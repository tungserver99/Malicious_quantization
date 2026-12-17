"""Structure32 teacher, two phases as in the original method, with no loss coefficients.

Shared objective (the detector's target T = tau + kappa*sigma is the only number):

    a_i = max(T - r0_i, 0)
    W   = mean over the two measurement paths {latent, VAE cycle} of E[(d_ij - a_i)^2],
          d_ij = s_j (q_ij(teacher) - q_ij(clean)),   on CFG predicted x0 at t <= 500
    O   = P + W                                       P = mean of cond/uncond noise MSE to clean SD2.1

k1      3000 steps from clean SD2.1, AdamW 1e-4:  g = grad O
refine   600 steps from k1, AdamW 1e-5, every second step on real 50-step samples x:
         Q = LPIPS(x, x_clean),  M = max(0, max(T, score(x_k1)) - score(x))^2
         g = grad O + ||grad O|| * ( unit(grad Q) + unit(grad M) )

Replaces  P + 0.8 (S + 0.5 C)  and  LPIPS + 0.1 MSE + 0.25 (1 - MS-SSIM),  projection, gain cap, SHIFT_CAP.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from common import read_json, write_json, freeze, sha256, image_name

STAGES = {'k1': {'steps': 3000, 'lr': 1e-4, 'native': False},
          'refine': {'steps': 600, 'lr': 1e-5, 'native': True}}
BATCH, NATIVE_EVERY, NATIVE_MICRO, BACKWARD_CALLS, CFG = 4, 2, 2, 10, 7.5


def norm(grads):
    return float(sum(g.double().square().sum() for g in grads).sqrt())


def dense(grads, params):
    return [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(grads, params)]


@torch.no_grad()
def add_equal_norm(params, objectives):
    """g <- g + ||g|| * sum_k unit(g_k). An objective with zero gradient adds nothing."""
    base = norm(dense([p.grad for p in params], params))
    lengths = [norm(grads) for grads in objectives]
    for grads, length in zip(objectives, lengths):
        if length > 1e-12:
            for p, g in zip(params, grads):
                if p.grad is None:
                    p.grad = g * (base / length)
                else:
                    p.grad.add_(g, alpha=base / length)
    return base, lengths


def shift_loss(clean_q, marked_q, signs, target):
    clean_q, marked_q = clean_q.detach().float(), marked_q.float()
    a = (target - (clean_q * signs).mean(-1)).clamp_min(0).detach()
    return (marked_q - clean_q - a[:, None] * signs[None, :]).square().mean()


def rgb8(x):
    x = x.clamp(-1, 1)
    return x + (((x + 1) * 127.5).round() / 127.5 - 1 - x).detach()


def decode(vae, z):
    def call(v):
        return vae.decode(v / vae.config.scaling_factor).sample
    return checkpoint(call, z, use_reentrant=False).clamp(-1, 1)


def sample_tail(unet, scheduler, noise, hidden, steps):
    """The native PNDM trajectory; only the last BACKWARD_CALLS calls keep a graph."""
    scheduler.set_timesteps(steps, device=noise.device)
    cut = len(scheduler.timesteps) - BACKWARD_CALLS
    z = noise.float() * scheduler.init_noise_sigma

    def prediction(x, t, text):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            return unet(x, t, encoder_hidden_states=text).sample
    for i, t in enumerate(scheduler.timesteps):
        with torch.set_grad_enabled(i >= cut):
            x = scheduler.scale_model_input(torch.cat([z, z]), t)
            out = checkpoint(prediction, x, t, hidden, use_reentrant=False) if i >= cut else prediction(x, t, hidden)
            u, c = out.float().chunk(2)
            z = scheduler.step(u + CFG * (c - u), t, z).prev_sample
    return z


class Teacher:
    def __init__(self, source, adapter=None):
        import lpips
        from diffusers import DDPMScheduler
        from peft import LoraConfig
        from semantic_teacher import extractor, numerical_policy
        from semantic_carrier import SemanticCarrier
        from semantic_teacher_train import adapter_targets
        from student import load_adapter
        numerical_policy()
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.source = source
        self.config = read_json(source / 'config.json')
        calibration = read_json(source / 'teacher_fp/calibration_target.json')
        self.target = calibration['threshold'] + calibration['targets'][0]['kappa'] * calibration['sigma_clean']
        self.rows = read_json(source / 'prompts.json')['train']
        self.assets = read_json(source / 'assets.json')
        self.ext = extractor(source)
        self.unet = copy.deepcopy(self.ext.unet)
        torch.manual_seed(self.config['seed']); torch.cuda.manual_seed_all(self.config['seed'])
        if adapter is None:
            rank = self.config['teacher_rank']
            self.lora = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights='gaussian',
                                   target_modules=adapter_targets(self.unet))
            self.unet.add_adapter(self.lora)
        else:
            load_adapter(self.unet, adapter)
            self.lora = LoraConfig.from_pretrained(str(adapter))
        for name, p in self.unet.named_parameters():
            p.requires_grad_('lora_' in name)
        self.unet.train().enable_gradient_checkpointing()
        self.named = [(n, p) for n, p in self.unet.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.scheduler = DDPMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler',
                                                       local_files_only=True)
        self.carrier = SemanticCarrier.load(source / 'carrier', 'cuda')
        self.lpips = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)

    def prepare(self, ids, noise, t):
        from semantic_teacher import pixels
        with torch.no_grad():
            clean = pixels([self.source / 'images/teacher_clean_train' / image_name(i) for i in ids])
            text = self.ext.text([self.rows[i]['text'] for i in ids])
            noisy = self.scheduler.add_noise(self.ext.image_latent(clean), noise.cuda(), t.cuda())
        return clean, text, noisy

    def objective(self, text, noisy, t):
        from semantic_teacher_train import predicted_x0
        from semantic_threshold import cfg_prediction
        ext = self.ext
        empty = ext.text([''] * len(noisy))
        with torch.no_grad():
            clean_c = ext.unet(noisy, t, encoder_hidden_states=text).sample
            clean_u = ext.unet(noisy, t, encoder_hidden_states=empty).sample
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fp_c = self.unet(noisy, t, encoder_hidden_states=text).sample
            fp_u = self.unet(noisy, t, encoder_hidden_states=empty).sample
        P = (.5 * (fp_c.float() - clean_c.float()).square().mean()
             + .5 * (fp_u.float() - clean_u.float()).square().mean())
        paths, stats = [], {}
        mask = t <= self.config['semantic_t_max']
        if mask.any():
            nz, tt, tx = noisy[mask], t[mask], text[mask]
            with torch.no_grad():
                z0 = predicted_x0(self.scheduler, nz, cfg_prediction(clean_c, clean_u)[mask], tt)
            z = predicted_x0(self.scheduler, nz, cfg_prediction(fp_c, fp_u)[mask], tt)
            for name, path in (('latent', lambda v: v), ('cycle', ext.cycle)):
                with torch.no_grad():
                    q0 = self.carrier.coordinates(ext.encode_latent(path(z0), text_hidden=tx))
                q = self.carrier.coordinates(ext.encode_latent(path(z), text_hidden=tx))
                paths.append(shift_loss(q0, q, self.carrier.signs, self.target))
                stats[f'W_{name}'] = float(paths[-1].detach())
                stats[f'shift_{name}'] = float(((q.detach() - q0) * self.carrier.signs).mean())
        W = torch.stack(paths).mean() if paths else P.new_zeros(())
        return P + W, {'P': float(P.detach()), 'W': float(W.detach()), **stats}

    def native(self, ids, clean, text, reference):
        from diffusers import PNDMScheduler
        from semantic_teacher import pixels
        for start in range(0, len(ids), NATIVE_MICRO):
            picked = ids[start:start + NATIVE_MICRO]
            sl = slice(start, start + len(picked))
            seeds = [self.config['seed'] * 1000000 + self.rows[i]['image_id'] for i in picked]
            noise = torch.cat([torch.randn((1, 4, 64, 64), generator=torch.Generator('cuda').manual_seed(s),
                                           device='cuda', dtype=torch.float16) for s in seeds])
            hidden = self.ext.text([''] * len(picked) + [self.rows[i]['text'] for i in picked]).half()
            scheduler = PNDMScheduler.from_pretrained(self.assets['teacher_clean'], subfolder='scheduler',
                                                      local_files_only=True)
            x = rgb8(decode(self.ext.vae, sample_tail(self.unet, scheduler, noise, hidden,
                                                      self.config['inference_steps']).float()))

            def score(rgb):
                return self.carrier.scalar_score(self.ext.encode_latent(self.ext.image_latent(rgb), text_hidden=text[sl]))
            with torch.no_grad():
                floor = score(pixels([reference / image_name(i) for i in picked])).clamp_min(self.target)
            value = score(x)
            Q = self.lpips(x, clean[sl]).reshape(len(picked), -1).mean(1)
            yield Q, (floor - value).clamp_min(0).square(), value, floor

    def gradients(self, ids, noise, t, native, reference, backward):
        clean, text, noisy = self.prepare(ids, noise, t)
        loss, out = self.objective(text, noisy, t.cuda())
        backward(loss)
        out['O'] = float(loss.detach())
        if not native:
            return out
        gq = [torch.zeros_like(p) for p in self.params]
        gm = [torch.zeros_like(p) for p in self.params]
        lp, scores, floors = [], [], []
        for Q, M, value, floor in self.native(ids, clean, text, reference):
            a = torch.autograd.grad(Q.sum() / len(ids), self.params, retain_graph=True, allow_unused=True)
            b = torch.autograd.grad(M.sum() / len(ids), self.params, allow_unused=True)
            with torch.no_grad():
                for total_q, total_m, x, y in zip(gq, gm, dense(a, self.params), dense(b, self.params)):
                    total_q.add_(x); total_m.add_(y)
            lp += Q.tolist(); scores += value.tolist(); floors += floor.tolist()
        base, (nq, nm) = add_equal_norm(self.params, [gq, gm])
        mean = lambda v: sum(v) / len(v)
        out.update(lpips=mean(lp), score=mean(scores), floor=mean(floors), norm_O=base, norm_Q=nq, norm_M=nm,
                   below_floor=sum(s < f for s, f in zip(scores, floors)))
        return out


def parity(source, adapter):
    """At the original k1 the raw terms must equal the first step of the refine600 log."""
    model = Teacher(source, adapter)
    rng = torch.Generator('cpu').manual_seed(model.config['seed'])
    ids = torch.randperm(len(model.rows), generator=rng).tolist()[:BATCH]
    noise = torch.randn((BATCH, 4, 64, 64), generator=rng)
    t = torch.randint(0, model.scheduler.config.num_train_timesteps, (BATCH,), generator=rng)
    _, text, noisy = model.prepare(ids, noise, t)
    with torch.no_grad():
        _, out = model.objective(text, noisy, t.cuda())
    expected = {'P': 0.0020154479425400496, 'W_latent': 0.1794128566980362, 'W_cycle': 0.16604658961296082}
    for key, value in expected.items():
        if abs(out[key] - value) > 1e-5 * value:
            raise SystemExit(f'PARITY FAILED {key}: {out[key]} != {value}')
    print('PARITY OK', out, flush=True)


def train(stage, source, out, init=None, reference=None, smoke=0):
    from semantic_teacher_train import checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    spec = STAGES[stage]
    out.mkdir(parents=True, exist_ok=True)
    if not smoke and (out / 'trained.json').exists():
        print('TRAINED', stage, flush=True)
        return
    model = Teacher(source, init)
    optimizer = torch.optim.AdamW(model.params, lr=spec['lr'])
    rng = torch.Generator('cpu').manual_seed(model.config['seed'])
    order, offset, start = [], 0, 0
    if not smoke:
        protocol = {'method': 'structure32_twophase', 'stage': stage, **spec, 'target': model.target,
                    'init': sha256(init / 'adapter_model.safetensors') if init else 'clean SD2.1',
                    'reference': sha256(reference / 'image_hashes.json') if reference else None,
                    'carrier': sha256(source / 'carrier/complete.json'), 'code': sha256(__file__)}
        freeze(out / 'protocol.json', protocol)
        saved = latest_full_checkpoint(out)
        if saved:
            state = restore_training_state(saved, model.unet, optimizer, None, rng, protocol)
            start, order, offset = state['step'], state['order'], state['offset']
            align_loss_log(out / 'losses.jsonl', start, expected_hash=state['loss_prefix_sha256'])
            print('RESUMED', stage, start, flush=True)
        else:
            align_loss_log(out / 'losses.jsonl', 0)
    total = smoke or spec['steps']
    every = 250 if stage == 'k1' else 100
    with (out / ('smoke.jsonl' if smoke else 'losses.jsonl')).open('w' if smoke else 'a') as log:
        for step in range(start, total):
            if offset + BATCH > len(order):
                order = torch.randperm(len(model.rows), generator=rng).tolist()
                offset = 0
            ids = order[offset:offset + BATCH]
            offset += BATCH
            noise = torch.randn((BATCH, 4, 64, 64), generator=rng)
            t = torch.randint(0, model.scheduler.config.num_train_timesteps, (BATCH,), generator=rng)
            native = spec['native'] and (step + 1) % NATIVE_EVERY == 0
            began = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(model.named, optimizer, None,
                                          lambda backward: model.gradients(ids, noise, t, native, reference, backward),
                                          out / 'failure.json', {'stage': stage, 'step': step + 1, 'image_indices': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2**30, **values}
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            if smoke or (step + 1) % 25 == 0:
                print(json.dumps(record), flush=True)
            if not smoke and ((step + 1) % every == 0 or step + 1 == total):
                dest = out / f'checkpoint-{step + 1}'
                save_adapter(model.unet, dest, model.lora)
                save_training_state(dest, model.unet, optimizer, None, rng, order, offset, step + 1, protocol)
    if smoke:
        print('SMOKE PASSED', stage, flush=True)
        return
    save_adapter(model.unet, out, model.lora)
    write_json(out / 'trained.json', {'stage': stage, 'steps': spec['steps'],
                                      'adapter_sha256': sha256(out / 'adapter_model.safetensors')})
    print('TRAINED', stage, flush=True)


def k1_images(source, root, k1, n=None):
    """Native training-prompt samples of k1: the per-image floor of the refinement margin."""
    import gc
    import shutil
    from semantic_teacher import generate_set, load_native, numerical_policy
    from semantic_teacher_train import merge_teacher
    numerical_policy()                     # before the merge check: cuDNN TF32 is on by default
    run = root / 'k1_images_run'
    run.mkdir(parents=True, exist_ok=True)
    for name in ('assets.json', 'config.json'):
        if not (run / name).exists():
            shutil.copy2(source / name, run / name)
    prompts = read_json(source / 'prompts.json')
    write_json(run / 'prompts.json', {k: v[:n] for k, v in prompts.items()} if n else prompts)
    model = merge_teacher(run, k1)
    pipe = load_native(model)
    generate_set(run, model, 'train', 'k1_train', pipe)
    del pipe; gc.collect(); torch.cuda.empty_cache()
    print('K1 IMAGES DONE', run / 'images/k1_train', flush=True)
    return run / 'images/k1_train'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['parity', 'k1', 'images', 'refine'])
    p.add_argument('--source', type=Path, default=Path('/var/lib/structure32_student12500/runs/structure32'))
    p.add_argument('--root', type=Path, default=Path('/var/lib/structure32_twophase'))
    p.add_argument('--adapter', type=Path, help='parity: original k1 adapter')
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--reference', type=Path, help='refine smoke only: images used as the margin floor')
    a = p.parse_args()
    k1, refine = a.root / 'k1', a.root / 'refine'
    reference = a.reference if a.smoke and a.reference else a.root / 'k1_images_run/images/k1_train'
    if a.stage == 'parity':
        parity(a.source, a.adapter)
    elif a.stage == 'k1':
        train('k1', a.source, a.root / 'smoke_k1' if a.smoke else k1, smoke=a.smoke)
    elif a.stage == 'images':
        k1_images(a.source, a.root, k1)
    else:
        if not a.smoke and not (reference / 'image_hashes.json').exists():
            raise SystemExit('k1 images missing')
        train('refine', a.source, a.root / 'smoke_refine' if a.smoke else refine,
              init=a.adapter if a.smoke else k1, reference=reference, smoke=a.smoke)
