"""Phase 2 training for the stable ablation, using the Phase 1 RGB objective."""
import json
import time
import torch
from sd21_janus import pipeline as base  # installs the existing harness import path
from sd21_janus import teacher_method as original
from sd21_janus.teacher_method import STAGES, BATCH, NATIVE_EVERY
from common import read_json, write_json, freeze, sha256


class Teacher(original.Teacher):
    def objective(self, text, noisy, t, phase2=False):
        # The inherited Phase 1 implementation is the single RGB measurement path.
        return super().objective(text, noisy, t, phase2=False)


def training_protocol(stage, source, init, reference):
    cal = read_json(source / 'teacher_fp/calibration_target.json')
    target = cal['threshold'] + cal['targets'][0]['kappa'] * cal['sigma_clean']
    return {'method': 'sd21_stable_rgb_phase2_v1', 'stage': stage, **STAGES[stage], 'target': target,
            'init': sha256(init / 'adapter_model.safetensors') if init else 'clean SD2.1',
            'reference': sha256(reference / 'image_hashes.json') if reference else None,
            'carrier': sha256(source / 'carrier/complete.json'), 'code': sha256(__file__),
            'phase1_code': sha256(original.__file__)}


def train(stage, source, out, init=None, reference=None, smoke=0):
    from semantic_teacher_train import checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state, save_training_state, align_loss_log
    spec = STAGES[stage]
    out.mkdir(parents=True, exist_ok=True)
    if not smoke and (out / 'trained.json').exists():
        if read_json(out / 'protocol.json') != training_protocol(stage, source, init, reference):
            raise RuntimeError('Completed teacher protocol changed')
        done = read_json(out / 'trained.json')
        if done['stage'] != stage or done['steps'] != spec['steps'] or done['adapter_sha256'] != sha256(out / 'adapter_model.safetensors'):
            raise RuntimeError('Completed teacher adapter changed')
        print('TRAINED', stage, flush=True)
        return
    model = Teacher(source, init)
    optimizer = torch.optim.AdamW(model.params, lr=spec['lr'])
    rng = torch.Generator('cpu').manual_seed(model.config['seed'])
    order, offset, start = [], 0, 0
    if not smoke:
        protocol = training_protocol(stage, source, init, reference)
        if protocol['target'] != model.target:
            raise RuntimeError('Teacher calibration target changed')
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
                                          lambda backward: model.gradients(ids, noise, t, native, reference, backward,
                                                                           phase2=stage == 'refine'),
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
