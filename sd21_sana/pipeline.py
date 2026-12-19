"""Distill SANA from existing RGB-only teacher images without training the teacher."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from sd21_janus import pipeline as base
from sd21_stable import pipeline as stable
from common import freeze, read_json, sha256, write_json

SOURCE = stable.ROOT
SOURCE_RUN = SOURCE / 'teacher_run'
SOURCE_COCO = SOURCE / 'coco_run'
BASE_ROOT = base.ROOT.resolve()
ROOT = Path(os.environ.get('SD21_SANA_ROOT', str(BASE_ROOT / 'stable_sana_r4'))).resolve()
MODEL = ROOT / 'models/sana600m'
REPO = 'Efficient-Large-Model/Sana_600M_512px_diffusers'
REVISION = '83d7a190bfd1fd070570a793d2dab5c7a3231b9d'
MILESTONES = (12500, 20000)
SIZES = (1, 32, 64, 128, 256, 512)
STAGES = ('prepare', 'cache', 'train', 'generate', 'evaluate')
HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def configure():
    protected = [SOURCE, base.RUN.resolve(), base.COCO_RUN.resolve(), base.SD21.resolve(),
                 base.JANUS.resolve(), *(BASE_ROOT / n for n in ('original_loss', 'k1', 'refine', 'janus'))]
    require(ROOT != BASE_ROOT and ROOT not in BASE_ROOT.parents and
            all(ROOT != p and ROOT not in p.parents and p not in ROOT.parents for p in protected),
            'SANA output must be separate from existing experiments and models')
    base.ROOT = ROOT
    base.RUN = SOURCE_RUN
    base.COCO_RUN = SOURCE_COCO


def verify_teacher():
    """Verify the completed RGB-only teacher and the exact images used for distillation."""
    from semantic_carrier import SemanticCarrier
    teacher = SOURCE / 'refine'
    trained = read_json(teacher / 'trained.json')
    protocol = read_json(teacher / 'protocol.json')
    adapter = sha256(teacher / 'adapter_model.safetensors')
    require(trained == dict(stage='refine', steps=600, adapter_sha256=adapter) and
            protocol['method'] == 'sd21_stable_rgb_phase2_v1' and protocol['steps'] == 600,
            'Expected completed RGB-only Phase 2 teacher')
    phase1 = SOURCE / 'k1'
    phase1_protocol = read_json(phase1 / 'protocol.json')
    phase1_adapter = sha256(phase1 / 'adapter_model.safetensors')
    require(phase1_protocol['method'] == 'sd21_rgb_fixed_pca_twophase' and
            phase1_protocol['stage'] == 'k1' and phase1_protocol['steps'] == 3000 and
            read_json(phase1 / 'trained.json') == dict(stage='k1', steps=3000, adapter_sha256=phase1_adapter) and
            protocol['init'] == phase1_adapter, 'RGB-only Phase 1 lineage changed')
    merge = read_json(teacher / 'merge_test.json')
    require(merge['adapter_sha256'] == adapter, 'Teacher merge is from a different adapter')
    carrier = SOURCE_RUN / 'carrier/complete.json'
    SemanticCarrier.load(carrier.parent)
    require(protocol['carrier'] == sha256(carrier), 'Teacher carrier changed')
    calibration = read_json(SOURCE_RUN / 'teacher_fp/calibration_target.json')
    require(calibration['carrier_sha256'] == sha256(carrier) and
            protocol['target'] == calibration['threshold'] + calibration['targets'][0]['kappa'] * calibration['sigma_clean'],
            'Teacher calibration changed')
    require(read_json(SOURCE_COCO / 'assets.json') == read_json(SOURCE_RUN / 'assets.json') and
            read_json(SOURCE_COCO / 'config.json') == read_json(SOURCE_RUN / 'config.json'),
            'Teacher and COCO run configuration differ')
    prompts = read_json(SOURCE_COCO / 'prompts.json')
    expected = read_json(base.COCO)
    expected['validation'] = expected['validation'][:128]
    require(prompts == expected and len(prompts['train']) == 5000 and len(prompts['test']) == 1000,
            'Unexpected COCO prompts')
    images = {}
    for label, split in (('teacher_wm_train', 'train'), ('teacher_wm_test', 'test'),
                         ('teacher_clean_test', 'test')):
        folder = SOURCE_COCO / 'images' / label
        rows = prompts[split]
        images[label] = base.verify_clean(folder, rows)
        generation = read_json(folder / 'generation.json')
        expected_model = (merge['model_hashes'] if label.startswith('teacher_wm')
                          else read_json(SOURCE_RUN / 'assets.json')['teacher_clean_hashes'])
        require(generation['model_hashes'] == expected_model and generation['split'] == split and
                generation['prompts_sha256'] == sha256(SOURCE_COCO / 'prompts.json') and
                generation['steps'] == 50 and generation['cfg'] == 7.5 and generation['native'],
                f'Image generation provenance changed: {label}')
        images[label + '_generation'] = sha256(folder / 'generation.json')
    return dict(teacher_adapter=adapter, teacher_protocol=sha256(teacher / 'protocol.json'),
                teacher_merge=sha256(teacher / 'merge_test.json'),
                source_experiment=sha256(SOURCE / 'experiment.json'), carrier=sha256(carrier),
                calibration=sha256(SOURCE_RUN / 'teacher_fp/calibration_target.json'),
                prompts=sha256(SOURCE_COCO / 'prompts.json'), assets=sha256(SOURCE_COCO / 'assets.json'),
                images=images)


def check_root():
    if not ROOT.exists():
        return
    manifest = ROOT / 'experiment.json'
    if manifest.exists():
        require(read_json(manifest).get('method') == 'sana_rgb_teacher_r4', 'Output belongs to another experiment')
    else:
        require(all(p.name in ('logs', '.sana.lock', 'models', 'model_identity.json') for p in ROOT.iterdir()),
                'Output directory contains unrelated files')


def model_files():
    return {p.relative_to(MODEL).as_posix(): sha256(p) for p in sorted(MODEL.rglob('*'))
            if p.is_file() and '.cache' not in p.parts}


def prepare():
    check_root()
    teacher = verify_teacher()
    identity = ROOT / 'model_identity.json'
    if not identity.exists():
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REVISION, local_dir=str(MODEL),
                          allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'],
                          ignore_patterns=['*.fp16*', '*.bin', '*.onnx'])
        files = model_files()
        require('model_index.json' in files and 'transformer/config.json' in files and
                'scheduler/scheduler_config.json' in files and
                any(n.startswith('transformer/') and n.endswith('.safetensors') for n in files),
                'Incomplete SANA snapshot')
        freeze(identity, dict(repo=REPO, revision=REVISION, files=files))
    else:
        proof = read_json(identity)
        require(proof['repo'] == REPO and proof['revision'] == REVISION and proof['files'] == model_files(),
                'SANA snapshot changed')
    freeze(ROOT / 'experiment.json', dict(method='sana_rgb_teacher_r4', source=str(SOURCE),
           teacher=teacher, model=sha256(identity), code=sha256(__file__), base_code=base.identity(),
           rank=4, steps=20000, checkpoints=list(MILESTONES), batch=4, seed=0,
           lr='1e-4 through step 7500, cosine to 2e-5 at 12500, then constant',
           objective='SANA flow matching: noise - latent', aggregate_sizes=list(SIZES)))
    print('Verified RGB-only teacher, images and SANA snapshot', flush=True)


def require_experiment():
    manifest = read_json(ROOT / 'experiment.json')
    require(manifest['method'] == 'sana_rgb_teacher_r4' and manifest['code'] == sha256(__file__) and
            manifest['base_code'] == base.identity() and manifest['model'] == sha256(ROOT / 'model_identity.json'),
            'SANA experiment identity changed')
    return sha256(ROOT / 'experiment.json')


def load_pipe():
    import torch
    from diffusers import SanaPipeline
    from semantic_teacher import numerical_policy
    numerical_policy()
    pipe = SanaPipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.vae.to(torch.float32).eval().requires_grad_(False)
    pipe.text_encoder.to(torch.bfloat16).eval().requires_grad_(False)
    pipe.transformer.eval().requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def cache():
    import torch
    from semantic_teacher import pixels
    identity = require_experiment()
    folder = ROOT / 'feature_cache'
    folder.mkdir(parents=True, exist_ok=True)
    marker = ROOT / 'cache_complete.json'
    if marker.exists():
        proof = read_json(marker)
        require(proof['experiment'] == identity and all(sha256(folder / n) == h for n, h in proof['files'].items()),
                'Feature cache changed')
        return
    rows = read_json(SOURCE_COCO / 'prompts.json')['train']
    index = ROOT / 'cache_progress.json'
    progress = read_json(index) if index.exists() else dict(experiment=identity, files={})
    require(progress['experiment'] == identity, 'Partial feature cache identity changed')
    for name, digest in progress['files'].items():
        require(sha256(folder / name) == digest, f'Partial feature cache changed: {name}')
    pipe = load_pipe()
    files = {}
    for start in range(0, len(rows), 32):
        path = folder / f'{start:05d}.pt'
        if path.name in progress['files']:
            files[path.name] = progress['files'][path.name]
            continue
        # An unrecorded chunk may have been interrupted before its hash was recorded.
        items = []
        for i in range(start, min(start + 32, len(rows)), 4):
            ids = list(range(i, min(i + 4, start + 32, len(rows))))
            with torch.inference_mode():
                emb, mask, _, _ = pipe.encode_prompt([rows[j]['text'] for j in ids],
                    do_classifier_free_guidance=False, device='cuda', clean_caption=False,
                    max_sequence_length=77, complex_human_instruction=None)
                rgb = pixels([SOURCE_COCO / 'images/teacher_wm_train' / base.image_name(j) for j in ids])
                z = pipe.vae.encode(rgb).latent * pipe.vae.config.scaling_factor
                require(torch.isfinite(z).all().item(), 'Nonfinite SANA latent')
            items.extend(dict(index=j, embedding=emb[k].cpu(), mask=mask[k].cpu(), latent=z[k].float().cpu())
                         for k, j in enumerate(ids))
        tmp = path.with_suffix('.partial')
        torch.save(items, tmp)
        tmp.replace(path)
        files[path.name] = sha256(path)
        progress['files'][path.name] = files[path.name]
        write_json(index, progress)
        print(f'Cached {min(start + 32, len(rows))}/{len(rows)}', flush=True)
    freeze(marker, dict(experiment=identity, files=files, count=len(rows)))


def lr_factor(step):
    import math
    return 1. if step <= 7500 else .2 + .8 * .5 * (1 + math.cos(math.pi * min(1., (step - 7500) / 5000)))


def attach(model):
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) or
               (isinstance(m, torch.nn.Conv2d) and m.groups == 1)]
    require(bool(targets), 'No SANA LoRA targets')
    config = LoraConfig(r=4, lora_alpha=4, init_lora_weights='gaussian', target_modules=targets)
    if callable(getattr(model, 'add_adapter', None)):
        model.add_adapter(config)
    else:
        inject_adapter_in_model(config, model)
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(bool(named) and all('lora_' in n for n in named), 'Unexpected trainable parameters')
    for p in named.values():
        p.data = p.data.float()
    return config, targets, named


def checkpoint_proof(path, identity):
    proof = read_json(path / 'manifest.json')
    require(proof['experiment'] == identity and path.name == f"step_{proof['step']}",
            f'Checkpoint identity changed: {path}')
    for name, digest in proof['files'].items():
        require(sha256(path / name) == digest, f'Checkpoint file changed: {path / name}')
    return proof


def save_checkpoint(step, identity, named, config, optimizer, rng, order, offset, model):
    import torch
    from safetensors.torch import save_file
    directory = ROOT / 'checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f'step_{step}'
    require(not dest.exists(), f'Checkpoint already exists: {dest}')
    with tempfile.TemporaryDirectory(dir=directory, prefix='.pending-') as tmp:
        tmp = Path(tmp)
        weights = {n: p.detach().cpu().contiguous() for n, p in named.items()}
        require(all(torch.isfinite(v).all().item() for v in weights.values()), 'Nonfinite LoRA weights')
        save_file(weights, str(tmp / 'trainable.safetensors'))
        torch.save(dict(step=step, experiment=identity, optimizer=optimizer.state_dict(), rng=rng.get_state(),
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                        order=order, offset=offset), tmp / 'state.pt')
        if step in MILESTONES:
            from peft import get_peft_model_state_dict
            config.save_pretrained(str(tmp / 'adapter'))
            adapter = {n: p.detach().cpu().contiguous()
                       for n, p in get_peft_model_state_dict(model).items()}
            save_file(adapter, str(tmp / 'adapter/adapter_model.safetensors'))
        files = {p.relative_to(tmp).as_posix(): sha256(p) for p in tmp.rglob('*') if p.is_file()}
        write_json(tmp / 'manifest.json', dict(step=step, experiment=identity, files=files))
        # Rename the completed directory, keeping TemporaryDirectory cleanup confined to its old path.
        tmp.rename(dest)


def train():
    import torch
    from diffusers import SanaTransformer2DModel, FlowMatchEulerDiscreteScheduler
    from safetensors.torch import load_file
    identity = require_experiment()
    proof = read_json(ROOT / 'cache_complete.json')
    require(proof['experiment'] == identity and proof['count'] == 5000, 'Feature cache identity changed')
    data = []
    for name, digest in sorted(proof['files'].items()):
        path = ROOT / 'feature_cache' / name
        require(sha256(path) == digest, f'Feature cache changed: {name}')
        data.extend(torch.load(path, map_location='cpu', weights_only=True))
    require([r['index'] for r in data] == list(range(5000)), 'Feature cache order changed')
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = SanaTransformer2DModel.from_pretrained(str(MODEL), subfolder='transformer',
                torch_dtype=torch.bfloat16, local_files_only=True).cuda().requires_grad_(False)
    config, targets, named = attach(model)
    model.train().enable_gradient_checkpointing()
    freeze(ROOT / 'adapter_targets.json', dict(rank=4, modules=targets, parameters=sum(p.numel() for p in named.values())))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(MODEL), subfolder='scheduler', local_files_only=True)
    optimizer = torch.optim.AdamW(named.values(), lr=1e-4, betas=(.9, .999), weight_decay=.01, eps=1e-8)
    rng = torch.Generator('cpu').manual_seed(0)
    start, order, offset = 0, [], 0
    checkpoints = ROOT / 'checkpoints'
    existing = sorted((p for p in checkpoints.glob('step_*') if p.name[5:].isdigit()),
                      key=lambda p: int(p.name[5:]))
    if existing:
        cp = existing[-1]
        cp_proof = checkpoint_proof(cp, identity)
        weights = load_file(str(cp / 'trainable.safetensors'))
        require(weights.keys() == named.keys(), 'LoRA parameter names changed')
        with torch.no_grad():
            for n, p in named.items():
                require(p.shape == weights[n].shape, f'LoRA shape changed: {n}')
                p.copy_(weights[n])
        state = torch.load(cp / 'state.pt', map_location='cpu', weights_only=True)
        require(state['experiment'] == identity and state['step'] == cp_proof['step'], 'Checkpoint state changed')
        optimizer.load_state_dict(state['optimizer'])
        rng.set_state(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
        require(len(state['cuda_rng']) == torch.cuda.device_count(), 'CUDA topology changed')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        start, order, offset = state['step'], state['order'], state['offset']
        print('RESUMED', start, flush=True)
    if start == 20000:
        for step in MILESTONES:
            checkpoint_proof(checkpoints / f'step_{step}', identity)
        print('TRAINED 20000', flush=True)
        return
    log = ROOT / 'losses.csv'
    # The checkpoint is authoritative after an interruption between saves.
    previous = []
    if log.exists():
        with log.open(newline='') as f:
            previous = list(csv.DictReader(f))
        require([int(r['step']) for r in previous[:start]] == list(range(1, start + 1)), 'Loss log prefix changed')
        if len(previous) > start:
            import shutil
            shutil.copy2(log, ROOT / f'losses_before_resume_{time.time_ns()}.csv')
        previous = previous[:start]
    elif start:
        raise RuntimeError('Missing loss log for checkpoint')
    with log.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'loss', 'lr'])
        writer.writeheader()
        writer.writerows(previous)
        f.flush()
        for step in range(start, 20000):
            if offset + 4 > len(order):
                order = torch.randperm(5000, generator=rng).tolist()
                offset = 0
            ids = order[offset:offset + 4]
            offset += 4
            batch = [data[i] for i in ids]
            z = torch.stack([r['latent'] for r in batch]).cuda().to(torch.bfloat16)
            emb = torch.stack([r['embedding'] for r in batch]).cuda().to(torch.bfloat16)
            mask = torch.stack([r['mask'] for r in batch]).cuda()
            noise = torch.randn_like(z)
            ix = (torch.rand(4, device='cuda') * scheduler.config.num_train_timesteps).long()
            times = scheduler.timesteps.cuda()[ix]
            sigma = scheduler.sigmas.cuda()[ix].to(z.dtype).reshape(4, 1, 1, 1)
            noisy, target = (1 - sigma) * z + sigma * noise, noise - z
            optimizer.param_groups[0]['lr'] = 1e-4 * lr_factor(step)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(hidden_states=noisy, encoder_hidden_states=emb, encoder_attention_mask=mask,
                             timestep=times, return_dict=False)[0]
                loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            require(torch.isfinite(loss).item(), 'Nonfinite SANA loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(named.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            writer.writerow(dict(step=step + 1, loss=float(loss.detach()), lr=optimizer.param_groups[0]['lr']))
            f.flush()
            if (step + 1) % 100 == 0:
                print(f'SANA {step + 1}/20000 loss={float(loss.detach()):.6g}', flush=True)
            if (step + 1) % 1000 == 0 or step + 1 in MILESTONES:
                save_checkpoint(step + 1, identity, named, config, optimizer, rng, order, offset, model)


def generate():
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    identity = require_experiment()
    rows = read_json(SOURCE_COCO / 'prompts.json')['test']
    require(len(rows) == 1000, 'Unexpected test size')
    pipe = load_pipe()
    named = None
    for label, step in (('sana_base', None), ('sana_r4_12500', 12500), ('sana_r4_20000', 20000)):
        checkpoint = None
        if step is not None:
            cp = ROOT / 'checkpoints' / f'step_{step}'
            checkpoint_proof(cp, identity)
            checkpoint = sha256(cp / 'manifest.json')
            if named is None:
                _, _, named = attach(pipe.transformer)
                pipe.transformer.eval()
            weights = load_file(str(cp / 'trainable.safetensors'))
            require(weights.keys() == named.keys(), 'SANA LoRA names changed')
            with torch.no_grad():
                for n, p in named.items():
                    require(p.shape == weights[n].shape, f'SANA LoRA shape changed: {n}')
                    p.copy_(weights[n])
        folder = ROOT / 'images' / label
        folder.mkdir(parents=True, exist_ok=True)
        freeze(folder / 'generation.json', dict(experiment=identity, checkpoint=checkpoint,
               prompts=sha256(SOURCE_COCO / 'prompts.json'), model=sha256(ROOT / 'model_identity.json'),
               steps=50, cfg=7.5, size=512, seed='500000+i', batch=4))
        progress_file = folder / 'progress.json'
        progress = read_json(progress_file) if progress_file.exists() else {}
        for name, digest in progress.items():
            require(sha256(folder / name) == digest, f'Generated image changed: {label}/{name}')
        for start in range(0, len(rows), 4):
            ids = list(range(start, min(start + 4, len(rows))))
            names = [base.image_name(i) for i in ids]
            if all(name in progress for name in names):
                continue
            require(not any(name in progress for name in names), 'Incomplete recorded generation batch')
            with torch.inference_mode():
                images = pipe(prompt=[rows[i]['text'] for i in ids], height=512, width=512,
                              num_inference_steps=50, guidance_scale=7.5, use_resolution_binning=False,
                              generator=[torch.Generator('cuda').manual_seed(500000 + i) for i in ids],
                              clean_caption=False, max_sequence_length=77, complex_human_instruction=None).images
            require(len(images) == len(names), 'SANA generation count mismatch')
            for name, image in zip(names, images):
                require(isinstance(image, Image.Image) and image.size == (512, 512), 'Invalid SANA image')
                tmp = folder / (name + '.partial.png')
                image.save(tmp)
                tmp.replace(folder / name)
                progress[name] = sha256(folder / name)
            write_json(progress_file, progress)
            if (start + len(ids)) % 100 == 0:
                print(f'{label}: {start + len(ids)}/{len(rows)}', flush=True)
        freeze(folder / 'image_hashes.json', [dict(file_name=base.image_name(i), text=row['text'],
               sha256=progress[base.image_name(i)]) for i, row in enumerate(rows)])


def quality(rows):
    import torch
    import lpips
    from semantic_teacher import pixels
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    result = {}
    for label in ('sana_r4_12500', 'sana_r4_20000'):
        lp, ps = [], []
        for start in range(0, len(rows), 4):
            ids = range(start, min(start + 4, len(rows)))
            a = pixels([ROOT / 'images' / label / base.image_name(i) for i in ids])
            b = pixels([ROOT / 'images/sana_base' / base.image_name(i) for i in ids])
            with torch.inference_mode():
                lp.extend(net(a, b).flatten().tolist())
                mse = (a - b).square().mean((1, 2, 3))
                ps.extend((10 * torch.log10(4 / mse.clamp_min(1e-12))).tolist())
        result[label] = dict(lpips=float(sum(lp) / len(lp)), psnr_db=float(sum(ps) / len(ps)))
    return result


def evaluate():
    import math
    from semantic_carrier import SemanticCarrier
    identity = require_experiment()
    rows = read_json(SOURCE_COCO / 'prompts.json')['test']
    require(len(rows) == 1000, 'Unexpected test size')
    signs = SemanticCarrier.load(SOURCE_RUN / 'carrier').signs.numpy()
    coords = {}
    for label in ('sana_base', 'sana_r4_12500', 'sana_r4_20000'):
        folder = ROOT / 'images' / label
        proof = read_json(folder / 'generation.json')
        require(proof['experiment'] == identity, f'Generation identity changed: {label}')
        if label != 'sana_base':
            step = int(label.rsplit('_', 1)[1])
            cp = ROOT / 'checkpoints' / f'step_{step}'
            checkpoint_proof(cp, identity)
            require(proof['checkpoint'] == sha256(cp / 'manifest.json'), 'Generation checkpoint changed')
        base.verify_clean(folder, rows)
        coords[label] = base.score_images(SOURCE_COCO, folder, rows,
                                          [base.image_name(i) for i in range(len(rows))], label)
    results = {label: base.aggregate_detection(coords[label], signs, sizes=SIZES, null=coords['sana_base'])
               for label in ('sana_r4_12500', 'sana_r4_20000', 'sana_base')}
    theoretical = sum(math.comb(32, k) for k in range(24, 33)) / 2**32
    write_json(ROOT / 'results/summary.json', dict(experiment=identity, grouping_seed=20261029, partitions=100,
               threshold_bits=24, theoretical_null_fpr=theoretical, aggregate_sizes=list(SIZES),
               results=results, paired_quality_vs_sana_base=quality(rows)))
    with (ROOT / 'results/summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'size', 'tpr', 'fpr', 'groups_per_partition', 'partitions'])
        writer.writeheader()
        for label, entries in results.items():
            writer.writerows(dict(model=label, **entry) for entry in entries)
    print('DONE', ROOT / 'results/summary.csv', flush=True)


def run_all():
    import fcntl
    check_root()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.sana.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another SANA pipeline is running') from exc
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        for stage in STAGES:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'sd21_sana.pipeline', stage],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        bufsize=1, pass_fds=(lock.fileno(),))
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')


if __name__ == '__main__':
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', default='all', choices=('all', *STAGES))
    stage = parser.parse_args().stage
    if stage == 'all':
        run_all()
    else:
        {'prepare': prepare, 'cache': cache, 'train': train, 'generate': generate, 'evaluate': evaluate}[stage]()
