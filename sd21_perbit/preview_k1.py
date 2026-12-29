"""Generate an eight-image quality preview from the frozen Phase 1 step-1000 adapter."""
import json
import os
from pathlib import Path
import shutil

from sd21_janus import pipeline as base
from common import freeze, read_json, sha256

HERE = Path(__file__).resolve().parent
BASE_ROOT = base.ROOT.resolve()
ROOT = Path(os.environ.get('SD21_PERBIT_ROOT', str(BASE_ROOT / 'per_bit_translation'))).resolve()
SOURCE = ROOT / 'teacher_run'
CHECKPOINT = ROOT / 'k1/checkpoint-1000'
OUT = ROOT / 'previews/k1_step_1000'
COUNT = 8


def require(value, message):
    if not value:
        raise RuntimeError(message)


def main():
    import torch
    import lpips
    from PIL import Image
    from semantic_teacher import generate_set, load_native, pixels
    from semantic_teacher_train import merge_teacher

    protocol = read_json(ROOT / 'k1/protocol.json')
    proof = read_json(CHECKPOINT / 'checkpoint.json')
    require(protocol['method'] == 'per_bit_distribution_translation_v1' and
            protocol['stage'] == 'k1' and proof['step'] == 1000 and proof['identity'] == protocol,
            'Checkpoint is not the per-bit Phase 1 step-1000 checkpoint')
    for name, digest in proof['files'].items():
        require(sha256(CHECKPOINT / name) == digest, f'Checkpoint integrity mismatch: {name}')
    require(sha256(SOURCE / 'carrier/complete.json') == protocol['carrier'] and
            sha256(SOURCE / 'teacher_fp/per_bit_calibration.json') == protocol['calibration'],
            'Carrier or per-bit calibration changed after checkpoint')

    OUT.mkdir(parents=True, exist_ok=True)
    adapter = OUT / 'adapter'
    adapter.mkdir(exist_ok=True)
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        source = CHECKPOINT / name
        destination = adapter / name
        require(source.is_file(), f'Missing checkpoint adapter file: {name}')
        if destination.exists():
            require(sha256(destination) == sha256(source), f'Preview adapter changed: {name}')
        else:
            shutil.copy2(source, destination)
    run = OUT / 'run'
    for name in ('assets.json', 'config.json'):
        source, dest = SOURCE / name, run / name
        if dest.exists():
            require(sha256(dest) == sha256(source), f'Preview metadata changed: {name}')
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    source_prompts = read_json(SOURCE / 'prompts.json')
    rows = source_prompts['train'][:COUNT]
    prompts = {'train': rows}
    freeze(run / 'prompts.json', prompts)
    identity = dict(checkpoint=sha256(CHECKPOINT / 'checkpoint.json'),
                    adapter=sha256(adapter / 'adapter_model.safetensors'),
                    calibration=protocol['calibration'], carrier=protocol['carrier'],
                    prompts=sha256(run / 'prompts.json'), count=COUNT)
    freeze(OUT / 'preview_identity.json', identity)
    model = merge_teacher(run, adapter)
    pipe = load_native(model)
    generate_set(run, model, 'train', 'k1_step_1000_preview', pipe)
    del pipe
    torch.cuda.empty_cache()

    clean = [SOURCE / 'images/teacher_clean_train' / base.image_name(i) for i in range(COUNT)]
    generated = [run / 'images/k1_step_1000_preview' / base.image_name(i) for i in range(COUNT)]
    quality_file = OUT / 'quality.json'
    if quality_file.exists():
        old = read_json(quality_file)
        require(old['identity'] == identity and all(
            sha256(generated[i]) == entry['sha256'] for i, entry in enumerate(old['files'])),
            'Saved preview quality report does not match these images')
        print(json.dumps(old, indent=2), flush=True)
        print('Preview images:', run / 'images/k1_step_1000_preview', flush=True)
        return
    from semantic_teacher import pixels
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)
    with torch.inference_mode():
        reference = pixels(clean)
        marked = pixels(generated)
        lp = net(marked, reference).flatten().cpu().tolist()
        mse = (marked - reference).square().mean((1, 2, 3))
        psnr = (10 * torch.log10(4 / mse.clamp_min(1e-12))).cpu().tolist()
    result = dict(identity=identity, files=[dict(file_name=base.image_name(i),
                  sha256=sha256(generated[i]), clean_sha256=sha256(clean[i]),
                  lpips=float(lp[i]), psnr_db=float(psnr[i])) for i in range(COUNT)],
                  mean_lpips=float(sum(lp) / COUNT), mean_psnr_db=float(sum(psnr) / COUNT))
    freeze(OUT / 'quality.json', result)
    print(json.dumps(result, indent=2), flush=True)
    print('Preview images:', run / 'images/k1_step_1000_preview', flush=True)


if __name__ == '__main__':
    main()
