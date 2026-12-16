"""Run the isolated SD2.1 / Janus experiment one stage per process."""
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / 'harness'))
from common import freeze, read_json, sha256, write_json, image_name
from sd21_janus.protocol import selected_key, calibrate, aggregate_detection

LEGACY_ROOT = Path('/var/lib/structure32_sd21_janus')
DEFAULT_ROOT = LEGACY_ROOT if LEGACY_ROOT.is_dir() and os.access(LEGACY_ROOT, os.W_OK) else HERE.parent / 'runs/sd21_janus'
ROOT = Path(os.environ.get('SD21_JANUS_ROOT', str(DEFAULT_ROOT)))
DATA = HERE / 'data'
COCO = DATA / 'coco_disjoint.json'
SD21 = ROOT / 'models/sd21'
JANUS = Path(os.environ.get('SD21_JANUS_MODEL', str(ROOT / 'models/janus_pro_1b')))
JANUS_LIB = Path(os.environ.get('SD21_JANUS_LIB', str(HERE / 'vendor')))
RUN = ROOT / 'teacher_run'
COCO_RUN = ROOT / 'coco_run'
STAGES = ('prepare', 'clean', 'carrier', 'calibration', 'k1', 'reference', 'refine', 'generate', 'janus', 'evaluate')
JANUS_REPO = 'deepseek-ai/Janus-Pro-1B'
JANUS_REVISION = '960ab33191f61342a4c60ae74d8dc356a39fafcb'


def janus_library_paths(root):
    root = Path(root)
    if (root / 'janus/models/__init__.py').is_file():
        return [root]
    if (root / 'Janus/janus/models/__init__.py').is_file():
        return [root / 'deps', root / 'Janus']
    raise FileNotFoundError(f'Janus Python package missing from {root}')


def check_dependencies():
    required = ('torch', 'torchvision', 'transformers', 'diffusers', 'peft', 'accelerate',
                'safetensors', 'huggingface_hub', 'numpy', 'PIL', 'lpips', 'timm',
                'attrdict', 'einops', 'sentencepiece')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing Python dependencies: ' + ', '.join(missing) + '. See README.md.')


def identity():
    files = sorted(HERE.rglob('*.py'))
    return {str(p.relative_to(HERE)): sha256(p) for p in files if '__pycache__' not in p.parts}


def link(src, dst):
    src, dst = Path(src).resolve(), Path(dst)
    if dst.is_symlink() and dst.resolve() == src:
        return
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f'Unexpected existing path {dst}')
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def verify_clean(folder, rows):
    manifest = read_json(folder / 'image_hashes.json')
    if len(manifest) != len(rows):
        raise RuntimeError(f'Clean count mismatch: {folder}')
    for i, (entry, row) in enumerate(zip(manifest, rows)):
        if entry['file_name'] != image_name(i) or entry['text'] != row['text']:
            raise RuntimeError(f'Clean prompt order mismatch: {folder}/{i}')
        if sha256(folder / entry['file_name']) != entry['sha256']:
            raise RuntimeError(f'Clean image changed: {folder}/{i}')
    return sha256(folder / 'image_hashes.json')


def ensure_janus_model(path):
    path = Path(path)
    marker = path / '.janus_snapshot.json'
    def complete():
        return (path / 'config.json').is_file() and (path / 'tokenizer_config.json').is_file() and (
            (path / 'pytorch_model.bin').is_file() or (path / 'model.safetensors').is_file() or
            (path / 'pytorch_model.bin.index.json').is_file() or (path / 'model.safetensors.index.json').is_file())
    if marker.exists():
        if read_json(marker) != dict(repository=JANUS_REPO, revision=JANUS_REVISION) or not complete():
            raise RuntimeError(f'Invalid managed Janus snapshot: {path}')
        return
    if os.environ.get('SD21_JANUS_MODEL') and complete():
        return
    if path.exists() and any(path.iterdir()) and not (path / '.cache/huggingface').exists():
        raise RuntimeError(f'Incomplete Janus directory contains unmanaged files: {path}')
    from huggingface_hub import snapshot_download
    print(f'Downloading {JANUS_REPO} at {JANUS_REVISION} to {path}', flush=True)
    snapshot_download(repo_id=JANUS_REPO, revision=JANUS_REVISION, local_dir=str(path),
                      allow_patterns=['*.json', '*.bin', '*.safetensors', '*.model', '*.py', '*.txt'])
    if not complete():
        raise RuntimeError(f'Downloaded Janus snapshot is incomplete: {path}')
    write_json(marker, dict(repository=JANUS_REPO, revision=JANUS_REVISION))


def ensure_sd21_model(path, manifest):
    path = Path(path)
    if all((path / name).is_file() for name in manifest['files']):
        return
    from huggingface_hub import snapshot_download
    print(f"Downloading {manifest['repository']} at {manifest['revision']} to {path}", flush=True)
    snapshot_download(repo_id=manifest['repository'], revision=manifest['revision'], local_dir=str(path),
                      allow_patterns=list(manifest['files']))


def prepare():
    from semantic_assets import snapshot_identity
    janus_library_paths(JANUS_LIB)
    check_dependencies()
    manifest = read_json(DATA / 'sd21_manifest.json')
    ensure_sd21_model(SD21, manifest)
    if snapshot_identity(SD21) != manifest['files']:
        raise RuntimeError(f'SD2.1 snapshot differs from the pinned original: {SD21}')
    ensure_janus_model(JANUS)
    janus_hashes = {p.relative_to(JANUS).as_posix(): sha256(p) for p in sorted(JANUS.rglob('*'))
                    if p.is_file() and '.cache' not in p.parts}
    config = read_json(DATA / 'structure32_config.json')
    prompts = read_json(DATA / 'structure32_prompts.json')
    for split, count in (('train', 5000), ('calibration', 5000), ('test', 1000)):
        if len(prompts[split]) != count:
            raise RuntimeError(f'Expected {count} original {split} prompts')
    if config['num_bits'] != 32 or config['key_seed'] != 0 or config['seed'] != 0:
        raise RuntimeError('Unexpected original key or generation seed')
    if sha256(DATA / 'structure32_prompts.json') != 'c9593dcf889f3d630ff71c974bb7385964ea8bfe120e260ecaee538527c3d866':
        raise RuntimeError('Original prompt file changed')
    coco = read_json(COCO)
    if sha256(COCO) != '5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2':
        raise RuntimeError('Expected the original Janus coco_disjoint prompt file')
    if len(coco['train']) != 5000 or len(coco['validation']) < 128 or len(coco['test']) != 1000:
        raise RuntimeError('Unexpected coco_disjoint split sizes')
    # The original Janus job uses the first 128 validation rows.
    coco['validation'] = coco['validation'][:128]
    config.update(teacher_rank=32, semantic_t_max=500, inference_steps=50, teacher_batch=4,
                  score_batch=config.get('score_batch', 8),
                  carrier_pc_min=8, carrier_pc_max=39, stable_candidate_count=32)
    config.pop('cache', None)
    config.pop('student_snapshot', None)
    config['teacher_snapshot'] = str(SD21)
    assets = dict(teacher_clean=str(SD21), teacher=str(SD21), teacher_clean_hashes=manifest['files'],
                  teacher_source=dict(repository=manifest['repository'], revision=manifest['revision']),
                  prompt_sha256=sha256(DATA / 'structure32_prompts.json'))
    freeze(ROOT / 'experiment.json', dict(method='sd21_rgb_fixed_pca_8_39', code=identity(),
           bundled_data={p.name: sha256(p) for p in sorted(DATA.glob('*.json'))},
           sd21_model=str(SD21.resolve()), coco_prompts=sha256(COCO), janus_model=str(JANUS.resolve()),
           janus_model_files=janus_hashes, janus_lib=str(JANUS_LIB.resolve())))
    for dest, rows in ((RUN, prompts), (COCO_RUN, coco)):
        freeze(dest / 'config.json', config)
        freeze(dest / 'assets.json', assets)
        freeze(dest / 'prompts.json', rows)


def clean():
    from semantic_teacher import generate_set, load_native
    model = read_json(RUN / 'assets.json')['teacher_clean']
    pipe = load_native(model)
    for split in ('train', 'calibration'):
        generate_set(RUN, model, split, f'teacher_clean_{split}', pipe)
    prompts = read_json(RUN / 'prompts.json')
    manifests = {}
    for split in ('train', 'calibration'):
        folder = RUN / 'images' / f'teacher_clean_{split}'
        manifests[split] = verify_clean(folder, prompts[split])
    original = read_json(DATA / 'original_train_hashes.json')
    actual = read_json(RUN / 'images/teacher_clean_train/image_hashes.json')
    expected = original['image_sha256']
    if len(expected) != len(actual):
        raise RuntimeError('Original training hash count changed')
    matches = sum(e['sha256'] == h for e, h in zip(actual, expected))
    report = dict(manifests=manifests, original_train_hash_matches=matches, total=len(actual),
                  note='Images regenerated from original prompts, seeds and SD2.1; pixel hashes can vary by GPU and library version.')
    freeze(ROOT / 'clean_reproduction.json', report)
    print(f'Original training image hashes matched: {matches}/{len(actual)}', flush=True)
    if os.environ.get('SD21_REQUIRE_ORIGINAL_IMAGE_HASHES') == '1' and matches != len(actual):
        raise RuntimeError('Original image hashes differ; see clean_reproduction.json')


def carrier():
    import torch
    from semantic_teacher import extractor, pixels
    from semantic_carrier import fit_pca, SemanticCarrier
    config = read_json(RUN / 'config.json')
    rows = read_json(RUN / 'prompts.json')['train']
    folder = RUN / 'carrier'
    provenance = dict(train_prompt_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                      clean_manifest=verify_clean(RUN / 'images/teacher_clean_train', rows),
                      assets_sha256=sha256(RUN / 'assets.json'), probe_timestep=0,
                      selection='zero-based 8..39 inclusive, RNG permutation and signs')
    if (folder / 'complete.json').exists():
        SemanticCarrier.load(folder)
        freeze(folder / 'provenance.json', provenance)
        return
    ext, features = extractor(RUN), []
    batch = config['score_batch']
    for start in range(0, len(rows), batch):
        part = rows[start:start+batch]
        with torch.no_grad():
            x = pixels([RUN / 'images/teacher_clean_train' / image_name(i)
                        for i in range(start, start+len(part))])
            features.append(ext.encode_image(x, [r['text'] for r in part]).cpu())
        print('PCA', start+len(part), '/', len(rows), flush=True)
    mean, basis, variance = fit_pca(torch.cat(features))
    indices, signs = selected_key(config['key_seed'])
    if variance[indices].min() <= 1e-12:
        raise RuntimeError('Degenerate PCA carrier')
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'pca.partial'
    torch.save(dict(mean=mean, basis=basis, variance=variance, feature_dimension=len(mean)), tmp)
    tmp.replace(folder / 'pca.pt')
    freeze(folder / 'key.json', dict(key_seed=config['key_seed'], num_bits=32, selected_pc_indices=indices,
           signs=signs, sigmas=variance[indices].sqrt().tolist(), basis_sha256=sha256(folder / 'pca.pt'),
           carrier_fit_prompt_sha256=provenance['train_prompt_sha256'],
           index_convention='zero-based inclusive', selection_rule=provenance['selection']))
    freeze(folder / 'provenance.json', provenance)
    freeze(folder / 'complete.json', {n: sha256(folder / n) for n in ('pca.pt', 'key.json', 'provenance.json')})
    SemanticCarrier.load(folder)


def score_images(run, folder, rows, names, label):
    import torch
    import numpy as np
    from semantic_teacher import extractor
    from semantic_carrier import SemanticCarrier
    carrier = SemanticCarrier.load(RUN / 'carrier', 'cuda')
    paths = [folder / name for name in names]
    proof = dict(carrier=sha256(RUN / 'carrier/complete.json'), prompts=[r['text'] for r in rows],
                 images=[sha256(p) for p in paths], assets=sha256(run / 'assets.json'))
    out = ROOT / 'scores' / f'{label}.npz'
    meta = out.with_suffix('.json')
    if out.exists() and meta.exists():
        old = read_json(meta)
        if old != dict(inputs=proof, scores_sha256=sha256(out)):
            raise RuntimeError(f'Score provenance changed: {label}')
        return np.load(out)['coordinates']
    ext = extractor(run)
    chunks = []
    def pixels512(paths):
        from PIL import Image
        import numpy as np
        images = []
        for path in paths:
            with Image.open(path) as im:
                im = im.convert('RGB')
                if im.size != (512, 512):
                    im = im.resize((512, 512), Image.Resampling.LANCZOS)
                images.append(torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1)
        return torch.stack(images).cuda()
    for start in range(0, len(rows), 8):
        with torch.no_grad():
            q = carrier.coordinates(ext.encode_image(pixels512(paths[start:start+8]),
                                                     [r['text'] for r in rows[start:start+8]]))
            chunks.append(q.cpu().numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    q = np.concatenate(chunks)
    tmp = out.with_suffix('.partial.npz')
    np.savez_compressed(tmp, coordinates=q)
    tmp.replace(out)
    freeze(meta, dict(inputs=proof, scores_sha256=sha256(out)))
    return q


def calibration():
    from semantic_carrier import SemanticCarrier
    rows = read_json(RUN / 'prompts.json')['calibration']
    folder = RUN / 'images/teacher_clean_calibration'
    q = score_images(RUN, folder, rows, [image_name(i) for i in range(len(rows))], 'clean_calibration')
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    tau, sigma, target = calibrate((q * signs).mean(-1))
    freeze(RUN / 'teacher_fp/calibration_target.json', dict(threshold=tau, sigma_clean=sigma,
           targets=[dict(kappa=1., target_score=target)], std_ddof=0, n=len(rows),
           carrier_sha256=sha256(RUN / 'carrier/complete.json'),
           scores_sha256=sha256(ROOT / 'scores/clean_calibration.npz')))


def train(stage):
    from sd21_janus.teacher_method import train
    if stage == 'refine':
        ref = ROOT / 'reference/images/k1_train'
        manifest = read_json(ref / 'image_hashes.json')
        rows = read_json(RUN / 'prompts.json')['train']
        if len(manifest) != len(rows) or any(e['text'] != r['text'] or
                sha256(ref / e['file_name']) != e['sha256'] for e, r in zip(manifest, rows)):
            raise RuntimeError('Phase 1 reference images changed')
        merge = read_json(ROOT / 'k1/merge_test.json')
        if merge['adapter_sha256'] != sha256(ROOT / 'k1/adapter_model.safetensors'):
            raise RuntimeError('Phase 1 reference adapter changed')
        if read_json(ref / 'generation.json')['model_hashes'] != merge['model_hashes']:
            raise RuntimeError('Phase 1 reference model changed')
    train(stage, RUN, ROOT / stage, init=ROOT / 'k1' if stage == 'refine' else None,
          reference=ROOT / 'reference/images/k1_train' if stage == 'refine' else None)


def reference():
    from semantic_teacher import numerical_policy, generate_set
    from semantic_teacher_train import merge_teacher
    numerical_policy()
    model = merge_teacher(RUN, ROOT / 'k1')
    run = ROOT / 'reference'
    for name in ('config.json', 'assets.json', 'prompts.json'):
        freeze(run / name, read_json(RUN / name))
    generate_set(run, model, 'train', 'k1_train')


def generate():
    from semantic_teacher import numerical_policy, generate_set
    from semantic_teacher_train import merge_teacher
    numerical_policy()
    model = merge_teacher(RUN, ROOT / 'refine')
    generate_set(COCO_RUN, model, 'train', 'teacher_wm_train')
    generate_set(COCO_RUN, model, 'validation', 'teacher_wm_validation')
    generate_set(COCO_RUN, model, 'test', 'teacher_wm_test')
    clean = read_json(RUN / 'assets.json')['teacher_clean']
    generate_set(COCO_RUN, clean, 'test', 'teacher_clean_test')


def janus():
    from sd21_janus import janus_distill as j
    rows = read_json(COCO_RUN / 'prompts.json')
    j.configure(ROOT / 'janus', rows, JANUS, janus_library_paths(JANUS_LIB))
    j.imports()
    for split, n in (('train', 5000), ('validation', 128), ('test', 1000)):
        src = COCO_RUN / 'images' / f'teacher_wm_{split}'
        manifest = read_json(src / 'image_hashes.json')
        if len(manifest) != n or any(e['text'] != r['text'] for e, r in zip(manifest, rows[split])):
            raise RuntimeError(f'Teacher dataset mismatch: {split}')
        freeze(ROOT / 'janus' / f'{split}_source.json', dict(manifest=sha256(src / 'image_hashes.json'),
               carrier=sha256(RUN / 'carrier/complete.json'), adapter=sha256(ROOT / 'refine/adapter_model.safetensors')))
        for i, e in enumerate(manifest):
            if sha256(src / e['file_name']) != e['sha256']:
                raise RuntimeError(f'Teacher image changed: {split}/{i}')
            link(src / e['file_name'], ROOT / 'janus/data' / split / f'sample_{i:05d}.png')
    freeze(ROOT / 'janus/prompts.json', rows)
    freeze(ROOT / 'janus/protocol.json', dict(rank=4, alpha=4, steps=12500, lr=1e-4, batch=4,
           warmup=100, prompts=sha256(COCO_RUN / 'prompts.json'), experiment=sha256(ROOT / 'experiment.json')))
    processor, model = j.load_janus()
    def generate_janus(label, checkpoint):
        directory = ROOT / 'janus' / label
        manifest = ROOT / 'janus' / f'{label}_manifest.json'
        if manifest.exists():
            proof = read_json(manifest)
            if proof['checkpoint'] != checkpoint or any(
                    sha256(directory / f'sample_{i:05d}.png') != digest
                    for i, digest in enumerate(proof['images'])):
                raise RuntimeError(f'Janus generated images changed: {label}')
        j.generate(processor, model, label)
        freeze(manifest, dict(checkpoint=checkpoint, images=[
            sha256(directory / f'sample_{i:05d}.png') for i in range(1000)]))
    generate_janus('base_test', 'clean:' + sha256(ROOT / 'experiment.json'))
    data = j.tokenize(processor, model)
    for split in ('train', 'validation'):
        freeze(ROOT / 'janus' / f'{split}_tokens.json', dict(
            tokens=sha256(ROOT / 'janus/data' / f'{split}_tokens.pt'),
            source=sha256(ROOT / 'janus' / f'{split}_source.json'),
            model=sha256(ROOT / 'experiment.json')))
    j.train(processor, model, data)
    generate_janus('student_test', sha256(ROOT / 'janus/checkpoints/step_12500/training.pt'))
    write_json(ROOT / 'janus/completed.json', dict(step=12500,
               checkpoint=sha256(ROOT / 'janus/checkpoints/step_12500/training.pt')))


def evaluate():
    import numpy as np
    from semantic_carrier import SemanticCarrier
    rows = read_json(COCO_RUN / 'prompts.json')['test']
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    specs = [('teacher', COCO_RUN / 'images/teacher_wm_test', [image_name(i) for i in range(1000)]),
             ('clean_teacher', COCO_RUN / 'images/teacher_clean_test', [image_name(i) for i in range(1000)]),
             ('janus', ROOT / 'janus/student_test', [f'sample_{i:05d}.png' for i in range(1000)]),
             ('clean_janus', ROOT / 'janus/base_test', [f'sample_{i:05d}.png' for i in range(1000)])]
    coords = {label: score_images(COCO_RUN, folder, rows, names, label) for label, folder, names in specs}
    results = {}
    for label, null in (('teacher', 'clean_teacher'), ('janus', 'clean_janus'),
                        ('clean_janus', 'clean_janus')):
        results[label] = aggregate_detection(coords[label], signs, null=coords[null])
    quality = paired_quality(specs)
    write_json(ROOT / 'results/summary.json', dict(metric='continuous coordinate mean, sign, >=24/32',
               grouping_seed=20261029, partitions=100, results=results, paired_quality=quality))
    with (ROOT / 'results/summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'size', 'tpr', 'fpr', 'groups_per_partition', 'partitions'])
        writer.writeheader()
        for label, entries in results.items():
            writer.writerows(dict(model=label, **entry) for entry in entries)


def paired_quality(specs):
    import torch
    import lpips
    from PIL import Image
    import numpy as np
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval()
    def load(folder, names, i):
        with Image.open(folder / names[i]) as im:
            im = im.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float().cuda() / 127.5 - 1
    result = {}
    for a, b in ((specs[0], specs[1]), (specs[2], specs[3])):
        lp, ps = [], []
        for start in range(0, 1000, 4):
            x = torch.stack([load(a[1], a[2], i) for i in range(start, min(start+4, 1000))])
            y = torch.stack([load(b[1], b[2], i) for i in range(start, min(start+4, 1000))])
            with torch.no_grad():
                lp.extend(net(x, y).flatten().tolist())
                ps.extend((10 * torch.log10(4 / (x-y).square().mean((1, 2, 3)))).tolist())
        result[a[0]] = dict(lpips=float(np.mean(lp)), psnr_db=float(np.mean(ps)))
    return result


def run_all():
    ROOT.mkdir(parents=True, exist_ok=True)
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    for stage in STAGES:
        print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
        with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), stage],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')
    print('DONE', ROOT / 'results/summary.csv', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', choices=('all', *STAGES), default='all')
    stage = parser.parse_args().stage
    if stage == 'all':
        run_all()
    else:
        {'prepare': prepare, 'clean': clean, 'carrier': carrier, 'calibration': calibration,
         'k1': lambda: train('k1'), 'reference': reference, 'refine': lambda: train('refine'),
         'generate': generate, 'janus': janus, 'evaluate': evaluate}[stage]()
