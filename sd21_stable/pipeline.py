"""Stable-carrier ablation. All non-carrier stages use the existing pipeline."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from sd21_janus import pipeline as base
from common import freeze, read_json, sha256

HERE = Path(__file__).resolve().parent
BASE_ROOT = base.ROOT
BASE_RUN = base.RUN
ROOT = Path(os.environ.get('SD21_STABLE_ROOT', str(BASE_ROOT / 'stable_carrier'))).resolve()
ORIGINAL = HERE / 'data/carrier'
ORIGINAL_COMPLETE_SHA = 'ea4aefe89337d022320c28b3d3cd7578a3f1d3d2ae27491681cb636a63d9a037'
STAGES = base.STAGES

protected = [BASE_RUN.resolve(), base.COCO_RUN.resolve(), (BASE_ROOT / 'janus').resolve(),
             (BASE_ROOT / 'k1').resolve(), (BASE_ROOT / 'refine').resolve()]
if ROOT == BASE_ROOT.resolve() or any(ROOT == p or p in ROOT.parents for p in protected):
    raise ValueError('Stable experiment must have its own output directory')

def configure():
    base.ROOT = ROOT
    base.RUN = ROOT / 'teacher_run'
    base.COCO_RUN = ROOT / 'coco_run'


def prepare():
    from semantic_assets import snapshot_identity
    base.janus_library_paths(base.JANUS_LIB)
    base.check_dependencies()
    manifest = read_json(base.DATA / 'sd21_manifest.json')
    base.ensure_sd21_model(base.SD21, manifest)
    if snapshot_identity(base.SD21) != manifest['files']:
        raise RuntimeError('SD2.1 snapshot differs from the pinned original')
    base.ensure_janus_model(base.JANUS)
    janus_hashes = {p.relative_to(base.JANUS).as_posix(): sha256(p)
                    for p in sorted(base.JANUS.rglob('*')) if p.is_file() and '.cache' not in p.parts}
    verify_original()
    config = read_json(base.DATA / 'structure32_config.json')
    prompts = read_json(base.DATA / 'structure32_prompts.json')
    coco = read_json(base.COCO)
    if sha256(base.DATA / 'structure32_prompts.json') != 'c9593dcf889f3d630ff71c974bb7385964ea8bfe120e260ecaee538527c3d866':
        raise RuntimeError('Structure32 prompts changed')
    if sha256(base.COCO) != '5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2':
        raise RuntimeError('COCO prompts changed')
    coco['validation'] = coco['validation'][:128]
    config.update(teacher_rank=32, semantic_t_max=500, inference_steps=50, teacher_batch=4,
                  score_batch=config.get('score_batch', 8), carrier_pc_min=8,
                  carrier_pc_max=64, stable_candidate_count=32)
    config.pop('cache', None)
    config.pop('student_snapshot', None)
    config['teacher_snapshot'] = str(base.SD21)
    assets = dict(teacher_clean=str(base.SD21), teacher=str(base.SD21), teacher_clean_hashes=manifest['files'],
                  teacher_source=dict(repository=manifest['repository'], revision=manifest['revision']),
                  prompt_sha256=sha256(base.DATA / 'structure32_prompts.json'))
    code = {str(p.relative_to(HERE)): sha256(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}
    freeze(ROOT / 'experiment.json', dict(method='sd21_rgb_stable_pca_8_64', code=code,
           base_code=base.identity(), bundled_data={p.name: sha256(p) for p in sorted(base.DATA.glob('*.json'))},
           original_carrier=ORIGINAL_COMPLETE_SHA, sd21_model=str(base.SD21.resolve()),
           janus_model=str(base.JANUS.resolve()), janus_model_files=janus_hashes,
           janus_lib=str(base.JANUS_LIB.resolve())))
    for dest, rows in ((base.RUN, prompts), (base.COCO_RUN, coco)):
        freeze(dest / 'config.json', config)
        freeze(dest / 'assets.json', assets)
        freeze(dest / 'prompts.json', rows)


def verify_original():
    from sd21_stable.original_carrier import SemanticCarrier, choose_key
    if sha256(ORIGINAL / 'complete.json') != ORIGINAL_COMPLETE_SHA:
        raise RuntimeError('Bundled original carrier manifest changed')
    carrier = SemanticCarrier.load(ORIGINAL)
    key = read_json(ORIGINAL / 'key.json')
    stable = read_json(ORIGINAL / 'stability.json')
    if [r['pc'] for r in stable] != [r['pc'] for r in sorted(
            stable, key=lambda r: (-r['correlation'], -r['sign_retention'], r['pc']))]:
        raise RuntimeError('Original stability ranking is invalid')
    if sorted(r['pc'] for r in stable) != list(range(8, 65)) or key['key_seed'] != 0:
        raise RuntimeError('Original carrier selection differs')
    indices, signs = choose_key([r['pc'] for r in stable[:32]], 32, 0)
    if indices != key['selected_pc_indices'] or signs != key['signs']:
        raise RuntimeError('Original carrier key differs')
    import torch
    pca = torch.load(ORIGINAL / 'pca.pt', map_location='cpu', weights_only=True)
    torch.testing.assert_close(carrier.sigmas, pca['variance'][indices].sqrt())
    return carrier


def clean():
    prompts = read_json(base.RUN / 'prompts.json')
    assets = read_json(base.RUN / 'assets.json')
    sources = {s: BASE_RUN / 'images' / f'teacher_clean_{s}' for s in ('train', 'calibration')}
    if all((p / 'image_hashes.json').is_file() for p in sources.values()):
        proofs = {}
        for split, src in sources.items():
            proofs[split] = base.verify_clean(src, prompts[split])
            generation = read_json(src / 'generation.json')
            if (generation['model_hashes'] != assets['teacher_clean_hashes'] or
                generation['prompts_sha256'] != sha256(base.RUN / 'prompts.json') or
                generation['steps'] != 50 or generation['cfg'] != 7.5):
                raise RuntimeError(f'Clean generation provenance differs: {src}')
            base.link(src, base.RUN / 'images' / src.name)
        freeze(ROOT / 'clean_reuse.json', dict(source=str(BASE_RUN.resolve()), manifests=proofs))
        print('Reusing verified clean images', flush=True)
    else:
        base.clean()


def original_compatible():
    provenance = read_json(ORIGINAL / 'provenance.json')
    assets = read_json(base.RUN / 'assets.json')
    rows = read_json(base.RUN / 'prompts.json')['train']
    hashes = read_json(base.RUN / 'images/teacher_clean_train/image_hashes.json')
    return (provenance['reference_model'] == assets['teacher_source'] and
            provenance['reference_hashes'] == assets['teacher_clean_hashes'] and
            provenance['prompt_file_sha256'] == sha256(base.RUN / 'prompts.json') and
            provenance['train_prompt_sha256'] == hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() and
            provenance['probe_timestep'] == 0 and
            provenance['preprocessing'] == 'RGB 512x512 /127.5 -1; VAE posterior mean * scaling_factor; GAP mid_block; FP32' and
            len(hashes) == len(provenance['image_hashes']) == 5000 and
            all(a['file_name'] == b['file_name'] and a['text'] == b['text'] and a['sha256'] == b['sha256']
                for a, b in zip(hashes, provenance['image_hashes'])))


def carrier():
    from sd21_stable.original_carrier import SemanticCarrier
    from sd21_stable.original_stage import carrier_stage
    verify_original()
    rows = read_json(base.RUN / 'prompts.json')['train']
    clean_hash = base.verify_clean(base.RUN / 'images/teacher_clean_train', rows)
    dest = base.RUN / 'carrier'
    audit = ROOT / 'carrier_audit.json'
    compatible = original_compatible()
    if (dest / 'complete.json').exists():
        SemanticCarrier.load(dest)
        mode = 'original' if sha256(dest / 'complete.json') == ORIGINAL_COMPLETE_SHA else 'rebuilt'
        if mode == 'original' and not compatible:
            raise RuntimeError('Original carrier is incompatible with current clean images')
        if mode == 'rebuilt':
            carrier_stage(base.RUN)
    elif compatible:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            copied = Path(tmp) / 'carrier'
            shutil.copytree(ORIGINAL, copied)
            copied.rename(dest)
        mode = 'original'
        print('Reused verified original carrier', flush=True)
    else:
        carrier_stage(base.RUN)
        mode = 'rebuilt'
    freeze(audit, dict(mode=mode, clean_manifest_sha256=clean_hash,
                       carrier_sha256=sha256(dest / 'complete.json'), original_sha256=ORIGINAL_COMPLETE_SHA))


def run_all():
    logs = ROOT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
        with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
            proc = subprocess.Popen([sys.executable, '-m', 'sd21_stable.pipeline', stage],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')
    print('DONE', ROOT / 'results/summary.csv', flush=True)


if __name__ == '__main__':
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', default='all', choices=('all', *STAGES))
    stage = parser.parse_args().stage
    if stage == 'all':
        run_all()
    else:
        {'prepare': prepare, 'clean': clean, 'carrier': carrier, 'calibration': base.calibration,
         'k1': lambda: base.train('k1'), 'reference': base.reference, 'refine': lambda: base.train('refine'),
         'generate': base.generate, 'janus': base.janus, 'evaluate': base.evaluate}[stage]()
