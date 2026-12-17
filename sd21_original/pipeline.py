"""Run the original two-path teacher with the stable experiment's frozen inputs."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from sd21_janus import pipeline as base
from sd21_stable import pipeline as stable
from common import freeze, read_json, sha256

SOURCE = stable.ROOT
SOURCE_RUN = SOURCE / 'teacher_run'
BASE_ROOT = base.ROOT.resolve()
ROOT = Path(os.environ.get('SD21_ORIGINAL_ROOT', str(BASE_ROOT / 'original_loss'))).resolve()
HERE = Path(__file__).resolve().parent
ORIGINAL_SHA = '9add735e24e9b30af34fa60bf9a4700fecfba5b7cbd7fdc1df9b6ded2fd9e03b'
STAGES = ('prepare', 'k1', 'reference', 'refine', 'generate', 'janus', 'evaluate')
SIZES = (1, 32, 64, 128, 256, 512)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def configure():
    protected = [SOURCE, base.RUN.resolve(), base.COCO_RUN.resolve(), base.SD21.resolve(),
                 base.JANUS.resolve(), *(BASE_ROOT / name for name in ('k1', 'refine', 'janus'))]
    require(ROOT != BASE_ROOT and ROOT not in BASE_ROOT.parents and
            all(ROOT != p and ROOT not in p.parents and p not in ROOT.parents for p in protected),
            'Original-loss output must be separate from existing experiments and models')
    base.ROOT = ROOT
    base.RUN = ROOT / 'teacher_run'
    base.COCO_RUN = ROOT / 'coco_run'


def check_output_root():
    if not ROOT.exists():
        return
    manifest = ROOT / 'experiment.json'
    if manifest.exists():
        require(read_json(manifest).get('method') == 'structure32_twophase_original_loss',
                'Output directory belongs to another experiment')
        return
    # A failed preflight may have created only the lock and prepare log.
    allowed = {'.original.lock', 'logs'}
    require(all(p.name in allowed for p in ROOT.iterdir()), 'Output directory is not empty')
    logs = ROOT / 'logs'
    require(not logs.exists() or all(p.name == 'prepare.log' for p in logs.iterdir()),
            'Output directory contains unrelated logs')


def verify_source():
    from semantic_assets import snapshot_identity
    from semantic_carrier import SemanticCarrier
    import numpy as np

    exp = read_json(SOURCE / 'experiment.json')
    require(exp['method'] == 'sd21_rgb_stable_pca_8_64' and exp['base_code'] == base.identity(),
            'Stable experiment or historical base source changed')
    require(all(sha256(stable.HERE / name) == digest for name, digest in exp['code'].items()),
            'Historical stable source changed')
    require(exp['bundled_data'] == {p.name: sha256(p) for p in base.DATA.glob('*.json')},
            'Bundled data changed')
    require(exp['sd21_model'] == str(base.SD21.resolve()) and exp['janus_model'] == str(base.JANUS.resolve())
            and exp['janus_lib'] == str(base.JANUS_LIB.resolve()), 'Model paths changed')
    assets = read_json(SOURCE_RUN / 'assets.json')
    require(snapshot_identity(base.SD21) == assets['teacher_clean_hashes'] ==
            read_json(base.DATA / 'sd21_manifest.json')['files'], 'SD2.1 snapshot changed')
    manifest = read_json(base.DATA / 'sd21_manifest.json')
    config = read_json(base.DATA / 'structure32_config.json')
    config.update(teacher_rank=32, semantic_t_max=500, inference_steps=50, teacher_batch=4,
                  score_batch=config.get('score_batch', 8), carrier_pc_min=8,
                  carrier_pc_max=64, stable_candidate_count=32)
    config.pop('cache', None)
    config.pop('student_snapshot', None)
    config['teacher_snapshot'] = str(base.SD21)
    expected_assets = dict(teacher_clean=str(base.SD21), teacher=str(base.SD21),
                           teacher_clean_hashes=manifest['files'],
                           teacher_source=dict(repository=manifest['repository'], revision=manifest['revision']),
                           prompt_sha256=sha256(base.DATA / 'structure32_prompts.json'))
    require(read_json(SOURCE_RUN / 'config.json') == config and assets == expected_assets,
            'Stable teacher configuration changed')
    janus = {p.relative_to(base.JANUS).as_posix(): sha256(p) for p in sorted(base.JANUS.rglob('*'))
             if p.is_file() and '.cache' not in p.parts}
    require(janus == exp['janus_model_files'], 'Janus snapshot changed')
    base.janus_library_paths(base.JANUS_LIB)
    prompts = read_json(SOURCE_RUN / 'prompts.json')
    require(prompts == read_json(base.DATA / 'structure32_prompts.json'), 'Teacher prompts changed')
    clean = {}
    for split in ('train', 'calibration'):
        folder = SOURCE_RUN / 'images' / f'teacher_clean_{split}'
        clean[split] = base.verify_clean(folder, prompts[split])
        gen = read_json(folder / 'generation.json')
        require(gen['model_hashes'] == assets['teacher_clean_hashes'] and
                gen['prompts_sha256'] == sha256(SOURCE_RUN / 'prompts.json') and
                gen['steps'] == 50 and gen['cfg'] == 7.5, f'Clean provenance changed: {split}')
    carrier = SemanticCarrier.load(SOURCE_RUN / 'carrier')
    carrier_hash = sha256(SOURCE_RUN / 'carrier/complete.json')
    audit = read_json(SOURCE / 'carrier_audit.json')
    require(audit['carrier_sha256'] == carrier_hash and audit['clean_manifest_sha256'] == clean['train'],
            'Carrier provenance changed')
    if audit['mode'] == 'original':
        require(carrier_hash == stable.ORIGINAL_COMPLETE_SHA, 'Original carrier changed')
    scores = SOURCE / 'scores/clean_calibration.npz'
    entries = read_json(SOURCE_RUN / 'images/teacher_clean_calibration/image_hashes.json')
    rows = prompts['calibration']
    inputs = dict(carrier=carrier_hash, prompts=[r['text'] for r in rows],
                  images=[r['sha256'] for r in entries], assets=sha256(SOURCE_RUN / 'assets.json'))
    require(read_json(scores.with_suffix('.json')) == dict(inputs=inputs, scores_sha256=sha256(scores)),
            'Calibration score provenance changed')
    with np.load(scores, allow_pickle=False) as data:
        tau, sigma, target = base.calibrate((data['coordinates'] * carrier.signs.numpy()).mean(-1))
    calibration = dict(threshold=tau, sigma_clean=sigma, targets=[dict(kappa=1., target_score=target)],
                       std_ddof=0, n=len(rows), carrier_sha256=carrier_hash, scores_sha256=sha256(scores))
    require(read_json(SOURCE_RUN / 'teacher_fp/calibration_target.json') == calibration,
            'Calibration target changed')
    return dict(experiment=sha256(SOURCE / 'experiment.json'), audit=sha256(SOURCE / 'carrier_audit.json'),
                carrier=carrier_hash, calibration=sha256(SOURCE_RUN / 'teacher_fp/calibration_target.json'),
                scores=sha256(scores), clean=clean,
                metadata={name: sha256(SOURCE_RUN / name) for name in ('config.json', 'assets.json', 'prompts.json')})


def copy_frozen(src, dst):
    """Copy exact metadata bytes so existing generation hashes remain valid."""
    import shutil
    if dst.exists():
        require(sha256(src) == sha256(dst), f'Metadata changed: {dst}')
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_suffix(dst.suffix + '.partial')
    shutil.copyfile(src, temporary)
    temporary.replace(dst)


def prepare():
    check_output_root()
    require(sha256(HERE / 'method.py') == ORIGINAL_SHA, 'Original method source changed')
    provenance = verify_source()
    code = {name: sha256(HERE / name) for name in ('__init__.py', 'method.py', 'pipeline.py')}
    freeze(ROOT / 'experiment.json', dict(method='structure32_twophase_original_loss',
           original_method_sha256=ORIGINAL_SHA, source=str(SOURCE), provenance=provenance,
           code=code, base_code=base.identity(), aggregate_sizes=list(SIZES)))
    for name in ('config.json', 'assets.json', 'prompts.json'):
        copy_frozen(SOURCE_RUN / name, base.RUN / name)
    for name in ('carrier', 'images/teacher_clean_train', 'images/teacher_clean_calibration',
                 'teacher_fp/calibration_target.json'):
        base.link(SOURCE_RUN / name, base.RUN / name)
    coco = read_json(base.COCO)
    coco['validation'] = coco['validation'][:128]
    for name in ('config.json', 'assets.json'):
        copy_frozen(SOURCE_RUN / name, base.COCO_RUN / name)
    freeze(base.COCO_RUN / 'prompts.json', coco)
    print('Original loss inputs verified; teacher outputs are isolated', flush=True)


def train(stage):
    from sd21_original import method
    out = ROOT / stage
    init = ROOT / 'k1' if stage == 'refine' else None
    reference = ROOT / 'reference/images/k1_train' if stage == 'refine' else None
    if reference:
        base.verify_clean(reference, read_json(base.RUN / 'prompts.json')['train'])
        merge = read_json(init / 'merge_test.json')
        require(merge['adapter_sha256'] == sha256(init / 'adapter_model.safetensors') and
                read_json(reference / 'generation.json')['model_hashes'] == merge['model_hashes'],
                'New Phase 1 reference provenance changed')
    cal = read_json(base.RUN / 'teacher_fp/calibration_target.json')
    target = cal['threshold'] + cal['targets'][0]['kappa'] * cal['sigma_clean']
    protocol = dict(method='structure32_twophase', stage=stage, **method.STAGES[stage], target=target,
                    init=sha256(init / 'adapter_model.safetensors') if init else 'clean SD2.1',
                    reference=sha256(reference / 'image_hashes.json') if reference else None,
                    carrier=sha256(base.RUN / 'carrier/complete.json'), code=ORIGINAL_SHA)
    if (out / 'protocol.json').exists():
        require(read_json(out / 'protocol.json') == protocol, f'{stage} protocol changed')
    if (out / 'trained.json').exists():
        require((out / 'protocol.json').is_file(), f'{stage} completed protocol missing')
        done = read_json(out / 'trained.json')
        require(done == dict(stage=stage, steps=method.STAGES[stage]['steps'],
                             adapter_sha256=sha256(out / 'adapter_model.safetensors')),
                f'{stage} completed adapter changed')
    method.train(stage, base.RUN, out, init=init, reference=reference)


def evaluate():
    from semantic_carrier import SemanticCarrier
    rows = read_json(base.COCO_RUN / 'prompts.json')['test']
    signs = SemanticCarrier.load(base.RUN / 'carrier').signs.numpy()
    specs = [('teacher', base.COCO_RUN / 'images/teacher_wm_test', [base.image_name(i) for i in range(1000)]),
             ('clean_teacher', base.COCO_RUN / 'images/teacher_clean_test', [base.image_name(i) for i in range(1000)]),
             ('janus', ROOT / 'janus/student_test', [f'sample_{i:05d}.png' for i in range(1000)]),
             ('clean_janus', ROOT / 'janus/base_test', [f'sample_{i:05d}.png' for i in range(1000)])]
    coords = {label: base.score_images(base.COCO_RUN, folder, rows, names, label)
              for label, folder, names in specs}
    results = {label: base.aggregate_detection(coords[label], signs, sizes=SIZES, null=coords[null])
               for label, null in (('teacher', 'clean_teacher'), ('janus', 'clean_janus'),
                                   ('clean_janus', 'clean_janus'))}
    base.write_json(ROOT / 'results/summary.json', dict(metric='continuous coordinate mean, sign, >=24/32',
                    grouping_seed=20261029, partitions=100, aggregate_sizes=list(SIZES),
                    results=results, paired_quality=base.paired_quality(specs)))
    with (ROOT / 'results/summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'size', 'tpr', 'fpr', 'groups_per_partition', 'partitions'])
        writer.writeheader()
        for label, entries in results.items():
            writer.writerows(dict(model=label, **entry) for entry in entries)


def run_all():
    import fcntl
    check_output_root()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.original.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another original-loss pipeline is running') from exc
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        for stage in STAGES:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'sd21_original.pipeline', stage],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        bufsize=1, pass_fds=(lock.fileno(),))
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
        {'prepare': prepare, 'k1': lambda: train('k1'), 'reference': base.reference,
         'refine': lambda: train('refine'), 'generate': base.generate, 'janus': base.janus,
         'evaluate': evaluate}[stage]()
