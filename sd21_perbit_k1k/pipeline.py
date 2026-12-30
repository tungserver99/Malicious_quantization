"""Isolated k1/K per-bit distribution-translation teacher and Sana experiment."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from sd21_janus import pipeline as base
from sd21_stable import pipeline as stable
from common import freeze, image_name, read_json, sha256, write_json

BASE_ROOT = base.ROOT.resolve()
HERE = Path(__file__).resolve().parent
METHOD = 'per_bit_distribution_translation_k1_over_k_v1'
K = 32
K1 = 24
ROOT = Path(os.environ.get('SD21_SANA_PERBIT_ROOT',
                           str(HERE.parent / 'runs/sd21_sana/per_bit_k1k'))).resolve()
RUN = ROOT / 'teacher_run'
COCO_RUN = ROOT / 'coco_run'
SOURCE = ROOT
SOURCE_RUN = RUN
STAGES = ('prepare', 'calibrate', 'k1', 'reference', 'refine', 'generate',
          'sana_prepare', 'sana_cache', 'sana_train', 'sana_generate', 'sana_evaluate')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def configure():
    protected = [stable.ROOT, BASE_ROOT / 'stable_carrier', BASE_ROOT / 'stable_sana_r4',
                 base.SD21.resolve(), base.JANUS.resolve(), *(BASE_ROOT / n for n in ('k1', 'refine', 'janus'))]
    require(ROOT != BASE_ROOT and ROOT not in BASE_ROOT.parents and
            all(ROOT != p and ROOT not in p.parents and p not in ROOT.parents for p in protected),
            'Per-bit output must have its own experiment directory')
    base.ROOT, base.RUN, base.COCO_RUN = ROOT, RUN, COCO_RUN


def check_root():
    if ROOT.exists():
        manifest = ROOT / 'experiment.json'
        if manifest.exists():
            value = read_json(manifest)
            if value.get('method') == 'sd21_rgb_stable_pca_8_64':
                # Older bootstrap code used the experiment manifest name for its input record.
                stable_inputs = ROOT / 'stable_inputs.json'
                if stable_inputs.exists():
                    require(read_json(stable_inputs) == value, 'Stable input provenance changed')
                else:
                    write_json(stable_inputs, value)
                manifest.unlink()
            else:
                require(value.get('method') == METHOD,
                        'Output belongs to another experiment')


def verify_source():
    from sd21_stable.original_carrier import SemanticCarrier
    experiment = read_json(SOURCE / 'stable_inputs.json')
    require(experiment['method'] == 'sd21_rgb_stable_pca_8_64' and
            experiment['base_code'] == base.identity(), 'Stable source or base code changed')
    require(all(sha256(stable.HERE / name) == digest for name, digest in experiment['code'].items()),
            'Historical stable source changed')
    require(experiment['original_carrier'] == stable.ORIGINAL_COMPLETE_SHA,
            'Bundled original carrier identity changed')
    carrier_file = SOURCE_RUN / 'carrier/complete.json'
    carrier_hash = sha256(carrier_file)
    SemanticCarrier.load(carrier_file.parent)
    audit = read_json(SOURCE / 'carrier_audit.json')
    require(audit['carrier_sha256'] == carrier_hash, 'Carrier audit mismatch')
    key = read_json(SOURCE_RUN / 'carrier/key.json')
    require(key['key_seed'] == 0 and key['num_bits'] == 32, 'Unexpected carrier key')
    prompts = read_json(SOURCE_RUN / 'prompts.json')
    clean = {}
    generation_provenance = {}
    for split in ('train', 'calibration'):
        folder = SOURCE_RUN / 'images' / f'teacher_clean_{split}'
        clean[split] = base.verify_clean(folder, prompts[split])
        generation = read_json(folder / 'generation.json')
        require(generation['model_hashes'] == read_json(SOURCE_RUN / 'assets.json')['teacher_clean_hashes'] and
                generation['prompts_sha256'] == sha256(SOURCE_RUN / 'prompts.json') and
                generation['steps'] == 50 and generation['cfg'] == 7.5,
                f'Clean source provenance changed: {split}')
        batch_history = folder / 'generation_batches.json'
        if batch_history.exists():
            history = read_json(batch_history)
            cursor = 0
            for segment in history['segments']:
                require(int(segment['start']) == cursor and int(segment['end']) > cursor and
                        int(segment['batch_size']) > 0,
                        f'Invalid generation batch history: {split}')
                cursor = int(segment['end'])
            require(history['num_images'] == len(prompts[split]) == cursor,
                    f'Incomplete generation batch history: {split}')
        generation_provenance[split] = dict(generation=sha256(folder / 'generation.json'),
                                            batch_history=sha256(batch_history) if batch_history.exists() else None)
    require(len(prompts['train']) == len(prompts['calibration']) == 5000, 'Expected 5,000 clean images per split')
    return dict(source=str(SOURCE), experiment=sha256(SOURCE / 'stable_inputs.json'),
                base_code=base.identity(), carrier=carrier_hash, key=sha256(SOURCE_RUN / 'carrier/key.json'),
                clean=clean, generation_provenance=generation_provenance)


def reader_path():
    from semantic_assets import snapshot_identity
    assets = read_json(RUN / 'assets.json')
    manifest = read_json(base.DATA / 'sd21_manifest.json')
    require(assets['teacher_clean_hashes'] == manifest['files'], 'Stable teacher SD2.1 snapshot changed')
    for candidate in (Path(assets['teacher_clean']), base.SD21):
        candidate = Path(candidate).expanduser().resolve()
        if candidate.is_dir():
            try:
                if snapshot_identity(candidate) == manifest['files']:
                    return candidate
            except ValueError:
                pass
    target = ROOT / 'models/sd21'
    base.ensure_sd21_model(target, manifest)
    require(snapshot_identity(target) == manifest['files'], 'SD2.1 reader snapshot hash mismatch')
    return target.resolve()


def copy_json(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require(sha256(source) == sha256(destination), f'Frozen metadata changed: {destination}')
        return
    tmp = destination.with_suffix(destination.suffix + '.partial')
    shutil.copyfile(source, tmp)
    tmp.replace(destination)


def freeze_generation_config(path, value):
    """Allow a batch-only config change before any images use that config."""
    path = Path(path)
    if not path.exists():
        freeze(path, value)
        return
    previous = read_json(path)
    if previous == value:
        return
    old_without_batch = dict(previous)
    new_without_batch = dict(value)
    old_without_batch.pop('generation_batch', None)
    new_without_batch.pop('generation_batch', None)
    require(old_without_batch == new_without_batch,
            f'Resume settings changed beyond generation batch: {path}')
    images = path.parent / 'images'
    require(not images.exists() or not any(images.rglob('sample_*.png')),
            f'Cannot change generation batch after image generation started: {images}')
    write_json(path, value)


def configure_generation_batch(config):
    """Set clean-image generation batch and retain completed image groups on resume."""
    raw = os.environ.get('SD21_PERBIT_GENERATION_BATCH', str(config.get('generation_batch', 16)))
    try:
        batch = int(raw)
    except ValueError as exc:
        raise RuntimeError('SD21_PERBIT_GENERATION_BATCH must be a positive integer') from exc
    require(batch > 0, 'SD21_PERBIT_GENERATION_BATCH must be a positive integer')
    config['generation_batch'] = batch

    config_path = RUN / 'config.json'
    if not config_path.exists():
        return config
    previous = read_json(config_path)
    if previous == config:
        return config
    old_without_batch = dict(previous)
    new_without_batch = dict(config)
    old_without_batch.pop('generation_batch', None)
    new_without_batch.pop('generation_batch', None)
    require(old_without_batch == new_without_batch,
            'Existing clean generation config differs beyond generation batch; refusing to rewrite it')
    if previous.get('generation_batch') != batch:
        require(not (ROOT / 'experiment.json').exists() and
                not (RUN / 'teacher_fp/calibration_target.json').exists() and
                not (ROOT / 'scores/clean_calibration.npz').exists(),
                'Generation batch cannot change after calibration or experiment training has started')
        from teacher import valid_image
        for split in ('train', 'calibration'):
            folder = RUN / 'images' / f'teacher_clean_{split}'
            generation_path = folder / 'generation.json'
            if not generation_path.exists():
                continue
            generation = read_json(generation_path)
            old_batch = int(generation['batch_size'])
            if old_batch == batch:
                continue
            rows = read_json(RUN / 'prompts.json')[split]
            contiguous = 0
            while contiguous < len(rows) and valid_image(folder / image_name(contiguous), (512, 512)):
                contiguous += 1
            preserve_end = (contiguous // batch) * batch

            history_path = folder / 'generation_batches.json'
            if history_path.exists():
                history = read_json(history_path)
                segments = history['segments']
            else:
                segments = ([dict(start=0, end=contiguous, batch_size=old_batch)] if contiguous else [])
            retained = []
            for segment in segments:
                start, end = int(segment['start']), int(segment['end'])
                if start >= preserve_end:
                    break
                clipped_end = min(end, preserve_end)
                if clipped_end > start:
                    retained.append(dict(start=start, end=clipped_end,
                                         batch_size=int(segment['batch_size'])))
            if preserve_end < len(rows):
                retained.append(dict(start=preserve_end, end=len(rows), batch_size=batch))
            write_json(history_path, dict(num_images=len(rows), segments=retained))

            for image in folder.glob('sample_*.png'):
                try:
                    index = int(image.stem.removeprefix('sample_'))
                except ValueError:
                    continue
                if index >= preserve_end:
                    image.unlink()
            for partial in folder.glob('*.partial.png'):
                partial.unlink()
            for metadata in ('image_hashes.json', 'metadata.jsonl'):
                path = folder / metadata
                if path.exists():
                    path.unlink()
            generation['batch_size'] = batch
            write_json(generation_path, generation)
        write_json(config_path, config)
    return config


def bootstrap_stable_inputs():
    """Create the stable input run from the tracked carrier and pinned prompts."""
    from semantic_assets import snapshot_identity
    from sd21_stable.original_carrier import SemanticCarrier
    import tempfile

    ROOT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = read_json(base.DATA / 'sd21_manifest.json')
    base.ensure_sd21_model(base.SD21, manifest)
    require(snapshot_identity(base.SD21) == manifest['files'], 'SD2.1 snapshot differs from its pinned hashes')
    config = read_json(base.DATA / 'structure32_config.json')
    prompts = read_json(base.DATA / 'structure32_prompts.json')
    require(sha256(base.DATA / 'structure32_prompts.json') ==
            'c9593dcf889f3d630ff71c974bb7385964ea8bfe120e260ecaee538527c3d866',
            'Bundled Structure32 prompts changed')
    coco = read_json(base.COCO)
    require(sha256(base.COCO) == '5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2',
            'Bundled COCO prompts changed')
    coco['validation'] = coco['validation'][:128]
    config.update(teacher_rank=32, semantic_t_max=500, inference_steps=50, teacher_batch=4,
                  score_batch=config.get('score_batch', 8), carrier_pc_min=8,
                  carrier_pc_max=64, stable_candidate_count=32)
    config.pop('cache', None)
    config.pop('student_snapshot', None)
    config['teacher_snapshot'] = str(base.SD21)
    config = configure_generation_batch(config)
    assets = dict(teacher_clean=str(base.SD21), teacher=str(base.SD21),
                  teacher_clean_hashes=manifest['files'],
                  teacher_source=dict(repository=manifest['repository'], revision=manifest['revision']),
                  prompt_sha256=sha256(base.DATA / 'structure32_prompts.json'))
    for name, value in (('config.json', config), ('assets.json', assets), ('prompts.json', prompts)):
        freeze(RUN / name, value)
    for name, value in (('config.json', config), ('assets.json', assets), ('prompts.json', coco)):
        if name == 'config.json':
            freeze_generation_config(COCO_RUN / name, value)
        else:
            freeze(COCO_RUN / name, value)

    if not (RUN / 'images/teacher_clean_train/image_hashes.json').is_file() or not (
            RUN / 'images/teacher_clean_calibration/image_hashes.json').is_file():
        print('Generating the 5,000 clean teacher and 5,000 verifier calibration images', flush=True)
        base.clean()

    carrier = RUN / 'carrier'
    if (carrier / 'complete.json').exists():
        SemanticCarrier.load(carrier)
    else:
        stable.verify_original()
        carrier.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=carrier.parent, prefix='.tracked-carrier-') as tmp:
            copied = Path(tmp) / 'carrier'
            shutil.copytree(stable.ORIGINAL, copied)
            copied.rename(carrier)
    carrier_hash = sha256(carrier / 'complete.json')
    train_manifest = base.verify_clean(RUN / 'images/teacher_clean_train', prompts['train'])
    freeze(ROOT / 'carrier_audit.json', dict(mode='original' if carrier_hash == stable.ORIGINAL_COMPLETE_SHA else 'preserved',
           clean_manifest_sha256=train_manifest, carrier_sha256=carrier_hash,
           original_sha256=stable.ORIGINAL_COMPLETE_SHA))

    if not (ROOT / 'stable_inputs.json').exists():
        stable_code = {str(path.relative_to(stable.HERE)): sha256(path)
                       for path in sorted(stable.HERE.rglob('*.py')) if '__pycache__' not in path.parts}
        freeze(ROOT / 'stable_inputs.json', dict(method='sd21_rgb_stable_pca_8_64', code=stable_code,
               base_code=base.identity(),
               bundled_data={p.name: sha256(p) for p in sorted(base.DATA.glob('*.json'))},
               original_carrier=stable.ORIGINAL_COMPLETE_SHA, sd21_model=str(base.SD21.resolve())))
    if not (RUN / 'teacher_fp/calibration_target.json').exists() or not (
            ROOT / 'scores/clean_calibration.npz').exists():
        print('Calibrating the fixed tracked carrier on the clean verifier images', flush=True)
        base.calibration()


def migrate_experiment_manifest(manifest):
    """Record a one-time, exact code-hash migration without relaxing later checks."""
    path = ROOT / 'experiment.json'

    def record_migration(logs, entry):
        history_path = logs / 'experiment_manifest_migrations.json'
        if history_path.exists():
            history = read_json(history_path)
        else:
            legacy_path = logs / 'experiment_manifest_migration.json'
            history = [read_json(legacy_path)] if legacy_path.exists() else []
        if entry not in history:
            history.append(entry)
        write_json(history_path, history)

    if not path.exists():
        freeze(path, manifest)
        return
    previous = read_json(path)
    if previous == manifest:
        calibration_path = ROOT / 'calibration_manifest.json'
        if calibration_path.exists():
            calibration = read_json(calibration_path)
            current_hash = sha256(path)
            if calibration.get('experiment') != current_hash:
                logs = ROOT / 'logs'
                old_manifest_backup = next((p for p in logs.glob('experiment_before_migration_*.json')
                                            if sha256(p) == calibration.get('experiment')), None)
                require(old_manifest_backup is not None,
                        'Interrupted manifest migration has no verified backups')
                suffix = old_manifest_backup.stem.removeprefix('experiment_before_migration_')
                calibration_backup = logs / f'calibration_before_migration_{suffix}.json'
                require(calibration_backup.exists(), 'Interrupted migration is missing calibration backup')
                old_manifest = read_json(old_manifest_backup)
                old_calibration = read_json(calibration_backup)
                require(calibration == old_calibration and
                        old_calibration.get('experiment') == sha256(old_manifest) and
                        calibration.get('calibration') == sha256(RUN / 'teacher_fp/per_bit_calibration.json'),
                        'Interrupted manifest migration backups do not match')
                old_code = old_manifest['code']
                new_code = manifest['code']
                calibration['experiment'] = current_hash
                write_json(calibration_path, calibration)
                record_migration(logs,
                                 dict(reason='resume allowlist and memory microbatch fixes only',
                                      old_experiment_sha256=sha256(old_manifest_backup),
                                      new_experiment_sha256=current_hash,
                                      old_code_sha256=old_code, new_code_sha256=new_code,
                                      calibration_sha256=calibration['calibration']))
        return

    old_without_code, new_without_code = dict(previous), dict(manifest)
    old_code = old_without_code.pop('code', {})
    new_code = new_without_code.pop('code', {})
    legacy_hashes = {
        'pipeline.py': '30948a29a1891a38e7d60ecfc354a961b5137beba08a2d5a323acaa80eac628f',
        'teacher.py': '60db0bcc28a61a95944042dbb45abf19b9200b291738fe726192e6ff1ccf94c8',
    }
    require(old_without_code == new_without_code and old_code.keys() == new_code.keys() and
            all(old_code[name] == new_code[name] or
                (name in legacy_hashes and old_code[name] == legacy_hashes[name])
                for name in new_code),
            'Existing experiment manifest differs beyond the known resume and memory fixes')

    logs = ROOT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    old_experiment_hash = sha256(path)
    suffix = old_experiment_hash[:12]
    old_manifest_backup = logs / f'experiment_before_migration_{suffix}.json'
    if old_manifest_backup.exists():
        require(read_json(old_manifest_backup) == previous, 'Existing manifest backup differs')
    else:
        write_json(old_manifest_backup, previous)

    calibration_path = ROOT / 'calibration_manifest.json'
    calibration_backup = logs / f'calibration_before_migration_{suffix}.json'
    calibration = None
    if calibration_path.exists():
        calibration = read_json(calibration_path)
        require(calibration.get('experiment') == old_experiment_hash and
                calibration.get('calibration') == sha256(RUN / 'teacher_fp/per_bit_calibration.json'),
                'Calibration manifest does not match the existing experiment')
        if calibration_backup.exists():
            require(read_json(calibration_backup) == calibration,
                    'Existing calibration backup differs')
        else:
            write_json(calibration_backup, calibration)

    old_teacher_hash = old_code.get('teacher.py')
    new_teacher_hash = new_code.get('teacher.py')
    if old_teacher_hash != new_teacher_hash:
        logs.mkdir(parents=True, exist_ok=True)
        for stage in ('k1', 'refine'):
            stage_root = ROOT / stage
            protocol_path = stage_root / 'protocol.json'
            if not protocol_path.exists():
                continue
            protocol = read_json(protocol_path)
            if protocol.get('teacher_code') == new_teacher_hash:
                continue
            require(protocol.get('teacher_code') == old_teacher_hash and
                    not (stage_root / 'trained.json').exists() and
                    not any(stage_root.glob('checkpoint-*')),
                    f'Cannot migrate {stage} protocol after a checkpoint or incompatible code change')
            backup = logs / f'{stage}_protocol_before_memory_microbatch.json'
            if backup.exists():
                require(read_json(backup) == protocol, f'Existing {stage} protocol backup differs')
            else:
                write_json(backup, protocol)
            protocol['teacher_code'] = new_teacher_hash
            write_json(protocol_path, protocol)

    write_json(path, manifest)
    new_experiment_hash = sha256(path)
    if calibration is not None:
        calibration['experiment'] = new_experiment_hash
        write_json(calibration_path, calibration)
    migration = dict(reason='resume allowlist and memory microbatch fixes only',
                     old_experiment_sha256=old_experiment_hash,
                     new_experiment_sha256=new_experiment_hash,
                     old_code_sha256=old_code, new_code_sha256=new_code,
                     calibration_sha256=calibration.get('calibration') if calibration else None)
    record_migration(logs, migration)


def prepare():
    check_root()
    if (ROOT / 'inputs_migrated.json').exists():
        provenance = verify_source()
    else:
        bootstrap_stable_inputs()
        provenance = verify_source()
    model = reader_path()
    assets = read_json(SOURCE_RUN / 'assets.json')
    assets['teacher_clean'] = str(model)
    assets['teacher'] = str(model)
    config = read_json(SOURCE_RUN / 'config.json')
    config['teacher_snapshot'] = str(model)
    freeze(RUN / 'assets.json', assets)
    freeze_generation_config(RUN / 'config.json', config)
    copy_json(SOURCE_RUN / 'teacher_fp/calibration_target.json', RUN / 'teacher_fp/calibration_target.json')
    coco = read_json(base.COCO)
    coco['validation'] = coco['validation'][:128]
    for name in ('config.json', 'assets.json'):
        copy_json(RUN / name, COCO_RUN / name)
    freeze(COCO_RUN / 'prompts.json', coco)
    manifest = dict(method=METHOD, source=provenance,
                    reader=str(model), reader_files=read_json(base.DATA / 'sd21_manifest.json')['files'],
                    code={name: sha256(HERE / name) for name in ('pipeline.py', 'teacher.py', 'trainer.py')},
                    original_method=sha256(__import__('sd21_original.method', fromlist=['__file__']).__file__),
                    base_code=base.identity(), k1=K1, num_bits=K,
                    reference_recovery_probability=K1 / K,
                    quantile=1. - K1 / K, quantile_method='numpy linear',
                    displacement='max(0, T_j - m0_j)', key_seed=0)
    migrate_experiment_manifest(manifest)
    print('Verified and linked stable carrier/key and clean data', flush=True)


def require_experiment():
    manifest = read_json(ROOT / 'experiment.json')
    expected = {name: sha256(HERE / name) for name in ('pipeline.py', 'teacher.py', 'trainer.py')}
    require(manifest['method'] == METHOD and
            manifest['code'] == expected and manifest['base_code'] == base.identity(),
            'Per-bit experiment identity changed')
    return sha256(ROOT / 'experiment.json')


def score_matrix(run, folder, rows, label, reusable=None):
    from common import image_name
    names = [image_name(i) for i in range(len(rows))]
    paths = [folder / name for name in names]
    proof = dict(carrier=sha256(RUN / 'carrier/complete.json'), prompts=[r['text'] for r in rows],
                 images=[sha256(path) for path in paths], assets=sha256(run / 'assets.json'))
    if reusable is not None:
        old = Path(reusable)
        meta = old.with_suffix('.json')
        if old.exists() and meta.exists() and read_json(meta) == dict(inputs=proof, scores_sha256=sha256(old)):
            with np.load(old, allow_pickle=False) as data:
                return data['coordinates'].copy(), old
    coordinates = base.score_images(run, folder, rows, names, label)
    return coordinates, ROOT / 'scores' / f'{label}.npz'


def calibrate():
    identity = require_experiment()
    cache = ROOT / 'scores'
    cache.mkdir(parents=True, exist_ok=True)
    verifier_rows = read_json(SOURCE_RUN / 'prompts.json')['calibration']
    rv, verifier_scores = score_matrix(RUN, RUN / 'images/teacher_clean_calibration', verifier_rows,
                                       'k1k_verifier_calibration', SOURCE / 'scores/clean_calibration.npz')
    train_rows = read_json(RUN / 'prompts.json')['train']
    r0q, clean_scores = score_matrix(RUN, RUN / 'images/teacher_clean_train', train_rows,
                                     'k1k_clean_teacher_train',
                                     SOURCE / 'scores/perbit_clean_teacher_train.npz')
    from semantic_carrier import SemanticCarrier
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    rv = np.asarray(rv, dtype=np.float64) * signs[None, :]
    r0 = np.asarray(r0q, dtype=np.float64) * signs[None, :]
    require(rv.shape == r0.shape == (5000, 32) and np.isfinite(rv).all() and np.isfinite(r0).all(),
            'Invalid per-bit calibration matrices')
    quantile = 1. - K1 / K
    tau = -np.quantile(rv, quantile, axis=0, method='linear')
    target = np.maximum(0., tau)
    m0 = r0.mean(axis=0)
    a = np.maximum(0., target - m0)
    require(np.isfinite(a).all() and np.isfinite(target).all() and np.isfinite(m0).all(),
            'Invalid per-bit calibration')
    result = dict(method=METHOD, carrier_sha256=sha256(RUN / 'carrier/complete.json'),
                  key_sha256=sha256(RUN / 'carrier/key.json'), verifier_score_sha256=sha256(verifier_scores),
                  clean_teacher_score_sha256=sha256(clean_scores),
                  verifier_images_sha256=sha256(RUN / 'images/teacher_clean_calibration/image_hashes.json'),
                  clean_teacher_images_sha256=sha256(RUN / 'images/teacher_clean_train/image_hashes.json'),
                  n_verifier=5000, n_clean_teacher=5000, k1=K1, num_bits=K,
                  reference_recovery_probability=K1 / K, quantile=quantile,
                  quantile_method='numpy linear', tau=tau.tolist(), T=target.tolist(),
                  m0=m0.tolist(), a=a.tolist())
    freeze(RUN / 'teacher_fp/per_bit_calibration.json', result)
    freeze(ROOT / 'calibration_manifest.json', dict(experiment=identity,
           calibration=sha256(RUN / 'teacher_fp/per_bit_calibration.json')))
    print('Calibrated the k1/K target mean and fixed per-bit displacements', flush=True)


def train(stage):
    from sd21_perbit_k1k.trainer import train as train_teacher
    require_experiment()
    calibration = RUN / 'teacher_fp/per_bit_calibration.json'
    require(calibration.is_file(), 'Run calibration before teacher training')
    init = ROOT / 'k1' if stage == 'refine' else None
    reference = ROOT / 'reference/images/k1_train' if stage == 'refine' else None
    if stage == 'refine':
        base.verify_clean(reference, read_json(RUN / 'prompts.json')['train'])
    train_teacher(stage, RUN, ROOT / stage, init=init, reference=reference)


def prepare_sana_context():
    from sd21_sana import pipeline as sana
    sana.SOURCE = ROOT
    sana.SOURCE_RUN = RUN
    sana.SOURCE_COCO = COCO_RUN
    sana.ROOT = ROOT / 'sana_r4'
    sana.MODEL = sana.ROOT / 'models/sana600m'
    sana.BASE_ROOT = BASE_ROOT
    base.ROOT, base.RUN, base.COCO_RUN = sana.ROOT, RUN, COCO_RUN

    def verify_teacher():
        teacher = ROOT / 'refine'
        phase1 = ROOT / 'k1'
        trained = read_json(teacher / 'trained.json')
        protocol = read_json(teacher / 'protocol.json')
        adapter = sha256(teacher / 'adapter_model.safetensors')
        require(trained['adapter_sha256'] == adapter and trained['steps'] == 600 and
                protocol['method'] == METHOD,
                'Per-bit teacher is not complete')
        phase1_adapter = sha256(phase1 / 'adapter_model.safetensors')
        phase1_protocol = read_json(phase1 / 'protocol.json')
        require(read_json(phase1 / 'trained.json') ==
                dict(stage='k1', steps=3000, adapter_sha256=phase1_adapter) and
                phase1_protocol['method'] == METHOD and phase1_protocol['init'] == 'clean SD2.1' and
                protocol['init'] == phase1_adapter,
                'Per-bit teacher phase lineage is invalid')
        merge = read_json(teacher / 'merge_test.json')
        require(merge['adapter_sha256'] == adapter, 'Merged teacher differs from per-bit adapter')
        calibration_path = RUN / 'teacher_fp/per_bit_calibration.json'
        calibration = read_json(calibration_path)
        require(calibration['method'] == METHOD and calibration['k1'] == K1 and
                calibration['num_bits'] == K and calibration['quantile'] == 1. - K1 / K and
                protocol['calibration'] == sha256(calibration_path) and
                protocol['carrier'] == sha256(RUN / 'carrier/complete.json'),
                'Teacher calibration or carrier provenance is invalid')
        prompts = read_json(COCO_RUN / 'prompts.json')
        require(len(prompts['train']) == 5000 and len(prompts['test']) == 1000,
                'Teacher/Sana prompt set has unexpected sizes')
        require(read_json(COCO_RUN / 'assets.json') == read_json(RUN / 'assets.json') and
                read_json(COCO_RUN / 'config.json') == read_json(RUN / 'config.json'),
                'Teacher and Sana datasets use different model/config metadata')
        image_hashes = {}
        for label, split, model_hashes in (
            ('teacher_wm_train', 'train', merge['model_hashes']),
            ('teacher_wm_test', 'test', merge['model_hashes']),
            ('teacher_clean_test', 'test', read_json(RUN / 'assets.json')['teacher_clean_hashes']),
        ):
            folder = COCO_RUN / 'images' / label
            image_hashes[label] = base.verify_clean(folder, prompts[split])
            gen = read_json(folder / 'generation.json')
            require(gen['model_hashes'] == model_hashes and
                    gen['prompts_sha256'] == sha256(COCO_RUN / 'prompts.json') and
                    gen['steps'] == 50 and gen['cfg'] == 7.5 and gen['native'],
                    f'Image provenance mismatch: {label}')
        return dict(teacher_adapter=adapter, teacher_protocol=sha256(teacher / 'protocol.json'),
                    phase1_adapter=phase1_adapter, per_bit_calibration=sha256(calibration_path),
                    carrier=sha256(RUN / 'carrier/complete.json'), images=image_hashes)

    sana.verify_teacher = verify_teacher
    return sana


def run_stage(stage):
    if stage == 'prepare':
        prepare()
    elif stage == 'calibrate':
        calibrate()
    elif stage in ('k1', 'refine'):
        train(stage)
    elif stage == 'reference':
        require_experiment()
        base.reference()
    elif stage == 'generate':
        require_experiment()
        base.generate()
    else:
        sana = prepare_sana_context()
        require_experiment()
        {'sana_prepare': sana.prepare, 'sana_cache': sana.cache, 'sana_train': sana.train,
         'sana_generate': sana.generate, 'sana_evaluate': sana.evaluate}[stage]()


def run_all():
    import fcntl
    check_root()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.k1k.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The Sana k1/K experiment is already running') from exc
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        for stage in STAGES:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'sd21_perbit_k1k.pipeline', stage],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                    pass_fds=(lock.fileno(),))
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
        run_stage(stage)
