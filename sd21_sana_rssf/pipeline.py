"""Isolated RSSF adaptive quantile-transport teacher and Sana experiment."""
import argparse
from datetime import datetime, timezone
import json
import math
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
METHOD = 'rssf_adaptive_quantile_transport_v1'
K = 32
K1 = 24
PRE_TEACHER_EVAL_PIPELINE_SHA256 = '6898f5b0df5bc3c89568470b2cea77dcb99b09f674ab4a0913ec1fc4659a77d3'
PRE_TARGET_EVAL_PIPELINE_SHA256 = '6368a436140b56872a1e678cc7a8c2ee818b975d0e4f71358eaaf3fc9dc86fe6'
PRE_TARGET_SCORE_PATH_PIPELINE_SHA256 = 'bc76992dbe861dd5a60fa652fb387f7ac01838faf5379d67583e87eab690acd1'
PRE_SELF_CONTAINED_TEACHER_PIPELINE_SHA256 = 'e49fae4c39dae05df28e06b83c82a5c40a05e5ac0d7ed19b8b2e936d22dee7e7'
INPUT_ROOT = Path(os.environ.get('SD21_RSSF_INPUT_ROOT',
                                 str(HERE.parent / 'runs/sd21_sana/per_bit_k1k'))).resolve()
INPUT_RUN = INPUT_ROOT / 'teacher_run'
INPUT_COCO = INPUT_ROOT / 'coco_run'
ROOT = Path(os.environ.get('SD21_RSSF_ROOT',
                           str(HERE.parent / 'runs/sd21_sana/rssf_adaptive_quantile_transport'))).resolve()
RUN = ROOT / 'teacher_run'
COCO_RUN = ROOT / 'coco_run'
SOURCE = INPUT_ROOT
SOURCE_RUN = INPUT_RUN
SOURCE_COCO = INPUT_COCO
STAGES = ('prepare', 'calibrate', 'k1', 'reference', 'refine', 'generate',
          'target_evaluate', 'teacher_evaluate', 'sana_prepare', 'sana_cache', 'sana_train', 'sana_generate', 'sana_evaluate')
AGGREGATE_SIZES = (1, 32, 64, 128, 256, 512)
TEACHER_STAGES = ('prepare', 'calibrate', 'k1', 'reference', 'refine', 'generate',
                  'target_evaluate', 'teacher_evaluate')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def configure():
    protected = [stable.ROOT, BASE_ROOT / 'stable_carrier', BASE_ROOT / 'stable_sana_r4',
                 base.SD21.resolve(), base.JANUS.resolve(), *(BASE_ROOT / n for n in ('k1', 'refine', 'janus'))]
    require(ROOT != INPUT_ROOT and ROOT not in INPUT_ROOT.parents and INPUT_ROOT not in ROOT.parents and
            ROOT != BASE_ROOT and ROOT not in BASE_ROOT.parents and
            all(ROOT != p and ROOT not in p.parents and p not in ROOT.parents for p in protected),
            'RSSF output must be separate from the k1/K input and other experiments')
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

    if any(not (RUN / f'images/teacher_clean_{split}/image_hashes.json').is_file()
           for split in ('train', 'calibration')):
        print('Generating 5,000 clean teacher training and 5,000 clean maintenance-calibration images',
              flush=True)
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
    if not (RUN / 'teacher_fp/calibration_target.json').is_file() or not (
            ROOT / 'scores/clean_calibration.npz').is_file():
        print('Calibrating the Phase 2 preservation floor on the clean verifier split', flush=True)
        base.calibration()


def freeze_experiment(provenance):
    target_carrier = RUN / 'carrier'
    code_names = ('pipeline.py', 'teacher.py', 'trainer.py', 'transport.py')
    manifest = dict(method=METHOD, source=provenance,
                    code={name: sha256(HERE / name) for name in code_names},
                    base_code=base.identity(), carrier=sha256(target_carrier / 'complete.json'),
                    k1=K1, num_bits=K, rho=K1 / K,
                    transport='empirical per-bit KL-optimal sign-mass quantile map',
                    tie_policy='midrank; F(0)=1-p0; stable interpolation; no random smoothing',
                    key_seed=0, teacher_steps={'k1': 3000, 'refine': 600},
                    sana_rank=4, sana_steps=20000, sana_checkpoints=[12500, 20000])
    migrate_teacher_eval_manifest(manifest)
    freeze(ROOT / 'experiment.json', manifest)
    print('Verified carrier and clean teacher images; RSSF experiment is ready', flush=True)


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
    if not (INPUT_ROOT / 'inputs_migrated.json').is_file():
        bootstrap_stable_inputs()
        prompts = read_json(RUN / 'prompts.json')
        provenance = dict(source='bundled carrier and fresh SD2.1 clean images',
                          stable_inputs=sha256(ROOT / 'stable_inputs.json'),
                          carrier=sha256(RUN / 'carrier/complete.json'),
                          key=sha256(RUN / 'carrier/key.json'),
                          clean_teacher_train=base.verify_clean(
                              RUN / 'images/teacher_clean_train', prompts['train']),
                          clean_generation=sha256(RUN / 'images/teacher_clean_train/generation.json'),
                          prompts=sha256(RUN / 'prompts.json'), assets=sha256(RUN / 'assets.json'))
        freeze_experiment(provenance)
        return

    migration = read_json(INPUT_ROOT / 'inputs_migrated.json')
    require(migration.get('mode') == 'move' and migration.get('method') ==
            'per_bit_distribution_translation_k1_over_k_v1',
            f'Expected verified clean inputs moved to {INPUT_ROOT}')
    provenance = verify_rssf_inputs(migration)
    input_prompts = read_json(INPUT_RUN / 'prompts.json')
    input_coco = read_json(INPUT_COCO / 'prompts.json')
    clean_test = base.verify_clean(INPUT_COCO / 'images/teacher_clean_test', input_coco['test'])
    for label, split, prompts, run, folder in (
        ('teacher_clean_train', 'train', input_prompts, INPUT_RUN, INPUT_RUN / 'images/teacher_clean_train'),
        ('teacher_clean_calibration', 'calibration', input_prompts, INPUT_RUN,
         INPUT_RUN / 'images/teacher_clean_calibration'),
        ('teacher_clean_test', 'test', input_coco, INPUT_COCO, INPUT_COCO / 'images/teacher_clean_test'),
    ):
        generation = read_json(folder / 'generation.json')
        require(generation['split'] == split and generation['model_hashes'] ==
                read_json(run / 'assets.json')['teacher_clean_hashes'] and
                generation['prompts_sha256'] == sha256(run / 'prompts.json') and
                generation['steps'] == 50 and generation['cfg'] == 7.5,
                f'Clean image provenance mismatch: {label}')

    RUN.mkdir(parents=True, exist_ok=True)
    COCO_RUN.mkdir(parents=True, exist_ok=True)
    for name in ('config.json', 'assets.json', 'prompts.json'):
        copy_json(INPUT_RUN / name, RUN / name)
    copy_json(INPUT_RUN / 'teacher_fp/calibration_target.json',
              RUN / 'teacher_fp/calibration_target.json')
    for name in ('config.json', 'assets.json', 'prompts.json'):
        copy_json(INPUT_COCO / name, COCO_RUN / name)

    source_carrier = INPUT_RUN / 'carrier'
    target_carrier = RUN / 'carrier'
    if target_carrier.exists():
        require(sha256(target_carrier / 'complete.json') == sha256(source_carrier / 'complete.json'),
                'RSSF carrier differs from the moved stable carrier')
    else:
        shutil.copytree(source_carrier, target_carrier)
    link_clean_dir(INPUT_RUN / 'images/teacher_clean_train', RUN / 'images/teacher_clean_train',
                   input_prompts['train'])
    link_clean_dir(INPUT_COCO / 'images/teacher_clean_test', COCO_RUN / 'images/teacher_clean_test',
                   input_coco['test'])

    provenance.update(input_root=str(INPUT_ROOT), input_migration=sha256(INPUT_ROOT / 'inputs_migrated.json'),
                      clean_teacher_test=clean_test)
    freeze_experiment(provenance)


def verify_rssf_inputs(migration):
    from sd21_stable.original_carrier import SemanticCarrier
    stable_inputs = read_json(INPUT_ROOT / 'stable_inputs.json')
    require(stable_inputs['method'] == 'sd21_rgb_stable_pca_8_64' and
            stable_inputs['base_code'] == base.identity() and
            all(sha256(stable.HERE / name) == digest for name, digest in stable_inputs['code'].items()),
            'Stable carrier source or base code changed')
    carrier = INPUT_RUN / 'carrier'
    carrier_hash = sha256(carrier / 'complete.json')
    SemanticCarrier.load(carrier)
    require(read_json(INPUT_ROOT / 'carrier_audit.json')['carrier_sha256'] == carrier_hash,
            'Moved stable carrier audit mismatch')
    key = read_json(carrier / 'key.json')
    require(key['key_seed'] == 0 and key['num_bits'] == K, 'Unexpected moved carrier key')
    prompts = read_json(INPUT_RUN / 'prompts.json')
    require(len(prompts['train']) == 5000, 'Expected 5,000 clean teacher train images')
    clean = INPUT_RUN / 'images/teacher_clean_train'
    clean_hash = base.verify_clean(clean, prompts['train'])
    generation = read_json(clean / 'generation.json')
    require(generation['split'] == 'train' and
            generation['model_hashes'] == read_json(INPUT_RUN / 'assets.json')['teacher_clean_hashes'] and
            generation['prompts_sha256'] == sha256(INPUT_RUN / 'prompts.json') and
            generation['steps'] == 50 and generation['cfg'] == 7.5,
            'Moved clean teacher training image provenance mismatch')
    return dict(input_root=str(INPUT_ROOT), migration=sha256(INPUT_ROOT / 'inputs_migrated.json'),
                stable_inputs=sha256(INPUT_ROOT / 'stable_inputs.json'), carrier=carrier_hash,
                key=sha256(carrier / 'key.json'), clean_teacher_train=clean_hash,
                clean_generation=sha256(clean / 'generation.json'),
                prompts=sha256(INPUT_RUN / 'prompts.json'), assets=sha256(INPUT_RUN / 'assets.json'))


def link_clean_dir(source, destination, rows):
    source = Path(source).resolve()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        require(destination.resolve() == source, f'Clean input link changed: {destination}')
    elif destination.exists():
        require(base.verify_clean(destination, rows) == base.verify_clean(source, rows),
                f'Existing clean inputs differ: {destination}')
    else:
        destination.symlink_to(source, target_is_directory=True)


def migrate_teacher_eval_manifest(expected):
    """Record the one-time evaluation-stage source change without weakening integrity checks."""
    path = ROOT / 'experiment.json'
    if not path.exists():
        return
    old = read_json(path)
    if old == expected:
        calibration_path = ROOT / 'calibration_manifest.json'
        if calibration_path.exists():
            calibration = read_json(calibration_path)
            current_hash = sha256(path)
            if calibration.get('experiment') != current_hash:
                backup = next((p for p in (ROOT / 'logs').glob(
                    'experiment_before_teacher_evaluation_*.json')
                    if sha256(p) == calibration.get('experiment')), None)
                require(backup is not None,
                        'Interrupted teacher-evaluation manifest migration has no verified backup')
                suffix = backup.stem.removeprefix('experiment_before_teacher_evaluation_')
                calibration_backup = ROOT / 'logs' / f'calibration_before_teacher_evaluation_{suffix}.json'
                require(calibration_backup.exists() and read_json(calibration_backup) == calibration and
                        calibration.get('calibration') == sha256(
                            RUN / 'teacher_fp/adaptive_quantile_calibration.json') and
                        calibration.get('tables') == sha256(
                            RUN / 'teacher_fp/adaptive_quantile_tables.npz'),
                        'Interrupted teacher-evaluation calibration backup does not match')
                calibration['experiment'] = current_hash
                write_json(calibration_path, calibration)
                old_manifest = read_json(backup)
                write_json(ROOT / 'logs/teacher_evaluation_manifest_migration.json', dict(
                    reason='added teacher TPR and paired LPIPS/PSNR evaluation only',
                    old_experiment_sha256=sha256(backup), new_experiment_sha256=current_hash,
                    old_pipeline_sha256=old_manifest['code']['pipeline.py'],
                    new_pipeline_sha256=expected['code']['pipeline.py'],
                    calibration_sha256=calibration.get('calibration')))
        return
    old_body, new_body = dict(old), dict(expected)
    old_code = old_body.pop('code', {})
    new_code = new_body.pop('code', {})
    require(old_body == new_body and old_code.keys() == new_code.keys() and
            old_code.get('pipeline.py') in {PRE_TEACHER_EVAL_PIPELINE_SHA256,
                                            PRE_TARGET_EVAL_PIPELINE_SHA256,
                                            PRE_TARGET_SCORE_PATH_PIPELINE_SHA256,
                                            PRE_SELF_CONTAINED_TEACHER_PIPELINE_SHA256} and
            all(old_code[name] == new_code[name] for name in new_code if name != 'pipeline.py'),
            'Existing RSSF experiment differs beyond the added teacher evaluation stage')

    calibration_path = ROOT / 'calibration_manifest.json'
    calibration = None
    if calibration_path.exists():
        calibration = read_json(calibration_path)
        require(calibration.get('experiment') == sha256(path) and
                calibration.get('calibration') == sha256(RUN / 'teacher_fp/adaptive_quantile_calibration.json') and
                calibration.get('tables') == sha256(RUN / 'teacher_fp/adaptive_quantile_tables.npz'),
                'RSSF calibration manifest does not match the existing experiment')
    else:
        require(not (ROOT / 'k1/trained.json').exists() and not (ROOT / 'refine/trained.json').exists() and
                not (RUN / 'teacher_fp/adaptive_quantile_calibration.json').exists(),
                'Cannot update experiment identity after training without its calibration manifest')

    logs = ROOT / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    old_hash = sha256(path)
    suffix = old_hash[:12]
    old_backup = logs / f'experiment_before_teacher_evaluation_{suffix}.json'
    if old_backup.exists():
        require(read_json(old_backup) == old, 'Existing experiment backup differs')
    else:
        write_json(old_backup, old)
    if calibration is not None:
        cal_backup = logs / f'calibration_before_teacher_evaluation_{suffix}.json'
        if cal_backup.exists():
            require(read_json(cal_backup) == calibration, 'Existing calibration backup differs')
        else:
            write_json(cal_backup, calibration)

    write_json(path, expected)
    new_hash = sha256(path)
    if calibration is not None:
        calibration['experiment'] = new_hash
        write_json(calibration_path, calibration)
    write_json(logs / 'teacher_evaluation_manifest_migration.json', dict(
        reason='added teacher TPR and paired LPIPS/PSNR evaluation only',
        old_experiment_sha256=old_hash, new_experiment_sha256=new_hash,
        old_pipeline_sha256=old_code['pipeline.py'], new_pipeline_sha256=new_code['pipeline.py'],
        calibration_sha256=calibration.get('calibration') if calibration else None))


def require_experiment():
    manifest = read_json(ROOT / 'experiment.json')
    expected = {name: sha256(HERE / name)
                for name in ('pipeline.py', 'teacher.py', 'trainer.py', 'transport.py')}
    require(manifest['method'] == METHOD and
            manifest['code'] == expected and manifest['base_code'] == base.identity(),
            'RSSF experiment identity changed')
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
    train_rows = read_json(RUN / 'prompts.json')['train']
    r0q, clean_scores = score_matrix(RUN, RUN / 'images/teacher_clean_train', train_rows,
                                     'rssf_clean_teacher_train',
                                     INPUT_ROOT / 'scores/perbit_clean_teacher_train.npz')
    from semantic_carrier import SemanticCarrier
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    r0 = np.asarray(r0q, dtype=np.float64) * signs[None, :]
    require(r0.shape == (5000, K) and np.isfinite(r0).all(), 'Invalid clean teacher score matrix')
    from sd21_sana_rssf.transport import fit
    fitted = fit(r0, K1 / K)
    table_path = RUN / 'teacher_fp/adaptive_quantile_tables.npz'
    table_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: fitted[key] for key in
              ('sorted_scores', 'p0', 'quantile_u', 'quantile_x', 'quantile_lengths')}
    if table_path.exists():
        with np.load(table_path, allow_pickle=False) as old:
            require(all(np.array_equal(old[name], value) for name, value in arrays.items()),
                    'Existing adaptive quantile tables differ from clean-teacher calibration')
    else:
        temp = table_path.with_suffix('.partial.npz')
        np.savez_compressed(temp, **arrays)
        temp.replace(table_path)
    result = dict(method=METHOD, carrier_sha256=sha256(RUN / 'carrier/complete.json'),
                  key_sha256=sha256(RUN / 'carrier/key.json'), clean_teacher_score_sha256=sha256(clean_scores),
                  clean_teacher_images_sha256=sha256(RUN / 'images/teacher_clean_train/image_hashes.json'),
                  n_clean_teacher=5000, k1=K1, num_bits=K, rho=K1 / K,
                  cdf='empirical midrank; F(0)=1-p0; endpoints saturated',
                  quantile='linear interpolation at (k-1)/(n-1), with zero anchor',
                  tie_policy='deterministic midrank; no smoothing; p0=0 is an error',
                  tables_sha256=sha256(table_path), per_bit=fitted['stats'])
    freeze(RUN / 'teacher_fp/adaptive_quantile_calibration.json', result)
    freeze(ROOT / 'calibration_manifest.json', dict(experiment=identity,
           calibration=sha256(RUN / 'teacher_fp/adaptive_quantile_calibration.json'),
           tables=sha256(table_path)))
    print('Calibrated clean-teacher per-bit quantile transport; fixed table ready', flush=True)


def train(stage):
    from sd21_sana_rssf.trainer import train as train_teacher
    require_experiment()
    calibration = RUN / 'teacher_fp/adaptive_quantile_calibration.json'
    require(calibration.is_file(), 'Run adaptive quantile calibration before teacher training')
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
        calibration_path = RUN / 'teacher_fp/adaptive_quantile_calibration.json'
        table_path = RUN / 'teacher_fp/adaptive_quantile_tables.npz'
        calibration = read_json(calibration_path)
        require(calibration['method'] == METHOD and calibration['k1'] == K1 and
                calibration['num_bits'] == K and calibration['rho'] == K1 / K and
                calibration['tables_sha256'] == sha256(table_path) and
                protocol['calibration'] == sha256(calibration_path) and
                protocol['calibration_table'] == sha256(table_path) and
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
                    phase1_adapter=phase1_adapter, adaptive_calibration=sha256(calibration_path),
                    adaptive_tables=sha256(table_path),
                    carrier=sha256(RUN / 'carrier/complete.json'), images=image_hashes)

    sana.verify_teacher = verify_teacher
    return sana


def teacher_quality(rows):
    import torch
    import lpips
    from PIL import Image

    names = [image_name(i) for i in range(len(rows))]
    watermarked = COCO_RUN / 'images/teacher_wm_test'
    clean = COCO_RUN / 'images/teacher_clean_test'
    net = lpips.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False)

    def pixels(folder, start, stop):
        values = []
        for name in names[start:stop]:
            with Image.open(folder / name) as image:
                image = image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
                values.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 127.5 - 1.)
        return torch.stack(values).cuda()

    lpips_values, psnr_values = [], []
    for start in range(0, len(rows), 4):
        stop = min(start + 4, len(rows))
        marked, reference = pixels(watermarked, start, stop), pixels(clean, start, stop)
        with torch.inference_mode():
            lpips_values.extend(net(marked, reference).flatten().tolist())
            mse = (marked - reference).square().mean((1, 2, 3))
            psnr_values.extend((10 * torch.log10(4. / mse.clamp_min(1e-12))).tolist())
    return dict(lpips=float(np.mean(lpips_values)), psnr_db=float(np.mean(psnr_values)),
                paired_images=len(rows), reference='paired clean teacher test, same prompts and seeds')


def teacher_evaluate():
    prepare()
    require_experiment()
    sana = prepare_sana_context()
    teacher_provenance = sana.verify_teacher()
    base.ROOT, base.RUN, base.COCO_RUN = ROOT, RUN, COCO_RUN
    from semantic_carrier import SemanticCarrier

    prompts = read_json(COCO_RUN / 'prompts.json')
    rows = prompts['test']
    require(len(rows) == 1000, 'Expected 1,000 held-out teacher test images')
    names = [image_name(i) for i in range(len(rows))]
    marked = base.score_images(COCO_RUN, COCO_RUN / 'images/teacher_wm_test', rows,
                               names, 'rssf_teacher_test')
    clean = base.score_images(COCO_RUN, COCO_RUN / 'images/teacher_clean_test', rows,
                              names, 'rssf_clean_teacher_test')
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    detection = base.aggregate_detection(marked, signs, sizes=AGGREGATE_SIZES, null=clean,
                                         repeats=100, seed=20261029)
    quality = teacher_quality(rows)
    theoretical_fpr = sum(math.comb(K, bit) for bit in range(K1, K + 1)) / (2 ** K)
    result = dict(method=METHOD, metric='TPR@1%FPR, accept at least 24/32 recovered bits',
                  threshold_bits=K1, theoretical_null_fpr=theoretical_fpr,
                  aggregate_sizes=list(AGGREGATE_SIZES), grouping_seed=20261029, partitions=100,
                  teacher=teacher_provenance, paired_quality=quality, detection=detection)
    output = ROOT / 'results'
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'teacher_summary.json', result)
    fields = ['model', 'size', 'tpr', 'fpr', 'groups_per_partition', 'partitions', 'lpips', 'psnr_db']
    with (output / 'teacher_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(dict(model='teacher', **row, lpips=quality['lpips'], psnr_db=quality['psnr_db'])
                         for row in detection)
    print(f'DONE {output / "teacher_summary.csv"}', flush=True)


def target_evaluate():
    """Measure single-image TPR of the adaptive targets before teacher training."""
    prepare()
    require_experiment()
    calibration_path = RUN / 'teacher_fp/adaptive_quantile_calibration.json'
    table_path = RUN / 'teacher_fp/adaptive_quantile_tables.npz'
    calibration = read_json(calibration_path)
    require(calibration['method'] == METHOD and calibration['k1'] == K1 and
            calibration['num_bits'] == K and calibration['tables_sha256'] == sha256(table_path),
            'Adaptive target calibration or table provenance is invalid')
    train_rows = read_json(RUN / 'prompts.json')['train']
    clean_train, clean_train_path = score_matrix(
        RUN, RUN / 'images/teacher_clean_train', train_rows, 'rssf_clean_teacher_train',
        INPUT_ROOT / 'scores/perbit_clean_teacher_train.npz')
    require(clean_train_path.is_file() and
            sha256(clean_train_path) == calibration['clean_teacher_score_sha256'],
            'Calibrated clean-teacher training score matrix is missing or changed')

    prompts = read_json(COCO_RUN / 'prompts.json')
    rows = prompts['test']
    names = [image_name(i) for i in range(len(rows))]
    clean_test = base.score_images(COCO_RUN, COCO_RUN / 'images/teacher_clean_test', rows,
                                   names, 'rssf_clean_teacher_test')
    from semantic_carrier import SemanticCarrier
    signs = SemanticCarrier.load(RUN / 'carrier').signs.numpy()
    with np.load(table_path, allow_pickle=False) as data:
        table = {name: data[name].copy() for name in data.files}
    from sd21_sana_rssf.transport import AdaptiveQuantileTransport
    transport = AdaptiveQuantileTransport(table, rho=calibration['rho'], device='cuda')

    import torch
    summaries = []
    for split, coordinates in (('train_calibration', clean_train), ('test_heldout', clean_test)):
        signed = np.asarray(coordinates, dtype=np.float32) * signs[None, :]
        require(signed.ndim == 2 and signed.shape[1] == K and np.isfinite(signed).all(),
                f'Invalid clean score matrix for {split}')
        clean_tensor = torch.as_tensor(signed, device='cuda', dtype=torch.float32)
        with torch.inference_mode():
            shift, _ = transport(clean_tensor)
            target = clean_tensor + shift
            correct_bits = (target > 0).sum(dim=1).cpu().numpy()
        summaries.append(dict(split=split, images=len(correct_bits), tpr=float(np.mean(correct_bits >= K1)),
                              mean_correct_bits=float(np.mean(correct_bits)),
                              median_correct_bits=float(np.median(correct_bits)),
                              min_correct_bits=int(np.min(correct_bits)),
                              max_correct_bits=int(np.max(correct_bits)), threshold_bits=K1))

    result = dict(method=METHOD, definition='r_star = signed_clean_score + adaptive_transport_shift',
                  rho=calibration['rho'], threshold_bits=K1, carrier_sha256=sha256(RUN / 'carrier/complete.json'),
                  calibration_sha256=sha256(calibration_path), table_sha256=sha256(table_path),
                  score_rule='count bits with r_star > 0; accept at least 24/32', summaries=summaries)
    output = ROOT / 'results'
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'target_summary.json', result)
    fields = ['split', 'images', 'tpr', 'mean_correct_bits', 'median_correct_bits',
              'min_correct_bits', 'max_correct_bits', 'threshold_bits']
    with (output / 'target_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f'DONE {output / "target_summary.csv"}', flush=True)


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
    elif stage == 'teacher_evaluate':
        teacher_evaluate()
    elif stage == 'target_evaluate':
        target_evaluate()
    else:
        sana = prepare_sana_context()
        require_experiment()
        {'sana_prepare': sana.prepare, 'sana_cache': sana.cache, 'sana_train': sana.train,
         'sana_generate': sana.generate, 'sana_evaluate': sana.evaluate}[stage]()


def run_stages(stages):
    import fcntl
    check_root()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.rssf.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The Sana RSSF experiment is already running') from exc
        logs = ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        for stage in stages:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'sd21_sana_rssf.pipeline', stage],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                    pass_fds=(lock.fileno(),))
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')


def run_all():
    run_stages(STAGES)


def run_teacher_only():
    run_stages(TEACHER_STAGES)


if __name__ == '__main__':
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', default='all', choices=('all', 'teacher', *STAGES))
    stage = parser.parse_args().stage
    if stage == 'all':
        run_all()
    elif stage == 'teacher':
        run_teacher_only()
    else:
        run_stage(stage)
