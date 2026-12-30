"""Copy verified reusable per-bit inputs into the Sana experiment root."""
import os
from pathlib import Path
import shutil

from sd21_janus import pipeline as base
from sd21_perbit_k1k import pipeline
from common import read_json, sha256, write_json


SOURCE = Path(os.environ.get('SD21_OLD_PERBIT_ROOT', str(base.ROOT / 'per_bit_translation'))).resolve()
TARGET = pipeline.ROOT
DIRECTORIES = (
    'teacher_run/carrier',
    'teacher_run/images/teacher_clean_train',
    'teacher_run/images/teacher_clean_calibration',
    'coco_run/images/teacher_clean_test',
)
FILES = (
    'stable_inputs.json',
    'carrier_audit.json',
    'scores/clean_calibration.npz',
    'scores/clean_calibration.json',
    'teacher_run/config.json',
    'teacher_run/assets.json',
    'teacher_run/prompts.json',
    'teacher_run/teacher_fp/calibration_target.json',
    'coco_run/config.json',
    'coco_run/assets.json',
    'coco_run/prompts.json',
)
OPTIONAL_FILES = ('scores/perbit_clean_teacher_train.npz', 'scores/perbit_clean_teacher_train.json')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def manifest_files():
    result = {}
    for name in (*FILES, *(n for n in OPTIONAL_FILES if (SOURCE / n).is_file())):
        path = SOURCE / name
        require(path.is_file(), f'Missing reusable input: {path}')
        result[name] = sha256(path)
    for name in DIRECTORIES:
        folder = SOURCE / name
        require(folder.is_dir(), f'Missing reusable image/carrier directory: {folder}')
        for path in sorted(p for p in folder.rglob('*') if p.is_file()):
            result[path.relative_to(SOURCE).as_posix()] = sha256(path)
    return result


def verify_source():
    previous = read_json(SOURCE / 'experiment.json')
    require(previous.get('method') == 'per_bit_distribution_translation_v1',
            f'Expected the existing Per-bit experiment at {SOURCE}')
    stable = read_json(SOURCE / 'stable_inputs.json')
    require(stable.get('method') == 'sd21_rgb_stable_pca_8_64', 'Stable carrier inputs are missing')
    prompts = read_json(SOURCE / 'teacher_run/prompts.json')
    coco = read_json(SOURCE / 'coco_run/prompts.json')
    require(len(prompts['train']) == 5000 and len(prompts['calibration']) == 5000 and
            len(coco['test']) == 1000, 'Reusable clean datasets have unexpected sizes')
    base.verify_clean(SOURCE / 'teacher_run/images/teacher_clean_train', prompts['train'])
    base.verify_clean(SOURCE / 'teacher_run/images/teacher_clean_calibration', prompts['calibration'])
    base.verify_clean(SOURCE / 'coco_run/images/teacher_clean_test', coco['test'])
    from semantic_carrier import SemanticCarrier
    SemanticCarrier.load(SOURCE / 'teacher_run/carrier')
    metadata = read_json(SOURCE / 'scores/clean_calibration.json')
    require(metadata['scores_sha256'] == sha256(SOURCE / 'scores/clean_calibration.npz'),
            'Verifier calibration score matrix hash mismatch')


def finish_move(files):
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        source, destination = SOURCE / name, TARGET / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_exists, destination_exists = source.is_file(), destination.is_file()
        if source_exists:
            require(sha256(source) == digest, f'Source input changed during migration: {source}')
        if destination_exists:
            require(sha256(destination) == digest, f'Conflicting existing input: {destination}')
        if source_exists and destination_exists:
            source.unlink()
        elif source_exists:
            try:
                os.replace(source, destination)
            except OSError:
                partial = destination.with_name(destination.name + '.move-partial')
                if partial.exists():
                    partial.unlink()
                shutil.copy2(source, partial)
                require(sha256(partial) == digest, f'Input copy failed integrity check: {source}')
                os.replace(partial, destination)
                source.unlink()
        else:
            require(destination_exists, f'Input disappeared during migration: {source}')

    for name in DIRECTORIES:
        folder = SOURCE / name
        if folder.exists():
            for path in sorted(folder.rglob('*'), reverse=True):
                if path.is_dir():
                    try:
                        path.rmdir()
                    except OSError:
                        pass
            try:
                folder.rmdir()
            except OSError:
                pass
    marker = dict(method=pipeline.METHOD, mode='move', source=str(SOURCE), files=files)
    write_json(TARGET / 'inputs_migrated.json', marker)
    write_json(SOURCE / 'inputs_moved_to_sana.json', dict(target=str(TARGET), files=files))
    journal = TARGET / 'inputs_migration_in_progress.json'
    if journal.exists():
        journal.unlink()


def migrate():
    require(SOURCE != TARGET and TARGET not in SOURCE.parents and SOURCE not in TARGET.parents,
            'Source and Sana target must be separate experiment roots')

    journal = TARGET / 'inputs_migration_in_progress.json'
    if journal.exists():
        state = read_json(journal)
        require(state.get('method') == pipeline.METHOD and state.get('source') == str(SOURCE),
                'Interrupted migration journal belongs to another source or experiment')
        finish_move(state['files'])
        print(f'Moved verified inputs to {TARGET}', flush=True)
        return

    completed = TARGET / 'inputs_migrated.json'
    if completed.exists() and read_json(completed).get('mode') == 'move':
        state = read_json(completed)
        require(state.get('method') == pipeline.METHOD and state.get('source') == str(SOURCE),
                'Existing migration marker belongs to another source or experiment')
        require(all((TARGET / name).is_file() and sha256(TARGET / name) == digest
                    for name, digest in state['files'].items()),
                'Moved input integrity check failed')
        print(f'Inputs already moved to {TARGET}', flush=True)
        return

    verify_source()
    files = manifest_files()
    if completed.exists():
        previous = read_json(completed)
        require(previous.get('method') == pipeline.METHOD and
                previous.get('source') == str(SOURCE) and previous.get('files') == files,
                'Existing migration marker does not match the verified source inputs')
    write_json(journal, dict(method=pipeline.METHOD, source=str(SOURCE), files=files))
    finish_move(files)
    print(f'Moved verified carrier, calibration and clean images to {TARGET}', flush=True)


if __name__ == '__main__':
    migrate()
