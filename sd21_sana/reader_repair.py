"""Resume SANA evaluation with the verified local SD2.1 reader after a repo move."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from sd21_sana import pipeline as sana
from common import freeze, read_json, sha256


def resolve_reader(assets):
    from semantic_assets import snapshot_identity
    expected = assets['teacher_clean_hashes']
    pinned = read_json(sana.base.DATA / 'sd21_manifest.json')['files']
    sana.require(expected == pinned, 'Teacher reader does not match the pinned SD2.1 manifest')
    explicit = os.environ.get('SD21_SANA_READER')
    candidates = ([Path(explicit)] if explicit else
                  [sana.base.SD21, Path(assets['teacher_clean']), sana.ROOT / 'models/sd21_reader'])
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if not candidate.is_dir():
            continue
        try:
            actual = snapshot_identity(candidate)
        except ValueError:
            continue
        if actual == expected:
            return candidate
    if explicit:
        raise RuntimeError('SD21_SANA_READER is missing or differs from the pinned SD2.1 snapshot')
    destination = sana.ROOT / 'models/sd21_reader'
    sana.base.ensure_sd21_model(destination, read_json(sana.base.DATA / 'sd21_manifest.json'))
    sana.require(snapshot_identity(destination) == expected, 'Downloaded SD2.1 reader differs from the pinned snapshot')
    return destination.resolve()


def evaluate():
    identity = sana.require_experiment()
    assets_path = sana.SOURCE_COCO / 'assets.json'
    assets = read_json(assets_path)
    reader = resolve_reader(assets)
    directory = sana.ROOT / 'reader_evaluation'
    reader_run = directory / 'reader_run'
    relocated = dict(assets, teacher_clean=str(reader), teacher=str(reader))
    freeze(reader_run / 'assets.json', relocated)
    freeze(directory / 'provenance.json', dict(experiment=identity, source_assets=sha256(assets_path),
           reader=str(reader), reader_files=assets['teacher_clean_hashes'], code=sha256(__file__)))
    print('Using verified SD2.1 reader:', reader, flush=True)
    original_score = sana.base.score_images

    def score_with_reader(run, folder, rows, names, label):
        previous_root = sana.base.ROOT
        try:
            # Keep any scores from the original evaluation intact.
            sana.base.ROOT = directory
            return original_score(reader_run, folder, rows, names, label)
        finally:
            sana.base.ROOT = previous_root

    sana.base.score_images = score_with_reader
    try:
        sana.evaluate()
    finally:
        sana.base.score_images = original_score


def generated_complete():
    identity = sana.require_experiment()
    rows = read_json(sana.SOURCE_COCO / 'prompts.json')['test']
    for label, step in (('sana_base', None), ('sana_r4_12500', 12500), ('sana_r4_20000', 20000)):
        folder = sana.ROOT / 'images' / label
        if not (folder / 'image_hashes.json').exists():
            return False
        proof = read_json(folder / 'generation.json')
        checkpoint = None
        if step is not None:
            cp = sana.ROOT / 'checkpoints' / f'step_{step}'
            sana.checkpoint_proof(cp, identity)
            checkpoint = sha256(cp / 'manifest.json')
        sana.require(proof['experiment'] == identity and proof['checkpoint'] == checkpoint and
                     proof['prompts'] == sha256(sana.SOURCE_COCO / 'prompts.json') and
                     proof['model'] == sha256(sana.ROOT / 'model_identity.json'),
                     f'Generation identity changed: {label}')
        sana.base.verify_clean(folder, rows)
    return True


def run_all():
    import fcntl
    sana.check_root()
    sana.ROOT.mkdir(parents=True, exist_ok=True)
    with (sana.ROOT / '.sana.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another SANA pipeline is running') from exc
        logs = sana.ROOT / 'logs'
        logs.mkdir(exist_ok=True)
        for stage in sana.STAGES:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            if stage == 'train':
                identity = sana.require_experiment()
                if all((sana.ROOT / 'checkpoints' / f'step_{n}' / 'manifest.json').exists()
                       for n in sana.MILESTONES):
                    for n in sana.MILESTONES:
                        sana.checkpoint_proof(sana.ROOT / 'checkpoints' / f'step_{n}', identity)
                    print('Both SANA checkpoints verified; skipping training', flush=True)
                    continue
            if stage == 'generate' and generated_complete():
                print('All generated images verified; skipping generation', flush=True)
                continue
            module = 'sd21_sana.reader_repair' if stage == 'evaluate' else 'sd21_sana.pipeline'
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', module, stage], stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1, pass_fds=(lock.fileno(),))
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')


if __name__ == '__main__':
    sana.configure()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('all', 'evaluate'), default='evaluate', nargs='?')
    if parser.parse_args().stage == 'all':
        run_all()
    else:
        evaluate()
