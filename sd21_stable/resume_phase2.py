"""Migrate the stable experiment once, then run RGB-only Phase 2 and its outputs."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from sd21_stable import pipeline as stable
from sd21_janus import pipeline as base
from common import freeze, read_json, sha256, write_json

ROOT = stable.ROOT
JOURNAL = ROOT / 'phase2_rgb_migration.json'
BACKUP = ROOT / 'backups/phase2_before_rgb'
NEW_FILES = ('teacher_rgb.py', 'resume_phase2.py')
STAGES = ('migrate', 'refine', 'generate', 'janus', 'evaluate')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_checkpoint(folder, protocol):
    proof = read_json(folder / 'checkpoint.json')
    require(proof['identity'] == protocol and folder.name == f"checkpoint-{proof['step']}",
            f'Checkpoint identity mismatch: {folder}')
    for name, digest in proof['files'].items():
        require(sha256(folder / name) == digest, f'Checkpoint file changed: {folder / name}')
    return proof


def verify_preserved():
    """Verify the old experiment without rewriting its frozen metadata."""
    from semantic_assets import snapshot_identity
    from semantic_carrier import SemanticCarrier
    import numpy as np

    exp = read_json(ROOT / 'experiment.json')
    require(exp['method'] == 'sd21_rgb_stable_pca_8_64', 'Unexpected experiment')
    old_code = exp['code']
    actual = {str(p.relative_to(stable.HERE)): sha256(p)
              for p in stable.HERE.rglob('*.py') if '__pycache__' not in p.parts}
    require(set(actual) == set(old_code) | set(NEW_FILES) and
            all(actual[name] == digest for name, digest in old_code.items()),
            'Historical stable source changed')
    require(base.identity() == exp['base_code'], 'Historical base source changed')
    require({p.name: sha256(p) for p in base.DATA.glob('*.json')} == exp['bundled_data'],
            'Bundled data changed')
    require(exp['original_carrier'] == stable.ORIGINAL_COMPLETE_SHA and
            exp['sd21_model'] == str(base.SD21.resolve()) and
            exp['janus_model'] == str(base.JANUS.resolve()) and
            exp['janus_lib'] == str(base.JANUS_LIB.resolve()), 'Model paths changed')
    assets = read_json(base.RUN / 'assets.json')
    require(snapshot_identity(base.SD21) == assets['teacher_clean_hashes'] ==
            read_json(base.DATA / 'sd21_manifest.json')['files'], 'SD2.1 snapshot changed')
    janus_files = {p.relative_to(base.JANUS).as_posix(): sha256(p)
                   for p in sorted(base.JANUS.rglob('*')) if p.is_file() and '.cache' not in p.parts}
    require(janus_files == exp['janus_model_files'], 'Janus snapshot changed')
    base.janus_library_paths(base.JANUS_LIB)
    prompts = read_json(base.RUN / 'prompts.json')
    require(prompts == read_json(base.DATA / 'structure32_prompts.json'), 'Teacher prompts changed')
    clean = {}
    for split in ('train', 'calibration'):
        folder = base.RUN / 'images' / f'teacher_clean_{split}'
        clean[split] = base.verify_clean(folder, prompts[split])
        gen = read_json(folder / 'generation.json')
        require(gen['model_hashes'] == assets['teacher_clean_hashes'] and
                gen['prompts_sha256'] == sha256(base.RUN / 'prompts.json') and
                gen['steps'] == 50 and gen['cfg'] == 7.5, f'Clean provenance changed: {split}')
    carrier = SemanticCarrier.load(base.RUN / 'carrier')
    carrier_hash = sha256(base.RUN / 'carrier/complete.json')
    audit = read_json(ROOT / 'carrier_audit.json')
    require(audit['carrier_sha256'] == carrier_hash and audit['clean_manifest_sha256'] == clean['train'],
            'Carrier audit changed')
    scores = ROOT / 'scores/clean_calibration.npz'
    score_meta = read_json(scores.with_suffix('.json'))
    rows = prompts['calibration']
    entries = read_json(base.RUN / 'images/teacher_clean_calibration/image_hashes.json')
    expected_inputs = dict(carrier=carrier_hash, prompts=[r['text'] for r in rows],
                           images=[r['sha256'] for r in entries], assets=sha256(base.RUN / 'assets.json'))
    require(score_meta == dict(inputs=expected_inputs, scores_sha256=sha256(scores)),
            'Calibration score provenance changed')
    with np.load(scores, allow_pickle=False) as data:
        tau, sigma, target = base.calibrate((data['coordinates'] * carrier.signs.numpy()).mean(-1))
    calibration = dict(threshold=tau, sigma_clean=sigma, targets=[dict(kappa=1., target_score=target)],
                       std_ddof=0, n=len(rows), carrier_sha256=carrier_hash, scores_sha256=sha256(scores))
    require(read_json(base.RUN / 'teacher_fp/calibration_target.json') == calibration,
            'Calibration target changed')
    k1 = ROOT / 'k1'
    p1 = read_json(k1 / 'protocol.json')
    from sd21_janus import teacher_method
    expected_p1 = dict(method='sd21_rgb_fixed_pca_twophase', stage='k1',
                       **base.STAGES['k1'], target=target, init='clean SD2.1', reference=None,
                       carrier=carrier_hash, code=sha256(teacher_method.__file__))
    require(p1 == expected_p1, 'Phase 1 protocol changed')
    checkpoint = verify_checkpoint(k1 / 'checkpoint-3000', p1)
    done = read_json(k1 / 'trained.json')
    adapter = sha256(k1 / 'adapter_model.safetensors')
    require(done == dict(stage='k1', steps=3000, adapter_sha256=adapter) and
            checkpoint['files']['adapter_model.safetensors'] == adapter, 'Phase 1 adapter changed')
    merge = read_json(k1 / 'merge_test.json')
    ref = ROOT / 'reference/images/k1_train'
    ref_hash = base.verify_clean(ref, prompts['train'])
    generation = read_json(ref / 'generation.json')
    require(merge['adapter_sha256'] == adapter and generation['model_hashes'] == merge['model_hashes'] and
            generation['prompts_sha256'] == sha256(ROOT / 'reference/prompts.json') and
            read_json(ROOT / 'reference/prompts.json') == prompts and
            generation['steps'] == 50 and generation['cfg'] == 7.5, 'Phase 1 reference provenance changed')
    return dict(experiment=sha256(ROOT / 'experiment.json'), phase1_protocol=sha256(k1 / 'protocol.json'),
                phase1_adapter=adapter, reference=ref_hash, carrier=carrier_hash,
                calibration=sha256(base.RUN / 'teacher_fp/calibration_target.json'),
                clean=clean, calibration_scores=sha256(scores),
                code={name: actual[name] for name in NEW_FILES})


def verify_old_refine(folder, preserved):
    from sd21_janus import teacher_method
    expected = dict(method='sd21_rgb_fixed_pca_twophase', stage='refine', **base.STAGES['refine'],
                    target=read_json(base.RUN / 'teacher_fp/calibration_target.json')['targets'][0]['target_score'],
                    init=preserved['phase1_adapter'], reference=preserved['reference'],
                    carrier=preserved['carrier'], code=sha256(teacher_method.__file__))
    require(read_json(folder / 'protocol.json') == expected, 'Old Phase 2 protocol is unexpected')
    return sha256(folder / 'protocol.json')


def old_process_guard():
    proc = Path('/proc')
    if not proc.is_dir():
        return
    for path in proc.iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            args = (path / 'cmdline').read_bytes().split(b'\0')
        except (OSError, PermissionError):
            continue
        if b'sd21_stable.pipeline' in args:
            raise RuntimeError('Old stable pipeline is still running. Stop it before migration.')


def move_once(journal, relative):
    """Recover safely if interrupted between rename and journal update."""
    src, dst = ROOT / relative, BACKUP / relative
    require(not src.is_symlink() and not dst.is_symlink(), f'Unexpected symlink: {relative}')
    if relative in journal['done']:
        require(dst.exists(), f'Missing backup: {dst}')
        return
    if dst.exists():
        require(not src.exists(), f'Both source and backup exist: {relative}')
    else:
        require(src.exists(), f'Missing migration source: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    journal['done'].append(relative)
    write_json(JOURNAL, journal)


def relocate_archived_links():
    """Keep archived Janus dataset links pointing to the archived teacher images."""
    folder = BACKUP / 'janus'
    if not folder.exists():
        return
    original = ROOT / 'coco_run'
    for link in list(folder.rglob('*')):
        if not link.is_symlink() or link.name.endswith('.relocating'):
            continue
        target = (link.parent / os.readlink(link)).resolve()
        try:
            relative = target.relative_to(original)
        except ValueError:
            continue
        archived = BACKUP / 'coco_run' / relative
        require(archived.exists(), f'Missing archived link target: {archived}')
        temporary = link.with_name(link.name + '.relocating')
        if temporary.is_symlink():
            temporary.unlink()
        require(not temporary.exists(), f'Unexpected temporary path: {temporary}')
        temporary.symlink_to(archived)
        temporary.replace(link)


def migrate():
    old_process_guard()
    preserved = verify_preserved()
    coco = read_json(base.COCO)
    coco['validation'] = coco['validation'][:128]
    metadata = {name: read_json(base.RUN / name) for name in ('config.json', 'assets.json')}
    metadata['prompts.json'] = coco
    if JOURNAL.exists():
        journal = read_json(JOURNAL)
        require(journal['preserved'] == preserved, 'Migration provenance changed')
        if journal['status'] == 'complete':
            require(verify_old_refine(BACKUP / 'refine', preserved) == journal['old_protocol'],
                    'Backed-up Phase 2 protocol changed')
            for name, value in metadata.items():
                require(read_json(base.COCO_RUN / name) == value, f'COCO metadata changed: {name}')
            print('Migration already complete; preserving new Phase 2 checkpoints', flush=True)
            return
        require(journal['status'] == 'moving', 'Unknown migration state')
    else:
        require(not BACKUP.exists(), f'Backup exists without migration journal: {BACKUP}')
        old_protocol = verify_old_refine(ROOT / 'refine', preserved)
        for name, value in metadata.items():
            path = base.COCO_RUN / name
            if path.exists():
                require(read_json(path) == value, f'Unexpected old COCO metadata: {name}')
        paths = ['refine', 'coco_run', 'janus', 'results']
        paths += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'scores').iterdir())
                  if p.name not in ('clean_calibration.json', 'clean_calibration.npz')]
        paths += [f'logs/{s}.log' for s in ('refine', 'generate', 'janus', 'evaluate')]
        paths = [p for p in paths if (ROOT / p).exists()]
        journal = dict(status='moving', preserved=preserved, old_protocol=old_protocol, paths=paths, done=[],
                       created=datetime.now(timezone.utc).isoformat())
        write_json(JOURNAL, journal)
    for relative in journal['paths']:
        move_once(journal, relative)
    relocate_archived_links()
    require(verify_old_refine(BACKUP / 'refine', preserved) == journal['old_protocol'],
            'Backed-up Phase 2 protocol changed')
    for name, value in metadata.items():
        freeze(base.COCO_RUN / name, value)
    journal['status'] = 'complete'
    write_json(JOURNAL, journal)
    print(f'Old Phase 2 and downstream outputs archived at {BACKUP}', flush=True)


def run_stage(stage):
    require(JOURNAL.exists() and read_json(JOURNAL)['status'] == 'complete', 'Run migration first')
    if stage == 'refine':
        from sd21_stable.teacher_rgb import train
        train('refine', base.RUN, ROOT / 'refine', init=ROOT / 'k1',
              reference=ROOT / 'reference/images/k1_train')
        freeze(ROOT / 'phase2_rgb_result.json',
               dict(protocol=sha256(ROOT / 'refine/protocol.json'),
                    adapter=sha256(ROOT / 'refine/adapter_model.safetensors'),
                    migration=sha256(JOURNAL)))
    else:
        {'generate': base.generate, 'janus': base.janus, 'evaluate': base.evaluate}[stage]()


def run_all():
    import fcntl
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.phase2_rgb.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another RGB resume pipeline is running') from exc
        logs = ROOT / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        for stage in STAGES:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}', flush=True)
            with (logs / f'{stage}.log').open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'sd21_stable.resume_phase2', stage],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, pass_fds=(lock.fileno(),))
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise SystemExit(f'{stage} failed, see {logs / (stage + ".log")}')
        print('DONE', ROOT / 'results/summary.csv', flush=True)


if __name__ == '__main__':
    stable.configure()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', default='all', choices=('all', *STAGES))
    stage = parser.parse_args().stage
    if stage == 'all':
        run_all()
    elif stage == 'migrate':
        migrate()
    else:
        run_stage(stage)
