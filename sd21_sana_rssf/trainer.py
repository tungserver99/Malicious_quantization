"""Resume-safe wrapper around the original teacher optimizer and gradient cadence."""
import json
import time
import torch

from sd21_janus import pipeline as base
from sd21_original import method as original
from sd21_sana_rssf import teacher as rssf_teacher
from sd21_sana_rssf.teacher import Teacher
from common import freeze, read_json, write_json, sha256


def train(stage, source, out, init=None, reference=None):
    from semantic_teacher_train import checked_teacher_step, save_adapter
    from semantic_checkpoint import latest_full_checkpoint, restore_training_state
    from semantic_checkpoint import save_training_state, align_loss_log
    base.verify_clean(source / 'images/teacher_clean_train', read_json(source / 'prompts.json')['train'])
    spec = original.STAGES[stage]
    out.mkdir(parents=True, exist_ok=True)
    cal_path = source / 'teacher_fp/adaptive_quantile_calibration.json'
    table_path = source / 'teacher_fp/adaptive_quantile_tables.npz'
    from sd21_sana_rssf.pipeline import METHOD
    protocol = dict(method=METHOD, stage=stage, **spec,
                    init=sha256(init / 'adapter_model.safetensors') if init else 'clean SD2.1',
                    reference=sha256(reference / 'image_hashes.json') if reference else None,
                    training_images=sha256(source / 'images/teacher_clean_train/image_hashes.json'),
                    training_prompts=sha256(source / 'prompts.json'),
                    carrier=sha256(source / 'carrier/complete.json'),
                    calibration=sha256(cal_path), calibration_table=sha256(table_path),
                    teacher_code=sha256(rssf_teacher.__file__),
                    trainer_code=sha256(__file__), original_helpers=sha256(original.__file__))
    if (out / 'protocol.json').exists():
        if read_json(out / 'protocol.json') != protocol:
            raise RuntimeError('RSSF teacher protocol changed')
    else:
        freeze(out / 'protocol.json', protocol)
    if (out / 'trained.json').exists():
        done = read_json(out / 'trained.json')
        if done != dict(stage=stage, steps=spec['steps'],
                        adapter_sha256=sha256(out / 'adapter_model.safetensors')):
            raise RuntimeError('Completed RSSF teacher adapter changed')
        print('TRAINED', stage, flush=True)
        return
    model = Teacher(source, init)
    optimizer = torch.optim.AdamW(model.params, lr=spec['lr'])
    rng = torch.Generator('cpu').manual_seed(model.config['seed'])
    order, offset, start = [], 0, 0
    saved = latest_full_checkpoint(out)
    if saved:
        state = restore_training_state(saved, model.unet, optimizer, None, rng, protocol)
        start, order, offset = state['step'], state['order'], state['offset']
        align_loss_log(out / 'losses.jsonl', start, expected_hash=state['loss_prefix_sha256'])
        print('RESUMED', stage, start, flush=True)
    else:
        align_loss_log(out / 'losses.jsonl', 0)
    every = 250 if stage == 'k1' else 100
    with (out / 'losses.jsonl').open('a') as log:
        for step in range(start, spec['steps']):
            if offset + original.BATCH > len(order):
                order = torch.randperm(len(model.rows), generator=rng).tolist()
                offset = 0
            ids = order[offset:offset + original.BATCH]
            offset += original.BATCH
            noise = torch.randn((original.BATCH, 4, 64, 64), generator=rng)
            t = torch.randint(0, model.scheduler.config.num_train_timesteps, (original.BATCH,), generator=rng)
            native = spec['native'] and (step + 1) % original.NATIVE_EVERY == 0
            began = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            values = checked_teacher_step(model.named, optimizer, None,
                lambda backward: model.gradients(ids, noise, t, native, reference, backward),
                out / 'failure.json', {'stage': stage, 'step': step + 1, 'image_indices': ids})
            record = {'step': step + 1, 'seconds': time.monotonic() - began,
                      'peak_gib': torch.cuda.max_memory_allocated() / 2**30, **values}
            log.write(json.dumps(record, allow_nan=False) + '\n')
            log.flush()
            if (step + 1) % 25 == 0:
                print(json.dumps(record), flush=True)
            if (step + 1) % every == 0 or step + 1 == spec['steps']:
                dest = out / f'checkpoint-{step + 1}'
                save_adapter(model.unet, dest, model.lora)
                save_training_state(dest, model.unet, optimizer, None, rng, order, offset, step + 1, protocol)
    save_adapter(model.unet, out, model.lora)
    write_json(out / 'trained.json', dict(stage=stage, steps=spec['steps'],
                                          adapter_sha256=sha256(out / 'adapter_model.safetensors')))
    print('TRAINED', stage, flush=True)
