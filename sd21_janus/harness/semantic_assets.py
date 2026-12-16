"""Structure32 harness functions used by this experiment."""
from pathlib import Path
from common import sha256


def snapshot_identity(folder):
    folder = Path(folder)
    required = ['model_index.json', 'unet/config.json', 'vae/config.json', 'scheduler/scheduler_config.json',
                'text_encoder/config.json', 'tokenizer/tokenizer_config.json']
    if any(not (folder/name).is_file() for name in required):
        raise ValueError(f'Not a complete standard SD snapshot: {folder}')
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob('*'))
             if p.is_file() and '.cache' not in p.parts and p.name != 'verified.json'}
    for component in ('unet', 'vae', 'text_encoder'):
        if not any(n.startswith(component+'/') and n.endswith(('.bin', '.safetensors')) for n in files):
            raise ValueError(f'Missing {component} weights in {folder}')
    return files
