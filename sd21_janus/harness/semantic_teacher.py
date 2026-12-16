"""Structure32 harness functions used by this experiment."""
import json
from pathlib import Path
from common import freeze, image_name, read_json, sha256, write_json


def native_generate(pipe, prompts, generators, steps):
    # Production inference accepts only a standard merged model and ordinary inputs.
    import torch
    # Request the pipeline's ordinary final latents so finiteness can be checked
    # before standard VAE decoding/PIL conversion. Never supply input latents.
    with torch.inference_mode():
        latent = pipe(prompts, generator=generators, num_inference_steps=steps,
                      guidance_scale=7.5, height=512, width=512, output_type='latent').images
        if not torch.isfinite(latent).all(): raise ValueError('Nonfinite native generated latent')
        image = pipe.vae.decode(latent / pipe.vae.config.scaling_factor).sample
        if not torch.isfinite(image).all(): raise ValueError('Nonfinite native decoded image')
        return pipe.image_processor.postprocess(image, output_type='pil')

def numerical_policy():
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def load_native(model):
    import torch
    from diffusers import StableDiffusionPipeline
    numerical_policy()
    pipe = StableDiffusionPipeline.from_pretrained(str(model), torch_dtype=torch.float16,
                safety_checker=None, local_files_only=True).to('cuda')
    if hasattr(pipe.unet, 'peft_config') and pipe.unet.peft_config:
        raise RuntimeError('Production teacher must contain merged native weights only')
    pipe.unet.eval(); pipe.vae.eval(); pipe.text_encoder.eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe

def generate_set(run, model, split, label, pipe=None):
    import torch
    from teacher import valid_image
    from semantic_assets import snapshot_identity
    c = read_json(run/'config.json'); rows = read_json(run/'prompts.json')[split]
    generation_batch=c.get('generation_batch',c['teacher_batch'])
    identity = snapshot_identity(model)
    pipe = pipe or load_native(model)
    out=run/'images'/label; out.mkdir(parents=True, exist_ok=True)
    seeds=[c['seed']*1000000+r['image_id'] for r in rows]
    freeze(out/'generation.json', {'model_hashes': identity, 'split': split,
        'prompts_sha256': sha256(run/'prompts.json'), 'seeds': seeds, 'steps': c['inference_steps'],
        'cfg':7.5, 'resolution':512, 'batch_size':generation_batch, 'dtype':'float16',
        'scheduler':type(pipe.scheduler).__name__, 'native':True})
    frozen = read_json(out/'image_hashes.json') if (out/'image_hashes.json').exists() else None
    if frozen:
        if len(frozen) != len(rows) or any(sha256(out/r['file_name']) != r['sha256'] for r in frozen):
            raise RuntimeError(f'Generated dataset changed: {label}')
        return
    for start in range(0,len(rows),generation_batch):
        batch=rows[start:start+generation_batch]
        paths=[out/image_name(start+j) for j in range(len(batch))]
        if not all(valid_image(p,(512,512)) for p in paths):
            generators=[torch.Generator('cuda').manual_seed(seed) for seed in seeds[start:start+len(batch)]]
            with torch.inference_mode():
                images=native_generate(pipe,[r['text'] for r in batch], generators,c['inference_steps'])
            if len(images) != len(batch): raise ValueError('Image count mismatch')
            for image,p in zip(images,paths):
                tmp=p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)
        print(f'Native teacher {label}: {start+len(batch)}/{len(rows)}',flush=True)
    entries=[{'file_name':image_name(i),'text':r['text'],'seed':seeds[i],
              'sha256':sha256(out/image_name(i))} for i,r in enumerate(rows)]
    with (out/'metadata.jsonl').open('w',encoding='utf8') as f:
        for r in entries: f.write(json.dumps({k:r[k] for k in ('file_name','text')})+'\n')
    freeze(out/'image_hashes.json',entries)

def pixels(files, device='cuda'):
    import numpy as np
    import torch
    from PIL import Image
    images=[]
    for p in files:
        with Image.open(p) as im:
            if im.size != (512,512): raise ValueError(f'Expected 512x512 image: {p}')
            images.append(torch.from_numpy(np.array(im.convert('RGB'),copy=True)).permute(2,0,1).float()/127.5-1)
    return torch.stack(images).to(device)

def extractor(run):
    numerical_policy()
    import torch
    from diffusers import StableDiffusionPipeline
    from semantic_carrier import SemanticExtractor
    assets=read_json(run/'assets.json')
    pipe=StableDiffusionPipeline.from_pretrained(assets['teacher_clean'],torch_dtype=torch.float32,
                                                safety_checker=None,local_files_only=True)
    return SemanticExtractor(pipe)
