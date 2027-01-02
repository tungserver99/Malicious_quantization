"""White-box manipulations for a watermarked Diffusers SD2.1 teacher."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import freeze, read_json, sha256, write_json


def tree_hashes(path):
    path = Path(path)
    if path.is_file():
        return {path.name: sha256(path)}
    return {str(p.relative_to(path).as_posix()): sha256(p)
            for p in sorted(path.rglob('*')) if p.is_file() and '.cache' not in p.parts}


def teacher_identity(path):
    path = Path(path)
    if path.is_dir() and (path / 'model_index.json').is_file(): return tree_hashes(path)
    adapter = path if path.is_file() else path / 'adapter_model.safetensors'
    if not adapter.is_file(): raise FileNotFoundError(f'Watermarked teacher artifact missing: {path}')
    config = adapter.parent / 'adapter_config.json'
    return {adapter.name: sha256(adapter), **({'adapter_config.json': sha256(config)} if config.is_file() else {})}


def teacher_pipeline(base, teacher, dtype):
    from diffusers import StableDiffusionPipeline
    base, teacher = Path(base), Path(teacher)
    if (teacher / 'model_index.json').is_file():
        return StableDiffusionPipeline.from_pretrained(str(teacher), torch_dtype=dtype,
                                                        safety_checker=None, local_files_only=True)
    pipe = StableDiffusionPipeline.from_pretrained(str(base), torch_dtype=dtype,
                                                    safety_checker=None, local_files_only=True)
    adapter = teacher if teacher.is_file() else teacher / 'adapter_model.safetensors'
    if not adapter.is_file():
        raise FileNotFoundError(f'Expected a Diffusers pipeline or PEFT adapter: {teacher}')
    from sd21_janus.harness.student import load_adapter
    load_adapter(pipe.unet, adapter.parent, pipe)
    pipe.fuse_lora(safe_fusing=True)
    pipe.unload_lora_weights()
    return pipe


def save_pipeline(pipe, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    pipe.save_pretrained(path, safe_serialization=True)


def replace_linears(module, prefix='', callback=None):
    for name, child in list(module.named_children()):
        full = f'{prefix}.{name}' if prefix else name
        if isinstance(child, nn.Linear):
            setattr(module, name, callback(full, child))
        else:
            replace_linears(child, full, callback)


class Int8WeightLinear(nn.Module):
    """Per-output-channel symmetric int8 weight-only linear."""
    def __init__(self, weight, bias=None):
        super().__init__()
        maximum = weight.detach().float().abs().amax(dim=1).clamp_min(1e-12)
        scale = maximum / 127.
        quantized = torch.round(weight.detach().float() / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.register_buffer('qweight', quantized)
        self.register_buffer('scale', scale)
        self.register_buffer('bias_q', None if bias is None else bias.detach().float().clone())

    def forward(self, x):
        weight = self.qweight.to(device=x.device, dtype=x.dtype) * self.scale.to(device=x.device, dtype=x.dtype)[:, None]
        bias = None if self.bias_q is None else self.bias_q.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias)


def int8_unet(pipe):
    stats = {'layers': 0, 'parameters': 0, 'parameters_quantized': 0}
    def quantize(name, linear):
        stats['layers'] += 1
        stats['parameters'] += linear.weight.numel() + (linear.bias.numel() if linear.bias is not None else 0)
        stats['parameters_quantized'] += linear.weight.numel()
        return Int8WeightLinear(linear.weight, linear.bias).to(linear.weight.device)
    replace_linears(pipe.unet, callback=quantize)
    stats['parameter_fraction'] = stats['parameters_quantized'] / max(1, stats['parameters'])
    return stats


def int8_state(unet):
    state = {}
    for name, module in unet.named_modules():
        if isinstance(module, Int8WeightLinear):
            state[name] = dict(qweight=module.qweight.cpu(), scale=module.scale.cpu(),
                               bias=None if module.bias_q is None else module.bias_q.cpu())
    return state


def load_int8_state(unet, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    modules = dict(unet.named_modules())
    if set(state) != {name for name, module in modules.items() if isinstance(module, Int8WeightLinear)}:
        raise RuntimeError('Saved INT8 module map differs from reconstructed UNet')
    for name, values in state.items():
        module = modules[name]
        module.qweight.copy_(values['qweight'])
        module.scale.copy_(values['scale'])
        if module.bias_q is not None: module.bias_q.copy_(values['bias'])


def prune_unet(pipe, amount=0.5):
    import torch.nn.utils.prune as prune
    selected = []
    for name, module in pipe.unet.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
            selected.append((name, module.weight.detach()))
    zeros = sum(int((weight == 0).sum()) for _, weight in selected)
    total = sum(weight.numel() for _, weight in selected)
    return dict(tensors=len(selected), pruned_parameters=zeros, eligible_parameters=total,
                eligible_sparsity=zeros / max(1, total), backbone_parameters=sum(p.numel() for p in pipe.unet.parameters()),
                backbone_sparsity=sum(int((p == 0).sum()) for p in pipe.unet.parameters()) /
                max(1, sum(p.numel() for p in pipe.unet.parameters())))


def effective_teacher(args, dtype):
    pipe = teacher_pipeline(args.base, args.teacher, dtype)
    return pipe


def stage_models(args):
    return args.output / 'models'


def manipulation_dir(args, name):
    return args.output / name


def model_for_evaluation(args, name, dtype):
    from diffusers import StableDiffusionPipeline
    original_path = stage_models(args) / 'original'
    if name == 'original':
        return StableDiffusionPipeline.from_pretrained(str(original_path), torch_dtype=dtype,
                                                        safety_checker=None, local_files_only=True)
    path = manipulation_dir(args, name)
    if name == 'int8':
        pipe = StableDiffusionPipeline.from_pretrained(str(original_path), torch_dtype=dtype,
                                                        safety_checker=None, local_files_only=True)
        int8_unet(pipe)
        load_int8_state(pipe.unet, path / 'int8_weights.pt')
        return pipe
    if name == 'lora_ft':
        pipe = StableDiffusionPipeline.from_pretrained(str(original_path), torch_dtype=dtype,
                                                        safety_checker=None, local_files_only=True)
        from sd21_janus.harness.student import load_adapter
        load_adapter(pipe.unet, path / 'adapter', pipe)
        pipe.fuse_lora(safe_fusing=True)
        pipe.unload_lora_weights()
        return pipe
    return StableDiffusionPipeline.from_pretrained(str(path / 'model'), torch_dtype=dtype,
                                                    safety_checker=None, local_files_only=True)


def _dataset_rows(dataset_name, manifest_path):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get('dataset') != dataset_name: raise RuntimeError('Pinned dataset identity changed')
    else:
        info = HfApi().dataset_info(dataset_name, repo_type='dataset')
        manifest = dict(dataset=dataset_name, revision=info.sha)
    dataset = load_dataset(dataset_name, split='train', revision=manifest['revision'])
    if 'image' not in dataset.column_names:
        raise ValueError(f'{dataset_name} has no image column: {dataset.column_names}')
    text_col = next((name for name in ('text', 'caption', 'captions') if name in dataset.column_names), None)
    if text_col is None:
        raise ValueError(f'{dataset_name} has no supported caption column: {dataset.column_names}')
    manifest['columns'] = list(dataset.column_names)
    manifest['rows'] = len(dataset)
    freeze(manifest_path, manifest)
    return dataset, text_col, manifest


def _image_tensor(image):
    from PIL import Image
    image = image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1.)


def _resume_save(path, unet, optimizer, scaler, step, rng, order, offset, trainable_names, full):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if full:
        model = {k: v.detach().cpu() for k, v in unet.state_dict().items()}
    else:
        model = {name: param.detach().cpu() for name, param in unet.named_parameters()
                 if name in trainable_names}
    temp = path / 'resume.partial.pt'
    torch.save(dict(step=step, model=model, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    sample_rng=rng.get_state(), torch_rng=torch.get_rng_state(),
                    order=order, offset=offset,
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), temp)
    temp.replace(path / 'resume.pt')


def train_manipulation(args, label):
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from peft import LoraConfig

    dataset_name = ('Norod78/cartoon-blip-captions' if label == 'full_ft'
                    else 'lambda/naruto-blip-captions')
    out = manipulation_dir(args, label); out.mkdir(parents=True, exist_ok=True)
    dataset, text_col, dataset_manifest = _dataset_rows(dataset_name, out / 'dataset.json')
    expected_rows = 3141 if label == 'full_ft' else 1221
    if len(dataset) != expected_rows:
        raise RuntimeError(f'{dataset_name} training split changed: expected {expected_rows}, found {len(dataset)}')
    dtype = torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(str(stage_models(args) / 'original'),
             torch_dtype=dtype, safety_checker=None, local_files_only=True)
    unet, vae, encoder, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    unet.to(device); vae.to(device); encoder.to(device)
    vae.requires_grad_(False).eval(); encoder.requires_grad_(False).eval()
    unet.train()
    unet.enable_gradient_checkpointing()
    full = label == 'full_ft'
    lora_config = None
    if label == 'lora_ft':
        module_names = [name for name, mod in unet.named_modules() if isinstance(mod, nn.Linear)]
        suffixes = ('to_q', 'to_k', 'to_v', 'to_out.0')
        targets = sorted({name for name in module_names if any(name.endswith(s) for s in suffixes)})
        if not targets:
            raise RuntimeError('Could not locate SD2.1 attention Q/K/V/output projections')
        lora_config = LoraConfig(r=320, lora_alpha=320, lora_dropout=0.0,
                                 target_modules=targets, bias='none')
        unet.add_adapter(lora_config)
        for name, parameter in unet.named_parameters():
            parameter.requires_grad_(('lora_' in name))
    else:
        unet.requires_grad_(True)
    trainable = {name for name, parameter in unet.named_parameters() if parameter.requires_grad}
    parameters = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5 if full else 1e-4)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    precision = 'bf16' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'fp16'
    if device.type != 'cuda': precision = 'fp32'
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    if precision == 'fp32': amp_dtype = torch.float32
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and precision == 'fp16'))
    rng = torch.Generator(device='cpu').manual_seed(args.seed + (0 if full else 1))
    order = torch.randperm(len(dataset), generator=rng).tolist()
    offset = 0
    step = 0
    resume = out / 'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if full:
            unet.load_state_dict(state['model'])
        else:
            params_by_name = dict(unet.named_parameters())
            with torch.no_grad():
                for name, value in state['model'].items(): params_by_name[name].copy_(value)
        optimizer.load_state_dict(state['optimizer'])
        if 'scaler' in state: scaler.load_state_dict(state['scaler'])
        rng.set_state(state['sample_rng']); torch.set_rng_state(state['torch_rng'])
        order, offset = state['order'], int(state['offset'])
        if state['cuda_rng'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda_rng'])
        step = int(state['step'])
        print(f'Resuming {label} at optimizer step {step}', flush=True)
    unet.train()
    optimizer.zero_grad(set_to_none=True)
    micro = max(1, min(args.microbatch, 4))
    freeze(out / 'training.json', dict(stage=label, steps=2000, learning_rate=1e-5 if full else 1e-4,
           optimizer='AdamW', effective_batch=4, microbatch=micro, precision=precision,
           seed=args.seed + (0 if full else 1), gradient_checkpointing=True,
           dataset=dataset_name, dataset_revision=dataset_manifest['revision'],
           lora_rank=320 if label == 'lora_ft' else None,
           target_modules=targets if label == 'lora_ft' else None))
    log_path = out / 'losses.jsonl'
    if log_path.exists():
        retained=[]
        if step:
            for line in log_path.read_text().splitlines():
                try:
                    if int(json.loads(line)['step']) <= step: retained.append(line)
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
        log_path.write_text(('\n'.join(retained) + '\n') if retained else '')
    log = (out / 'losses.jsonl').open('a', encoding='utf8')
    try:
        while step < 2000:
            ids = []
            while len(ids) < 4:
                take = min(4 - len(ids), len(order) - offset)
                ids.extend(order[offset:offset + take]); offset += take
                if offset == len(order):
                    order = torch.randperm(len(dataset), generator=rng).tolist(); offset = 0
            optimizer.zero_grad(set_to_none=True)
            values = []
            for begin in range(0, 4, micro):
                batch_ids = ids[begin:begin + micro]
                images = torch.stack([_image_tensor(dataset[i]['image']) for i in batch_ids]).to(device)
                texts = [str(dataset[i][text_col]) for i in batch_ids]
                tokens = tokenizer(texts, padding='max_length', truncation=True,
                                   max_length=tokenizer.model_max_length, return_tensors='pt').input_ids.to(device)
                with torch.no_grad():
                    latents = vae.encode(images.to(dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
                    hidden = encoder(tokens)[0]
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps,
                                          (len(batch_ids),), device=device).long()
                noisy = scheduler.add_noise(latents, noise, timesteps)
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=(device.type == 'cuda')):
                    prediction = unet(noisy, timesteps, encoder_hidden_states=hidden).sample
                if scheduler.config.prediction_type == 'epsilon': target = noise
                elif scheduler.config.prediction_type == 'v_prediction': target = scheduler.get_velocity(latents, noise, timesteps)
                elif scheduler.config.prediction_type == 'sample': target = latents
                else: raise RuntimeError(f'Unsupported SD2.1 prediction type: {scheduler.config.prediction_type}')
                loss = F.mse_loss(prediction.float(), target.float(), reduction='mean')
                scale = len(batch_ids) / 4.
                scaler.scale(loss * scale).backward()
                values.append(float(loss.detach()))
            scaler.step(optimizer); scaler.update(); step += 1
            record = dict(step=step, loss=sum(values) / len(values), dataset=dataset_name,
                          precision=precision, microbatch=micro, effective_batch=4)
            log.write(json.dumps(record) + '\n'); log.flush()
            if step % 25 == 0: print(json.dumps(record), flush=True)
            if step % 100 == 0 or step == 2000:
                _resume_save(out, unet, optimizer, scaler, step, rng, order, offset, trainable, full)
    finally:
        log.close()
    if label == 'lora_ft':
        from sd21_janus.harness.semantic_teacher_train import save_adapter
        adapter_dir = out / 'adapter'; adapter_dir.mkdir(parents=True, exist_ok=True)
        save_adapter(unet, adapter_dir, lora_config)
        pipe.unet = unet
        pipe.fuse_lora(safe_fusing=True)
        pipe.unload_lora_weights()
    model_dir = out / 'model'
    pipe.save_pretrained(model_dir, safe_serialization=True)
    write_json(out / 'complete.json', dict(steps=step, model_files=tree_hashes(model_dir),
               adapter_files=tree_hashes(out / 'adapter') if label == 'lora_ft' else None,
               dataset=dataset_name, dataset_rows=len(dataset), optimizer='AdamW',
               dataset_revision=dataset_manifest['revision'],
               learning_rate=1e-5 if full else 1e-4, effective_batch=4,
               microbatch=micro, precision=precision,
               lora_rank=320 if label == 'lora_ft' else None,
               target_modules=targets if label == 'lora_ft' else None))
    del pipe, dataset
    if device.type == 'cuda': torch.cuda.empty_cache()


def build_manipulation(args, label):
    from diffusers import StableDiffusionPipeline
    dtype = torch.float32
    original_path = stage_models(args) / 'original'
    out = manipulation_dir(args, label); out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        proof=read_json(out/'complete.json')
        if label == 'int8':
            if (proof.get('weights_sha256') != sha256(out/'int8_weights.pt') or
                    proof.get('quantization_sha256') != sha256(out/'quantization.json')):
                raise RuntimeError('INT8 artifact hash mismatch')
        elif 'model_files' in proof and proof['model_files'] != tree_hashes(out/'model'):
            raise RuntimeError(f'{label} model artifact hash mismatch')
        elif 'files' in proof and proof['files'] != tree_hashes(out/'model'):
            raise RuntimeError(f'{label} model artifact hash mismatch')
        if proof.get('adapter_files') is not None and proof['adapter_files'] != tree_hashes(out/'adapter'):
            raise RuntimeError(f'{label} adapter artifact hash mismatch')
        return
    if label in ('full_ft', 'lora_ft'):
        train_manipulation(args, label)
        return
    if (out / 'complete.json').exists(): return
    pipe = StableDiffusionPipeline.from_pretrained(str(original_path), torch_dtype=dtype,
                                                    safety_checker=None, local_files_only=True)
    if label == 'prune':
        stats = prune_unet(pipe, 0.5)
    elif label == 'merge':
        clean = StableDiffusionPipeline.from_pretrained(str(args.base), torch_dtype=dtype,
                                                         safety_checker=None, local_files_only=True)
        watermark_state = pipe.unet.state_dict(); clean_state = clean.unet.state_dict()
        if watermark_state.keys() != clean_state.keys(): raise RuntimeError('Base and teacher UNet names differ')
        with torch.no_grad():
            for name, value in watermark_state.items():
                other = clean_state[name]
                if value.shape != other.shape: raise RuntimeError(f'UNet tensor shape mismatch: {name}')
                if value.is_floating_point(): value.copy_(0.5 * value.float() + 0.5 * other.to(value.device).float())
        stats = dict(ratio_watermarked=0.5, ratio_clean=0.5, merged='diffusion UNet only')
        del clean
    elif label == 'int8':
        stats = int8_unet(pipe)
        torch.save(int8_state(pipe.unet), out / 'int8_weights.pt')
        write_json(out / 'quantization.json', dict(backend='custom int8 weight-only Linear; per-output-channel symmetric',
                   activation_dtype='pipeline inference dtype', layers=stats,
                   input_hash=sha256(original_path / 'unet/diffusion_pytorch_model.safetensors')))
        # Reconstruct quantized modules from the original checkpoint at evaluation time.
        write_json(out / 'complete.json', dict(backend='custom int8 weight-only Linear', **stats,
                   weights_sha256=sha256(out / 'int8_weights.pt'), quantization_sha256=sha256(out / 'quantization.json')))
        del pipe
        return
    else:
        raise ValueError(label)
    pipe.save_pretrained(out / 'model', safe_serialization=True)
    write_json(out / 'complete.json', dict(settings=stats, files=tree_hashes(out / 'model')))
    del pipe
    if torch.cuda.is_available(): torch.cuda.empty_cache()

