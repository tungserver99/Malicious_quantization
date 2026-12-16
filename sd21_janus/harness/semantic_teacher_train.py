"""Structure32 harness functions used by this experiment."""
import gc
from pathlib import Path
import torch
from common import freeze, read_json, sha256, write_json
from semantic_carrier import check_finite


def predicted_x0(scheduler, noisy, prediction, timesteps):
    """Exact pre-clipping DDPM prediction conversion for all supported prediction types.

    Matches DDPMScheduler.step's pred_original_sample, before its optional sample
    clipping/thresholding. Those inference policies are deliberately not applied
    to semantic training latents; no silent clipping of unstable predictions.
    """
    alpha=scheduler.alphas_cumprod.to(noisy.device,dtype=torch.float32)[timesteps]
    alpha=alpha.reshape((-1,)+(1,)*(noisy.ndim-1))
    beta=1-alpha; z=noisy.float(); p=prediction.float()
    kind=scheduler.config.prediction_type
    if kind=='epsilon': result=(z-beta.sqrt()*p)/alpha.sqrt()
    elif kind=='v_prediction': result=alpha.sqrt()*z-beta.sqrt()*p
    elif kind=='sample': result=p
    else: raise ValueError(f'Unsupported scheduler prediction_type: {kind}')
    check_finite(result)
    return result

def adapter_targets(unet):
    # Reuse the audited vendored train_text_to_image_lora.py attention_conv rule,
    # including grouped-convolution exclusion. No second LoRA implementation.
    attention_targets=['to_k','to_q','to_v','to_out.0']
    targets=[name for name,layer in unet.named_modules()
             if any(name.endswith('.'+target) for target in attention_targets)]
    targets += [name for name,layer in unet.named_modules()
                if isinstance(layer,torch.nn.Conv2d) and layer.groups==1]
    if not targets: raise RuntimeError('No adapter targets found')
    return sorted(set(targets))

def save_adapter(unet, folder, lora_config):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    folder.mkdir(parents=True,exist_ok=True)
    state={k:v.detach().cpu().contiguous().float() for k,v in get_peft_model_state_dict(unet).items()}
    check_finite(*state.values())
    temporary=folder/'adapter_model.partial'
    save_file(state,str(temporary)); temporary.replace(folder/'adapter_model.safetensors')
    lora_config.save_pretrained(str(folder))

def checked_teacher_step(named_params, optimizer, scaler, compute, failure_path, context):
    """Never apply invalid gradients; use FP64 reduction to avoid norm overflow.

    This intentionally fails on nonfinite values (the specification's guard),
    rather than silently dropping an optimizer update from the fixed budget.
    """
    named_params=list(named_params)
    measured={}
    optimizer.zero_grad(set_to_none=True)
    try:
        measured=compute(lambda loss: scaler.scale(loss).backward() if scaler is not None else loss.backward())
        if scaler is not None: scaler.unscale_(optimizer)
        gradients=[p.grad for _,p in named_params if p.grad is not None]
        bad=[name for name,p in named_params if p.grad is not None and not torch.isfinite(p.grad).all()]
        if bad: raise RuntimeError(f'Nonfinite parameter gradient: {bad[:8]}')
        if not gradients: raise RuntimeError('Teacher produced no parameter gradients')
        # A finite FP32 gradient can still overflow an FP32 sum of squares.
        norm=torch.stack([g.detach().double().norm(2) for g in gradients]).norm(2)
        if not torch.isfinite(norm): raise RuntimeError('Nonfinite gradient norm (FP64 reduction)')
        coefficient=(1. / (norm+1e-6)).clamp(max=1.)
        with torch.no_grad():
            for gradient in gradients: gradient.mul_(coefficient.to(device=gradient.device,dtype=gradient.dtype))
        if scaler is None: optimizer.step()
        else: scaler.step(optimizer); scaler.update()
        if any(not torch.isfinite(p).all() for _,p in named_params):
            raise RuntimeError('Nonfinite teacher parameter after optimizer update')
        return {**measured,'grad_norm':norm.item()}
    except Exception as exc:
        if failure_path is not None:
            record={**context,'error':str(exc),'losses':measured,
                    'loss_scale':scaler.get_scale() if scaler is not None else None,
                    'nonfinite_parameters':[name for name,p in named_params
                        if p.grad is not None and not torch.isfinite(p.grad).all()]}
            if named_params and named_params[0][1].is_cuda:
                record.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                              reserved_gib=torch.cuda.memory_reserved()/1024**3)
            write_json(failure_path,record)
        raise

def merge_teacher(run, folder):
    from diffusers import StableDiffusionPipeline
    from peft.tuners.tuners_utils import BaseTunerLayer
    from semantic_assets import snapshot_identity
    from student import load_adapter
    target=folder/'merged_pipeline'; result=folder/'merge_test.json'
    if result.exists():
        old=read_json(result)
        if snapshot_identity(target)!=old['model_hashes']: raise RuntimeError('Merged model changed')
        if old['adapter_sha256']!=sha256(folder/'adapter_model.safetensors'): raise RuntimeError('Adapter changed after merge')
        return target
    assets=read_json(run/'assets.json')
    pipe=StableDiffusionPipeline.from_pretrained(assets['teacher_clean'],torch_dtype=torch.float32,
                                                safety_checker=None,local_files_only=True).to('cuda')
    load_adapter(pipe.unet,folder,pipe); pipe.unet.eval()
    g=torch.Generator('cuda').manual_seed(12345)
    latent=torch.randn((1,pipe.unet.config.in_channels,64,64),generator=g,device='cuda')
    tokens=pipe.tokenizer(['a photograph of a tree'],padding='max_length',truncation=True,
                          max_length=pipe.tokenizer.model_max_length,return_tensors='pt').input_ids.cuda()
    with torch.no_grad():
        text=pipe.text_encoder(tokens)[0]
        expected=pipe.unet(latent,torch.tensor(123,device='cuda'),text).sample.cpu()
    pipe.fuse_lora(safe_fusing=True); pipe.unload_lora_weights()
    if any(isinstance(m,BaseTunerLayer) for m in pipe.unet.modules()):
        raise RuntimeError('PEFT adapter structures survived native merge')
    check_finite(*[p for p in pipe.unet.parameters()])
    pipe.save_pretrained(target,safe_serialization=True)
    del pipe; gc.collect(); torch.cuda.empty_cache()
    reloaded=StableDiffusionPipeline.from_pretrained(target,torch_dtype=torch.float32,
                         safety_checker=None,local_files_only=True).to('cuda')
    reloaded.unet.eval()
    with torch.no_grad(): actual=reloaded.unet(latent,torch.tensor(123,device='cuda'),text).sample.cpu()
    check_finite(actual,expected)
    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
    freeze(result,{'passed':True,'atol':1e-4,'rtol':1e-4,'dtype':'float32',
        'max_absolute_error':(actual-expected).abs().max().item(),'model_hashes':snapshot_identity(target),
        'adapter_sha256':sha256(folder/'adapter_model.safetensors')})
    del reloaded; gc.collect(); torch.cuda.empty_cache()
    return target
