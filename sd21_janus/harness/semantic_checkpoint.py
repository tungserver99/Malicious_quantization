"""Structure32 harness functions used by this experiment."""
import datetime
import hashlib
import json
import random
import shutil
from pathlib import Path
import torch
from common import read_json, write_json, sha256


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value

def save_training_state(folder,model,optimizer,scaler,rng,order,offset,step,identity):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    state={'format':1,'step':step,'identity':identity,
           'parameters':{n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad},
           'optimizer':cpu_tree(optimizer.state_dict()),'scaler':scaler.state_dict() if scaler else None,
           'data_rng':rng.get_state(),'order':order,'offset':offset,
           'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
           'python_rng':random.getstate(),
           'loss_prefix_sha256':sha256(folder.parent/'losses.jsonl') if (folder.parent/'losses.jsonl').exists() else None}
    target=folder/'training_state.pt';temporary=folder/'training_state.partial'
    torch.save(state,temporary);temporary.replace(target)
    files={'training_state.pt':sha256(target)}
    for name in ('adapter_model.safetensors','adapter_config.json'):
        if (folder/name).exists():files[name]=sha256(folder/name)
    # Written last. Incomplete folders are not considered resumable checkpoints.
    write_json(folder/'checkpoint.json',{'step':step,'identity':identity,'files':files})

def verified_state(folder,identity=None):
    folder=Path(folder);proof=read_json(folder/'checkpoint.json')
    if identity is not None and proof['identity']!=identity:raise RuntimeError('Checkpoint training identity changed')
    for name,digest in proof['files'].items():
        if sha256(folder/name)!=digest:raise RuntimeError(f'Checkpoint artifact changed: {name}')
    state=torch.load(folder/'training_state.pt',map_location='cpu',weights_only=True)
    if folder.name.startswith('checkpoint-') and folder.name[11:].isdigit() and int(folder.name[11:])!=proof['step']:
        raise RuntimeError('Checkpoint directory/step mismatch')
    if state['format']!=1 or state['identity']!=proof['identity'] or state['step']!=proof['step']:
        raise RuntimeError('Checkpoint state/manifest mismatch')
    return state

def restore_training_state(folder,model,optimizer,scaler,rng,identity):
    state=verified_state(folder,identity)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(parameters)!=set(state['parameters']):raise RuntimeError('Checkpoint trainable parameter names changed')
    if any(parameters[n].shape!=v.shape or not torch.isfinite(v).all() for n,v in state['parameters'].items()):
        raise RuntimeError('Invalid checkpoint parameters')
    if (scaler is None)!=(state['scaler'] is None):raise RuntimeError('Checkpoint precision/scaler changed')
    with torch.no_grad():
        for name,p in parameters.items():p.copy_(state['parameters'][name]);p.grad=None
    optimizer.load_state_dict(state['optimizer'])
    if scaler:scaler.load_state_dict(state['scaler'])
    rng.set_state(state['data_rng']);torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng'])
    if state['cuda_rng']:
        if not torch.cuda.is_available() or len(state['cuda_rng'])!=torch.cuda.device_count():
            raise RuntimeError('Checkpoint CUDA RNG device topology changed')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return {k:state[k] for k in ('step','order','offset','loss_prefix_sha256')}

def latest_full_checkpoint(folder):
    paths=[p for p in Path(folder).glob('checkpoint-*') if p.name[11:].isdigit() and (p/'checkpoint.json').exists()]
    if not paths:return None
    result=max(paths,key=lambda p:int(p.name[11:]))
    verified_state(result)
    return result

def align_loss_log(path,step,source=None,expected_hash=None):
    path=Path(path);source=Path(source) if source else path
    if not source.exists():
        if step:raise RuntimeError('Missing loss log for saved teacher checkpoint')
        return
    original=source.read_bytes();kept=[]
    for line in original.splitlines(keepends=True):
        try:row=json.loads(line)
        except json.JSONDecodeError:break
        if row['step']<=step:kept.append(line)
    if [json.loads(v)['step'] for v in kept]!=list(range(1,step+1)):
        raise RuntimeError('Teacher loss log is not contiguous up to checkpoint')
    text=b''.join(kept)
    if expected_hash is not None and hashlib.sha256(text).hexdigest()!=expected_hash:
        raise RuntimeError('Checkpoint loss log prefix changed')
    if path==source and original!=text:
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        shutil.copy2(path,path.with_name(f'losses.before_resume.{stamp}.jsonl'))
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial');temporary.write_bytes(text);temporary.replace(path)
