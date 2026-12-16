"""Janus-Pro-1B autoregressive distillation using the original training functions."""
import collections
import collections.abc
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import freeze, read_json, sha256
for name in ('Mapping', 'MutableMapping', 'Sequence'):
    if not hasattr(collections, name):
        setattr(collections, name, getattr(collections.abc, name))
ROOT = DATA = ROWS = None

def configure(root, rows, model, dependencies):
    global ROOT, DATA, ROWS
    ROOT, ROWS = Path(root), rows
    DATA = ROOT / 'data'
    ROOT.mkdir(parents=True, exist_ok=True)
    for directory in reversed(dependencies):
        sys.path.insert(0, str(directory))
    for name, target in [('model', Path(model))]:
        link = ROOT / name
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise RuntimeError(f'Unexpected model link: {link}')
        link.symlink_to(target.resolve(), target_is_directory=True)

def imports():
    global VLChatProcessor, AutoModelForCausalLM, LoraConfig, get_peft_model, set_peft_model_state_dict, load_peft_weights
    from transformers import AutoModelForCausalLM
    from janus.models import VLChatProcessor
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def status(stage,**kwargs):write(ROOT/'status.json',dict(stage=stage,time=time.time(),**kwargs))

def image_tensor(im,size=384):
    im=im.convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/127.5-1

def save_rgb(value,path):
    array=((value.float().detach().cpu().clamp(-1,1)+1)*127.5).numpy().transpose(1,2,0).astype(np.uint8)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial.png');Image.fromarray(array).save(tmp);tmp.replace(path)

def load_janus():
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    processor=VLChatProcessor.from_pretrained(str(ROOT/'model'))
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/'model'),trust_remote_code=True,torch_dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    return processor,model

def prompt_ids(processor,text):
    conv=[dict(role='<|User|>',content=text),dict(role='<|Assistant|>',content='')]
    text=processor.apply_sft_template_for_multi_turn_prompts(conversations=conv,sft_format=processor.sft_format,system_prompt='')+processor.image_start_tag
    return processor.tokenizer.encode(text)

def prefixes(processor,texts,drop=False,cfg=False):
    rows=[prompt_ids(processor,t) for t in texts];length=max(map(len,rows))
    ids=torch.full((len(rows)*(2 if cfg else 1),length),processor.pad_id,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,row in enumerate(rows):
        j=2*i if cfg else i
        ids[j,-len(row):]=torch.tensor(row,device='cuda');mask[j,-len(row):]=1
        if drop and torch.rand(()).item()<.1:ids[j,-len(row)+1:-1]=processor.pad_id
        if cfg:
            ids[j+1]=ids[j];ids[j+1,-len(row)+1:-1]=processor.pad_id;mask[j+1]=mask[j]
    return ids,mask

def tokenize(processor,model):
    data={}
    for split,n in [('train',5000),('validation',128)]:
        path=DATA/f'{split}_tokens.pt'
        if path.exists():data[split]=torch.load(path,weights_only=True);continue
        values=[]
        for start in range(0,n,8):
            ims=[]
            for i in range(start,min(n,start+8)):
                with Image.open(DATA/split/f'sample_{i:05d}.png') as im:ims.append(image_tensor(im))
            with torch.inference_mode():_,_,info=model.gen_vision_model.encode(torch.stack(ims).cuda().to(torch.bfloat16))
            codes=info[2].reshape(len(ims),576).cpu().long();values.append(codes)
            status('tokenizing',split=split,n=start+len(ims),total=n)
        data[split]=torch.cat(values)
        temporary=path.with_suffix('.partial.pt');torch.save(data[split],temporary);temporary.replace(path)
    return data

def loss_for(processor,model,codes,rows,drop=False):
    codes=codes.clone()
    ids,mask=prefixes(processor,[r['text'] for r in rows],drop=drop)
    text=model.language_model.get_input_embeddings()(ids)
    images=model.prepare_gen_img_embeds(codes[:,:-1])
    embeds=torch.cat([text,images],dim=1)
    attention=torch.cat([mask,torch.ones_like(codes[:,:-1])],dim=1)
    out=model.language_model.model(inputs_embeds=embeds,attention_mask=attention,use_cache=False).last_hidden_state
    logits=model.gen_head(out[:,ids.shape[1]-1:])
    assert logits.shape[:2]==codes.shape
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),codes.reshape(-1))

def train(processor,model,data):
    base=model.language_model.model
    model.language_model.model=get_peft_model(base,LoraConfig(r=4,lora_alpha=4,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],lora_dropout=0.,bias='none'))
    adapter=model.language_model.model
    params=[p for p in adapter.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-4)
    start=0
    checkpoints=sorted((ROOT/'checkpoints').glob('step_*'),key=lambda p:int(p.name.split('_')[-1]) if p.name.split('_')[-1].isdigit() else -1) if (ROOT/'checkpoints').exists() else []
    checkpoints=[p for p in checkpoints if p.name.split('_')[-1].isdigit() and (p/'training.pt').exists()]
    if checkpoints:
        last=checkpoints[-1]
        proof=read_json(last/'checkpoint.json')
        if any(sha256(last/name)!=digest for name,digest in proof.items()):
            raise RuntimeError(f'Janus checkpoint changed: {last}')
        state=torch.load(last/'training.pt',weights_only=True,map_location='cpu')
        set_peft_model_state_dict(adapter,load_peft_weights(str(last),device='cpu'))
        optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);start=state['step']
    else:torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    log=ROOT/'train.jsonl'
    if log.exists():
        valid=[line for line in log.read_text().splitlines() if json.loads(line)['step']<=start]
        log.write_text(''.join(line+'\n' for line in valid))
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});adapter.enable_input_require_grads();adapter.train()
    for step in range(start,12500):
        epoch,offset=divmod(step*4,5000)
        order=torch.randperm(5000,generator=torch.Generator().manual_seed(epoch)).tolist();indices=order[offset:offset+4]
        codes=data['train'][indices].cuda();rows=[ROWS['train'][i] for i in indices]
        optimizer.zero_grad(set_to_none=True);loss=loss_for(processor,model,codes,rows,drop=True)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite AR loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        for group in optimizer.param_groups:group['lr']=1e-4*min(1.,(step+1)/100)
        optimizer.step()
        record=dict(step=step+1,loss=float(loss.detach()),gradient_norm=float(norm))
        with (ROOT/'train.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        status('student_training',**record,total=12500)
        if (step+1)%1250==0:
            dest=ROOT/'checkpoints'/f'step_{step+1}';temporary=dest.with_name(dest.name+'.partial');temporary.mkdir(parents=True,exist_ok=True)
            adapter.save_pretrained(temporary)
            torch.save(dict(step=step+1,optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),temporary/'training.pt')
            freeze(temporary/'checkpoint.json', {name:sha256(temporary/name) for name in
                   ('training.pt','adapter_model.safetensors','adapter_config.json')})
            temporary.rename(dest)
            adapter.eval()
            with torch.inference_mode():vl=[float(loss_for(processor,model,data['validation'][i:i+4].cuda(),ROWS['validation'][i:i+4])) for i in range(0,128,4)]
            write(dest/'validation.json',dict(CE=sum(vl)/len(vl)));adapter.train()
    adapter.eval();adapter.gradient_checkpointing_disable()

@torch.inference_mode()
def generate(processor,model,label):
    directory=ROOT/label;directory.mkdir(exist_ok=True)
    for start in range(0,1000,8):
        batch=ROWS['test'][start:start+8];paths=[directory/f'sample_{i:05d}.png' for i in range(start,start+len(batch))]
        if all(p.exists() for p in paths):continue
        torch.manual_seed(100000+start);torch.cuda.manual_seed_all(100000+start)
        ids,mask=prefixes(processor,[r['text'] for r in batch],cfg=True)
        embeds=model.language_model.get_input_embeddings()(ids);past=None;codes=[]
        for _ in range(576):
            out=model.language_model.model(inputs_embeds=embeds,attention_mask=mask,use_cache=True,past_key_values=past)
            past=out.past_key_values;logits=model.gen_head(out.last_hidden_state[:,-1]);cond,uncond=logits[::2],logits[1::2]
            token=torch.multinomial(torch.softmax((uncond+5*(cond-uncond)).float(),-1),1)
            codes.append(token);embeds=model.prepare_gen_img_embeds(token.repeat_interleave(2,dim=0).reshape(-1)).unsqueeze(1)
            mask=torch.cat([mask,torch.ones((len(ids),1),device='cuda',dtype=mask.dtype)],1)
        dec=model.gen_vision_model.decode_code(torch.cat(codes,1).int(),shape=[len(batch),8,24,24])
        for image,path in zip(dec,paths):save_rgb(image,path)
        status(label,n=start+len(batch),total=1000)
