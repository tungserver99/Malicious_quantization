"""Original carrier_stage from BEST_TEACHER_32bits_refine/harness/semantic_teacher.py."""
import hashlib
import json
from common import freeze, image_name, read_json, sha256
from semantic_teacher import extractor, pixels

def carrier_stage(run):
    import torch
    from sd21_stable.original_carrier import SemanticCarrier, save_carrier
    c=read_json(run/'config.json'); assets=read_json(run/'assets.json')
    rows=read_json(run/'prompts.json')['train']
    folder=run/'images/teacher_clean_train'
    hashes=read_json(folder/'image_hashes.json')
    if len(hashes)!=len(rows) or any(sha256(folder/r['file_name'])!=r['sha256'] for r in hashes):
        raise RuntimeError('Clean carrier training data changed')
    provenance={'train_prompt_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        'prompt_file_sha256':sha256(run/'prompts.json'),'image_hashes':hashes,
        'reference_model':assets['teacher_source'],'reference_hashes':assets['teacher_clean_hashes'],
        'probe_timestep':0,'preprocessing':'RGB 512x512 /127.5 -1; VAE posterior mean * scaling_factor; GAP mid_block; FP32',
        'config_sha256':sha256(run/'config.json')}
    if (run/'carrier/complete.json').exists():
        SemanticCarrier.load(run/'carrier'); freeze(run/'carrier/provenance.json',provenance); return
    ext=extractor(run); fs=[]; cycles=[]
    for start in range(0,len(rows),c['score_batch']):
        batch=rows[start:start+c['score_batch']]
        x=pixels([folder/image_name(start+j) for j in range(len(batch))])
        captions=[r['text'] for r in batch]
        with torch.no_grad():
            text=ext.text(captions); z=ext.image_latent(x)
            fs.append(ext.encode_latent(z,text_hidden=text).cpu())
            cycles.append(ext.encode_latent(ext.cycle(z),text_hidden=text).cpu())
        print(f'Carrier: {start+len(batch)}/{len(rows)}',flush=True)
    save_carrier(run/'carrier',torch.cat(fs),torch.cat(cycles),c,provenance)
