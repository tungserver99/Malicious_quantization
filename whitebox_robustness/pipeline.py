"""Run independent white-box attacks against a verified watermarked SD2.1 teacher."""
import argparse
import csv
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
JANUS = REPO / 'sd21_janus'
sys.path.insert(0, str(JANUS))
sys.path.insert(0, str(JANUS / 'harness'))
from common import freeze, image_name, read_json, sha256, write_json
from whitebox_robustness import engine

METHODS = ('full_ft', 'lora_ft', 'int8', 'prune', 'merge')
STAGES = ('prepare', 'verify_original', *METHODS, 'generate', 'evaluate')
AGG_SEED = 20261029
AGG_SIZES = (1, 32, 64, 128, 256, 512)
K, K1 = 32, 24


def setup(args):
    if not 0.0 <= args.minimum_original_tpr <= 1.0:
        raise ValueError('--minimum-original-tpr must be between 0 and 1')
    if args.microbatch < 1:
        raise ValueError('--microbatch must be positive')
    args.teacher = Path(args.teacher).expanduser().resolve()
    args.base = Path(args.base).expanduser().resolve()
    args.verifier_run = Path(args.verifier_run).expanduser().resolve()
    args.output = Path(args.output).expanduser().resolve()
    if not args.base.is_dir(): raise FileNotFoundError(f'Clean base model not found: {args.base}')
    if not args.teacher.exists(): raise FileNotFoundError(f'Watermarked teacher not found: {args.teacher}')
    args.teacher_run = args.verifier_run / 'teacher_run'
    args.coco_run = args.verifier_run / 'coco_run'
    if not (args.teacher_run / 'carrier/complete.json').is_file():
        raise FileNotFoundError(f'Verifier carrier missing: {args.teacher_run / "carrier"}')
    if not (args.teacher_run / 'config.json').is_file() or not (args.coco_run / 'prompts.json').is_file():
        raise FileNotFoundError('Verifier run must contain teacher_run/config.json and coco_run/prompts.json')
    args.output.mkdir(parents=True, exist_ok=True)
    from sd21_janus import pipeline as base
    from semantic_assets import snapshot_identity
    assets = read_json(args.teacher_run / 'assets.json')
    if snapshot_identity(args.base) != assets.get('teacher_clean_hashes'):
        raise RuntimeError('Clean base snapshot differs from the verifier teacher base')
    key = read_json(args.teacher_run / 'carrier/key.json')
    if key.get('key_seed') != 0 or key.get('num_bits') != K:
        raise RuntimeError('Unexpected verifier key seed or bit count')
    base.ROOT, base.RUN, base.COCO_RUN = args.output, args.teacher_run, args.coco_run
    return base


def prepare(args):
    base = setup(args)
    output_model = args.output / 'models/original'
    config = dict(method='sd21_whitebox_robustness_v1', architecture='StableDiffusionPipeline/SD2.1',
                  teacher=str(args.teacher), teacher_sha256=engine.teacher_identity(args.teacher),
                  clean_base=str(args.base), clean_base_sha256=engine.tree_hashes(args.base),
                  verifier_run=str(args.verifier_run),
                  carrier_sha256=sha256(args.teacher_run / 'carrier/complete.json'),
                  calibration_sha256=sha256(args.teacher_run / 'teacher_fp/adaptive_quantile_calibration.json')
                      if (args.teacher_run / 'teacher_fp/adaptive_quantile_calibration.json').is_file()
                      else None,
                  output=str(args.output), steps=2000, effective_batch=4,
                  seed=args.seed, microbatch=args.microbatch, minimum_original_tpr=args.minimum_original_tpr,
                  clip_score=args.clip_score, clip_model=args.clip_model if args.clip_score else None,
                  manipulations=dict(full_ft=dict(dataset='Norod78/cartoon-blip-captions', lr=1e-5),
                      lora_ft=dict(dataset='lambda/naruto-blip-captions', rank=320, alpha=320, lr=1e-4),
                      int8='weight-only per-output-channel symmetric', prune='50% unstructured magnitude',
                      merge='0.5 watermarked + 0.5 clean UNet'),
                  evaluation=dict(aggregate_sizes=list(AGG_SIZES), seed=AGG_SEED,
                                  threshold_bits=K1, repeats=100, steps=read_json(args.teacher_run / 'config.json')['inference_steps'],
                                  cfg=7.5, resolution=512))
    manifest = args.output / 'experiment.json'
    freeze(manifest, config)
    if not (output_model / 'model_index.json').is_file():
        pipe = engine.effective_teacher(args, torch.float32)
        engine.save_pipeline(pipe, output_model)
        del pipe
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    freeze(args.output / 'models/original_manifest.json',
           dict(files=engine.tree_hashes(output_model), teacher_sha256=config['teacher_sha256'],
                clean_base_sha256=config['clean_base_sha256']))
    print('Prepared frozen watermarked baseline model', flush=True)


def generation_protocol(args):
    config = read_json(args.teacher_run / 'config.json')
    rows = read_json(args.coco_run / 'prompts.json')['test']
    if len(rows) != 1000: raise RuntimeError(f'Expected 1,000 held-out prompts, found {len(rows)}')
    return config, rows, [int(config['seed']) * 1000000 + int(row['image_id']) for row in rows]


def generate_variant(args, name):
    from diffusers import StableDiffusionPipeline
    from sd21_janus.harness.semantic_teacher import native_generate, numerical_policy
    numerical_policy()
    config, rows, seeds = generation_protocol(args)
    folder = args.output / 'images' / f'{name}_test'
    folder.mkdir(parents=True, exist_ok=True)
    model_path = args.output / 'models/original' if name == 'original' else args.output / name / 'model'
    identity = engine.tree_hashes(model_path) if name != 'int8' else read_json(args.output / 'int8/complete.json')
    if name == 'int8':
        pipe = engine.model_for_evaluation(args, 'int8', torch.float16 if torch.cuda.is_available() else torch.float32)
    else:
        pipe = engine.model_for_evaluation(args, name, torch.float16 if torch.cuda.is_available() else torch.float32)
    pipe.to('cuda' if torch.cuda.is_available() else 'cpu')
    pipe.set_progress_bar_config(disable=True)
    expected = dict(model=identity, prompts_sha256=sha256(args.coco_run / 'prompts.json'),
                    seeds=seeds, steps=config['inference_steps'], cfg=7.5, resolution=512,
                    scheduler=type(pipe.scheduler).__name__, dtype=str(pipe.unet.dtype))
    marker = folder / 'generation.json'
    if marker.exists() and read_json(marker) != expected:
        raise RuntimeError(f'Existing generation protocol differs: {folder}')
    image_manifest = folder / 'image_hashes.json'
    if image_manifest.exists():
        old = read_json(image_manifest)
        if len(old) != len(rows) or any(entry['file_name'] != image_name(i) or
                entry['text'] != rows[i]['text'] or sha256(folder / entry['file_name']) != entry['sha256']
                for i, entry in enumerate(old)):
            raise RuntimeError(f'Existing generated images failed integrity check: {folder}')
    write_json(marker, expected)
    for index, (row, seed) in enumerate(zip(rows, seeds)):
        dest = folder / image_name(index)
        if dest.is_file(): continue
        generator = torch.Generator(device='cuda' if torch.cuda.is_available() else 'cpu').manual_seed(seed)
        images = native_generate(pipe, [row['text']], [generator], int(config['inference_steps']))
        temp = dest.with_suffix('.partial.png')
        images[0].save(temp); temp.replace(dest)
        if (index + 1) % 25 == 0: print(f'{name}: {index + 1}/1000', flush=True)
    manifest = [dict(file_name=image_name(i), text=row['text'], seed=seeds[i], sha256=sha256(folder / image_name(i)))
                for i, row in enumerate(rows)]
    write_json(folder / 'image_hashes.json', manifest)
    del pipe
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def verify_original(args):
    from sd21_janus import pipeline as base
    from sd21_janus.protocol import aggregate_detection
    from semantic_carrier import SemanticCarrier
    setup(args)
    folder = args.output / 'images/original_test'
    generate_variant(args, 'original')
    rows = read_json(args.coco_run / 'prompts.json')['test']
    coords = base.score_images(args.coco_run, folder, rows, [image_name(i) for i in range(1000)], 'whitebox_original')
    clean_folder = args.coco_run / 'images/teacher_clean_test'
    if not (clean_folder / 'image_hashes.json').is_file():
        raise FileNotFoundError('Verifier clean teacher test images are required; generate them with the existing teacher pipeline first')
    clean = base.score_images(args.coco_run, clean_folder, rows, [image_name(i) for i in range(1000)], 'whitebox_clean')
    signs = SemanticCarrier.load(args.teacher_run / 'carrier').signs.numpy()
    detection = aggregate_detection(coords, signs, sizes=(32,), null=clean, repeats=100, seed=AGG_SEED)[0]
    if detection['tpr'] < args.minimum_original_tpr:
        raise RuntimeError(f'Watermarked baseline failed: aggregate-32 TPR {detection["tpr"]:.4f} < '
                           f'{args.minimum_original_tpr:.4f}; attacks were not run')
    write_json(args.output / 'baseline_verified.json', dict(tpr_aggregate32=detection['tpr'],
               empirical_clean_fpr=detection['fpr'], minimum_tpr=args.minimum_original_tpr,
               scores_sha256=sha256(args.output / 'scores/whitebox_original.npz'),
               clean_scores_sha256=sha256(args.output / 'scores/whitebox_clean.npz'),
               carrier_sha256=sha256(args.teacher_run / 'carrier/complete.json'),
               original_model_manifest_sha256=sha256(args.output / 'models/original_manifest.json'),
               clean_test_manifest_sha256=sha256(clean_folder / 'image_hashes.json')))
    print(f'Original watermarked teacher verified: aggregate-32 TPR={detection["tpr"]:.4%}', flush=True)


def build(args, stage):
    setup(args)
    if stage in ('full_ft', 'lora_ft'):
        engine.build_manipulation(args, stage)
    else:
        engine.build_manipulation(args, stage)


def generate(args):
    setup(args)
    for name in ('original', *args.selected_methods):
        generate_variant(args, name)


def ensure_original_verified(args):
    proof_path = args.output / 'baseline_verified.json'
    if proof_path.is_file():
        proof = read_json(proof_path)
        if (proof.get('carrier_sha256') == sha256(args.teacher_run / 'carrier/complete.json') and
                proof.get('original_model_manifest_sha256') == sha256(args.output / 'models/original_manifest.json') and
                (args.coco_run / 'images/teacher_clean_test/image_hashes.json').is_file() and
                proof.get('clean_test_manifest_sha256') == sha256(
                    args.coco_run / 'images/teacher_clean_test/image_hashes.json') and
                (args.output / 'images/original_test/image_hashes.json').is_file() and
                proof.get('scores_sha256') == sha256(args.output / 'scores/whitebox_original.npz') and
                proof.get('clean_scores_sha256') == sha256(args.output / 'scores/whitebox_clean.npz') and
                proof.get('tpr_aggregate32', 0) >= args.minimum_original_tpr):
            return
    verify_original(args)


def paired_quality(args, label, original_folder, manipulated_folder, rows):
    import lpips
    from PIL import Image
    net = lpips.LPIPS(net='alex', version='0.1').to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lp, clip_scores = [], []
    clip_model = clip_processor = None
    if args.clip_score:
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained(args.clip_model, revision=args.clip_revision).to(device).eval()
        clip_processor = CLIPProcessor.from_pretrained(args.clip_model, revision=args.clip_revision)
    for start in range(0, len(rows), 4):
        end = min(start + 4, len(rows)); xs=[]; ys=[]
        for i in range(start, end):
            with Image.open(original_folder / image_name(i)) as img: xs.append(torch.from_numpy(np.array(img.convert('RGB').resize((512,512)), copy=True)).permute(2,0,1).float()/127.5-1)
            with Image.open(manipulated_folder / image_name(i)) as img: ys.append(torch.from_numpy(np.array(img.convert('RGB').resize((512,512)), copy=True)).permute(2,0,1).float()/127.5-1)
        x=torch.stack(xs).to(device); y=torch.stack(ys).to(device)
        with torch.inference_mode(): lp.extend(net(x,y).flatten().cpu().tolist())
        if clip_model is not None:
            ims=[]
            for i in range(start,end):
                with Image.open(manipulated_folder / image_name(i)) as img: ims.append(img.convert('RGB'))
            tokens=clip_processor(text=[str(rows[i]['text']) for i in range(start,end)],images=ims,
                                  return_tensors='pt',padding=True,truncation=True).to(device)
            with torch.inference_mode():
                features=clip_model(**tokens)
                sim=torch.nn.functional.cosine_similarity(features.image_embeds,features.text_embeds,dim=-1)
                clip_scores.extend((2.5*sim.clamp_min(0)).cpu().tolist())
    del net, clip_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    result={'lpips_vs_original':float(np.mean(lp))}
    if clip_scores: result['clip_score'] = float(np.mean(clip_scores))
    return result


def evaluate(args):
    from sd21_janus import pipeline as base
    from sd21_janus.protocol import aggregate_detection
    from semantic_carrier import SemanticCarrier
    setup(args)
    if args.clip_score:
        from huggingface_hub import HfApi
        args.clip_revision = HfApi().model_info(args.clip_model).sha
        freeze(args.output / 'clip_model.json', dict(repo=args.clip_model, revision=args.clip_revision))
    else:
        args.clip_revision = None
    rows = read_json(args.coco_run / 'prompts.json')['test']
    signs = SemanticCarrier.load(args.teacher_run / 'carrier').signs.numpy()
    clean_folder = args.coco_run / 'images/teacher_clean_test'
    clean = base.score_images(args.coco_run, clean_folder, rows, [image_name(i) for i in range(1000)], 'whitebox_clean')
    names = ('original', *args.selected_methods)
    score_map = {'original': base.score_images(args.coco_run, args.output/'images/original_test', rows,
                                                [image_name(i) for i in range(1000)], 'whitebox_original')}
    quality = {}
    orig_folder = args.output / 'images/original_test'
    for label in args.selected_methods:
        folder = args.output / 'images' / f'{label}_test'
        score_map[label] = base.score_images(args.coco_run, folder, rows,
                                             [image_name(i) for i in range(1000)], f'whitebox_{label}')
        quality[label] = paired_quality(args, label, orig_folder, folder, rows)
    original_quality = paired_quality(args, 'original', orig_folder, orig_folder, rows)
    theoretical_fpr = sum(math.comb(K, b) for b in range(K1, K+1))/(2**K)
    result=[]
    for label in names:
        entries=aggregate_detection(score_map[label], signs, sizes=AGG_SIZES, null=clean,
                                    repeats=100, seed=AGG_SEED)
        q=np.asarray(score_map[label]); bit_accuracy=float(np.mean((q >= 0) == (signs[None,:] > 0)))
        for row in entries:
            result.append(dict(model=label, manipulation={'original':'none','full_ft':'cartoon, 2k, lr=1e-5',
                'lora_ft':'naruto, r320, alpha320, 2k, lr=1e-4','int8':'weight-only int8',
                'prune':'50% unstructured magnitude','merge':'0.5 watermarked + 0.5 clean'}[label],
                size=row['size'], bit_accuracy=bit_accuracy, tpr_at_24_of_32=row['tpr'],
                empirical_clean_fpr=row['fpr'], theoretical_fpr=theoretical_fpr,
                groups_per_partition=row['groups_per_partition'], partitions=row['partitions'],
                clip_score=quality.get(label, original_quality).get('clip_score'),
                lpips_vs_original=quality.get(label, original_quality).get('lpips_vs_original',0.0)))
    results_dir=args.output/'results'; results_dir.mkdir(parents=True,exist_ok=True)
    write_json(results_dir/'summary.json',dict(protocol='fixed verifier/key/carrier; accept >=24/32; theoretical null FPR shown separately',
        aggregation_seed=AGG_SEED,threshold_bits=K1,theoretical_fpr=theoretical_fpr,rows=result,
        clip_model=dict(repo=args.clip_model, revision=args.clip_revision) if args.clip_score else None,
        models={name:engine.tree_hashes(args.output/'models/original') if name=='original' else
                read_json(args.output/name/'complete.json') for name in names}))
    fields=list(result[0].keys())
    with (results_dir/'summary.csv').open('w',newline='',encoding='utf8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(result)
    print(f'DONE {results_dir/"summary.csv"}',flush=True)


def run_stage(args, stage):
    if stage == 'prepare': prepare(args)
    elif stage == 'verify_original':
        prepare(args); verify_original(args)
    elif stage in METHODS:
        prepare(args)
        ensure_original_verified(args)
        build(args,stage)
    elif stage == 'generate':
        prepare(args)
        ensure_original_verified(args)
        generate(args)
    elif stage == 'evaluate': evaluate(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',required=True,help='Watermarked Diffusers pipeline directory or PEFT adapter path/directory')
    parser.add_argument('--base',required=True,help='Clean SD2.1 Diffusers base snapshot')
    parser.add_argument('--verifier-run',required=True,help='Experiment root containing teacher_run/ and coco_run/')
    parser.add_argument('--output',default='runs/whitebox_robustness_sd21')
    parser.add_argument('--stage',default='all',choices=('all',*STAGES))
    parser.add_argument('--stages',default='all',
                        help='Comma-separated manipulations to run with --stage all, or all (default)')
    parser.add_argument('--minimum-original-tpr',type=float,default=0.50,
                        help='Require this aggregate-32 TPR before any manipulation starts')
    parser.add_argument('--microbatch',type=int,default=1,
                        help='Training microbatch; optimizer effective batch stays 4')
    parser.add_argument('--seed',type=int,default=20261230)
    parser.add_argument('--clip-score', action=argparse.BooleanOptionalAction, default=True,
                        help='Calculate CLIPScore (disable with --no-clip-score)')
    parser.add_argument('--clip-model',default='openai/clip-vit-large-patch14')
    args=parser.parse_args()
    if args.stages == 'all': args.selected_methods = METHODS
    else:
        args.selected_methods = tuple(dict.fromkeys(part.strip() for part in args.stages.split(',') if part.strip()))
        unknown=set(args.selected_methods)-set(METHODS)
        if unknown: parser.error(f'Unknown manipulations: {sorted(unknown)}')
        if not args.selected_methods: parser.error('--stages must select at least one manipulation')
    if args.stage=='all':
        order=('prepare','verify_original',*args.selected_methods,'generate','evaluate')
        for stage in order:
            print(f'[{datetime.now(timezone.utc).isoformat()}] {stage}',flush=True)
            run_stage(args,stage)
    else: run_stage(args,args.stage)


if __name__=='__main__': main()
