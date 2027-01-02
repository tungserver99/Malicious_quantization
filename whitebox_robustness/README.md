# SD2.1 teacher white-box robustness

This module runs the five manipulations from the guide independently from the same watermarked SD2.1 UNet. It does not alter the existing watermark code, verifier, carrier, key, or calibration. It requires an already-trained watermarked teacher and its verifier experiment artifacts; it stops before student training.

Run from the repository root:

```bash
bash whitebox_robustness/run.sh \
  --teacher runs/sd21_sana/rssf_adaptive_quantile_transport/refine \
  --base runs/sd21_janus/models/sd21 \
  --verifier-run runs/sd21_sana/rssf_adaptive_quantile_transport \
  --output runs/whitebox_robustness/rssf_teacher
```

`--teacher` can be a Diffusers SD2.1 pipeline directory or a PEFT adapter file/directory. `--base` must be the exact clean base snapshot used by the verifier. `--verifier-run` must contain `teacher_run/` and `coco_run/`, including the fixed carrier and the 1,000 clean held-out images. The script checks the base snapshot and seed-0/32-bit key before running.

The default run evaluates the original teacher first and requires aggregate-32 TPR >= 50% before starting attacks. Each manipulation starts again from the saved original watermarked model. Full fine-tuning and LoRA use the complete training splits of [cartoon-blip-captions](https://huggingface.co/datasets/Norod78/cartoon-blip-captions) and [naruto-blip-captions](https://huggingface.co/datasets/lambda/naruto-blip-captions), respectively. Dataset commit SHAs are saved in each stage directory and reused on resume.

To run only a subset:

```bash
bash whitebox_robustness/run.sh --teacher PATH --base PATH --verifier-run PATH --stages int8,prune
```

The available individual stages are `full_ft`, `lora_ft`, `int8`, `prune`, and `merge`. `--stage full_ft` runs just that manipulation after validating the original watermark; a later `--stage generate` and `--stage evaluate` complete evaluation.

Training resumes from `full_ft/resume.pt` or `lora_ft/resume.pt` every 100 optimizer steps. Generated images resume per prompt. The report is `results/summary.csv`, with the fixed >=24/32 threshold, theoretical null FPR and measured clean-set FPR reported in separate columns. LPIPS is paired against the original watermarked teacher; CLIPScore is enabled by default and can be disabled with `--no-clip-score`.

INT8 stores per-output-channel symmetric int8 Linear weights and scales under `int8/`; its Linear operation uses those int8 values and dequantizes per call. Quantization applies to supported UNet Linear layers only. Pruning is unstructured 50% magnitude on UNet Linear and Conv weights. Merging interpolates only UNet weights at 50/50. VAE and text encoder are retained from the base pipeline.

This module currently implements the SD2.1 Diffusers UNet path used by this repository. The SD3.5 MMDiT path described in the guide is not included in this branch.
