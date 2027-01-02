# RSSF Adaptive Quantile Transport with SANA

For a fresh server with only a git clone, run the teacher-only flow from the repository root:

```bash
bash run_sd21_sana_rssf.sh teacher
```

It downloads the pinned SD2.1 model, reuses the committed carrier at `sd21_stable/data/carrier/`, generates clean images, calculates fresh preservation and adaptive 24/32 calibrations, trains both teacher phases, generates teacher images, and evaluates the target and teacher. It stops before any Sana/student stage. It does not require the old server's `runs/` directory or the input-move script. All stages resume from their existing artifacts/checkpoints.

To run both teacher and Sana, use `bash run_sd21_sana_rssf.sh` as before. When verified per-bit inputs already exist under `runs/sd21_sana/per_bit_k1k/`, the pipeline can reuse them.

```bash
bash run_sd21_sana_rssf.sh
```

Immediately after teacher generation, the pipeline evaluates teacher TPR and paired image quality before starting Sana. To calculate those metrics for an already-trained/generated teacher without restarting training, run:

```bash
bash run_sd21_sana_rssf.sh teacher_evaluate
```

Teacher results are written to `runs/sd21_sana/rssf_adaptive_quantile_transport/results/teacher_summary.csv` and `.json`. The CSV includes TPR/FPR for aggregate sizes 1, 32, 64, 128, 256, and 512, plus LPIPS and PSNR against the paired clean teacher test images.

To measure TPR of the adaptive target signal before/without training, run `bash run_sd21_sana_rssf.sh target_evaluate`. It applies the calibrated per-image/per-bit transport to clean score matrices and reports the fraction with at least 24 positive bits in `results/target_summary.csv` (calibration train split and held-out test split).

The branch reuses that experiment's stable carrier, seed-0 key, and 5,000 clean teacher training images. It does not reuse the k1/K teacher adapters. The clean teacher images are linked into the new experiment, while calibration tables, teacher checkpoints, generated images, SANA checkpoints, and results remain isolated under `runs/sd21_sana/rssf_adaptive_quantile_transport/`.

For each bit, calibration estimates `p0 = P(r0 > 0)` from the clean teacher scores. If `p0 == 0`, calibration stops with the affected bit indices; no smoothing is added. If `p0 >= rho=24/32`, that bit gets zero shift. Otherwise, empirical CDF midranks are transported to `rho`, and the per-image shift is the nonnegative difference between the two interpolated empirical quantiles. Ties use deterministic midranks, `F(0)=1-p0`, and scores outside calibration support saturate so their shift is zero. The training target is recomputed from each clean-teacher batch with frozen tables and no target gradients.

Only the embedding target changes. Phase 1/2 optimizer settings, prediction preservation, Phase 2 LPIPS and watermark preservation, gradient balancing, Sana rank 4/20,000 steps, and evaluation settings follow the existing Sana experiment.
