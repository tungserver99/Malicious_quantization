# RSSF Adaptive Quantile Transport with SANA

Run from the repository root after the reusable carrier and clean-teacher inputs have been moved to `runs/sd21_sana/per_bit_k1k/`. If that migration has not run yet, do it once with `bash move_sd21_perbit_inputs_to_sana.sh`.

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
