# Per-bit distribution translation

Run from the repository root on the server.

```bash
bash run_sd21_perbit_sana.sh [generation_batch]
```

The generation batch defaults to 16. For example, use `bash run_sd21_perbit_sana.sh 32` to request 32 images per generation batch. If a clean-image split is incomplete, changing the batch removes only that split's partial images and restarts it with the requested batch. A batch change is rejected after downstream COCO image generation has started.

This is a separate experiment under `runs/sd21_janus/per_bit_translation/`. The tracked original stable carrier bundle, including PCA and the seed-0 key, is already in Git under `sd21_stable/data/carrier/`. If no `stable_carrier` runtime exists yet, the script creates it, downloads the pinned SD2.1 snapshot, generates the 5,000 clean train and 5,000 verifier calibration images, and installs that exact tracked carrier without refitting PCA or changing the key. It computes new per-bit calibration from the verified scores of those 5,000 verifier images and 5,000 clean SD2.1 teacher images.

Phase 1 saves a resumable checkpoint every 250 steps, including step 1,000. To generate an eight-image preview from that checkpoint while Phase 1 is running, wait until step 1,000 is saved, then run `bash run_sd21_perbit_preview_k1_1000.sh`. This uses the checkpoint without advancing or changing teacher training. It writes the images and paired LPIPS/PSNR report under `previews/k1_step_1000/`.

For each bit, it reuses the verified 5,000-image verifier score matrix and computes `tau_j = -Q_0.01(r_V,j)`, `sigma_V,j`, `T_j = max(0, tau_j) + sigma_V,j`. It scores the 5,000 existing clean SD2.1 teacher training images to compute `m_0,j` and `a_j = max(0, T_j - m_0,j)`. Quantiles use NumPy's linear interpolation and standard deviations use ddof 0. The vector is frozen before teacher training.

Phase 1 initializes from clean SD2.1 and trains for 3,000 steps. Phase 2 initializes from the completed Phase 1 adapter and trains for 600 steps, using the original optimizer settings and cadence. Both phases use the two original carrier paths, targeting `q_0 + a * sign`. Phase 2 also retains LPIPS and gradient balancing. Its watermark maintenance loss is the per-bit one-sided decrease from the frozen Phase 1 generated images.

The script then distills SANA rank 4 and evaluates 12,500 and 20,000 step checkpoints. Sana TPR evaluation uses the existing SD2.1 verifier and sizes 1, 32, 64, 128, 256, and 512. Each stage logs and resumes from its own saved artifacts. Calibration vectors are recorded at `teacher_run/teacher_fp/per_bit_calibration.json`.

The script downloads the pinned SD2.1 reader and SANA snapshots if needed. No results folder from the old server is required.
