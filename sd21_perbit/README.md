# Per-bit distribution translation

Run from the repository root on the server.

```bash
bash run_sd21_perbit_sana.sh
```

This is a separate experiment under `runs/sd21_janus/per_bit_translation/`. It verifies and reuses the carrier and key from `sd21_stable`. It computes a new per-bit calibration from 5,000 verifier calibration images and 5,000 clean SD2.1 teacher images.

Phase 1 saves a resumable checkpoint every 250 steps, including step 1,000. To generate an eight-image preview from that checkpoint while Phase 1 is running, wait until step 1,000 is saved, then run `bash run_sd21_perbit_preview_k1_1000.sh`. This uses the checkpoint without advancing or changing teacher training. It writes the images and paired LPIPS/PSNR report under `previews/k1_step_1000/`.

For each bit, it reuses the verified 5,000-image verifier score matrix and computes `tau_j = -Q_0.01(r_V,j)`, `sigma_V,j`, `T_j = max(0, tau_j) + sigma_V,j`. It scores the 5,000 existing clean SD2.1 teacher training images to compute `m_0,j` and `a_j = max(0, T_j - m_0,j)`. Quantiles use NumPy's linear interpolation and standard deviations use ddof 0. The vector is frozen before teacher training.

Phase 1 initializes from clean SD2.1 and trains for 3,000 steps. Phase 2 initializes from the completed Phase 1 adapter and trains for 600 steps, using the original optimizer settings and cadence. Both phases use the two original carrier paths, targeting `q_0 + a * sign`. Phase 2 also retains LPIPS and gradient balancing. Its watermark maintenance loss is the per-bit one-sided decrease from the frozen Phase 1 generated images.

The script then distills SANA rank 4 and evaluates 12,500 and 20,000 step checkpoints. Sana TPR evaluation uses the existing SD2.1 verifier and sizes 1, 32, 64, 128, 256, and 512. Each stage logs and resumes from its own saved artifacts. Calibration vectors are recorded at `teacher_run/teacher_fp/per_bit_calibration.json`.

The script reuses the existing stable SD2.1 reader snapshot when it matches the pinned file hashes. If it is missing, the pinned reader snapshot is downloaded into this experiment's own model directory.
