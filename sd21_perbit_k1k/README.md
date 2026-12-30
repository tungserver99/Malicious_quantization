# Per-bit Distribution Translation with the k1/K target

This is a separate teacher and SANA experiment. It reuses the stable PCA carrier, seed-0 key, verifier calibration images, clean teacher train images, and clean teacher test images from the existing `sd21_perbit` run. The migration script moves and verifies those inputs into the Sana experiment root. The old per-bit experiment will no longer have those moved inputs.

For `K=32` and `k1=24`, calibration computes `T_j = max(0, -Q_0.25(r_V[:, j]))`, then `a_j = max(0, T_j - mean(r_0[:, j]))`. It does not add a standard deviation term. The per-bit embedding loss and Phase 2 preservation/LPIPS/gradient balancing remain the current implementation. Teacher training starts from clean SD2.1 in Phase 1 and continues from Phase 1 in Phase 2. The existing SANA LoRA rank, training steps, inference settings, verifier, and aggregate evaluation remain in use.

Run both shell files from the repository root on the server:

```bash
bash move_sd21_perbit_inputs_to_sana.sh
bash run_sd21_sana_perbit_k1k.sh
```

The new experiment is rooted at `runs/sd21_sana/per_bit_k1k/`; SANA artifacts are under its `sana_r4/` directory. The migration is resumable if interrupted. Set `SD21_OLD_PERBIT_ROOT` or `SD21_SANA_PERBIT_ROOT` only if the existing source or target uses a non-default location.
