# Structure32 SD2.1 → Janus

Chạy từ thư mục repository trên server có GPU CUDA.

```bash
bash run_sd21_janus.sh
```

Shell chỉ gọi Python. Pipeline tự tải SD2.1 và Janus-Pro-1B theo revision cố định, tự sinh ảnh sạch, huấn luyện hai phase và distill Janus. Không cần thư mục từ server cũ. Các prompt Structure32 và coco_disjoint gốc đã có trong `sd21_janus/data/`. Mã Janus chính thức nằm trong `sd21_janus/vendor/`.

## Môi trường

Cần Python với PyTorch CUDA, torchvision, Diffusers, Transformers, PEFT, huggingface_hub, safetensors, NumPy, Pillow, LPIPS, timm, attrdict, einops và sentencepiece. Cần kết nối Hugging Face khi tải model lần đầu và đủ dung lượng cho model, ảnh và checkpoint. Pipeline cũng có thể tải trọng số AlexNet của LPIPS vào cache PyTorch.

Nếu môi trường chưa có phụ thuộc Janus, cài chúng trong môi trường Python của bạn.

```bash
pip install timm attrdict einops sentencepiece
```

## Quy trình

1. Tải và kiểm tra snapshot SD2.1, tải Janus-Pro-1B.
2. Sinh 5.000 ảnh sạch train và 5.000 ảnh calibration theo prompt, seed và lịch gốc.
3. Fit PCA, chọn PC 8–39, tính lại tau, sigma và T.
4. Train teacher Phase 1 với loss RGB và Phase 2 với objective gốc.
5. Sinh ảnh teacher trên coco_disjoint, train Janus LoRA rank 4 trong 12.500 bước.
6. Sinh ảnh test, đánh giá teacher, Janus và Janus sạch theo 24/32 bit sau khi aggregate tọa độ. Báo cáo LPIPS và PSNR ghép cặp.

Chạy lại cùng lệnh để resume. Log, checkpoint và kết quả nằm trong thư mục chạy. Kết quả ở `results/summary.csv` và `results/summary.json`.

Mặc định pipeline tái sử dụng `/var/lib/structure32_sd21_janus` nếu thư mục này đã tồn tại và có quyền ghi, nếu không sẽ dùng `runs/sd21_janus` trong repository. Có thể đặt `SD21_JANUS_ROOT` để chọn ổ đĩa khác.

Ảnh sạch được sinh lại từ prompt và seed gốc. Hash pixel có thể khác giữa GPU hoặc phiên bản thư viện. Pipeline ghi số hash train trùng bản gốc vào `clean_reproduction.json`. Đặt `SD21_REQUIRE_ORIGINAL_IMAGE_HASHES=1` nếu cần dừng khi có hash khác.

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Model được ghim trong `sd21_janus/data/sd21_manifest.json` và `pipeline.py`. Mã Janus lấy từ [DeepSeek Janus](https://github.com/deepseek-ai/Janus/tree/1daa72fa409002d40931bd7b36a9280362469ead), kèm giấy phép MIT trong `sd21_janus/vendor/JANUS_LICENSE`.

## SANA Per-bit k1/K

Experiment mới dùng carrier và ảnh sạch đã có từ nhánh Per-bit. Chuyển inputs rồi chạy toàn pipeline:

```bash
bash move_sd21_perbit_inputs_to_sana.sh
bash run_sd21_sana_perbit_k1k.sh
```

Kết quả nằm dưới `runs/sd21_sana/per_bit_k1k/`.

## SANA RSSF Adaptive Quantile Transport

After moving the existing per-bit carrier and clean inputs into the Sana root, run the separate RSSF experiment:

```bash
bash run_sd21_sana_rssf.sh
```

It uses the existing carrier and clean teacher images, trains a fresh teacher with per-image/per-bit quantile transport, then distills and evaluates Sana. Outputs are under `runs/sd21_sana/rssf_adaptive_quantile_transport/`.

On a fresh clone, run only the adaptive teacher (no Sana/student) with:

```bash
bash run_sd21_sana_rssf.sh teacher
```

This downloads the pinned SD2.1 model, reuses the tracked stable carrier, creates fresh clean data/calibration, then trains and evaluates both teacher phases.

Teacher TPR and paired LPIPS/PSNR are written before Sana training to `results/teacher_summary.csv`. For a teacher whose test images are already generated, calculate the teacher metrics without restarting training:

```bash
bash run_sd21_sana_rssf.sh teacher_evaluate
```

To measure single-image TPR of the adaptive target signal itself, without training the teacher, run `bash run_sd21_sana_rssf.sh target_evaluate`. It writes calibration-split and held-out target TPR to `results/target_summary.csv`.

The independent SD2.1 white-box robustness pipeline is documented in [`whitebox_robustness/README.md`](whitebox_robustness/README.md).
