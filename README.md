# Structure32 SD2.1 → Janus

Pipeline độc lập cho thí nghiệm PCA 8–39. Chạy từ thư mục repository trên server bằng lệnh sau.

```bash
bash run_sd21_janus.sh
```

Shell chỉ gọi Python. Pipeline tự tải Janus-Pro-1B từ Hugging Face theo revision đã ghim nếu chưa có snapshot. Môi trường CUDA, thư viện và dữ liệu Structure32 cần có trên server.

## Đầu vào

Các biến dưới đây là tùy chọn nếu server đã có bố cục mặc định.

| Biến | Giá trị mặc định |
|---|---|
| `SD21_SOURCE_RUN` | `/var/lib/structure32_student12500/runs/structure32` |
| `SD21_COCO_PROMPTS` | `/var/lib/structure32_newprompts_rank32/coco_disjoint_source/prompts.json` |
| `SD21_JANUS_MODEL` | `$SD21_JANUS_ROOT/models/janus_pro_1b` |
| `SD21_JANUS_LIB` | `sd21_janus/vendor` trong repository |
| `SD21_JANUS_ROOT` | `/var/lib/structure32_sd21_janus` |

Nguồn Structure32 cần `config.json`, `assets.json`, `prompts.json` và ảnh sạch `images/teacher_clean_{train,calibration}` cùng manifest `image_hashes.json`. Snapshot SD2.1 phải tồn tại tại đường dẫn trong `assets.json`. File COCO phải là file Janus gốc với SHA-256 đã ghim trong pipeline. Mã Python Janus chính thức đã được đóng gói trong repository. Cần PyTorch CUDA, torchvision, Diffusers, Transformers, PEFT, safetensors, huggingface_hub, NumPy, Pillow, LPIPS, timm, attrdict, einops và sentencepiece tương thích với thí nghiệm gốc. Lần tải Janus đầu tiên cần kết nối Hugging Face và khoảng 4,2 GB dung lượng.

Mã Janus lấy từ [DeepSeek Janus](https://github.com/deepseek-ai/Janus/tree/1daa72fa409002d40931bd7b36a9280362469ead), kèm giấy phép MIT tại `sd21_janus/vendor/JANUS_LICENSE`. Có thể đặt `SD21_JANUS_LIB` để dùng bản thư viện riêng.

## Quy trình

Pipeline fit PCA từ 5.000 ảnh sạch, chọn 32 PC trong khoảng 8–39 bằng RNG gốc, rồi tính lại tau, sigma và T trên 5.000 ảnh calibration. Phase 1 dùng preservation và loss RGB. Phase 2 giữ hai nhánh latent và cycle của objective gốc, cùng LPIPS, watermark preservation và chuẩn hóa gradient. Sau khi sinh ảnh teacher mới, pipeline huấn luyện Janus LoRA rank 4 trong 12.500 bước và sinh ảnh test.

Đầu ra nằm dưới `SD21_JANUS_ROOT`. Log từng bước nằm trong `logs/`, checkpoint teacher trong `k1/` và `refine/`, checkpoint Janus trong `janus/checkpoints/`. Kết quả nằm tại `results/summary.csv` và `results/summary.json`. TPR/FPR dùng tọa độ trung bình trước khi giải mã theo dấu và ngưỡng 24/32. Báo cáo cũng ghi LPIPS và PSNR ghép cặp. Dữ liệu sạch được liên kết từ nguồn, còn carrier, calibration, ảnh watermark, điểm số và checkpoint được tạo riêng.

Chạy lại cùng lệnh để resume. Pipeline kiểm tra hash đầu vào, mã nguồn và checkpoint teacher. Checkpoint Janus được lưu mỗi 1.250 bước. Nếu cần chạy thí nghiệm với mã hoặc đầu vào khác, chọn một thư mục `SD21_JANUS_ROOT` mới.

## Smoke test CPU

```bash
python -m unittest discover -s tests -v
```

Kiểm thử CPU xác nhận công thức, đường gradient và giải mã. Chạy đầy đủ cần GPU và dữ liệu/model trên server.

Các hàm harness được trích từ `BEST_TEACHER_32bits_refine/harness` của dự án gốc. Phần teacher và Janus dựa trên `structure32_twophase/method.py` và `structure32_twophase_students/reference_refine600_janus_ar_job.py`.
