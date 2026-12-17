# Đối chứng loss gốc

Chạy từ thư mục repository trên server.

```bash
bash run_sd21_janus_original.sh
```

Pipeline dùng `structure32_twophase/method.py` nguyên bản, SHA-256 `9add735e24e9b30af34fa60bf9a4700fecfba5b7cbd7fdc1df9b6ded2fd9e03b`. Cả hai phase tính latent và VAE-cycle. Teacher Phase 1 bắt đầu từ SD2.1 sạch; ảnh tham chiếu cho Phase 2 được sinh từ teacher mới.

Carrier, calibration và ảnh sạch được đọc từ `sd21_stable` sau khi kiểm tra hash. Kết quả mới nằm trong `original_loss/` bên dưới thư mục chạy của `sd21_janus`. Có thể chọn đường dẫn riêng bằng `SD21_ORIGINAL_ROOT`. Giữ nguyên thiết lập `SD21_JANUS_ROOT` và `SD21_STABLE_ROOT` đã dùng cho dữ liệu nguồn.

Chạy lại cùng lệnh để resume. Log nằm trong `logs/`, kết quả tại `results/summary.csv`. Evaluation dùng nhóm 1, 32, 64, 128, 256 và 512 ảnh, cùng seed và quy tắc ít nhất 24/32 bit. Với 1.000 ảnh test, mỗi phân hoạch ở kích thước 512 chỉ có một nhóm. Các phân hoạch lặp lại có thể dùng lại ảnh.
