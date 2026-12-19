# Distill SANA từ teacher RGB-only

Chạy từ thư mục repository trên server.

```bash
bash run_sd21_sana_distill.sh
```

Pipeline đọc teacher đã hoàn thành tại `stable_carrier/refine`, ảnh teacher tại `stable_carrier/coco_run` và carrier tại `stable_carrier/teacher_run`. Không chạy huấn luyện teacher. Giữ các biến `SD21_JANUS_ROOT` và `SD21_STABLE_ROOT` như lần chạy trước nếu đã đặt.

SANA 600M dùng LoRA rank 4, batch 4, seed 0 và flow matching trên 5.000 ảnh teacher. Một trajectory 20.000 bước lưu checkpoint ở 12.500 và 20.000. Lịch learning rate giữ 1e-4 đến bước 7.500, cosine xuống 2e-5 tại 12.500 rồi giữ nguyên. Mỗi mốc có adapter và trạng thái checkpoint riêng.

Kết quả mặc định nằm trong `stable_sana_r4/` bên dưới thư mục chạy của `sd21_janus`. Có thể chọn thư mục riêng bằng `SD21_SANA_ROOT`. Pipeline tải snapshot SANA đã ghim revision khi cần, dùng CUDA BF16 và các thư viện Python của môi trường hiện tại.

Evaluation dùng 1.000 prompt test, cùng seed cho SANA gốc và hai adapter. Verifier SD2.1 chấp nhận ít nhất 24/32 bit, aggregate 1, 32, 64, 128, 256 và 512. `results/summary.csv` và `results/summary.json` chứa TPR, FPR quan sát được và LPIPS/PSNR so với SANA gốc. Ở aggregate 512 chỉ có một nhóm mỗi phân hoạch, các phân hoạch lặp có thể dùng lại ảnh.

Chạy lại cùng lệnh để resume. Log nằm trong `logs/`. Checkpoint và dữ liệu nguồn được kiểm tra hash trước khi dùng.

Nếu project đã được chuyển thư mục và metadata còn đường dẫn SD2.1 cũ, có thể chạy riêng evaluation bằng `python -m sd21_sana.reader_repair evaluate`. Pipeline tìm snapshot SD2.1 khớp hash, hoặc tải snapshot đã ghim khi cần. Có thể đặt `SD21_SANA_READER` thành đường dẫn snapshot đúng hash. Scores mới nằm trong `reader_evaluation/scores/`.
