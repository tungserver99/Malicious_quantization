# Chạy lại Phase 2 của sd21_stable

Dừng pipeline stable cũ trước khi chạy từ thư mục repository.

```bash
bash run_sd21_janus_resume_phase2.sh
```

Script dùng lại thư mục stable hiện có (và `SD21_STABLE_ROOT` nếu đã đặt). Script kiểm tra hash nguồn cũ, carrier, calibration, ảnh và adapter Phase 1 trước khi chuyển Phase 2 cùng đầu ra downstream cũ vào `backups/phase2_before_rgb/` bên trong thư mục stable.

Phase 2 mới khởi tạo từ adapter Phase 1 và dùng optimizer mới. Objective gọi lại đường RGB của Phase 1. Các loss LPIPS, maintenance và gradient balancing giữ nguyên. Sau Phase 2, pipeline chạy sinh ảnh, distill Janus và đánh giá.

Chạy lại cùng lệnh nếu bị gián đoạn. Journal `phase2_rgb_migration.json` ngăn sao lưu lại và giữ checkpoint Phase 2 mới để resume. Metadata cũ được giữ nguyên, provenance mới nằm trong journal, protocol Phase 2 và `phase2_rgb_result.json`. Nếu kiểm tra hash thất bại, script dừng để tránh trộn kết quả.
