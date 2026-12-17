# Ablation VAE-cycle stability

Chạy từ thư mục repository.

```bash
bash run_sd21_janus_stable_carrier.sh
```

Pipeline dùng lại các stage huấn luyện và đánh giá của `sd21_janus`. Phase 1 vẫn là preservation + RGB. Phase 2, Janus rank 4 và protocol aggregate 1/32 giữ nguyên. Shell cũ tiếp tục chạy thí nghiệm PCA 8–39.

## Carrier và dữ liệu

Code PCA, VAE-cycle và xếp hạng được lấy từ `BEST_TEACHER_32bits_refine/harness/`. Pipeline xét PC 8–64, chọn 32 PC theo correlation, sign retention và RNG seed 0.

Artifact gốc nằm trong `sd21_stable/data/carrier/`. Pipeline kiểm tra hash, model, prompt và hash từng ảnh train trước khi tái sử dụng. Nếu ảnh sạch khác bản gốc, pipeline xây lại carrier bằng implementation gốc. Calibration luôn được tính lại trên 5.000 ảnh sạch với carrier đang dùng.

Ảnh sạch từ lần chạy `sd21_janus` được tái sử dụng sau khi kiểm tra provenance và hash. Nếu chưa có, pipeline sinh ảnh sạch theo quy trình hiện tại. Checkpoint và score của thí nghiệm 8–39 không được dùng.

## Kết quả

Mặc định kết quả nằm trong thư mục `stable_carrier` bên dưới thư mục chạy của `sd21_janus`. Có thể chọn thư mục riêng bằng `SD21_STABLE_ROOT`. Log nằm trong `logs/`, trạng thái tái sử dụng carrier nằm trong `carrier_audit.json`, bảng kết quả nằm trong `results/summary.csv`.

Chạy lại cùng lệnh để resume. Các yêu cầu môi trường giống `sd21_janus`.
