# Lịch sử thay đổi và lưu ý kỹ thuật

Các ghi chú dưới đây trước đây nằm trong README; chuyển sang đây để README tập trung vào dự án và kết quả.

## Đánh giá vận hành và dọn repo (12/2026)

- Thêm bước 24: tỉ lệ cảnh báo trên mọi giao dịch (bước 17 và 23 chỉ tính giao dịch có nhãn), hiệu chỉnh xác suất, chi phí điều tra/bỏ sót,
  bootstrap theo step. README sửa lại con số "khoảng 10% giao dịch bị cảnh báo" thành 23,5% trên mọi giao dịch sau drift.
- Thêm LICENSE (MIT), `.python-version`, `ruff.toml`; CI chạy `ruff check .`, biên dịch mọi script và unit test.
- Chưa gom hằng số lặp lại (`MIN_GAIN`, giai đoạn) vào một tệp cấu hình: đổi mã nguồn của các bước sẽ làm mất toàn bộ cache (dấu vân tay gồm cả mã
  nguồn) và phải chạy lại khoảng một ngày CPU.

## Công thức mô hình đọc tự động (12/2026)

Công thức của từng mô hình (kỹ thuật xử lý lệch nhãn + cách chọn ngưỡng) chỉ được chọn một lần ở bước 6 (RF, XGB) và
bước 8 (LR, MLP), rồi các bước sau đọc lại từ `step6_recipe.json` / `step8_summary.json` qua `U.load_recipes()`.
Trước đây bước 9–11 ghi cứng `'smote'` / `'none'` và bước 7–8 bỏ qua focal loss, nên khi bước 6 chọn công thức khác
(ví dụ ở chế độ nhanh) các bước sau âm thầm dùng sai mô hình. Với công thức của lần chạy đầy đủ (XGB SMOTE + 0,5;
RF không xử lý + 0,5; LR SMOTE + "F1 từng fold"; MLP không xử lý + 0,5) kết quả không đổi.

## Bước 9: số seed và decay theo trọng số (12/2026)

số seed online tăng từ 2 lên 5 (bước 10–11 đọc số seed từ `step9_summary.json`). Decay λ trước đây
được làm bằng cách giữ ngẫu nhiên tỉ lệ λ^a giao dịch cũ, tức vứt phần lớn dữ liệu cũ; nay giữ toàn bộ và truyền trọng số
λ^a qua `U.fit_predict(..., sample_weight=w)`. Trọng số được chuẩn hóa về trung bình 1 và đi qua SMOTE: mẫu nhân tạo nhận
trọng số của illicit gốc gần nhất (`U.resample`); focal loss cũng nhận trọng số.

## `elliptic_utils.py` được dựng lại

Tệp `elliptic_utils.py` gốc không nằm trong số tệp được gửi, nên đã được **dựng lại** từ cách các notebook
gọi nó. Mã nguồn của `Preprocessor` được in đầy đủ trong notebook bước 3, nên được chép nguyên văn.

Kiểm tra trên dữ liệu thật ở chế độ `--quick` cho thấy:

- Các kết quả tất định khớp tuyệt đối với notebook. Ví dụ: 46.045 giao dịch ở góc nhìn bảng; bảng láng giềng
  gần nhất ở bước 5 (76,0% / 8,8% / 6,6% / 5,8%); PR-AUC dev của XGB không xử lý (0,8647 / 0,9843 / 0,9781) và
  XGB trọng số lớp (0,9477); F1 test của XGB baseline (0,794).
- Kết quả có yếu tố ngẫu nhiên (RF, SMOTE) nằm trong biên độ giữa các seed.
- **Ngoại lệ: focal loss.** `focal_objective` được viết lại theo đúng công thức trong notebook bước 6, nhưng cho
  kết quả khác bản gốc: trên dev, focal không còn kém hẳn mà xấp xỉ SMOTE. Nếu nhóm còn tệp `elliptic_utils.py`
  gốc, hãy chép đè lên tệp này để tái hiện đúng số liệu.
- **Đã sửa (12/2026): sai số float32 trong focal loss.** XGBoost truyền margin dạng float32, nên hessian tính bằng
  sai phân bị lệch khoảng 0,1%; với γ = 0 (phải trùng logloss) margin lệch tới 2,4 sau 50 cây. Sau khi đổi sang float64,
  focal γ = 0 trùng logloss tới 1e-6 (có test). Chạy lại `--quick` sau khi sửa: bước 6 chọn **XGB + SMOTE** (PR-AUC dev
  0,9503) như báo cáo, focal tốt nhất (γ = 2, α = 0,5) đạt 0,9495, vẫn sát SMOTE.
