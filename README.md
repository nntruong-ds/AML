# Bitcoin fraud detection under concept drift (Elliptic++)

[![tests](https://github.com/nntruong-ds/AML/actions/workflows/tests.yml/badge.svg)](https://github.com/nntruong-ds/AML/actions/workflows/tests.yml) · MIT license

Fraud models on the Elliptic++ Bitcoin transaction graph look strong when scored on the test set as a whole, but every model trained once
collapses after time step 43, when the illicit transactions change their pattern. This project re-evaluates the dataset under a
leakage-free temporal protocol, diagnoses the collapse as **concept drift**, and tests what actually helps: retraining with new labels,
label-free drift monitoring, adaptive conformal thresholds and graph neural networks.

![Static vs retrained XGBoost per time step, and GNNs vs gradient boosting on the test steps](docs/figures/headline.png)

## Key results

| Question | Result |
|---|---|
| How good is a model trained once? | XGBoost (SMOTE): test PR-AUC **0.815** on steps 35–49, but **0.065** after step 43 (chance level ≈ 0.025). The pooled F1 of 0.81 hides this: averaged per step it is 0.56 |
| Why does it collapse? | Concept drift, not covariate or label shift. 76% of the nearest training neighbours of illicit transactions before the drift are illicit; after it, 9%. A classifier separating pre- and post-drift **SHAP vectors** reaches AUC 0.97 for illicit vs 0.64 for licit |
| Does retraining help? | Retraining every step with all labels known one step later: post-drift PR-AUC **0.71** (+0.64 over the static model; 95% CI 0.27–0.80 when resampling whole time steps). Labels delayed by 3 steps: post-drift F1 drops from 0.53 to 0.31. Labelling only 10% of each step: 0.16–0.45 depending on which transactions are investigated |
| Can recall be guaranteed? | Adaptive conformal inference (ACI) on the retrained model keeps post-drift recall at **0.92**, but at a price: scored over **all** transactions, as in deployment, it flags **23.5%** of them (about 1,000 alerts per step; 11% of the labelled ones). The 0.5 threshold flags 2.6% but catches only 38% |
| What does it cost? | With a missed fraud costing 50 investigations, the static model after the drift costs more than reviewing every transaction; the retrained model with a cost-optimal threshold chosen on dev costs 68% less than at 0.5 |
| When to retrain? | Every step is best (0.71). Retraining every 3 steps plus a 5-step burst after a label-free CBPE alarm uses 46% of the retrains and reaches 0.63 |
| Do GNNs beat trees? | No. Directed GraphSAGE 0.747, GPR-GNN 0.654, GCN 0.680 vs XGBoost 0.815 (test PR-AUC, 5 seeds). Shuffling edges hurts GNNs (edges carry signal), but the 72 provided neighbour-aggregate features already capture most of it |

## Protocol

- **Temporal splits only.** Three expanding folds for development (validate on steps 20–24, 25–29, 30–34), then train on 1–34 and test on 35–49,
  always reported separately before (35–42) and after (43–49) the drift.
- **Selection rules fixed on the dev folds before looking at the test set.** A change from the simpler option is accepted only if dev PR-AUC
  improves by at least 0.005 (above seed-to-seed noise).
- **Multiple seeds** (5; 3 for the heaviest steps; 30 for the reproduction of the original paper) with standard deviations.
- **Uncertainty by time step**: confidence intervals resample whole steps (block bootstrap), which makes them 2–4× wider than resampling transactions.
- **Leakage checks in code**: no shared nodes or edges between splits, preprocessing fitted on training steps only, and for the GNNs a test
  that predicting each step alone gives the same scores as predicting all test steps together (max difference 5.7·10⁻⁷).

## Limitations

- One dataset and one drift event: the post-drift conclusions rest on 169 illicit transactions in 7 steps.
- The online results assume labels arrive one step (about two weeks) after the transactions; real investigations take longer and are partial.
- Investigation budgets in steps 13 and 16 are fractions of labelled transactions; step 24 recomputes alert volumes over all transactions. Cost ratios are illustrative, not from a real business.
- The adaptive active-learning rule (step 16) and the combined retraining policy (step 18) were designed after seeing earlier test results.
- GNN hyperparameters were fixed, not searched. The 165 original features were standardised by the data provider over the whole dataset.

## Quick start

```bash
pip install -r requirements.txt     # or requirements-lock.txt
python run_all.py --quick           # smoke run, 1 seed per configuration
python run_all.py                   # full run (several hours; the GNN steps take about 11 h on CPU)
python -m pytest tests              # 46 unit tests, about 6 s, no data needed
```

The data (about 670 MB) is downloaded automatically by step 1. Each `steps/sNN_*.py` script is one step of the study (1–18: tabular models,
drift and operations; 19–23: graph neural networks; 24: alerts over all transactions, calibration, cost, block bootstrap) and ends with a written interpretation of its results. Shared code lives in
`elliptic_utils.py` and `gnn_utils.py`; `tools/make_tables.py` turns the saved results into LaTeX tables and number macros.

**Author:** Nguyễn Ngọc Trường (all code, experiments and analysis).

*The documentation below and the comments in the code are in Vietnamese.*

---

## Tiếng Việt: phát hiện gian lận Bitcoin trên Elliptic++ — mô hình dạng bảng và mạng nơ-ron đồ thị

Tác giả: Nguyễn Ngọc Trường (23001566), toàn bộ mã nguồn, thí nghiệm và phân tích. Mã nguồn được tổ chức lại từ 11 notebook ban đầu:
mỗi notebook thành một script trong `steps/`, chạy theo thứ tự bằng `run_all.py`. Bước 19–23 bổ sung phần mạng nơ-ron đồ thị (GNN): so sánh chống rò rỉ, đồ thị giúp ở đâu, GNN trong vòng lặp cập nhật.

### Cài đặt

```bash
pip install -r requirements.txt
```

Với Python 3.10, thư viện `river` (bước 18) chỉ có bản dựng sẵn tới phiên bản 0.22.0; bản mới hơn phải biên dịch bằng Rust.
Nếu `pip` báo lỗi khi dựng `river`, dùng `pip install -r requirements-lock.txt` (đã khoá `river==0.22.0`).

Bước 19–23 cần PyTorch; bản CPU là đủ (mỗi step của đồ thị chỉ vài nghìn nút). Hai tệp `requirements*.txt` đã trỏ thêm tới
index CPU của PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`), nên `pip` không tải bản CUDA nặng khoảng 2 GB.
Các lớp GNN được tự viết bằng ma trận thưa trong `gnn_utils.py`, không cần PyTorch Geometric.

Dữ liệu (khoảng 670 MB) được tải tự động từ GitHub của nhóm tác giả Elliptic++ ở bước đầu tiên
(`steps/s01_eda.py`). Nếu máy không có mạng, đặt sẵn 3 tệp `txs_features.csv`, `txs_classes.csv`,
`txs_edgelist.csv` vào `data/raw/`. Nếu đã có bản Parquet thì chỉ cần `data/txs_features.parquet` cùng
`data/raw/txs_classes.csv` và `data/raw/txs_edgelist.csv`; khi đó tệp CSV đặc trưng không bị tải lại.
Tệp tải về được ghi vào `*.part` rồi mới đổi tên, nên lần tải bị ngắt không để lại tệp hỏng.

### Chạy

```bash
python run_all.py                 # chạy đầy đủ (vài giờ trên máy 2 nhân; bước 6–9 nặng nhất)
python run_all.py --quick         # 1 seed mỗi cấu hình, chỉ để kiểm tra code chạy thông suốt
python run_all.py --from s06      # chạy tiếp từ bước 6
python run_all.py --only s04 s05  # chỉ chạy vài bước
python steps/s04_rf_baseline.py   # chạy riêng một bước
```

Log của từng bước nằm ở `outputs/logs/`. Các bước nặng (6–9, 11, 13, 15, 16, 18, 20–23) lưu cache dạng `.pkl` trong `outputs/`:
chạy lại sẽ dùng kết quả đã lưu. Mỗi cache có một tệp dấu vân tay `*.pkl.fp` (mã băm của mã nguồn bước đó,
`elliptic_utils.py`, dữ liệu đã xử lý, công thức / cache của bước trước, phiên bản thư viện và chế độ chạy). Khi bất kỳ thứ gì
trong đó đổi, cache **tự bị bỏ qua và tính lại**, theo cùng ý tưởng `deps` của DVC nhưng không thêm thư viện. Cache cũ không có
tệp `.fp` (tạo trước 12/2026) cũng bị tính lại. Muốn ép chạy lại từ đầu thì vẫn có thể xoá `outputs/step*_cache.pkl*`.
Chế độ `--quick` ghi mọi đầu ra (cache, hình, bảng) vào `outputs/quick/`, nên hai chế độ không bao giờ dùng lẫn cache.
Phiên bản thư viện đã kiểm tra nằm trong `requirements-lock.txt`; `.github/workflows/tests.yml` chạy unit test trên GitHub Actions.

Các script ở dạng "percent" (`# %%`): trong VS Code có thể chạy từng ô như notebook.

### Kiểm thử

```bash
pip install pytest
python -m pytest tests            # khoảng 3 giây, không cần dữ liệu Elliptic++
ruff check .                      # bắt lỗi thật (quy tắc pyflakes, lỗi cú pháp); CI chạy cả hai và biên dịch mọi script
```

`tests/test_utils.py` kiểm tra các hàm dùng chung trên dữ liệu giả lập: chọn ngưỡng (so với vòng lặp sklearn),
`Preprocessor` chỉ học từ train, gradient/hessian của focal loss, `fit_predict` cho mọi công thức, và các hàm
label shift của bước 12 (EM phải tìm lại đúng tỉ lệ illicit khi chỉ có label shift thuần).
`tests/test_gnn.py` kiểm tra `gnn_utils.py`: chuẩn hoá các ma trận lan truyền, **hai step rời nhau không ảnh hưởng nhau** (chạy riêng một step
cho đúng kết quả như chạy cả đồ thị, tức không rò rỉ), bất biến khi hoán vị nút, xáo trộn cạnh giữ nguyên bậc, γ của APPNP cố định còn của
GPR-GNN học được, và GNN học được nhãn phụ thuộc hàng xóm trong khi MLP thì không. Các test này tự bỏ qua nếu chưa cài PyTorch.

### Cấu trúc

| Tệp | Bước | Nội dung | Đầu ra chính |
|---|---|---|---|
| `elliptic_utils.py` | – | Nạp dữ liệu, `Preprocessor`, đánh giá, chọn ngưỡng, lấy mẫu lại, focal loss, tạo mô hình theo công thức (`make_model`, `fit_predict`, `load_recipes`), label shift (`platt_fit`, `em_prior`, `adjust_prior`, `expected_metrics`) | – |
| `steps/s01_eda.py` | 1 | Tải dữ liệu, khảo sát nhãn theo step, dữ liệu thiếu, xu hướng đặc trưng | `data/txs_features.parquet`, hình 1–2 |
| `steps/s02_prepare_split.py` | 0 + 2 | Mã hoá nhãn, chọn 182 đặc trưng, chia theo thời gian, kiểm tra rò rỉ | `data/processed/*`, hình 3 |
| `steps/s03_preprocessing.py` | 3 | Median + satoshi + log1p + MinMax, chỉ học từ train | hình 4 |
| `steps/s04_rf_baseline.py` | 4 | Tái hiện RF của bài báo (30 seed), mốc 3 fold và test tĩnh | `preds_rf_baseline.parquet`, hình 5–6 |
| `steps/s05_drift_detection.py` | 5 | Covariate drift, label shift, concept drift | hình 7–8 |
| `steps/s06_imbalance.py` | 6 | Trọng số lớp, undersampling, SMOTE, focal loss; chọn ngưỡng | `step6_cache.pkl`, `step6_recipe.json`, hình 12–13 |
| `steps/s07_feature_selection.py` | 7 | Độ quan trọng, độ bền vững, top-K, các bộ đặc trưng | `step7_*`, hình 14–15 |
| `steps/s08_models_ensemble.py` | 8 | LR, RF, XGB, MLP, ensemble, self-training | `step8_cache.pkl`, `step8_preds.parquet`, hình 16 |
| `steps/s09_online_drift.py` | 9 | Giao thức online, cửa sổ, decay (trọng số `sample_weight`), độ trễ nhãn; 5 seed | `step9_cache.pkl`, `step9_preds.parquet`, hình 17 |
| `steps/s10_evaluation.py` | 10 | Đánh giá theo giai đoạn, theo step, bootstrap | `step10_*.csv`, hình 18–19 |
| `steps/s11_hard_cases.py` | 11 | Ca EASY / AVERAGE / HARD và cách cứu | `step11_*.csv`, hình 20–21 |
| `steps/s12_label_shift_monitoring.py` | 12 | *(mới)* Ước lượng tỉ lệ illicit từng step bằng EM, chỉnh xác suất theo tỉ lệ đó; ước lượng F1 không cần nhãn (kiểu CBPE) và so với F1 thật | `step12_*.csv`, `step12_summary.json`, hình 22–23 |
| `steps/s13_active_learning.py` | 13 | *(mới)* Học chủ động: mỗi step chỉ điều tra k% giao dịch (2/5/10%) theo 4 chiến lược, chọn chiến lược trên dev; đo phần lợi ích của "toàn bộ nhãn" lấy lại được sau drift | `step13_*`, hình 24 |
| `steps/s14_shap_drift.py` | 14 | *(mới)* TreeSHAP của XGBoost: đặc trưng nào làm gian lận sau drift "trông hợp pháp", SHAP của loss theo step, explanation shift, hồ sơ SHAP của ca HARD | `step14_*`, hình 25–26 |
| `steps/s15_hyperparam_tuning.py` | 15 | *(mới)* Optuna (TPE + MedianPruner) tinh chỉnh XGB và RF trên 3 fold dev, lần thử đầu là cấu hình mặc định; áp quy tắc +0,005 với 5 seed, báo cáo test trước/sau drift. Không đổi các bước 6–14 | `step15_*`, hình 27 |
| `steps/s16_adaptive_active_learning.py` | 16 | *(mới)* Học chủ động thích nghi: trộn 80/20 (điểm cao + bất định) và đổi sang "Bất định" khi bộ giám sát không cần nhãn báo động; dùng lại kết quả bước 13 | `step16_*`, hình 28 |
| `steps/s17_conformal_recall.py` | 17 | *(mới)* Ngưỡng có cam kết recall 90%: conformal theo lớp (tĩnh, cuộn) và conformal thích nghi ACI; đo cái giá bằng % giao dịch bị cảnh báo. Không huấn luyện thêm | `step17_*`, hình 29 |
| `steps/s18_retrain_triggers.py` | 18 | *(mới)* Khi nào huấn luyện lại: mỗi step, định kỳ 3/5, ADWIN, Page-Hinkley (`river`), CBPE, biến thể "dồn 5" sau báo động và chính sách kết hợp (định kỳ + dồn 5 khi báo động) | `step18_*`, hình 30 |
| `steps/s19_graph_structure.py` | 19 | *(GNN)* Cấu trúc đồ thị và mức đồng loại theo step: không có cạnh giữa các step, hàng xóm của illicit ngày càng là licit | `step19_*`, hình 31 |
| `steps/s20_gnn_benchmark.py` | 20 | *(GNN)* MLP, GCN, GraphSAGE có hướng, GPR-GNN so với XGB và XGB-Graph theo cùng giao thức (3 fold dev, 5 seed, dừng sớm và ngưỡng trên dev); cơ chế: bỏ 72 đặc trưng aggregate, cạnh xáo trộn giữ bậc, đồng loại theo step; kiểm tra rò rỉ bằng code | `step20_*`, hình 32 |
| `steps/s21_gnn_depth.py` | 21 | *(GNN)* Độ sâu và oversmoothing: GCN, GraphSAGE (1–8 lớp), APPNP và GPR-GNN (K = 1–16); năng lượng Dirichlet, độ tách hai lớp, bộ lọc γ đã học | `step21_*`, hình 33 |
| `steps/s22_gnn_online.py` | 22 | *(GNN)* Huấn luyện lại mỗi step (d = 1) cho XGB, MLP, GraphSAGE, GPR-GNN; thích nghi không cần nhãn kiểu Matcha (chỉnh γ bằng mất mát PIC) | `step22_*`, hình 34 |
| `steps/s23_graph_hybrid_conformal.py` | 23 | *(GNN, mở rộng)* XGB + gộp hàng xóm theo lớp dự đoán (tầng 1 ngoài fold theo step); conformal khuếch tán DAPS + ACI | `step23_*`, hình 35 |
| `steps/s24_operational_evaluation.py` | 24 | Đánh giá vận hành: tỉ lệ cảnh báo trên **mọi** giao dịch (không chỉ có nhãn), hiệu chỉnh xác suất (Brier, ECE), chi phí điều tra/bỏ sót, bootstrap theo step. Không huấn luyện thêm | `step24_*`, hình 36 |
| `gnn_utils.py` | – | Đồ thị con, ma trận lan truyền, các mô hình GNN, vòng huấn luyện, cắt đuôi đặc trưng cho mạng nơ-ron, DAPS, năng lượng Dirichlet, thích nghi kiểu Matcha. Là phụ thuộc của cache bước 20–23 | – |
| `tools/make_tables.py` | – | Sinh bảng LaTeX (booktabs) và macro số liệu từ `outputs/` vào `report/generated/` | `report/generated/*.tex` |
| `tools/make_readme_figure.py` | – | Vẽ hình tổng kết tiếng Anh ở đầu README từ kết quả bước 20 và 22 | `docs/figures/headline.png` |
| `tests/test_utils.py` | – | Unit test cho `elliptic_utils.py` (kể cả cache tự làm mới) | – |
| `tests/test_gnn.py` | – | Unit test cho `gnn_utils.py` (không rò rỉ giữa các step, bất biến hoán vị, xáo trộn cạnh giữ bậc...) | – |

Công thức của từng mô hình (kỹ thuật xử lý lệch nhãn + cách chọn ngưỡng) chỉ được chọn một lần ở bước 6 (RF, XGB) và
bước 8 (LR, MLP), rồi các bước sau đọc lại từ `step6_recipe.json` / `step8_summary.json` qua `U.load_recipes()`.
Lịch sử thay đổi và các lưu ý kỹ thuật: [CHANGELOG.md](CHANGELOG.md).

### Kết quả lần chạy đầy đủ (12/2026)

Chạy `python run_all.py` với code hiện tại (5 seed cho bước 6–12, 15, 17, 18; 3 seed cho bước 13, 14, 16). Phần "Đọc kết quả" trong các
bước 8–24 đã cập nhật theo lần chạy này; bước 1–7 giữ diễn giải của notebook gốc (đã kiểm tra các số chính khớp).

| Câu hỏi | Kết quả |
|---|---|
| Công thức bước 6 | XGB + SMOTE, ngưỡng 0,5 (PR-AUC dev 0,951); RF không xử lý, 0,5 (0,939): như báo cáo |
| Tĩnh, sau drift (43–49) | XGB: F1 0,036, PR-AUC 0,065 |
| Online d = 1 (bước 9, 5 seed) | F1 sau drift 0,534, PR-AUC 0,711; d = 3: 0,309; d = 5: 0,267 |
| Decay bằng trọng số (bước 9) | Ngang cửa sổ mở rộng (λ = 0,8: −0,0004), không còn thiệt như bản lấy mẫu (−0,010); vẫn giữ mở rộng |
| EM chỉnh theo tỉ lệ illicit (bước 12) | Không được chọn (F1 dev −0,014); sau drift EM về 0, CBPE báo động vì mô hình ngừng cảnh báo |
| Học chủ động (bước 13) | "Bất định" tốt nhất sau drift (10% ngân sách: 77% khoảng cách), nhưng dev chọn "Ngẫu nhiên" (chỉ 15%): chiến lược tốt nhất phụ thuộc kiểu drift |
| SHAP (bước 14) | Margin illicit +5,8 → −6,4 sau drift; `size` lật dấu (Δφ −3,1); explanation shift AUC 0,97 (illicit) so với 0,64 (licit) |
| Optuna (bước 15) | XGB: +0,003 dev, giữ mặc định. RF: +0,005 (chủ yếu nhờ 289 cây thay vì 50), F1 test 0,821 → 0,828. Sau drift không cấu hình nào cứu được |
| Học chủ động thích nghi (bước 16) | Bộ giám sát không cần nhãn báo đúng 43–48 (9/9 lần), báo nhầm ở dev 2/9 lần. Đổi sang "Bất định" khi báo động: 10% ngân sách lấp 62% khoảng cách (so với 15% của chiến lược dev chọn). Trộn 80/20 ở 10%: PR-AUC sau drift 0,51 mà vẫn bắt 93% số gian lận của "Điểm cao nhất" |
| Conformal / ACI, mục tiêu recall 90% (bước 17) | Conformal tĩnh vỡ sau drift (recall 0,05). Mô hình tĩnh + ACI: recall sau drift 0,77 nhưng gắn cờ 29% giao dịch. Mô hình online + ACI: recall 0,91 với khoảng 10% cảnh báo |
| Khi nào huấn luyện lại (bước 18) | Mỗi step tốt nhất (PR-AUC sau drift 0,71); định kỳ 3 còn 0,51. Page-Hinkley trên log-loss báo đúng step 43, ADWIN trên lỗi 0/1 trễ 5–6 step. Một lần huấn luyện lại lúc phát hiện chưa đủ (0,55); thêm "dồn 5" thì đạt 0,71 với ít hơn 30% số lần. Kết hợp "Định kỳ 3 + CBPE dồn 5": 16 lần (46% của mỗi step), ngang mỗi step lúc ổn định, sau drift 0,63 (định kỳ 3: 0,51), CBPE không báo nhầm và báo đúng step 43 ở cả 5 seed |

#### Phần đồ thị (bước 19–23, 5 seed; bước 21, 22: 3 seed)

| Câu hỏi | Kết quả |
|---|---|
| Cấu trúc đồ thị (bước 19) | 0 cạnh nối hai step. Đồng loại cạnh 0,95–0,98 (do licit), nhưng đồng loại của illicit giảm 0,55 (train) → 0,41 (trước drift) → 0,26 (sau drift); 56–63% hàng xóm của illicit không có nhãn |
| GNN so với cây, inductive không rò rỉ (bước 20) | GNN tốt nhất là GraphSAGE có hướng: PR-AUC test 0,747 so với XGB 0,815 (dev thua 0,051, không được chọn). GCN 0,680, thua cả MLP 0,690. Chạy từng step riêng và cả khoảng lệch tối đa 5,7·10⁻⁷ |
| Đồ thị có thông tin không? (bước 20) | Có: xáo trộn cạnh làm GCN tụt 0,24, SAGE tụt 0,08. Nhưng XGB-Graph chỉ thêm +0,002 khi có đặc trưng aggregate, +0,017 khi bỏ chúng: các cột aggregate đã chứa phần lớn thông tin hàng xóm |
| Độ sâu và oversmoothing (bước 21) | GCN và SAGE tốt nhất ở 2 lớp, tụt ở 8 lớp (GCN 0,851 → 0,713). APPNP giữ nguyên tới K = 16; GPR-GNN tăng đều (0,879 → 0,899). Bộ lọc học được: γ₀ = 0,91, γ₂ = 0,34 > γ₁ = 0,17 (giữ đặc trưng của chính nút, hàng xóm 2 bước có ích hơn 1 bước) |
| GNN trong vòng online (bước 22) | Sau drift: XGB online 0,703; MLP online 0,147; GPR online 0,127; SAGE online 0,099. Thích nghi kiểu Matcha (không nhãn) không được chọn (dev −0,004; lr ≥ 0,02 phá mô hình), vì drift ở step 43 là concept drift chứ không phải dịch chuyển cấu trúc |
| Gộp hàng xóm theo lớp dự đoán (bước 23) | XGB + đặc trưng gộp ngoài fold: dev +0,0019 (dưới +0,005, không chọn); test 0,815 → 0,822 |
| DAPS + ACI, mục tiêu recall 90% (bước 23) | Dev chọn λ = 0 (không khuếch tán) cho cả XGB và SAGE: khuếch tán làm tăng cảnh báo mà giảm recall vì illicit nằm giữa licit. XGB online + ACI: recall sau drift 0,917 với 11,1% cảnh báo; SAGE online + ACI: 0,759 với 25% |

**Kết luận phần đồ thị.** Khi so sánh không rò rỉ, GNN thua cây trên Elliptic++ và không cứu được giai đoạn sau drift; các kỹ thuật dựa trên đồng loại
(GCN, DAPS) làm hại vì gian lận ngày càng nằm lẫn giữa giao dịch hợp pháp. Cách dùng đồ thị tốt nhất là đưa thông tin hàng xóm vào cây (XGB-Graph, gộp
theo lớp dự đoán); giải pháp cho drift vẫn là huấn luyện lại với nhãn mới (bước 9, 18) kèm ACI (bước 17).

#### Đánh giá vận hành (bước 24)

Tính trên **mọi** giao dịch, XGB online + ACI sau drift gắn cờ 23,5% (khoảng 1 000 cảnh báo mỗi step), không phải 11% như khi chỉ tính giao dịch có nhãn; precision 0,02–0,21. Chi phí (bỏ sót = 50 lần điều tra): mô hình tĩnh sau drift đắt hơn điều tra toàn bộ; mô hình online với ngưỡng chọn trên dev rẻ hơn ngưỡng 0,5 khoảng 68%. Bootstrap theo step rộng gấp 2–4 lần bootstrap theo giao dịch, nhưng lợi ích của huấn luyện lại sau drift (+0,64, CI 0,27–0,80) và khoảng cách XGB − GraphSAGE (+0,07, CI 0,03–0,13) vẫn có ý nghĩa

### Đối chiếu với các dự án và nghiên cứu liên quan

| Nguồn | Điểm chính | Dự án này |
|---|---|---|
| [git-disl/EllipticPlusPlus](https://github.com/git-disl/EllipticPlusPlus) (Elmougy & Liu, KDD 2023) | Bộ dữ liệu + notebook phân loại RF/XGB/LR/MLP/LSTM, một lần chạy, chia 1–34 / 35–49 | Tái hiện có 30 seed (bước 4), thêm dev 3 fold, chọn công thức trước khi xem test |
| Maganti (2026), [arXiv:2604.19514](https://arxiv.org/abs/2604.19514) | Dưới giao thức inductive không rò rỉ, mô hình bảng thắng GNN trên Elliptic; mọi mô hình sụp sau step 42 | Cùng kết luận về cú sụp ở step 43 (bước 5, 10) với mô hình bảng |
| Vassallo và cộng sự (2021), ASXGB, *SN Computer Science* | XGBoost thích nghi theo luồng để chống concept drift | Bước 9: cập nhật mô hình mỗi step (mở rộng / cửa sổ / decay), đo thêm độ trễ nhãn |
| Lorenz và cộng sự (2020), [arXiv:2005.14635](https://arxiv.org/abs/2005.14635) | Phát hiện bất thường không giám sát không đủ; học chủ động đạt mức có giám sát với 5% nhãn | Bước 11 cho kết quả tương tự với Isolation Forest; học chủ động là hướng mở (Chương 5) |
| Saerens 2002; Alexandari và cộng sự (ICML 2020), [kundajelab/labelshiftexperiments](https://github.com/kundajelab/labelshiftexperiments) | EM + hiệu chỉnh xác suất là cách mạnh để ước lượng và sửa label shift | **Bước 12 (mới)** |
| [NannyML](https://github.com/NannyML/nannyml), thuật toán CBPE | Ước lượng hiệu năng khi nhãn đến chậm, dựa trên xác suất đã hiệu chỉnh | **Bước 12 (mới)**: kiểm tra CBPE có phát hiện được concept drift không |
| Weber và cộng sự (2019), [arXiv:1908.02591](https://arxiv.org/abs/1908.02591) | Elliptic, chia 1–34 / 35–49: RF 0,788, RF + embedding GCN 0,796, GCN 0,628 (F1 illicit, một lần chạy) | Bước 20 tái hiện GCN với 5 seed, dừng sớm và ngưỡng trên dev |
| [GADBench](https://github.com/squareRoot3/GADBench) (Tang và cộng sự, NeurIPS 2023) | Cây cộng gộp hàng xóm mạnh nhất; trên Elliptic chia theo thời gian, GNN tốt nhất (GraphSAGE) 57,8 AUPRC so với RF 78,4 | XGB-Graph (bước 20) dùng đúng công thức x‖Ax‖A²x |
| BWGNN (ICML 2022), GHRN (WWW 2023), [GPR-GNN](https://github.com/jianhao2016/GPRGNN) (ICLR 2021), H2GCN (NeurIPS 2020), AGDN (2025) | Gian lận dồn năng lượng phổ lên tần số cao; đồ thị dị loại cần tách nút khỏi hàng xóm hoặc bộ lọc học được | GraphSAGE có hướng và GPR-GNN (bước 20–21); đo đồng loại theo step (bước 19) |
| Oversmoothing: Rusch, Bronstein & Mishra (2023); Chen và cộng sự (AAAI 2020); Wu và cộng sự (NeurIPS 2023); Roth & Liebig (2023). Khuếch tán: GRAND (ICML 2021), ADGNN (2025) | Định nghĩa và đo oversmoothing (năng lượng Dirichlet, MAD); khuếch tán là bộ lọc thông thấp | Bước 21: độ sâu, năng lượng Dirichlet, APPNP (γ cố định) so với GPR-GNN (γ học được) |
| Deprez và cộng sự (2024), [B-Deprez/AML_Network](https://github.com/B-Deprez/AML_Network); Inspection-L (Lo và cộng sự 2023) | GraphSAGE 0,639 AUC-PR (không có cây đối chứng); embedding GNN tự giám sát + RF đạt F1 0,828 (một lần chạy) | Bước 20 luôn có MLP và XGB làm đối chứng |
| [Matcha](https://github.com/baowenxuan/Matcha) (ICLR 2025), [GTrans](https://github.com/ChandlerBang/GTrans) (ICLR 2023) | Thích nghi lúc dự đoán, không cần nhãn, khi cấu trúc đồ thị thay đổi | Bước 22: bản rút gọn kiểu Matcha cho GPR-GNN, chọn tốc độ học trên dev |
| [DAPS](https://github.com/soroushzargar/DAPS) (ICML 2023), CF-GNN (NeurIPS 2023) | Conformal trên đồ thị, khuếch tán điểm theo giả định đồng loại | Bước 23: DAPS kết hợp ACI dưới drift (chưa có công trình nào làm) |
| GAGA (WWW 2023), PMP (ICLR 2024) | Gộp hàng xóm tách theo nhãn để chống dị loại | Bước 23: gộp theo **lớp dự đoán** ngoài fold, vì nút test không có hàng xóm có nhãn |

**Cảnh giác với số liệu bị thổi phồng.** Một số bài trên Elliptic báo F1 trên 0,9 cho GNN (ví dụ một bài tổng quan AML dẫn F1 = 98,2%), trong khi mọi nghiên cứu chia
theo thời gian chỉ đạt khoảng 0,6–0,8. Nguyên nhân thường gặp: chia ngẫu nhiên, chọn ngưỡng hoặc dừng sớm trên test, BatchNorm tính trên cả nút test, dùng nhãn ví
của Elliptic++ (suy ra từ nhãn giao dịch). Phần GNN của dự án tránh cả bốn: chia theo thời gian, mọi lựa chọn trên dev, không BatchNorm, không dùng dữ liệu ví;
bước 20 còn kiểm tra bằng code rằng dự đoán của mỗi step không phụ thuộc các step khác.

### Bảng LaTeX sinh tự động

Sau `python run_all.py`, chạy `python tools/make_tables.py` để ghi các bảng (booktabs) và `macros.tex` vào `report/generated/`
(thư mục này không nằm trong repo). Trong một tài liệu LaTeX, dùng `\input{generated/macros}` một lần, rồi `\input{generated/tab_step13}`... hoặc macro trong
câu văn (`\LatePrAucFull`, `\ShiftAucIllicit`...). Theo mô hình "paper tables generated from code" của showyourwork!: chạy lại quy trình là
báo cáo cập nhật, không chép số bằng tay. Có bảng cho bước 10, 12–23.
