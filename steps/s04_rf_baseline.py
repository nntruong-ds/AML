# -*- coding: utf-8 -*-
"""Bước 4 — Baseline Random Forest

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s04_rf_baseline.py``
(hoặc ``python run_all.py`` để chạy cả quy trình). Đầu ra ghi vào ``outputs/``.
"""
# %%
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import matplotlib
matplotlib.use('Agg')
import elliptic_utils as U
from elliptic_utils import show as display


# %% [markdown]
# # Bước 4 — Baseline Random Forest
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ kết hợp mô hình đồ thị (ADGNN)
#
# Bước này có hai mục tiêu:
#
# 1. **Tái hiện đúng kết quả RF của bài báo** (Bảng 7: P 0,975 / R 0,719 / F1 0,828) để chắc pipeline dữ liệu đúng. Đồng thời kiểm tra xem 17 feature augmented có thực sự giúp RF như bài báo nói không.
# 2. **Đặt mốc baseline trong khung đánh giá của mình**: 3 fold kiểm định, test tĩnh, tách test đầu / test cuối, và từng step. Mọi cải tiến ở các bước 6–9 sẽ được so với mốc này.
#
# **Cấu hình RF giữ nguyên như bài báo:** `RandomForestClassifier(n_estimators=50)`, tham số mặc định, ngưỡng 0,5. Bài báo **không cố định seed**, nên kết quả thay đổi theo mỗi lần chạy. Ở đây mỗi cấu hình được chạy **nhiều seed** và báo cáo trung bình ± độ lệch chuẩn.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, time
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
pd.set_option('display.width', 200)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
COL = {'licit': '#2a78d6', 'illicit': '#eb6834', 'unknown': '#c3c2b7'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); steps = nodes.step.to_numpy()
ORIG = groups['local'] + groups['aggregate']; AUG = groups['augmented']
METRICS = ['precision', 'recall', 'f1', 'pr_auc', 'mcc', 'micro_f1']

def rf(seed):
    return RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)

def summarize(rows, cols=METRICS):
    d = pd.DataFrame(rows)[cols]
    return d.mean().round(3).astype(str) + ' ± ' + d.std().round(3).astype(str)

# %% [markdown]
# ## 4.1 Tái hiện đúng giao thức bài báo
# Làm đúng như notebook gốc trên GitHub:
#
# - Bỏ dòng thiếu feature và giao dịch unknown, còn 46.045 giao dịch.
# - MinMax 17 feature augmented, fit trên **toàn bộ** dữ liệu.
# - Train step 1–34, test step 35–49, không dùng `Time step` làm feature.
#
# Chạy **30 seed** cho hai bộ feature:
#
# - **EC**: 165 feature gốc của Elliptic.
# - **TX**: 165 + 17 augmented của Elliptic++.

# %%
ok = ~nodes.aug_missing.to_numpy()
P = X[ok].copy(); P[AUG] = MinMaxScaler().fit_transform(P[AUG])        # như bài báo: fit trên toàn bộ
yy, ss = y[ok], steps[ok]; lab = yy >= 0
tr, te = lab & (ss <= 34), lab & (ss >= 35)
print('Train:', tr.sum(), '| Test:', te.sum(), '| illicit ở test:', int(yy[te].sum()))

N_SEEDS = len(U.seeds(30))
repro = {}
for name, cols in {'EC (165 feature gốc)': ORIG, 'TX (182 = 165 + 17 augmented)': ORIG + AUG}.items():
    rows = []
    for seed in range(N_SEEDS):
        m = rf(seed).fit(P.loc[tr, cols].values, yy[tr])
        rows.append(U.evaluate(yy[te], m.predict_proba(P.loc[te, cols].values)[:, 1]))
    repro[name] = pd.DataFrame(rows)

paper = pd.DataFrame({'precision': [0.940, 0.975], 'recall': [0.724, 0.719], 'f1': [0.818, 0.828]},
                     index=['EC (165 feature gốc)', 'TX (182 = 165 + 17 augmented)'])
cmp = pd.concat({'Bài báo (1 lần chạy)': paper,
                 f'Tái hiện — trung bình {N_SEEDS} seed': pd.DataFrame({k: v[['precision', 'recall', 'f1']].mean() for k, v in repro.items()}).T.round(3),
                 'Tái hiện — độ lệch chuẩn': pd.DataFrame({k: v[['precision', 'recall', 'f1']].std() for k, v in repro.items()}).T.round(3),
                 'Tái hiện — khoảng [min, max]': pd.DataFrame({k: v[['precision', 'recall', 'f1']].agg(lambda s: f'[{s.min():.3f}, {s.max():.3f}]') for k, v in repro.items()}).T}, axis=1)
display(cmp)

# %%
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, met in zip(ax, ['precision', 'recall', 'f1']):
    data = [repro[k][met] for k in repro]
    a.boxplot(data, widths=0.5, medianprops={'color': '#0b0b0b'}, patch_artist=True,
              boxprops={'facecolor': '#cde2fb', 'edgecolor': '#2a78d6'})
    for i, k in enumerate(repro, start=1):
        a.scatter(i, paper.loc[k, met], marker='*', s=140, color=COL['illicit'], zorder=3, label='Bài báo' if i == 1 else None)
    a.set_xticks([1, 2]); a.set_xticklabels(['EC', 'TX']); a.set_title(met, loc='left'); a.grid(axis='y', alpha=0.25)
ax[0].legend(frameon=False, loc='lower left')
plt.suptitle(f'Phân bố kết quả RF qua {N_SEEDS} seed (hộp) so với số bài báo công bố (sao)', x=0.01, ha='left', fontsize=10.5)
plt.tight_layout(); plt.savefig(OUT / 'fig5_rf_reproduction.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Đọc kết quả, đây là phát hiện quan trọng:**
#
# - **Recall và F1 khớp với bài báo**: recall khoảng 0,72, F1 khoảng 0,82. Pipeline dữ liệu đúng.
# - **RF trên EC khớp gần như tuyệt đối** với bài báo (P 0,940 / R 0,724 / F1 0,818).
# - **RF trên TX thì không đạt precision 0,975 như bài báo.** Trung bình 30 seed chỉ khoảng 0,946, và **không seed nào đạt 0,975** (giá trị cao nhất khoảng 0,965).
# - **17 feature augmented gần như không giúp RF.** Trung bình 30 seed của EC và TX gần như trùng nhau (precision 0,944 so với 0,946; F1 đều 0,819). Chênh lệch nhỏ hơn nhiều so với mức dao động giữa các seed (độ lệch chuẩn khoảng 0,01).
#
# **Diễn giải:** bài báo chạy **một lần, không cố định seed**, và báo cáo mức cải thiện EC → TX của RF là 3,5 điểm precision. Với 30 seed, mức cải thiện đó **không tái hiện được một cách ổn định**: phần lớn nằm trong biên độ ngẫu nhiên. Nhiều khả năng con số 0,975 là một lần chạy may mắn.
#
# **Ý nghĩa cho dự án:**
#
# 1. Đây là lý do mọi thí nghiệm của mình phải **chạy nhiều seed và báo cáo ± độ lệch**. Đây cũng là một đóng góp phương pháp có thể nêu trong báo cáo.
# 2. Khi so sánh với bài báo, nên so với **mức tái hiện (khoảng 0,95 / 0,72 / 0,82)**, không so với 0,975. Nếu không, mọi mô hình mới đều trông kém hơn một cách oan uổng.
# 3. 17 feature augmented có thể vẫn hữu ích cho **mô hình không phải cây** (bước 3 cho thấy LR được lợi khi xử lý đúng). Bước 7 sẽ kiểm tra lại.

# %% [markdown]
# ## 4.2 RF baseline trong khung đánh giá của mình
# Cùng một RF, giờ chạy với:
#
# - Cách chia của bước 2: 3 fold kiểm định và test tĩnh (train 1–34 → test 35–49).
# - Tiền xử lý của bước 3. RF không bị ảnh hưởng bởi log hay MinMax, nên kết quả test tĩnh phải **khớp** với mục 4.1. Đây là một phép kiểm tra chéo.
# - Chấm điểm trên tập nút `in_tabular` (nút có nhãn, đủ feature).
# - **10 seed** mỗi cấu hình.
#
# ### a) Kiểm định 3 fold (giao thức phát triển)

# %%
N = len(U.seeds(10))
fold_rows = []
for k, f in SPL['folds'].items():
    pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, f['train'])]); Z = pp.transform(X)
    trm, vam = U.tabular_mask(nodes, f['train']), U.tabular_mask(nodes, f['val'])
    for seed in range(N):
        m = rf(seed).fit(Z.values[trm], y[trm])
        fold_rows.append({'fold': k, 'seed': seed, **U.evaluate(y[vam], m.predict_proba(Z.values[vam])[:, 1])})
fold_df = pd.DataFrame(fold_rows)
fold_tab = fold_df.groupby('fold')[METRICS].mean().round(3)
fold_tab.loc['Trung bình 3 fold'] = fold_df.groupby('fold')[METRICS].mean().mean().round(3)
display(fold_tab)

# %% [markdown]
# **Đọc kết quả:** đây là **mốc phát triển**. Các bước 6–8 sẽ so cải tiến bằng trung bình 3 fold này, chủ yếu theo **PR-AUC** (không phụ thuộc ngưỡng) và **F1** (ở ngưỡng đã chọn). Kết quả thay đổi khá nhiều giữa các fold, nên dùng một fold duy nhất để chọn mô hình sẽ không đáng tin.

# %% [markdown]
# ### b) Test tĩnh (train 1–34 → test 35–49)

# %%
pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, SPL['final']['train'])]); Z = pp.transform(X)
trm, tem = U.tabular_mask(nodes, SPL['final']['train']), U.tabular_mask(nodes, SPL['final']['test'])
early, late = U.steps_mask(nodes, SPL['test_periods']['test_early']), U.steps_mask(nodes, SPL['test_periods']['test_late'])

scores, rows, step_rows = [], [], []
for seed in range(N):
    m = rf(seed).fit(Z.values[trm], y[trm]); s = np.full(len(X), np.nan); s[tem] = m.predict_proba(Z.values[tem])[:, 1]
    scores.append(s)
    for period, pm in {'Test (35–49)': tem, 'Test đầu (35–42)': tem & early, 'Test cuối (43–49)': tem & late}.items():
        rows.append({'period': period, 'seed': seed, **U.evaluate(y[pm], s[pm])})
    st = U.evaluate_by_step(steps[tem], y[tem], s[tem]); st['seed'] = seed; step_rows.append(st)
static = pd.DataFrame(rows)
static_tab = static.groupby('period', sort=False)[['n', 'illicit'] + METRICS].agg(lambda c: f'{c.mean():.3f} ± {c.std():.3f}' if c.name in METRICS else int(c.iloc[0]))
display(static_tab)

# %% [markdown]
# **Đọc kết quả:**
#
# - **Test tĩnh toàn phần khớp với mục 4.1**: P khoảng 0,95, R khoảng 0,72, F1 khoảng 0,82. Tiền xử lý mới và cách chia mới không làm sai lệch gì so với cách làm của bài báo.
# - **Khác biệt giữa test đầu và test cuối rất lớn.**
#   - Step 35–42: RF rất tốt (F1 khoảng 0,91, PR-AUC khoảng 0,91).
#   - Step 43–49: RF **gần như mất khả năng phát hiện** (recall khoảng 0,02, F1 khoảng 0,03).
#   - PR-AUC ở test cuối chỉ khoảng 0,04, trong khi một mô hình đoán ngẫu nhiên đạt khoảng 0,026 (bằng tỉ lệ illicit). Nghĩa là RF ở cuối kỳ **chỉ nhỉnh hơn đoán bừa một chút**.
#   - Đây chính là drift đã thấy ở bước 1: gian lận cuối kỳ vừa ít hơn vừa "trông giống licit" hơn.
# - Con số tổng hợp của bài báo (F1 khoảng 0,82) **che giấu** sự sụp đổ này. Phần lớn illicit nằm ở test đầu, nên kéo trung bình lên.

# %% [markdown]
# ### c) Theo từng step

# %%
by_step = pd.concat(step_rows).reset_index(names='step').groupby('step')[['illicit', 'precision', 'recall', 'f1', 'pr_auc']].mean()
fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw={'height_ratios': [1.4, 1]})
a0.plot(by_step.index, by_step.recall, color='#2a78d6', lw=2, marker='o', ms=4, label='Recall')
a0.plot(by_step.index, by_step.f1, color='#1baf7a', lw=2, marker='s', ms=4, label='F1')
a0.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.3, lw=0); a0.text(46, 1.02, 'test cuối', ha='center', color='#52514e', fontsize=9)
a0.set_ylim(-0.03, 1.08); a0.set_ylabel('Giá trị (trung bình 10 seed)'); a0.legend(frameon=False, ncol=2, loc='lower left'); a0.grid(alpha=0.25)
a0.set_title('RF baseline theo từng step ở tập test', loc='left')
a1.bar(by_step.index, by_step.illicit, color=COL['illicit'], width=0.7)
for x, v in by_step.illicit.items(): a1.text(x, v, int(v), ha='center', va='bottom', fontsize=8, color='#52514e')
a1.set_ylabel('Số GD illicit'); a1.set_xlabel('Time step'); a1.grid(axis='y', alpha=0.25)
plt.tight_layout(); plt.savefig(OUT / 'fig6_rf_by_step.png', bbox_inches='tight'); plt.close('all')
display(by_step.round(3).T)

# %% [markdown]
# **Đọc kết quả:** từ step 43 trở đi, recall của RF gần như bằng 0 (trừ step 46, chỉ có 2 giao dịch illicit). Hầu hết giao dịch illicit cuối kỳ bị bỏ sót, dù ở step 35–42 RF bắt được 64–99%.
#
# Cần đọc kèm hàng "Số GD illicit": step 45, 46 chỉ có 5 và 2 giao dịch illicit, nên chỉ số ở đó rất nhiễu. Nhưng step 43, 44, 47, 48, 49 có 22–56 giao dịch mà recall vẫn gần 0, nên đây là **sụp đổ thật**, không phải do mẫu nhỏ.
#
# Đây là mục tiêu chính cho các bước sau: **bước 9 (thích nghi drift, giao thức online)** và **bước 11 (xử lý ca HARD)**.

# %% [markdown]
# ## 4.3 Lưu dự đoán baseline
# Lưu xác suất illicit của RF (trung bình 10 seed) trên tập test, để dùng ở bước 10 (so sánh mô hình) và bước 11 (phân tích EASY/HARD/AVERAGE).

# %%
S = np.vstack(scores)
pred = nodes.loc[tem, ['node_idx', 'txId', 'step', 'y']].copy()
pred['rf_score_mean'] = S[:, tem].mean(axis=0)
pred['rf_score_std'] = S[:, tem].std(axis=0)
pred['rf_correct_seeds'] = ((S[:, tem] >= 0.5).astype(int) == y[tem]).sum(axis=0)   # số seed dự đoán đúng (0–10)
pred.to_parquet(OUT / 'preds_rf_baseline.parquet', index=False)
fold_df.to_csv(OUT / 'rf_baseline_folds.csv', index=False); static.to_csv(OUT / 'rf_baseline_static.csv', index=False)
print(pred.shape); display(pred.head())

# %% [markdown]
# ## Tổng kết bước 4
#
# | Hạng mục | Kết quả |
# |---|---|
# | Tái hiện bài báo (30 seed) | Recall và F1 **khớp**. Precision của TX chỉ khoảng 0,95, **không đạt 0,975** ở seed nào |
# | Đóng góp của 17 feature augmented cho RF | **Không đáng kể**, nằm trong biên độ dao động giữa các seed |
# | Mốc phát triển | Trung bình 3 fold (bảng ở mục 4.2a), dùng để so cải tiến ở bước 6–8 |
# | Mốc test tĩnh | Toàn phần khoảng 0,95 / 0,72 / 0,82. Test đầu F1 khoảng 0,91; **test cuối F1 khoảng 0,03** (PR-AUC chỉ nhỉnh hơn đoán ngẫu nhiên) |
# | Dự đoán đã lưu | `outputs/preds_rf_baseline.parquet` |
#
# **Ba điều mang sang các bước sau:**
#
# 1. **Luôn chạy nhiều seed** và báo cáo ± độ lệch chuẩn. So với bài báo bằng **mức tái hiện**, không bằng con số 0,975.
# 2. **Luôn tách test đầu và test cuối.** Con số tổng che giấu sự sụp đổ ở step 43–49.
# 3. RF dùng ngưỡng 0,5 mặc định và chưa xử lý lệch nhãn. **Bước 5 (phát hiện drift)** sẽ xác nhận nguyên nhân của sự sụp đổ, rồi **bước 6** xử lý lệch nhãn bằng trọng số lớp và chọn ngưỡng.
