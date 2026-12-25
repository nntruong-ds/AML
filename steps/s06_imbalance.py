# -*- coding: utf-8 -*-
"""Bước 6 — Xử lý lệch nhãn

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s06_imbalance.py``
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
# # Bước 6 — Xử lý lệch nhãn
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Vấn đề
# Dữ liệu bị **lệch nhãn** (class imbalance): giao dịch illicit ít hơn licit rất nhiều. Theo bước 1–2:
#
# | Giai đoạn | licit : illicit |
# |---|---|
# | Train (1–34) | khoảng 8 : 1 |
# | Test đầu (35–42) | khoảng 10 : 1 |
# | Test cuối (43–49) | khoảng **39 : 1** |
#
# Lệch nhãn gây ra hai vấn đề **khác nhau**, cần xử lý bằng hai nhóm kỹ thuật khác nhau:
#
# 1. **Khi huấn luyện:** mô hình có xu hướng "lười", ưu tiên lớp đa số, vì đoán licit hết đã đúng khoảng 89%. → Xử lý bằng **kỹ thuật cân bằng**: trọng số lớp, lấy mẫu lại, focal loss.
# 2. **Khi ra quyết định:** ngưỡng 0,5 mặc định không nhất thiết tối ưu khi hai lớp chênh lệch. → Xử lý bằng **chọn ngưỡng**.
#
# Bước 6 so sánh có hệ thống cả hai nhóm, trên hai mô hình mạnh nhất từ bước 4: **RF** (baseline) và **XGB**. Kết quả là một **"công thức"** (kỹ thuật + cách chọn ngưỡng) cho từng mô hình, dùng lại ở bước 8.
#
# ## Quy tắc chọn (đặt ra trước khi xem kết quả)
# - Mọi lựa chọn dựa trên **3 fold phát triển** (val 20–24, 25–29, 30–34). Test (35–49) chỉ dùng để báo cáo.
# - **Kỹ thuật cân bằng:** chỉ áp dụng nếu tăng PR-AUC trung bình 3 fold **ít nhất 0,005** so với "không xử lý". Ngưỡng 0,005 lớn hơn mức dao động thông thường giữa các seed; dưới mức đó, coi như không có cải thiện thật và giữ phương án đơn giản.
# - **Cách chọn ngưỡng:** đánh giá bằng **leave-one-fold-out** (chọn ngưỡng trên 2 fold, kiểm tra trên fold còn lại). Chỉ thay ngưỡng 0,5 nếu F1 tăng **ít nhất 0,005**.
# - Mỗi cấu hình chạy **5 seed**, báo cáo trung bình ± độ lệch chuẩn.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, warnings
from pathlib import Path
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
FOLDS = list(SPL['folds'])
SEEDS = U.seeds(5)
MIN_GAIN = 0.005
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}

# %% [markdown]
# ## 6.1 Các kỹ thuật cân bằng được thử
#
# | Kỹ thuật | Cách làm | Ưu điểm | Nhược điểm |
# |---|---|---|---|
# | **Không xử lý** | Huấn luyện trên dữ liệu gốc | Đơn giản, không bóp méo dữ liệu | Mô hình có thể bỏ qua lớp thiểu số |
# | **Trọng số lớp** | Lỗi trên mẫu illicit bị phạt nặng hơn (khoảng ×8). RF: `class_weight='balanced_subsample'`; XGB: `scale_pos_weight` = licit/illicit | Không thêm hay bớt dữ liệu | Có thể làm xác suất bị "thổi phồng", ngưỡng 0,5 không còn phù hợp |
# | **Undersampling** | Bỏ ngẫu nhiên giao dịch licit cho tới khi cân bằng 1:1 | Huấn luyện nhanh | **Vứt bỏ khoảng 87% dữ liệu licit**, mất thông tin |
# | **SMOTE** | Tạo giao dịch illicit "nhân tạo" bằng nội suy giữa các illicit gần nhau, tới khi cân bằng 1:1 | Không vứt dữ liệu, mẫu mới đa dạng hơn nhân bản | Mẫu nhân tạo có thể không thực tế; chỉ dùng được cho mô hình dạng bảng (không dùng cho đồ thị) |
# | **Focal loss** (chỉ XGB) | Hàm mất mát giảm trọng số mẫu "dễ" (đã đoán đúng chắc chắn), tập trung vào mẫu khó. Tham số γ (mức tập trung) và α (trọng số lớp dương) | Nhắm thẳng vào ca khó; dùng lại được cho GNN | Thêm 2 tham số cần chọn |
#
# Mọi kỹ thuật lấy mẫu lại chỉ áp dụng cho **tập train của từng fold**, không bao giờ cho val hay test. Trọng số lớp tính từ train của chính fold đó.
#
# Focal loss được cài cho XGB qua hàm mục tiêu tùy chỉnh (`U.focal_objective`). Kiểm tra đúng đắn: với γ = 0 và α = 0,5, gradient trùng với logloss thông thường tới sai số 1e-10. Lưới tham số: γ ∈ {1, 2}, α ∈ {0,25; 0,5; 0,75}, chọn bằng 3 fold.

# %%
FOCAL_GRID = [(1, 0.5), (2, 0.25), (2, 0.5), (2, 0.75)]
TECH = {'RF':  ['none', 'weight', 'under', 'smote'],
        'XGB': ['none', 'weight', 'under', 'smote'] + [f'focal_{g}_{a}' for g, a in FOCAL_GRID]}
TECH_VI = {'none': 'Không xử lý', 'weight': 'Trọng số lớp', 'under': 'Undersampling', 'smote': 'SMOTE'}
def tech_name(t):
    if t in TECH_VI: return TECH_VI[t]
    _, g, a = t.split('_'); return f'Focal (γ={g}, α={a})'

fit_predict = U.fit_predict   # mô hình + kỹ thuật dùng chung cho bước 6–11, xem elliptic_utils.make_model

# %% [markdown]
# ### Huấn luyện
# Với mỗi cách chia (3 fold + final), mỗi mô hình, mỗi kỹ thuật và 5 seed: huấn luyện rồi lưu xác suất dự đoán. Mọi phân tích phía sau (PR-AUC, ngưỡng) đều tính lại từ các xác suất này, không cần huấn luyện thêm. Thời gian chạy khoảng 15–20 phút.
#
# Tiền xử lý dùng `Preprocessor` của bước 3, **fit lại theo train của từng cách chia**.

# %%
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
import pickle
CACHE_FILE = OUT / 'step6_cache.pkl'          # lưu xác suất dự đoán để chạy lại notebook không phải huấn luyện lại
DEPS = U.DATA_DEPS                             # cache tự bỏ khi mã, dữ liệu hay thư viện đổi (xem U.cache_load)
cache, IDX = U.cache_load(CACHE_FILE, __file__, DEPS, default=lambda: ({}, {}))
t0 = time.time()
for sp, (trr, ter) in SPLITS.items():
    if sp in IDX: print(f'{sp}: dùng kết quả đã lưu'); continue
    Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, trr)]).transform(X).to_numpy()
    trm, tem = U.tabular_mask(nodes, trr), U.tabular_mask(nodes, ter); IDX[sp] = np.where(tem)[0]
    for model, techs in TECH.items():
        for tech in techs:
            if sp == 'final' and tech.startswith('focal'):   # focal: chỉ chạy trên test cho tham số được chọn (xem 6.2)
                continue
            for seed in SEEDS:
                cache[(sp, model, tech, seed)] = fit_predict(model, tech, Z[trm], y[trm], Z[tem], seed)
    print(f'{sp}: xong sau {time.time() - t0:.0f}s')
    U.cache_save(CACHE_FILE, (cache, IDX), __file__, DEPS)

# %% [markdown]
# ## 6.2 Kết quả trên 3 fold: kỹ thuật cân bằng nào giúp?
# Thước đo chính: **PR-AUC** (diện tích dưới đường precision–recall của lớp illicit). PR-AUC **không phụ thuộc ngưỡng**, nên tách riêng được câu hỏi "kỹ thuật cân bằng có giúp mô hình **xếp hạng** giao dịch tốt hơn không?" khỏi câu hỏi chọn ngưỡng ở mục 6.3.

# %%
def dev_pr_auc(model, tech, seed):
    return [U.evaluate(y[IDX[f]], cache[(f, model, tech, seed)])['pr_auc'] for f in FOLDS]

rows = []
for model, techs in TECH.items():
    for tech in techs:
        for seed in SEEDS:
            v = dev_pr_auc(model, tech, seed)
            rows.append({'model': model, 'tech': tech, 'seed': seed, **dict(zip(FOLDS, v)), 'mean': np.mean(v)})
dev = pd.DataFrame(rows)
dev_tab = dev.groupby(['model', 'tech'], sort=False).agg(**{f: (f, 'mean') for f in FOLDS}, **{'Trung bình 3 fold': ('mean', 'mean'), '± (giữa seed)': ('mean', 'std')})
dev_tab['so với Không xử lý'] = dev_tab['Trung bình 3 fold'] - dev_tab.groupby(level=0)['Trung bình 3 fold'].transform(lambda s: s.loc[(s.name, 'none')])
dev_tab.index = pd.MultiIndex.from_tuples([(m, tech_name(t)) for m, t in dev_tab.index], names=['Mô hình', 'Kỹ thuật'])
display(dev_tab.round(4))

# %%
# Chọn tham số focal tốt nhất trên 3 fold, rồi chạy nó trên test (final)
foc = dev[(dev.model == 'XGB') & dev.tech.str.startswith('focal')].groupby('tech')['mean'].mean()
BEST_FOCAL = foc.idxmax()
print('Focal được chọn theo 3 fold:', tech_name(BEST_FOCAL), f'(PR-AUC dev {foc.max():.4f})')
Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, SPLITS['final'][0])]).transform(X).to_numpy()
trm, tem = U.tabular_mask(nodes, SPLITS['final'][0]), U.tabular_mask(nodes, SPLITS['final'][1])
for seed in SEEDS:
    if ('final', 'XGB', BEST_FOCAL, seed) not in cache:
        cache[('final', 'XGB', BEST_FOCAL, seed)] = fit_predict('XGB', BEST_FOCAL, Z[trm], y[trm], Z[tem], seed)
U.cache_save(CACHE_FILE, (cache, IDX), __file__, DEPS)
CANDIDATES = {'RF': TECH['RF'], 'XGB': ['none', 'weight', 'under', 'smote', BEST_FOCAL]}

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=False)
for a, model in zip(ax, ['RF', 'XGB']):
    d = dev[dev.model == model].groupby('tech', sort=False)['mean'].agg(['mean', 'std']).loc[CANDIDATES[model]]
    base = d.loc['none', 'mean']
    colors = ['#c3c2b7' if t == 'none' else ('#2a78d6' if m - base >= MIN_GAIN else '#86b6ef') for t, m in zip(d.index, d['mean'])]
    a.bar(range(len(d)), d['mean'], yerr=d['std'], color=colors, capsize=3, width=0.65)
    a.axhline(base, color='#52514e', ls='--', lw=1); a.axhline(base + MIN_GAIN, color='#52514e', ls=':', lw=1)
    a.set_xticks(range(len(d))); a.set_xticklabels([tech_name(t).replace(' (', '\n(') for t in d.index], fontsize=8.5)
    lo = d['mean'].min() - 0.01; a.set_ylim(lo, d['mean'].max() + 0.008); a.grid(axis='y', alpha=0.25)
    a.set_title(f'{model}: PR-AUC trung bình 3 fold', loc='left')
ax[0].set_ylabel('PR-AUC (dev)')
plt.tight_layout(rect=(0, 0.07, 1, 1))
fig.text(0.01, 0.01, 'Nét đứt = Không xử lý · Nét chấm = mức cần vượt (+0,005) · Xanh đậm = vượt mức, được phép chọn · Thanh lỗi = ± độ lệch chuẩn giữa 5 seed', fontsize=8.5, color='#52514e')
plt.savefig(OUT / 'fig12_imbalance_dev.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 6.2
# **RF: không kỹ thuật nào vượt ngưỡng cải thiện 0,005**, nên RF giữ "Không xử lý".
# - SMOTE nhỉnh nhất (+0,0022), nhưng mức này chỉ bằng khoảng 1 độ lệch chuẩn giữa các seed (0,0018), chưa đủ để coi là cải thiện thật.
# - Trọng số lớp hơi kém hơn (−0,0017).
# - **Undersampling kém nhất (−0,0076)**: vứt bỏ khoảng 87% giao dịch licit làm mô hình mất thông tin về "giao dịch bình thường trông như thế nào".
#
# **XGB: SMOTE (+0,0086) và trọng số lớp (+0,0053) đều vượt ngưỡng; SMOTE tốt nhất nên được chọn.**
# - SMOTE tốt hơn ở cả 3 fold, không chỉ ở một fold.
# - Undersampling lại kém hơn (−0,0064), giống RF.
#
# **Focal loss không giúp XGB.**
# - Tổ hợp tốt nhất (γ=2, α=0,5) xấp xỉ "Không xử lý" (−0,0006).
# - Các tổ hợp khác kém hơn rõ, nhất là α=0,25 (−0,096). α là trọng số của lớp illicit; α=0,25 nghĩa là **giảm** trọng số lớp gian lận, đi ngược mục tiêu. Giá trị 0,25 mặc định trong bài báo gốc về focal loss được chọn cho bài toán nhận dạng ảnh, không áp dụng nguyên được ở đây.
# - Focal loss vẫn sẽ được thử lại cho GNN ở bước 8. Với GNN, SMOTE không dùng được (không thể "nội suy" ra nút mới có cạnh thật), nên chỉnh hàm mất mát là lựa chọn chính.
#
# **Ghi chú kỹ thuật:** XGB với tham số mặc định không lấy mẫu ngẫu nhiên, nên kết quả giống hệt nhau ở mọi seed (độ lệch chuẩn 0). Seed chỉ ảnh hưởng tới các kỹ thuật có yếu tố ngẫu nhiên (SMOTE, undersampling).
#
# **Nhận xét chung:** mức cải thiện tối đa chỉ khoảng 0,009 PR-AUC. Với tỉ lệ khoảng 8:1 ở train, mức lệch nhãn này chỉ ở mức vừa phải, và mô hình cây vốn đã xử lý tương đối tốt.

# %% [markdown]
# ## 6.3 Chọn ngưỡng
# Mô hình cho ra **xác suất illicit**. Ngưỡng quyết định xác suất bao nhiêu thì gắn cờ. Bốn cách chọn:
#
# | Cách | Mô tả |
# |---|---|
# | **0,5** | Mặc định |
# | **F1 từng fold** | Trên mỗi fold, tìm ngưỡng cho F1 cao nhất, rồi lấy trung bình |
# | **F1 gộp** | Gộp điểm dự đoán của các fold rồi tìm một ngưỡng cho F1 cao nhất |
# | **Precision ≥ 95%** | Ngưỡng thấp nhất (bắt được nhiều nhất) mà precision vẫn ≥ 95%. Mô phỏng yêu cầu thực tế: "trong số cảnh báo gửi cho điều tra viên, tối đa 5% là báo động giả" |
#
# **Đánh giá trung thực bằng leave-one-fold-out:** chọn ngưỡng trên 2 fold, đo F1 trên fold thứ 3, lặp 3 lần. Nếu chọn và đo trên cùng một fold, F1 luôn trông tốt một cách ảo. Cách này cũng mô phỏng đúng tình huống thật: ngưỡng chọn trên quá khứ, áp dụng cho một giai đoạn mới có tỉ lệ illicit khác.

# %%
choose_threshold, THR_METHODS = U.choose_threshold, U.THR_METHODS

rows = []
for model, techs in CANDIDATES.items():
    for tech in techs:
        for seed in SEEDS:
            for meth in THR_METHODS:
                f1s = []
                for hold in FOLDS:
                    oth = [f for f in FOLDS if f != hold]
                    t = choose_threshold(meth, [y[IDX[f]] for f in oth], [cache[(f, model, tech, seed)] for f in oth])
                    f1s.append(U.evaluate(y[IDX[hold]], cache[(hold, model, tech, seed)], t)['f1'])
                t_all = choose_threshold(meth, [y[IDX[f]] for f in FOLDS], [cache[(f, model, tech, seed)] for f in FOLDS])
                rows.append({'model': model, 'tech': tech, 'seed': seed, 'method': meth, 'lofo_f1': np.mean(f1s), 'threshold': t_all})
thr_df = pd.DataFrame(rows)
lofo = thr_df.groupby(['model', 'tech', 'method'], sort=False)[['lofo_f1', 'threshold']].mean().unstack('method')
lofo = lofo.reorder_levels([1, 0], axis=1)[[(m, c) for m in THR_METHODS for c in ['lofo_f1', 'threshold']]]
lofo.index = pd.MultiIndex.from_tuples([(m, tech_name(t)) for m, t in lofo.index], names=['Mô hình', 'Kỹ thuật'])
display(lofo.round(3))

# %% [markdown]
# **Bảng:** `lofo_f1` là F1 leave-one-fold-out (trung bình 5 seed); `threshold` là ngưỡng chọn khi dùng cả 3 fold (sẽ áp cho test).

# %% [markdown]
# ### Đọc kết quả 6.3
# **Với kỹ thuật đã chọn, ngưỡng 0,5 đã gần như tối ưu:**
# - RF + Không xử lý: ngưỡng 0,5 có F1 LOFO cao nhất (0,908). Các cách "tối ưu" ngưỡng đều **kém hơn** (0,898–0,903).
# - XGB + SMOTE: mọi cách chọn ngưỡng cho F1 LOFO 0,916–0,918, chênh lệch dưới 0,005. Theo quy tắc, giữ 0,5.
#
# **Trường hợp đáng chú ý: XGB không xử lý.** Ở ngưỡng 0,5, F1 LOFO chỉ 0,845. Hạ ngưỡng xuống khoảng 0,13–0,20 nâng F1 lên khoảng 0,906. Thoạt nhìn, tối ưu ngưỡng có vẻ giúp nhiều. Mục 6.4 sẽ cho thấy điều này **đánh lừa**: trên test, ngưỡng tối ưu lại nằm ở phía ngược lại.
#
# **Kỹ thuật cân bằng làm dịch chuyển ngưỡng tối ưu:**
# - RF + trọng số lớp: ngưỡng tối ưu giảm xuống khoảng 0,27–0,31.
# - XGB + trọng số lớp: ngưỡng tối ưu tăng lên khoảng 0,45–0,72.
# - Undersampling: ngưỡng tối ưu lên tới khoảng 0,7–0,96.
#
# Lý do: các kỹ thuật này làm thay đổi "mức tự tin" của xác suất dự đoán. Vì vậy **kỹ thuật và ngưỡng phải được chọn cùng nhau**; không thể dùng một ngưỡng cố định cho mọi kỹ thuật.

# %% [markdown]
# ## 6.4 Vì sao ngưỡng chọn trên val khó chuyển sang test? (chỉ để phân tích)
# Vẽ **F1 theo ngưỡng** trên từng fold val và trên test, cho XGB và RF. Đường test **chỉ dùng để giải thích**, không dùng để chọn gì. Đây là minh họa trực tiếp cho **label shift** đã thấy từ bước 1.

# %%
grid = U.THR_GRID
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
for a, (model, tech) in zip(ax, [('RF', 'none'), ('XGB', 'none')]):
    for f, col in zip(FOLDS, ['#b7d3f6', '#6da7ec', '#256abf']):
        yy, ss = y[IDX[f]], np.mean([cache[(f, model, tech, s)] for s in SEEDS], axis=0)
        rate = yy.mean() * 100
        a.plot(grid, [f1_score(yy, ss >= t, zero_division=0) for t in grid], color=col, lw=1.8, label=f'val {f} ({rate:.0f}% illicit)')
    yy, ss = y[IDX['final']], np.mean([cache[('final', model, tech, s)] for s in SEEDS], axis=0)
    curve = [f1_score(yy, ss >= t, zero_division=0) for t in grid]
    a.plot(grid, curve, color='#eb6834', lw=2.4, label=f'test 35–49 ({yy.mean() * 100:.0f}% illicit)')
    a.axvline(grid[int(np.argmax(curve))], color='#eb6834', ls=':', lw=1)
    a.set_title(f'{model} ({tech_name(tech)}): F1 theo ngưỡng', loc='left'); a.set_xlabel('Ngưỡng'); a.grid(alpha=0.25)
ax[0].set_ylabel('F1 lớp illicit'); ax[0].legend(frameon=False, fontsize=8, loc='lower center')
plt.tight_layout(); plt.savefig(OUT / 'fig13_threshold_shift.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 6.4
# **Đây là phát hiện quan trọng nhất của bước 6.**
#
# - Trên các fold val (13–24% illicit), F1 đạt đỉnh ở **ngưỡng thấp**: RF khoảng 0,3–0,5; XGB khoảng 0,1–0,2.
# - Trên test (khoảng 7% illicit), đỉnh **dịch hẳn sang phải**: RF khoảng 0,54; **XGB khoảng 0,88**.
#
# **Giải thích:** khi gian lận hiếm hơn, mỗi ngưỡng thấp tạo ra nhiều báo động giả hơn so với số ca gian lận thật bắt được, nên precision tụt. Ngưỡng tối ưu vì thế phải tăng lên. Đây chính là **label shift** đã thấy ở bước 1, giờ thể hiện trực tiếp lên quyết định của mô hình.
#
# **Hệ quả:**
# 1. Mọi ngưỡng "tối ưu" chọn trên val đều **thấp hơn mức nên dùng cho test**, kéo precision xuống. Ví dụ ở phụ lục: XGB không xử lý với ngưỡng tối ưu trên val chỉ đạt F1 test khoảng 0,70–0,74, trong khi ngưỡng 0,5 đạt 0,794.
# 2. Leave-one-fold-out **không phát hiện được** vấn đề này, vì cả 3 fold đều có tỉ lệ illicit cao hơn test. Đây là giới hạn cố hữu của dữ liệu (không có đoạn quá khứ nào giống test), cần ghi vào báo cáo.
# 3. **Bài học triển khai:** ngưỡng phải được **hiệu chỉnh lại khi tỉ lệ gian lận thay đổi**, ví dụ dùng nhãn của các step gần nhất. Đây sẽ là một nội dung của bước 9 (giao thức online).

# %% [markdown]
# ## 6.5 Chốt công thức cho từng mô hình
# Áp dụng **đúng quy tắc đã đặt ở đầu notebook**, bằng code, không chỉnh tay:
#
# 1. Kỹ thuật = kỹ thuật có PR-AUC dev cao nhất, **nếu** cao hơn "Không xử lý" ít nhất 0,005; nếu không thì giữ "Không xử lý".
# 2. Với kỹ thuật đã chọn: cách chọn ngưỡng = cách có F1 leave-one-fold-out cao nhất, **nếu** cao hơn ngưỡng 0,5 ít nhất 0,005; nếu không thì giữ 0,5.

# %%
RECIPE = {}
for model, techs in CANDIDATES.items():
    m = dev[dev.model == model].groupby('tech')['mean'].mean().loc[techs]
    tech = m.idxmax() if m.max() - m['none'] >= MIN_GAIN else 'none'
    l = thr_df[(thr_df.model == model) & (thr_df.tech == tech)].groupby('method')['lofo_f1'].mean()
    meth = l.idxmax() if l.max() - l['0,5'] >= MIN_GAIN else '0,5'
    thr_seed = thr_df[(thr_df.model == model) & (thr_df.tech == tech) & (thr_df.method == meth)].set_index('seed')['threshold']
    RECIPE[model] = {'technique': tech, 'technique_vi': tech_name(tech), 'threshold_method': meth,
                     'threshold_mean': round(float(thr_seed.mean()), 3), 'dev_pr_auc': round(float(m[tech]), 4),
                     'dev_pr_auc_none': round(float(m['none']), 4), 'lofo_f1': round(float(l[meth]), 4), 'lofo_f1_at_0.5': round(float(l['0,5']), 4),
                     'thresholds_by_seed': {int(k): float(v) for k, v in thr_seed.items()}}
(OUT / 'step6_recipe.json').write_text(json.dumps(RECIPE, indent=1, ensure_ascii=False))
display(pd.DataFrame(RECIPE).T.drop(columns=['thresholds_by_seed', 'technique']))

# %% [markdown]
# ## 6.6 Kết quả trên test (35–49): baseline so với công thức đã chọn
# - **Baseline** = cấu hình của bài báo: không xử lý, ngưỡng 0,5.
# - **Công thức** = lựa chọn ở mục 6.5.

# %%
def test_eval(model, tech, method):
    rows = []
    for seed in SEEDS:
        t = 0.5 if method == '0,5' else thr_df[(thr_df.model == model) & (thr_df.tech == tech) & (thr_df.method == method) & (thr_df.seed == seed)].threshold.iloc[0]
        s = cache[('final', model, tech, seed)]; idx = IDX['final']
        for per, (a, b) in PERIODS.items():
            mm = (st[idx] >= a) & (st[idx] <= b)
            rows.append({'period': per, 'seed': seed, **U.evaluate(y[idx][mm], s[mm], t)})
    return pd.DataFrame(rows)

MET = ['precision', 'recall', 'f1', 'pr_auc', 'mcc']
fmt = lambda g: pd.Series({c: f'{g[c].mean():.3f} ± {g[c].std():.3f}' for c in MET})
blocks = {}
for model, r in RECIPE.items():
    blocks[(model, 'Baseline (bài báo)')] = test_eval(model, 'none', '0,5')
    blocks[(model, f"Công thức: {r['technique_vi']} + ngưỡng {r['threshold_method']}")] = test_eval(model, r['technique'], r['threshold_method'])
final_tab = pd.concat({k: v.groupby('period', sort=False).apply(fmt) for k, v in blocks.items()})
final_tab.index.names = ['Mô hình', 'Cấu hình', 'Giai đoạn']
pd.concat(blocks).to_csv(OUT / 'step6_test_results.csv')
display(final_tab)

# %% [markdown]
# ### Đọc kết quả 6.6
# - **RF:** công thức trùng với baseline (không xử lý, ngưỡng 0,5), nên kết quả y hệt: F1 0,820 ± 0,003.
# - **XGB: SMOTE nâng F1 test từ 0,794 lên 0,814 (+0,020).**
#   - Cải thiện chủ yếu nhờ **precision** (0,870 lên 0,922), recall gần như giữ nguyên (khoảng 0,73). SMOTE giúp XGB bớt báo động giả.
#   - PR-AUC cũng tăng (0,805 lên 0,814), khớp với cải thiện đã thấy trên 3 fold. Lựa chọn dựa trên dev đã chuyển sang test đúng hướng.
# - **Test đầu (35–42):** cả hai mô hình đạt F1 khoảng 0,91.
# - **Test cuối (43–49): vẫn thất bại** (F1 khoảng 0,03–0,04), đúng như bước 5 dự đoán. Xử lý lệch nhãn chỉ thay đổi cách mô hình cân bằng giữa hai lớp; nó không giúp được khi gian lận đã đổi kiểu (concept drift).
#
# **Kiểm tra quy tắc chọn (phụ lục):** công thức chọn bằng 3 fold đạt gần như **bằng tổ hợp tốt nhất có thể trên test** (RF 0,820 = 0,820; XGB 0,814 so với 0,815). Quy tắc hoạt động tốt và không bỏ sót lựa chọn nào tốt hơn hẳn. Phụ lục cũng cho thấy hai "bẫy" mà quy tắc tránh được:
# - **Undersampling + ngưỡng 0,5:** F1 test tụt mạnh (RF 0,554; XGB 0,630).
# - **XGB không xử lý + ngưỡng tối ưu trên val:** F1 test chỉ khoảng 0,70–0,74.

# %% [markdown]
# ## Phụ lục — Mọi tổ hợp trên test (chỉ để minh bạch, không dùng để chọn)
# Bảng dưới cho F1 trên toàn bộ test của mọi tổ hợp (kỹ thuật × cách chọn ngưỡng). Mục đích: cho thấy quy tắc chọn bằng 3 fold có dẫn tới lựa chọn gần tốt nhất trên test hay không, và kiểm tra có tổ hợp nào tốt hơn hẳn mà quy tắc bỏ lỡ.

# %%
app = []
for model, techs in CANDIDATES.items():
    for tech in techs:
        for meth in THR_METHODS:
            r = test_eval(model, tech, meth); full = r[r.period == 'Test (35–49)']
            app.append({'Mô hình': model, 'Kỹ thuật': tech_name(tech), 'Ngưỡng': meth, 'F1 test': full.f1.mean(),
                        'F1 test đầu': r[r.period == 'Test đầu (35–42)'].f1.mean(), 'F1 test cuối': r[r.period == 'Test cuối (43–49)'].f1.mean(),
                        'Là công thức?': (tech == RECIPE[model]['technique'] and meth == RECIPE[model]['threshold_method'])})
app = pd.DataFrame(app)
for model in CANDIDATES:
    a = app[app['Mô hình'] == model]
    print(f"{model}: công thức đạt F1 {a[a['Là công thức?']]['F1 test'].iloc[0]:.3f}; tổ hợp tốt nhất trên test (nhìn đáp án) đạt {a['F1 test'].max():.3f}")
display(app.pivot_table(index=['Mô hình', 'Kỹ thuật'], columns='Ngưỡng', values='F1 test', sort=False)[THR_METHODS].round(3))

# %% [markdown]
# ## Tổng kết bước 6
# | Câu hỏi | Kết luận |
# |---|---|
# | Kỹ thuật cân bằng có giúp không? | **Ít.** Cải thiện tối đa khoảng 0,009 PR-AUC (dev). Chỉ XGB được lợi rõ (SMOTE) |
# | Kỹ thuật nào nên tránh? | **Undersampling**: kém ở cả hai mô hình. **Focal loss** với α thấp: làm hỏng mô hình |
# | Có nên tối ưu ngưỡng? | **Không, ở giao thức tĩnh.** Ngưỡng chọn trên val bị lệch do label shift (test ít gian lận hơn); ngưỡng 0,5 an toàn hơn |
# | Có cứu được test cuối (43–49)? | **Không.** Đúng như bước 5 dự đoán: đây là concept drift, không phải vấn đề lệch nhãn |
#
# **Công thức chốt** (lưu ở `outputs/step6_recipe.json`, dùng lại ở bước 8):
#
# | Mô hình | Kỹ thuật | Ngưỡng | F1 test (35–49) | So với baseline |
# |---|---|---|---|---|
# | RF | Không xử lý | 0,5 | 0,820 ± 0,003 | = |
# | XGB | **SMOTE** | 0,5 | **0,814 ± 0,003** | **+0,020** |
#
# **Mang sang các bước sau:**
# 1. **Bước 7 (chọn đặc trưng):** dùng công thức trên khi đánh giá các bộ đặc trưng.
# 2. **Bước 8 (mô hình + ensemble):** áp **cùng quy tắc chọn** cho LR và MLP. Với GNN/ADGNN, SMOTE không dùng được, nên thử trọng số lớp trong hàm mất mát và focal loss (đã có sẵn `U.focal_objective` và các hàm chọn ngưỡng trong `elliptic_utils.py`).
# 3. **Bước 9 (online):** thêm **hiệu chỉnh lại ngưỡng** theo các step gần nhất, vì mục 6.4 cho thấy ngưỡng tối ưu thay đổi theo tỉ lệ gian lận.
#
# **Ghi chú:** notebook này thay cho phần "cấu hình B, C" trong notebook gộp `Step6_8_Tabular_Models.ipynb` trước đó. Notebook cũ dùng chung "trọng số lớp + ngưỡng F1" cho mọi mô hình; ở đây kỹ thuật và ngưỡng được chọn riêng cho từng mô hình theo quy tắc rõ ràng, và kết quả cho thấy cách cũ không phải lựa chọn tốt cho RF.
