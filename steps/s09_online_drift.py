# -*- coding: utf-8 -*-
"""Bước 9 — Thích nghi drift (giao thức online)

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s09_online_drift.py``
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
# # Bước 9 — Thích nghi drift (giao thức online)
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Vấn đề
# Bước 5 kết luận: mô hình sụp ở step 43–49 vì **concept drift**. Gian lận đổi sang kiểu mới, trông giống giao dịch hợp pháp. Bước 6–8 cho thấy không tinh chỉnh nào trên một mô hình huấn luyện **một lần** cứu được giai đoạn này.
#
# Cách khắc phục tự nhiên: **cập nhật mô hình khi có nhãn mới**, giống một hệ thống thật. Mỗi kỳ, điều tra viên xác minh các giao dịch, nhãn được đưa vào, mô hình được huấn luyện lại.
#
# ## Giao thức online
# Với mỗi step t (theo thứ tự thời gian):
# 1. Mô hình được huấn luyện trên các step **đã có nhãn tại thời điểm t**.
# 2. Dự đoán toàn bộ giao dịch của step t.
# 3. Sau đó nhãn của step t mới được "mở" và dùng cho các lần huấn luyện sau.
#
# **Độ trễ nhãn (d):** điều tra cần thời gian. Với d = 1, nhãn của step t−1 đã có khi dự đoán step t (giả định lạc quan nhất, như phiên bản rút gọn trước đây). Với d = 3, chỉ có nhãn tới step t−3. Bước này thử d = 1, 3, 5.
#
# **Quan trọng:** giao thức online dùng nhãn của các step test trước đó, nên **không so trực tiếp được** với giao thức tĩnh (bước 4–8). Hai kết quả được báo cáo riêng và trả lời hai câu hỏi khác nhau:
# - Tĩnh: "một mô hình huấn luyện một lần dùng được bao lâu?"
# - Online: "nếu cập nhật liên tục thì có theo kịp gian lận mới không?"
#
# ## Thiết kế
# - **Mô hình chính:** XGB (SMOTE), mô hình được chọn ở bước 8. **RF** chạy với cấu hình mặc định để đối chiếu.
# - **Chạy liên tục từ step 15 tới 49**, như một hệ thống vận hành suốt thời gian đó:
#   - **Step 20–34 = giai đoạn phát triển:** dùng để chọn cấu hình.
#   - **Step 35–49 = test:** chỉ báo cáo.
# - **Quy tắc chọn (giống các bước trước):** mặc định là *cửa sổ mở rộng + ngưỡng 0,5*. Chỉ đổi nếu cải thiện ≥ 0,005 trên giai đoạn phát triển.
# - **5 seed** cho mỗi cấu hình, như các bước 6–8, dù phải huấn luyện lại ở mỗi step (35 lần huấn luyện mỗi cấu hình mỗi seed). Phiên bản trước chỉ dùng 2 seed để tiết kiệm thời gian, khiến kết quả online kém tin cậy hơn phần còn lại.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
SEEDS = U.seeds(5); MIN_GAIN = 0.005
START, DEV, TEST = 15, (20, 34), (35, 49)
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
STEP_IDX = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(1, 50)}

# %% [markdown]
# ## 9.1 Các cách cập nhật mô hình
# | Cấu hình | Dữ liệu huấn luyện tại step t (với độ trễ d) | Ý tưởng |
# |---|---|---|
# | **Mở rộng** (mặc định) | Mọi step từ 1 tới t−d | Không quên gì; càng về sau càng nhiều dữ liệu |
# | **Trượt W** (W = 5, 10, 15) | Chỉ W step gần nhất | "Quên" quá khứ xa để thích nghi nhanh với kiểu gian lận mới |
# | **Decay λ** (λ = 0,8; 0,9; 0,95) | Mọi step, giao dịch cũ hơn a kỳ có **trọng số λ^a** khi huấn luyện | Dung hòa: vẫn nhớ quá khứ nhưng ưu tiên dữ liệu gần đây |
#
# **Decay bằng trọng số, không bằng lấy mẫu.** Phiên bản trước giữ ngẫu nhiên tỉ lệ λ^a giao dịch, tức vứt bỏ phần lớn dữ liệu cũ và thêm nhiễu theo seed. Bản này giữ toàn bộ dữ liệu và truyền `sample_weight` vào mô hình (cách chuẩn trong học trực tuyến). Trọng số được chuẩn hóa về trung bình 1. Với SMOTE của công thức XGB, mẫu nhân tạo nhận trọng số của giao dịch illicit gốc gần nhất (xem `U.resample`).
#
# Tiền xử lý (`Preprocessor` của bước 3) được fit lại ở mỗi step, chỉ trên dữ liệu của cửa sổ huấn luyện.

# %%
CONFIGS = {'Mở rộng': {}, 'Trượt 5': {'window': 5}, 'Trượt 10': {'window': 10}, 'Trượt 15': {'window': 15},
           'Decay 0,8': {'decay': 0.8}, 'Decay 0,9': {'decay': 0.9}, 'Decay 0,95': {'decay': 0.95}}

XGB_TECH = U.load_recipes()['XGB']['technique']   # công thức XGB chọn ở bước 6 (bản đầy đủ: SMOTE)

def fit_predict(model, Ztr, ytr, Zte, seed, w=None):
    # XGB theo công thức bước 6; RF giữ cấu hình bài báo (không xử lý lệch nhãn) để đối chiếu
    return U.fit_predict(model, XGB_TECH if model == 'XGB' else 'none', Ztr, ytr, Zte, seed, sample_weight=w)

def run_online(model, cfg, seed, delay=1):
    scores = np.full(len(y), np.nan)
    for t in range(START, 50):
        last = t - delay
        lo = max(1, last - cfg['window'] + 1) if 'window' in cfg else 1
        rows = np.where(U.tabular_mask(nodes, (lo, last)))[0]
        w = cfg['decay'] ** (last - st[rows]) if 'decay' in cfg else None
        pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (lo, last))])
        te = STEP_IDX[t]
        scores[te] = fit_predict(model, pp.transform(X.iloc[rows]).to_numpy(), y[rows], pp.transform(X.iloc[te]).to_numpy(), seed, w)
    return scores

CACHE = OUT / 'step9_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
def get(model, cname, seed, delay=1):
    key = (model, cname, seed, delay)
    if key not in store:
        store[key] = run_online(model, CONFIGS[cname], seed, delay); U.cache_save(CACHE, store, __file__, DEPS)
    return store[key]

t0 = time.time()
for cname in CONFIGS:
    for seed in SEEDS: get('XGB', cname, seed)
    print(f'XGB – {cname}: xong ({time.time() - t0:.0f}s)')
for seed in SEEDS: get('RF', 'Mở rộng', seed)
print(f'RF – Mở rộng: xong ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 9.2 Chọn cách cập nhật trên giai đoạn phát triển (step 20–34)
# Thước đo: **PR-AUC gộp** của mọi dự đoán online trong step 20–34. Mỗi dự đoán đều được tạo **trước khi** nhãn của step đó được mở, nên đây là đánh giá trung thực.

# %%
def pooled(scores, a, b, thr=None):
    idx = np.concatenate([STEP_IDX[t] for t in range(a, b + 1)])
    return U.evaluate(y[idx], scores[idx], 0.5 if thr is None else thr)

rows = []
for cname in CONFIGS:
    for seed in SEEDS:
        s = get('XGB', cname, seed)
        rows.append({'Cấu hình': cname, 'seed': seed, 'PR-AUC dev': pooled(s, *DEV)['pr_auc'], 'F1 dev (0,5)': pooled(s, *DEV)['f1']})
cfg_tab = pd.DataFrame(rows).groupby('Cấu hình', sort=False)[['PR-AUC dev', 'F1 dev (0,5)']].mean()
cfg_tab['so với Mở rộng'] = cfg_tab['PR-AUC dev'] - cfg_tab.loc['Mở rộng', 'PR-AUC dev']
best = cfg_tab['PR-AUC dev'].idxmax()
CHOSEN = best if cfg_tab.loc[best, 'so với Mở rộng'] >= MIN_GAIN else 'Mở rộng'
print('Cấu hình được chọn:', CHOSEN)
display(cfg_tab.round(4))

# %% [markdown]
# ### Đọc kết quả 9.2
# - **Mặc định (cửa sổ mở rộng) đạt PR-AUC 0,981** trên step 20–34.
# - **Trượt 15** nhỉnh nhất (+0,003), nhưng chưa đạt mức 0,005, nên theo quy tắc **giữ cửa sổ mở rộng**.
# - **Vứt bỏ dữ liệu cũ gây hại:** Trượt 5 kém rõ (−0,012). Các kiểu gian lận trong quá khứ vẫn tái xuất hiện, nên bỏ hẳn dữ liệu cũ làm mất thông tin hữu ích.
# - **Giảm trọng số thì không hại:** decay bằng trọng số gần như ngang cửa sổ mở rộng (chế độ nhanh: λ = 0,8 −0,001; λ = 0,9 +0,002), khác hẳn bản cũ làm decay bằng lấy mẫu (λ = 0,8: −0,010). Nghĩa là phần thiệt của "decay" trước đây đến từ việc vứt dữ liệu, không phải từ việc ưu tiên dữ liệu mới. Dù vậy vẫn chưa cấu hình nào vượt mức 0,005, nên vẫn **giữ cửa sổ mở rộng**. *(Số của lần chạy nhanh, 1 seed; cần cập nhật theo lần chạy đầy đủ.)*
#
# **Giới hạn cần ghi rõ:** giai đoạn phát triển (20–34) **không có một cú drift đột ngột** như step 43. Vì vậy nó khó cho thấy lợi ích của việc "quên nhanh" (nếu có) trong lúc drift. Bằng chứng từ phiên bản rút gọn trước đó (notebook `Step6_8`, phần C) cho thấy ngay ở test cuối, cửa sổ trượt 10 step cũng không tốt hơn cửa sổ mở rộng (PR-AUC 0,682 so với 0,687). Như vậy lựa chọn này không bị thiệt bởi giới hạn trên.

# %% [markdown]
# ## 9.3 Hiệu chỉnh ngưỡng theo thời gian
# Bước 6 cho thấy ngưỡng tối ưu **thay đổi theo tỉ lệ gian lận**: nhiều gian lận thì ngưỡng thấp, ít gian lận thì ngưỡng cao. Trong giao thức online có thể hiệu chỉnh ngưỡng liên tục:
#
# - **Ngưỡng cuộn:** tại step t, chọn ngưỡng cho F1 cao nhất trên **các dự đoán online của 5 step gần nhất đã có nhãn** (từ step t−d−4 tới t−d). Các dự đoán này được tạo trước khi biết nhãn, nên không có rò rỉ. Nếu 5 step đó không có giao dịch illicit nào, dùng 0,5.
# - So với **ngưỡng cố định 0,5**.
#
# Quy tắc: chỉ dùng ngưỡng cuộn nếu F1 gộp trên step 20–34 tăng ≥ 0,005.

# %%
K_HIST = 5
def rolling_thresholds(scores, delay=1):
    thr = {}
    for t in range(START, 50):
        hist = [h for h in range(t - delay - K_HIST + 1, t - delay + 1) if h >= START]
        if not hist: thr[t] = 0.5; continue
        idx = np.concatenate([STEP_IDX[h] for h in hist])
        thr[t] = U.f1_opt_threshold(y[idx], scores[idx]) if y[idx].sum() > 0 else 0.5
    return thr

def labels(scores, thr_map):
    lab = np.zeros(len(y), int)
    for t in range(START, 50):
        lab[STEP_IDX[t]] = (scores[STEP_IDX[t]] >= (thr_map[t] if isinstance(thr_map, dict) else thr_map)).astype(int)
    return lab

def period_eval(scores, lab, a, b):
    idx = np.concatenate([STEP_IDX[t] for t in range(a, b + 1)])
    r = U.evaluate(y[idx], lab[idx].astype(float), 0.5); r['pr_auc'] = U.evaluate(y[idx], scores[idx])['pr_auc']
    return r

rows = []
for seed in SEEDS:
    s = get('XGB', CHOSEN, seed)
    for tname, tm in [('Cố định 0,5', 0.5), ('Cuộn 5 step', rolling_thresholds(s))]:
        r = period_eval(s, labels(s, tm), *DEV)
        rows.append({'Ngưỡng': tname, 'seed': seed, 'F1 dev': r['f1'], 'Precision dev': r['precision'], 'Recall dev': r['recall']})
thr_tab = pd.DataFrame(rows).groupby('Ngưỡng', sort=False).mean().drop(columns='seed')
THR_MODE = 'Cuộn 5 step' if thr_tab.loc['Cuộn 5 step', 'F1 dev'] - thr_tab.loc['Cố định 0,5', 'F1 dev'] >= MIN_GAIN else 'Cố định 0,5'
print('Cách đặt ngưỡng được chọn:', THR_MODE)
display(thr_tab.round(4))

# %% [markdown]
# ### Đọc kết quả 9.3
# - **Ngưỡng cuộn kém hơn ngưỡng 0,5** trên giai đoạn phát triển (F1 0,934 so với 0,941), nên **giữ 0,5**.
# - **Hình ở mục 9.4 (dưới) giải thích vì sao:**
#   1. **Ngưỡng cuộn rất nhiễu**: nhảy giữa khoảng 0,1 và 0,7, vì chỉ được chọn dựa trên 5 step với số giao dịch illicit hạn chế.
#   2. **Ở cuối kỳ, ngưỡng cuộn lại *giảm*** (khoảng 0,3) dù tỉ lệ gian lận giảm mạnh. Điều này **ngược** với dự đoán ở bước 6 (gian lận ít thì ngưỡng nên tăng).
# - **Lý do:** có hai lực kéo ngược chiều nhau.
#   - *Label shift* (ít gian lận hơn) muốn **tăng** ngưỡng.
#   - *Concept drift* (gian lận mới bị chấm điểm thấp) muốn **giảm** ngưỡng để bắt được chúng.
#   - Một quy tắc đơn giản dựa trên F1 gần đây không tách được hai hiệu ứng này. Ngưỡng 0,5 cố định là lựa chọn **ổn định hơn**.

# %% [markdown]
# ## 9.4 Kết quả trên test (35–49)
# So sánh:
# - **Tĩnh:** XGB (SMOTE) huấn luyện một lần trên 1–34, như bước 6–8 (dùng lại dự đoán đã lưu ở bước 6).
# - **Online – mặc định:** cửa sổ mở rộng, ngưỡng 0,5, d = 1.
# - **Online – cấu hình đã chọn:** cấu hình và ngưỡng theo mục 9.2–9.3, d = 1.
# - **RF online** (mở rộng, 0,5, d = 1) để đối chiếu.

# %%
c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
def static_scores(seed):
    s = np.full(len(y), np.nan); s[IDX6['final']] = c6[('final', 'XGB', XGB_TECH, seed)]; return s

def thr_for(scores, mode, delay=1):
    return rolling_thresholds(scores, delay) if mode == 'Cuộn 5 step' else 0.5

VARIANTS = {'XGB tĩnh (bước 6–8)': lambda s: (static_scores(s), 0.5),
            'XGB online – mặc định (mở rộng, 0,5)': lambda s: (get('XGB', 'Mở rộng', s), 0.5),
            f'XGB online – đã chọn ({CHOSEN}, {THR_MODE})': lambda s: (get('XGB', CHOSEN, s), thr_for(get('XGB', CHOSEN, s), THR_MODE)),
            'RF online (mở rộng, 0,5)': lambda s: (get('RF', 'Mở rộng', s), 0.5)}
rows = []
for name, fn in VARIANTS.items():
    for seed in SEEDS:
        sc, tm = fn(seed)
        lab = labels(sc, tm) if name != 'XGB tĩnh (bước 6–8)' else (np.nan_to_num(sc) >= 0.5).astype(int)
        for per, (a, b) in PERIODS.items():
            rows.append({'Cách': name, 'seed': seed, 'period': per, **period_eval(sc, lab, a, b)})
res = pd.DataFrame(rows); res.to_csv(OUT / 'step9_results.csv', index=False)
tab = res.groupby(['Cách', 'period'], sort=False)[['precision', 'recall', 'f1', 'pr_auc', 'mcc']].mean().unstack('period')
tab = tab.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS for c in ['precision', 'recall', 'f1', 'pr_auc']]]
display(tab.round(3))

# %%
fig, ax = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
steps = range(DEV[0], 50)
styles = [('XGB tĩnh (bước 6–8)', '#c3c2b7', 2), ('XGB online – mặc định (mở rộng, 0,5)', '#2a78d6', 2),
          (f'XGB online – đã chọn ({CHOSEN}, {THR_MODE})', '#eb6834', 2.4), ('RF online (mở rộng, 0,5)', '#1baf7a', 1.6)]
for name, col, lw in dict.fromkeys(styles):
    vals = []
    for t in steps:
        per_seed = []
        for seed in SEEDS:
            sc, _ = VARIANTS[name](seed)
            per_seed.append(U.evaluate(y[STEP_IDX[t]], sc[STEP_IDX[t]])['pr_auc'] if not np.isnan(sc[STEP_IDX[t]]).any() else np.nan)
        vals.append(np.mean(per_seed))
    ax[0].plot(list(steps), vals, marker='o', ms=3.5, lw=lw, color=col, label=name)
for a in ax: a.axvspan(34.5, 49.5, color='#f0efec', lw=0); a.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.3, lw=0); a.grid(alpha=0.25)
ax[0].text(27, 1.03, 'phát triển (chọn cấu hình)', ha='center', fontsize=9, color='#52514e'); ax[0].text(39, 1.03, 'test đầu', ha='center', fontsize=9, color='#52514e'); ax[0].text(46, 1.03, 'test cuối', ha='center', fontsize=9, color='#52514e')
ax[0].set_ylim(-0.03, 1.1); ax[0].set_ylabel('PR-AUC theo step'); ax[0].legend(frameon=False, fontsize=8.5, loc='lower left')
rate = [y[STEP_IDX[t]].mean() * 100 for t in steps]
thr0 = rolling_thresholds(get('XGB', CHOSEN, 0))
ax[1].bar(list(steps), rate, color='#eb6834', alpha=0.35, width=0.7, label='% illicit (thực tế)')
ax2 = ax[1].twinx(); ax2.plot(list(steps), [thr0[t] for t in steps], color='#6250d6', lw=2, marker='s', ms=3.5, label='Ngưỡng cuộn (seed 0)')
ax2.set_ylim(0, 1.05); ax2.set_ylabel('Ngưỡng', color='#6250d6'); ax2.spines['top'].set_visible(False)
ax[1].set_ylabel('% illicit'); ax[1].set_xlabel('Time step')
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc='upper right')
ax[0].set_title('Giao thức online: PR-AUC theo step', loc='left'); ax[1].set_title('Tỉ lệ gian lận và ngưỡng cuộn theo thời gian', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig17_online_by_step.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 9.4
# **1. Cập nhật mô hình cải thiện mạnh, gần như toàn bộ nhờ giai đoạn drift.**
#
# | | F1 toàn bộ | F1 test đầu | F1 test cuối | PR-AUC test cuối |
# |---|---|---|---|---|
# | XGB tĩnh | 0,815 | 0,907 | 0,039 | 0,075 |
# | **XGB online** | **0,869** | **0,915** | **0,540** | **0,712** |
#
# - **Test đầu (35–42): chỉ tăng nhẹ** (+0,008). Khi chưa có drift, mô hình huấn luyện một lần vẫn dùng tốt; cập nhật thêm không mang lại nhiều.
# - **Test cuối (43–49): PR-AUC tăng khoảng 9,5 lần** (0,075 → 0,712); F1 từ 0,039 lên 0,540. Precision rất cao (0,92), recall còn vừa phải (0,38).
#
# **2. Đường hồi phục sau drift (hình trên):**
# - Step 43–44 vẫn yếu (PR-AUC khoảng 0,4). Đây là những step đầu tiên của kiểu gian lận mới; mô hình chưa từng thấy nhãn nào của nó.
# - Khi nhãn mới được đưa vào, mô hình hồi phục nhanh: step 47 khoảng 0,51, **step 48 khoảng 0,90, step 49 khoảng 0,99**.
# - Step 45 (5 illicit) và 46 (2 illicit) quá ít mẫu nên không đáng tin.
#
# **3. XGB thích nghi tốt hơn RF rõ rệt.** RF online chỉ đạt PR-AUC 0,475 và F1 0,226 ở test cuối.
# - XGB (boosting) xây cây mới tập trung vào **những mẫu bị đoán sai**. Vì vậy vài chục giao dịch kiểu gian lận mới vừa có nhãn đã được chú ý ngay.
# - RF lấy trung bình nhiều cây độc lập, phần lớn bị chi phối bởi kiểu gian lận cũ chiếm đa số trong dữ liệu.
#
# **4. So với phiên bản rút gọn trước** (notebook `Step6_8`, XGB + trọng số lớp + ngưỡng 0,72): F1 test cuối tăng từ 0,418 lên 0,540, nhờ dùng công thức đã chọn chặt chẽ ở bước 6 (SMOTE, ngưỡng 0,5).
#
# (Đường "mặc định" và "đã chọn" trùng nhau vì quy tắc giữ nguyên cấu hình mặc định.)

# %% [markdown]
# ## 9.5 Nếu nhãn đến chậm thì sao?
# Thực tế, xác minh một giao dịch gian lận có thể mất nhiều tuần. Chạy lại **cấu hình đã chọn** với độ trễ nhãn d = 3 và d = 5 (mỗi step khoảng 2 tuần, nên d = 5 tương đương khoảng 2,5 tháng). Đây là **điều kiện môi trường**, không phải lựa chọn, nên báo cáo tất cả.

# %%
DELAYS = [1, 3, 5]
for d in DELAYS[1:]:
    for seed in SEEDS: get('XGB', CHOSEN, seed, d)
rows = []
for d in DELAYS:
    for seed in SEEDS:
        sc = get('XGB', CHOSEN, seed, d); lab = labels(sc, thr_for(sc, THR_MODE, d))
        for per, (a, b) in PERIODS.items():
            rows.append({'Độ trễ nhãn': f'd = {d}', 'seed': seed, 'period': per, **period_eval(sc, lab, a, b)})
dres = pd.DataFrame(rows)
dtab = dres.groupby(['Độ trễ nhãn', 'period'], sort=False)[['f1', 'pr_auc', 'precision', 'recall']].mean().unstack('period')
dtab = dtab.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS for c in ['f1', 'pr_auc']]]
static_row = res[res['Cách'] == 'XGB tĩnh (bước 6–8)'].groupby('period', sort=False)[['f1', 'pr_auc']].mean()
dtab.loc['Tĩnh (không cập nhật)'] = [static_row.loc[p, c] for p in PERIODS for c in ['f1', 'pr_auc']]
display(dtab.round(3))

# %%
# PR-AUC theo từng step của giai đoạn drift (43–49), kèm số giao dịch illicit để biết step nào đáng tin
rows = {}
for t in range(43, 50):
    r = {'Số GD illicit': int(y[STEP_IDX[t]].sum())}
    r['Tĩnh'] = np.mean([U.evaluate(y[STEP_IDX[t]], static_scores(s)[STEP_IDX[t]])['pr_auc'] for s in SEEDS])
    for d in DELAYS:
        r[f'Online d = {d}'] = np.mean([U.evaluate(y[STEP_IDX[t]], get('XGB', CHOSEN, s, d)[STEP_IDX[t]])['pr_auc'] for s in SEEDS])
    rows[t] = r
display(pd.DataFrame(rows).round(3))

# %% [markdown]
# ### Đọc kết quả 9.5
# **Tốc độ có nhãn quan trọng ngang với mô hình.**
#
# | | F1 test cuối | PR-AUC test cuối | F1 toàn bộ test |
# |---|---|---|---|
# | Online, d = 1 (khoảng 2 tuần) | 0,540 | 0,712 | 0,869 |
# | Online, d = 3 (khoảng 6 tuần) | 0,170 | 0,318 | 0,827 |
# | Online, d = 5 (khoảng 10 tuần) | 0,121 | 0,273 | 0,820 |
# | Tĩnh | 0,039 | 0,075 | 0,815 |
#
# - Mỗi step chậm trễ tương đương khoảng 2 tuần kiểu gian lận mới **hoạt động mà không bị phát hiện**. Với d = 3 hoặc 5, lợi ích ở giai đoạn drift giảm hơn một nửa.
# - **Mô hình vẫn hồi phục, chỉ chậm hơn:** với d = 5, PR-AUC đạt 0,66 ở step 48 và 0,88 ở step 49 (so với 0,90 và 0,99 khi d = 1).
# - **Kể cả khi nhãn đến chậm 5 step, cập nhật vẫn tốt hơn không cập nhật** ở giai đoạn drift (PR-AUC 0,27 so với 0,08).
# - Trên toàn bộ test, với độ trễ thực tế, mức cải thiện chỉ còn nhỏ (F1 0,820–0,827 so với 0,815), vì lợi ích tập trung vào giai đoạn drift.
#
# **Ý nghĩa thực tế:** đầu tư vào **quy trình điều tra nhanh** (rút ngắn thời gian từ khi giao dịch xảy ra tới khi có nhãn) có tác động lớn không kém việc chọn mô hình tốt hơn.

# %%
idx = np.concatenate([STEP_IDX[t] for t in range(35, 50)])
out = nodes.iloc[idx][['node_idx', 'txId', 'step', 'y']].reset_index(drop=True)
sc = np.mean([get('XGB', CHOSEN, s) for s in SEEDS], axis=0)
out['xgb_online_score'] = sc[idx]
lab = np.mean([labels(get('XGB', CHOSEN, s), thr_for(get('XGB', CHOSEN, s), THR_MODE)) for s in SEEDS], axis=0)
out['xgb_online_pred'] = lab[idx] >= 0.5
for d in DELAYS[1:]:
    out[f'xgb_online_d{d}_score'] = np.mean([get('XGB', CHOSEN, s, d) for s in SEEDS], axis=0)[idx]
out['rf_online_score'] = np.mean([get('RF', 'Mở rộng', s) for s in SEEDS], axis=0)[idx]
out.to_parquet(OUT / 'step9_preds.parquet', index=False)
(OUT / 'step9_summary.json').write_text(json.dumps({'chosen_config': CHOSEN, 'threshold_mode': THR_MODE, 'k_hist': K_HIST, 'delays': DELAYS, 'n_seeds': len(SEEDS)}, ensure_ascii=False, indent=1))
print(out.shape, CHOSEN, THR_MODE)

# %% [markdown]
# ## Tổng kết bước 9
# | Câu hỏi | Kết luận |
# |---|---|
# | Cập nhật mô hình có cứu được giai đoạn drift không? | **Có, phần lớn.** XGB online: PR-AUC test cuối 0,075 → 0,712; F1 0,039 → 0,540 (khi nhãn có sau 1 step) |
# | Cách cập nhật nào tốt nhất? | **Cửa sổ mở rộng** (giữ toàn bộ quá khứ). Vứt dữ liệu cũ (cửa sổ 5 step) làm kém đi; decay bằng trọng số ngang mở rộng nhưng không vượt mức 0,005 |
# | Có nên hiệu chỉnh ngưỡng theo thời gian? | **Không** với quy tắc đơn giản: ngưỡng cuộn nhiễu, và label shift với concept drift kéo ngược chiều nhau. Giữ 0,5 |
# | XGB hay RF cho online? | **XGB**, thích nghi nhanh hơn nhiều (PR-AUC test cuối 0,71 so với 0,48) |
# | Nếu nhãn đến chậm? | Lợi ích giảm mạnh (d = 3: PR-AUC test cuối 0,32; d = 5: 0,27), nhưng vẫn hơn hẳn không cập nhật (0,08) |
#
# **Thông điệp chính cho báo cáo:** trên Elliptic++, **cập nhật mô hình bằng nhãn mới** là biện pháp duy nhất trong dự án cải thiện đáng kể giai đoạn drift, gấp hàng chục lần mọi tinh chỉnh ở bước 6–8. Hiệu quả của nó phụ thuộc mạnh vào **tốc độ có nhãn**. Ngay cả khi cập nhật, các step đầu tiên của một kiểu gian lận mới (43–44) vẫn khó phát hiện. Đây là chỗ một nguồn tín hiệu khác ngoài feature, ví dụ **cấu trúc đồ thị** (bước 8 phần B), có thể bổ sung.
#
# **Mang sang các bước sau:** `step9_preds.parquet` (dự đoán online của XGB với d = 1, 3, 5 và RF) dùng cho **bước 10** (đánh giá tổng hợp theo step và trước/sau drift) và **bước 11** (đo xem online cứu được bao nhiêu ca HARD).
