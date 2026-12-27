# -*- coding: utf-8 -*-
"""Bước 17 — Ngưỡng có cam kết recall: conformal prediction và conformal thích nghi (ACI)

Bước bổ sung. Chạy từ bất kỳ đâu: ``python steps/s17_conformal_recall.py`` (cần đã chạy bước 6 và 9).
Không huấn luyện thêm mô hình: dùng lại điểm số đã lưu. Đầu ra ghi vào ``outputs/``.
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
# # Bước 17 — Ngưỡng có cam kết recall
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Ngưỡng 0,5 không hứa hẹn gì: sau drift, recall của XGB tĩnh rơi xuống khoảng 2% mà hệ thống không hề biết. Bước này hỏi: nếu yêu cầu
# **"bắt được ít nhất 90% giao dịch gian lận"**, có cách đặt ngưỡng nào giữ được cam kết đó không, và cái giá (số cảnh báo) là bao nhiêu?
#
# ## Các cách đặt ngưỡng (mục tiêu recall 1 − α = 90%)
# | Cách | Ngưỡng ở step t | Ghi chú |
# |---|---|---|
# | **Ngưỡng 0,5** | 0,5 | Như các bước trước |
# | **Conformal tĩnh** | Phân vị α của điểm số các giao dịch illicit trong giai đoạn dev (20–34) | Conformal chia tập theo lớp (Mondrian / class-conditional): nếu điểm số của illicit mới **cùng phân phối** với illicit dev thì recall ≥ 90% được bảo đảm. Concept drift phá đúng giả định này |
# | **Conformal cuộn** | Phân vị α của điểm illicit trong 5 step gần nhất đã có nhãn (t−5 … t−1, độ trễ nhãn d = 1) | Cập nhật tập hiệu chỉnh theo thời gian |
# | **ACI** (Gibbs & Candès 2021, *NeurIPS*) | Như conformal cuộn nhưng mức α_t tự điều chỉnh: α_{t+1} = α_t + γ·(α − tỉ lệ bỏ sót của step t) | Bỏ sót nhiều hơn 10% thì hạ ngưỡng ở các step sau, và ngược lại. Có bảo đảm về **tỉ lệ bỏ sót trung bình dài hạn** ngay cả khi phân phối thay đổi tùy ý |
#
# Phân vị conformal: với n điểm illicit trong tập hiệu chỉnh, ngưỡng là điểm nhỏ thứ ⌊α(n + 1)⌋; nếu số đó < 1 thì cảnh báo mọi giao dịch.
# Áp dụng cho hai dòng điểm số: **XGB tĩnh** (dev: mô hình của từng fold; test: mô hình huấn luyện trên 1–34) và **XGB online** (bước 9, d = 1).
#
# **Chọn γ trên dev (quy tắc đặt trước):** γ ∈ {0,005; 0,02; 0,05; 0,1}; chọn γ có sai lệch trung bình |recall step − 90%| nhỏ nhất trên các step dev
# 25–34 có ≥ 10 giao dịch illicit (step 20–24 dùng để tích lũy tập hiệu chỉnh), riêng cho từng dòng điểm số.
#
# **Thước đo:** recall (gộp và theo step), **tỉ lệ cảnh báo** (% giao dịch bị gắn cờ, tức khối lượng việc của điều tra viên), precision và F1.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, warnings
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
ALPHA, K_CAL, DELAY = 0.10, 5, 1
GAMMAS = [0.005, 0.02, 0.05, 0.1]
START, DEV_EVAL, TEST = 20, (25, 34), (35, 49)
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
STEP_IDX = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(1, 50)}
RELIABLE = [t for t in range(1, 50) if y[STEP_IDX[t]].sum() >= 10]

c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
s9 = pickle.load(open(OUT / 'step9_cache.pkl', 'rb')); S9 = json.loads((OUT / 'step9_summary.json').read_text())
SEEDS = range(min(len(U.seeds(5)), S9['n_seeds']))

def static_stream(seed):
    s = np.full(N, np.nan)
    for sp in list(SPL['folds']) + ['final']:                     # dev: điểm của mô hình từng fold trên val của nó; test: mô hình 1–34
        s[IDX6[sp]] = c6[(sp, 'XGB', TECH, seed)]
    return s

STREAMS = {'XGB tĩnh': static_stream, 'XGB online (d = 1)': lambda seed: s9[('XGB', S9['chosen_config'], seed, 1)]}

# %%
def conformal_thr(cal, alpha):
    """Ngưỡng sao cho tỉ lệ illicit hiệu chỉnh có điểm ≥ ngưỡng đạt ít nhất 1 − α (phân vị conformal dưới)."""
    n = len(cal)
    if n == 0: return 0.5
    k = int(np.floor(alpha * (n + 1)))
    if k < 1: return -np.inf                                        # không đủ điểm để bảo đảm: cảnh báo tất cả
    return float(np.sort(cal)[min(k, n) - 1])

def run(scores, method, gamma=None):
    """Trả về ngưỡng của từng step từ START tới 49 (chỉ dùng nhãn của các step ≤ t − DELAY)."""
    thr, a_t = {}, ALPHA
    dev_cal = np.concatenate([scores[STEP_IDX[h]][y[STEP_IDX[h]] == 1] for h in range(20, 35)])
    for t in range(START, 50):
        if method == 'Ngưỡng 0,5':
            thr[t] = 0.5; continue
        if method == 'Conformal tĩnh':
            thr[t] = conformal_thr(dev_cal, ALPHA) if t >= TEST[0] else np.nan; continue
        hist = [h for h in range(t - DELAY - K_CAL + 1, t - DELAY + 1) if h >= START]
        cal = np.concatenate([scores[STEP_IDX[h]][y[STEP_IDX[h]] == 1] for h in hist]) if hist else np.array([])
        if method == 'ACI' and t - DELAY >= START:                   # cập nhật α theo tỉ lệ bỏ sót của step vừa có nhãn
            h = t - DELAY; ih = STEP_IDX[h][y[STEP_IDX[h]] == 1]
            if len(ih):
                a_t = a_t + gamma * (ALPHA - np.mean(scores[ih] < thr[h]))
        thr[t] = conformal_thr(cal, ALPHA if method == 'Conformal cuộn' else a_t) if a_t < 1 else np.inf
    return thr

def per_step(scores, thr, steps):
    rows = []
    for t in steps:
        if np.isnan(thr.get(t, np.nan)): continue
        te = STEP_IDX[t]; flag = scores[te] >= thr[t]; ill = y[te] == 1
        rows.append({'step': t, 'illicit': int(ill.sum()), 'n': len(te), 'thr': thr[t], 'flagged': int(flag.sum()),
                     'tp': int((flag & ill).sum()), 'recall': (flag & ill).sum() / ill.sum() if ill.any() else np.nan})
    return pd.DataFrame(rows)

def pooled(ps):
    tp, fl, ill, n = ps.tp.sum(), ps.flagged.sum(), ps.illicit.sum(), ps.n.sum()
    p, r = (tp / fl if fl else np.nan), tp / ill
    return {'recall': r, 'tỉ lệ cảnh báo (%)': 100 * fl / n, 'precision': p, 'f1': 2 * p * r / (p + r) if fl and tp else 0.0}

# %% [markdown]
# ## 17.1 Chọn γ của ACI trên dev

# %%
dev_steps = [t for t in range(DEV_EVAL[0], DEV_EVAL[1] + 1) if t in RELIABLE]
GSEL = {}
rows = []
for sname, fn in STREAMS.items():
    for g in GAMMAS:
        err = []
        for seed in SEEDS:
            sc = fn(seed); ps = per_step(sc, run(sc, 'ACI', g), dev_steps)
            err.append(np.mean(np.abs(ps.recall - (1 - ALPHA))))
            rows.append({'Dòng điểm số': sname, 'γ': g, 'seed': seed, 'sai lệch |recall − 90%| dev': err[-1], **pooled(ps)})
    t_ = pd.DataFrame(rows); t_ = t_[t_['Dòng điểm số'] == sname].groupby('γ')['sai lệch |recall − 90%| dev'].mean()
    GSEL[sname] = float(t_.idxmin())
GTAB = pd.DataFrame(rows).groupby(['Dòng điểm số', 'γ'])[['sai lệch |recall − 90%| dev', 'recall', 'tỉ lệ cảnh báo (%)']].mean()
display(GTAB.round(3))
print('γ được chọn:', GSEL)

# %% [markdown]
# ## 17.2 Kết quả trên test

# %%
METHODS = ['Ngưỡng 0,5', 'Conformal tĩnh', 'Conformal cuộn', 'ACI']
rows, steps_rows = [], []
for sname, fn in STREAMS.items():
    for seed in SEEDS:
        sc = fn(seed)
        for m in METHODS:
            ps = per_step(sc, run(sc, m, GSEL[sname]), range(TEST[0], 50))
            ps['Dòng điểm số'], ps['Cách'], ps['seed'] = sname, m, seed; steps_rows.append(ps)
            rel = ps[ps.step.isin(RELIABLE)]
            for per, (a, b) in PERIODS.items():
                rows.append({'Dòng điểm số': sname, 'Cách': m, 'seed': seed, 'period': per, **pooled(ps[(ps.step >= a) & (ps.step <= b)])})
            rows.append({'Dòng điểm số': sname, 'Cách': m, 'seed': seed, 'period': 'Theo step (đủ tin cậy)',
                         'recall': rel.recall.mean(), 'tỉ lệ cảnh báo (%)': np.nan, 'precision': np.nan,
                         'f1': np.nan, '% step đạt ≥ 90% recall': 100 * (rel.recall >= 1 - ALPHA).mean()})
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step17_results.csv', index=False)
STEPS = pd.concat(steps_rows); STEPS.to_csv(OUT / 'step17_by_step.csv', index=False)
tab = RES[RES.period != 'Theo step (đủ tin cậy)'].groupby(['Dòng điểm số', 'Cách', 'period'], sort=False)[
    ['recall', 'tỉ lệ cảnh báo (%)', 'precision', 'f1']].mean().unstack('period')
tab = tab.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS for c in ['recall', 'tỉ lệ cảnh báo (%)', 'precision']]]
display(tab.round(3))
ok = RES[RES.period == 'Theo step (đủ tin cậy)'].groupby(['Dòng điểm số', 'Cách'], sort=False)[['recall', '% step đạt ≥ 90% recall']].mean()
print('Recall trung bình theo step và % step (đủ tin cậy) có recall ≥ 90%:'); display(ok.round(3))

# %%
fig, ax = plt.subplots(2, 2, figsize=(13, 6.4), sharex=True)
COL = {'Ngưỡng 0,5': '#c3c2b7', 'Conformal tĩnh': '#6250d6', 'Conformal cuộn': '#2a78d6', 'ACI': '#eb6834'}
for j, sname in enumerate(STREAMS):
    g = STEPS[STEPS['Dòng điểm số'] == sname].groupby(['Cách', 'step'])
    rec, rate = g.recall.mean(), (g.flagged.sum() / g.n.sum() * 100)
    for m in METHODS:
        ax[0, j].plot(range(35, 50), [rec.get((m, t), np.nan) for t in range(35, 50)], marker='o', ms=3.5, lw=2.2 if m == 'ACI' else 1.5, color=COL[m], label=m)
        ax[1, j].plot(range(35, 50), [rate.get((m, t), np.nan) for t in range(35, 50)], marker='o', ms=3.5, lw=2.2 if m == 'ACI' else 1.5, color=COL[m])
    ax[0, j].axhline(1 - ALPHA, color='#52514e', ls='--', lw=1); ax[0, j].set_ylim(-0.03, 1.05)
    ax[0, j].set_title(f'{sname}: recall theo step (mục tiêu 90%)', loc='left'); ax[1, j].set_title(f'{sname}: % giao dịch bị cảnh báo', loc='left')
    for a_ in ax[:, j]: a_.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0); a_.grid(alpha=0.25)
    ax[1, j].set_xlabel('Time step')
ax[0, 0].legend(frameon=False, fontsize=8.5, loc='lower left'); ax[0, 0].set_ylabel('Recall'); ax[1, 0].set_ylabel('% cảnh báo')
plt.tight_layout(); plt.savefig(OUT / 'fig29_conformal_recall.png', bbox_inches='tight'); plt.close('all')

summary = {'alpha': ALPHA, 'k_cal': K_CAL, 'gamma_chosen': GSEL,
           'test': {f'{s} · {m}': {p: {c: round(float(tab.loc[(s, m), (p, c)]), 4) for c in ['recall', 'tỉ lệ cảnh báo (%)', 'precision']}
                                   for p in PERIODS} for s in STREAMS for m in METHODS},
           'step_recall_mean': {f'{s} · {m}': round(float(ok.loc[(s, m), 'recall']), 4) for s in STREAMS for m in METHODS}}
(OUT / 'step17_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print('Đã lưu step17_results.csv, step17_by_step.csv, step17_summary.json, fig29')

# %% [markdown]
# ### Đọc kết quả 17 (lần chạy đầy đủ, 5 seed)
# **1. Chọn γ:** dev gần như không phân biệt các γ (sai lệch 0,081–0,092), quy tắc chọn γ = 0,005 (nhỏ nhất) cho cả hai dòng điểm số. Với γ nhỏ,
# ACI gần trùng conformal cuộn: phần lớn lợi ích đến từ việc **cập nhật tập hiệu chỉnh**, phần tự điều chỉnh α của ACI chỉ thêm khoảng +0,01–0,02 recall
# sau drift. Dev không có drift đột ngột nên không cho thấy cần thích nghi mạnh, cùng hạn chế với các bước trước.
#
# **2. Conformal tĩnh vỡ đúng như lý thuyết dự báo.** Bảo đảm recall ≥ 90% dựa trên giả định illicit mới cùng phân phối với illicit dev. Sau drift,
# recall chỉ còn 0,05 với XGB tĩnh và 0,28 với XGB online, không hơn ngưỡng 0,5: concept drift phá tính hoán đổi (exchangeability) mà mọi bảo đảm
# conformal cần.
#
# **3. Với mô hình tĩnh, giữ cam kết rất đắt.** Conformal cuộn và ACI kéo recall sau drift lên 0,75–0,77, nhưng phải gắn cờ **28–29% giao dịch**
# (precision 0,07, tức khoảng 15 cảnh báo mới có 1 gian lận). Không khả thi cho một đội điều tra.
#
# **4. Với mô hình online, cam kết gần như giữ được với chi phí vừa phải.** ACI đạt recall sau drift 0,91 khi gắn cờ khoảng 10% giao dịch (precision 0,23).
# Trên toàn test: recall 0,88 với 11,5% cảnh báo, so với 0,79 và 5,4% của ngưỡng 0,5. Tỉ lệ step đủ tin cậy có recall ≥ 90% tăng từ 37% lên 54%.
#
# **5. Trước drift, conformal hơi thận trọng:** tỉ lệ cảnh báo tăng từ khoảng 8% lên 12% để recall nhích từ 0,86 lên 0,88, vì tập hiệu chỉnh 5 step
# chứa cả các step có illicit bị chấm thấp (step 40, 42 với nhiều ca HARD) nên ngưỡng bị kéo xuống.
#
# **Thông điệp cho báo cáo:** muốn có bảo đảm recall khi có drift thì phải cập nhật **cả mô hình lẫn ngưỡng**. Ngưỡng thích nghi trên một mô hình tĩnh chỉ
# đổi gian lận bị bỏ sót thành hàng nghìn cảnh báo nhầm. ACI có bảo đảm về tỉ lệ bỏ sót trung bình **dài hạn**, nhưng trong 7 step sau drift với vài chục
# illicit mỗi step, bảo đảm dài hạn chưa kịp phát huy.
