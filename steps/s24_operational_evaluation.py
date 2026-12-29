# -*- coding: utf-8 -*-
"""Bước 24 — Đánh giá vận hành: cảnh báo trên toàn bộ giao dịch, hiệu chỉnh xác suất, chi phí, bootstrap theo step

Bước bổ sung. Chạy từ bất kỳ đâu: ``python steps/s24_operational_evaluation.py`` (cần đã chạy bước 6, 20 và 22).
Không huấn luyện mô hình mới: chỉ đọc dự đoán đã lưu. Đầu ra ghi vào ``outputs/``.
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import matplotlib
matplotlib.use('Agg')
import elliptic_utils as U
from elliptic_utils import show as display

# %% [markdown]
# # Bước 24 — Đánh giá vận hành
#
# Các bước trước đánh giá mô hình theo cách của nghiên cứu. Bước này kiểm tra lại bốn điểm mà một người triển khai sẽ hỏi, và mà các con số
# trước đó có thể đang nói quá:
#
# | Câu hỏi | Vì sao cần | Cách làm |
# |---|---|---|
# | **A. Cảnh báo trên toàn bộ giao dịch** | Bước 17, 23 tính tỉ lệ cảnh báo chỉ trên giao dịch có nhãn (khoảng 23% tổng số). Khi triển khai, mọi giao dịch đều được chấm điểm | ACI trên dòng điểm XGB online (bước 22), đếm cảnh báo trên mọi nút của step; precision có cận dưới khi coi mọi cảnh báo vào giao dịch không nhãn là báo nhầm |
# | **B. Hiệu chỉnh xác suất** | XGB học trên dữ liệu SMOTE (tỉ lệ illicit bị đẩy lên 50%) nên xác suất bị thổi phồng; ngưỡng 0,5 và mọi phép tính chi phí giả định xác suất đúng | Brier, ECE (10 ngăn), tỉ lệ dự đoán trung bình so với tỉ lệ thật, theo giai đoạn |
# | **C. Chi phí** | Điều tra một giao dịch tốn công; bỏ sót một vụ gian lận tốn hơn nhiều. F1 không phản ánh đánh đổi đó | Chi phí = số cảnh báo × 1 + số illicit bỏ sót × R, với R = 10, 50, 200; so ngưỡng 0,5, ngưỡng Bayes 1/(1 + R) và ngưỡng tối thiểu chi phí chọn trên dev |
# | **D. Bootstrap theo step** | Bootstrap của bước 10 lấy mẫu lại từng giao dịch, coi chúng độc lập, trong khi giao dịch cùng step tương quan mạnh; khoảng tin cậy vì vậy quá hẹp | Lấy mẫu lại **cả step** (block bootstrap), so với bootstrap theo giao dịch |
#
# Độ trễ nhãn (d = 3, 5) và nhãn một phần (ngân sách 2/5/10%) đã có ở bước 9, 13, 16; README đưa chúng lên cạnh kết quả chính.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, warnings
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
FOLDS = list(SPL['folds'])
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
ALPHA, K_CAL, GAMMA, START = 0.10, 5, 0.005, 20          # như bước 17 và 23
COSTS = [10, 50, 200]
N_BOOT = 1000

c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
S20 = pickle.load(open(OUT / 'step20_cache.pkl', 'rb'))
S22 = pickle.load(open(OUT / 'step22_cache.pkl', 'rb'))
SEEDS6 = sorted({k[3] for k in c6 if k[0] == 'final' and k[1] == 'XGB' and k[2] == TECH})
SEEDS22 = sorted({k[2] for k in S22 if k[0] == 'online' and k[1] == 'XGB'})
TEST = IDX6['final']; st_te, y_te = st[TEST], y[TEST]
ALL = {t: np.where(st == t)[0] for t in range(START, 50)}                       # mọi giao dịch của step
LAB = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(START, 50)}  # giao dịch có nhãn
print('Seed bước 6:', SEEDS6, '| seed bước 22:', SEEDS22)

# %% [markdown]
# ## 24.1 Cảnh báo trên toàn bộ giao dịch

# %%
def conformal_thr(cal, alpha):
    n = len(cal)
    if n == 0: return 0.5
    k = int(np.floor(alpha * (n + 1)))
    return -np.inf if k < 1 else float(np.sort(cal)[min(k, n) - 1])

def alerts_by_step(sc, method):
    """Ngưỡng theo step (0,5 hoặc ACI như bước 17), rồi đếm cảnh báo trên giao dịch có nhãn và trên mọi giao dịch."""
    thr, a_t, rows = {}, ALPHA, []
    for t in range(START, 50):
        if method == 'ACI':
            hist = [h for h in range(t - K_CAL, t) if h >= START]
            cal = np.concatenate([sc[LAB[h]][y[LAB[h]] == 1] for h in hist]) if hist else np.array([])
            if t - 1 >= START:
                ih = LAB[t - 1][y[LAB[t - 1]] == 1]
                if len(ih): a_t = a_t + GAMMA * (ALPHA - np.mean(sc[ih] < thr[t - 1]))
            thr[t] = conformal_thr(cal, a_t) if a_t < 1 else np.inf
        else:
            thr[t] = 0.5
        lab, alln = LAB[t], ALL[t]
        fl, ill = sc[lab] >= thr[t], y[lab] == 1
        rows.append({'step': t, 'n có nhãn': len(lab), 'n tất cả': len(alln), 'illicit': int(ill.sum()), 'tp': int((fl & ill).sum()),
                     'cảnh báo (có nhãn)': int(fl.sum()), 'cảnh báo (tất cả)': int((sc[alln] >= thr[t]).sum())})
    return pd.DataFrame(rows).set_index('step')

def pooled_alerts(ps, a, b):
    q = ps.loc[a:b]
    tp, ill = q.tp.sum(), q.illicit.sum()
    fl_lab, fl_all = q['cảnh báo (có nhãn)'].sum(), q['cảnh báo (tất cả)'].sum()
    return {'recall': tp / ill,
            '% cảnh báo / có nhãn': 100 * fl_lab / q['n có nhãn'].sum(),
            '% cảnh báo / tất cả': 100 * fl_all / q['n tất cả'].sum(),
            'cảnh báo mỗi step (tất cả)': fl_all / len(q),
            'precision (có nhãn)': tp / fl_lab if fl_lab else np.nan,
            'precision cận dưới (tất cả)': tp / fl_all if fl_all else np.nan}

rows = []
for method in ['Ngưỡng 0,5', 'ACI']:
    for s in SEEDS22:
        ps = alerts_by_step(S22[('online', 'XGB', s)].astype(np.float64), method)
        for per, (a, b) in PERIODS.items():
            rows.append({'Cách': f'XGB online + {method}', 'seed': s, 'period': per, **pooled_alerts(ps, a, b)})
AL = pd.DataFrame(rows)
ATAB = AL.groupby(['Cách', 'period'], sort=False).mean(numeric_only=True).drop(columns='seed')
display(ATAB.round(3))

# %% [markdown]
# **Cách đọc:** "precision (có nhãn)" là số các bước trước báo cáo. "Precision cận dưới" coi mọi cảnh báo rơi vào giao dịch không nhãn là báo nhầm, nên là
# kịch bản xấu nhất; precision thật nằm giữa hai con số, vì một phần giao dịch không nhãn có thể là gian lận chưa bị phát hiện.

# %% [markdown]
# ## 24.2 Hiệu chỉnh xác suất

# %%
def ece(yt, p, bins=10):
    edges_ = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges_) - 1, 0, bins - 1)
    return float(sum(abs(yt[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))

STREAMS = {'XGB tĩnh (bước 6)': {s: c6[('final', 'XGB', TECH, s)] for s in SEEDS6},
           'XGB online (bước 22)': {s: S22[('online', 'XGB', s)][TEST].astype(np.float64) for s in SEEDS22}}
rows = []
for name, by_seed in STREAMS.items():
    for s, sc in by_seed.items():
        for per, (a, b) in PERIODS.items():
            k = (st_te >= a) & (st_te <= b)
            rows.append({'Dòng điểm': name, 'seed': s, 'period': per, 'Brier': float(np.mean((sc[k] - y_te[k]) ** 2)), 'ECE': ece(y_te[k], sc[k]),
                         'xác suất TB (%)': 100 * sc[k].mean(), 'tỉ lệ illicit thật (%)': 100 * y_te[k].mean()})
CAL = pd.DataFrame(rows).groupby(['Dòng điểm', 'period'], sort=False).mean(numeric_only=True).drop(columns='seed')
display(CAL.round(4))

# %% [markdown]
# ## 24.3 Chi phí: điều tra so với bỏ sót
#
# Chi phí của một step = (số cảnh báo) × 1 + (số illicit bỏ sót) × R. R là tỉ lệ "một vụ bỏ sót đắt bằng bao nhiêu lần điều tra một giao dịch"; dự án không
# có số liệu chi phí thật nên thử ba mức. Báo cáo chi phí trên 1 000 giao dịch có nhãn, và mức "không mô hình" để so: cảnh báo tất cả (chi phí = 1 000)
# hoặc không cảnh báo gì (chi phí = R × số illicit). Ba cách chọn ngưỡng:
# - **0,5**: mặc định của dự án;
# - **Bayes 1/(1 + R)**: tối ưu nếu xác suất được hiệu chỉnh đúng;
# - **Chọn trên dev**: ngưỡng có chi phí thấp nhất trên dev (3 fold với mô hình tĩnh; step 20–34 với mô hình online).

# %%
def cost(yt, sc, thr, R):
    fl = sc >= thr
    return fl.sum() + R * ((~fl) & (yt == 1)).sum()

GRID = np.unique(np.r_[np.linspace(0.001, 0.999, 400), [0.5]])

def dev_threshold(pairs, R):
    """pairs: danh sách (y, điểm) trên dev; trả về ngưỡng có tổng chi phí nhỏ nhất."""
    return float(GRID[np.argmin([sum(cost(yy, ss, g, R) for yy, ss in pairs) for g in GRID])])

DEV_STEPS = np.where(U.tabular_mask(nodes, (START, 34)))[0]
rows = []
for R in COSTS:
    for name, by_seed in STREAMS.items():
        for s, sc in by_seed.items():
            if name.startswith('XGB tĩnh'):
                dev = [(y[IDX6[f]], c6[(f, 'XGB', TECH, s)]) for f in FOLDS]
            else:
                dev = [(y[DEV_STEPS], S22[('online', 'XGB', s)][DEV_STEPS].astype(np.float64))]
            thrs = {'0,5': 0.5, 'Bayes 1/(1+R)': 1 / (1 + R), 'Chọn trên dev': dev_threshold(dev, R)}
            for per, (a, b) in PERIODS.items():
                k = (st_te >= a) & (st_te <= b); n = k.sum()
                r = {'R': R, 'Dòng điểm': name, 'seed': s, 'period': per,
                     'Không mô hình': 1000 * min(n, R * y_te[k].sum()) / n}
                for tn, tv in thrs.items():
                    r[tn] = 1000 * cost(y_te[k], sc[k], tv, R) / n
                r['ngưỡng dev'] = thrs['Chọn trên dev']
                rows.append(r)
CO = pd.DataFrame(rows)
COTAB = CO.groupby(['R', 'Dòng điểm', 'period'], sort=False).mean(numeric_only=True).drop(columns='seed')
display(COTAB.drop(columns='ngưỡng dev').round(1))
print('Ngưỡng chọn trên dev (trung bình seed):')
display(CO.groupby(['R', 'Dòng điểm'], sort=False)['ngưỡng dev'].mean().unstack('Dòng điểm').round(3))

# %% [markdown]
# ## 24.4 Bootstrap theo step so với theo giao dịch

# %%
rng = np.random.default_rng(0)

def boot_diff(score_a, score_b, steps, yt, st_, block):
    """Chênh lệch PR-AUC (A − B, trung bình qua seed) với khoảng tin cậy 95%; block=True lấy mẫu lại cả step."""
    uniq = np.array(sorted(set(steps)))
    pos = {t: np.where(st_ == t)[0] for t in uniq}
    base = np.where(np.isin(st_, uniq))[0]
    diffs = []
    for _ in range(N_BOOT):
        if block:
            idx = np.concatenate([pos[t] for t in rng.choice(uniq, len(uniq), replace=True)])
        else:
            idx = rng.choice(base, len(base), replace=True)
        if yt[idx].sum() == 0: continue
        diffs.append(np.mean([average_precision_score(yt[idx], s[idx]) for s in score_a]) - np.mean([average_precision_score(yt[idx], s[idx]) for s in score_b]))
    point = np.mean([average_precision_score(yt[base], s[base]) for s in score_a]) - np.mean([average_precision_score(yt[base], s[base]) for s in score_b])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi

static = [c6[('final', 'XGB', TECH, s)] for s in SEEDS6]
online = [S22[('online', 'XGB', s)][TEST].astype(np.float64) for s in SEEDS22]
sage = [S20[('SAGE', 'Đầy đủ', 'thật', s, 'final')]['scores'] for s in SEEDS6]
COMPARE = [('XGB online − XGB tĩnh', online, static, (43, 49)),
           ('XGB online − XGB tĩnh', online, static, (35, 42)),
           ('XGB tĩnh − GraphSAGE', static, sage, (35, 49)),
           ('XGB tĩnh − GraphSAGE', static, sage, (43, 49))]
rows = []
for name, A, B, (a, b) in COMPARE:
    steps = range(a, b + 1)
    for block in [False, True]:
        pt, lo, hi = boot_diff(A, B, steps, y_te, st_te, block)
        rows.append({'So sánh': name, 'Giai đoạn': f'{a}–{b}', 'Bootstrap': 'theo step' if block else 'theo giao dịch',
                     'Chênh lệch PR-AUC': pt, 'CI 2,5%': lo, 'CI 97,5%': hi, 'Độ rộng CI': hi - lo, 'Có ý nghĩa': bool(lo > 0 or hi < 0)})
BT = pd.DataFrame(rows)
display(BT.round(3))

# %% [markdown]
# ## 24.5 Hình và lưu kết quả

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
aci = AL[AL['Cách'] == 'XGB online + ACI'].groupby('period', sort=False).mean(numeric_only=True)
per_lab = list(PERIODS)
xs = np.arange(len(per_lab))
ax[0].bar(xs - 0.2, [aci.loc[p, '% cảnh báo / có nhãn'] for p in per_lab], 0.4, color='#2a78d6', label='trên giao dịch có nhãn')
ax[0].bar(xs + 0.2, [aci.loc[p, '% cảnh báo / tất cả'] for p in per_lab], 0.4, color='#eb6834', label='trên mọi giao dịch')
ax[0].set_xticks(xs); ax[0].set_xticklabels([p.split(' (')[0] for p in per_lab]); ax[0].set_ylabel('% giao dịch bị cảnh báo')
ax[0].set_title('A. XGB online + ACI: tỉ lệ cảnh báo', loc='left'); ax[0].legend(frameon=False, fontsize=8.5); ax[0].grid(alpha=0.25, axis='y')
for name, color in [('XGB tĩnh (bước 6)', '#eb6834'), ('XGB online (bước 22)', '#2a78d6')]:
    k = (st_te >= 35)
    sc = np.mean(list(STREAMS[name].values()), axis=0)[k]; yt = y_te[k]
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(sc, bins) - 1, 0, 9)
    px = [sc[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]; py = [yt[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
    ax[1].plot(px, py, marker='o', color=color, lw=2, label=name)
ax[1].plot([0, 1], [0, 1], ls=':', color='#52514e', lw=1); ax[1].set_xlabel('Xác suất dự đoán (trung bình ngăn)'); ax[1].set_ylabel('Tỉ lệ illicit thật')
ax[1].set_title('B. Đường hiệu chỉnh trên test (35–49)', loc='left'); ax[1].legend(frameon=False, fontsize=8.5); ax[1].grid(alpha=0.25)
sub = BT.copy(); sub['nhãn'] = sub['So sánh'] + ' · ' + sub['Giai đoạn']
labels = list(dict.fromkeys(sub['nhãn']))
for j, (bt, color, dy) in enumerate([('theo giao dịch', '#c3c2b7', -0.15), ('theo step', '#2a78d6', 0.15)]):
    q = sub[sub['Bootstrap'] == bt].set_index('nhãn').loc[labels]
    yy = np.arange(len(labels)) + dy
    ax[2].errorbar(q['Chênh lệch PR-AUC'], yy, xerr=[q['Chênh lệch PR-AUC'] - q['CI 2,5%'], q['CI 97,5%'] - q['Chênh lệch PR-AUC']], fmt='o', color=color, capsize=3, label=f'bootstrap {bt}')
ax[2].axvline(0, color='#52514e', lw=0.8); ax[2].set_yticks(range(len(labels))); ax[2].set_yticklabels(labels, fontsize=8)
ax[2].set_xlabel('Chênh lệch PR-AUC, khoảng tin cậy 95%'); ax[2].set_title('D. Bootstrap theo step rộng hơn', loc='left'); ax[2].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'fig36_operational.png', bbox_inches='tight'); plt.close('all')

ATAB.to_csv(OUT / 'step24_alerts_table.csv'); CAL.to_csv(OUT / 'step24_calibration_table.csv')
COTAB.to_csv(OUT / 'step24_cost_table.csv'); BT.to_csv(OUT / 'step24_bootstrap_table.csv', index=False)
(OUT / 'step24_summary.json').write_text(json.dumps({
    'alerts': {f'{m} · {p}': {c: round(float(v), 4) for c, v in row.items()} for (m, p), row in ATAB.iterrows()},
    'calibration': {f'{m} · {p}': {c: round(float(v), 4) for c, v in row.items()} for (m, p), row in CAL.iterrows()},
    'cost': {f'R={R} · {m} · {p}': {c: round(float(v), 2) for c, v in row.items()} for (R, m, p), row in COTAB.iterrows()},
    'bootstrap': BT.round(4).to_dict(orient='records')}, ensure_ascii=False, indent=1))
print('Đã lưu step24_alerts_table.csv, step24_calibration_table.csv, step24_cost_table.csv, step24_bootstrap_table.csv, step24_summary.json, fig36')

# %% [markdown]
# ### Đọc kết quả 24 (5 seed cho XGB tĩnh, 3 seed cho XGB online; bootstrap 1 000 lần)
# **A. Tính trên mọi giao dịch, ACI đắt gấp đôi so với con số trước đây.**
#
# | XGB online | Recall | % cảnh báo / có nhãn | % cảnh báo / mọi giao dịch | Cảnh báo mỗi step | Precision (có nhãn) | Precision cận dưới |
# |---|---|---|---|---|---|---|
# | Ngưỡng 0,5 · trước drift | 0,86 | 8,3 | 7,2 | 341 | 0,97 | 0,29 |
# | Ngưỡng 0,5 · sau drift | 0,38 | 1,1 | 2,6 | 108 | 0,89 | 0,09 |
# | ACI · trước drift | 0,87 | 12,1 | 16,2 | 767 | 0,68 | 0,13 |
# | **ACI · sau drift** | **0,92** | 11,1 | **23,5** | **996** | 0,21 | **0,02** |
#
# Bước 17 và 23 báo "recall khoảng 0,91 với khoảng 10% giao dịch bị cảnh báo"; con số đó chỉ đúng **trên giao dịch có nhãn**. Khi chấm điểm mọi giao dịch như
# lúc triển khai, ACI sau drift gắn cờ **23,5%** giao dịch, khoảng 1 000 cảnh báo mỗi step, vì mô hình chấm giao dịch không nhãn cao hơn giao dịch licit đã
# biết. Precision thật nằm giữa 0,02 (coi mọi cảnh báo vào giao dịch không nhãn là nhầm) và 0,21. Kết luận đúng: **cam kết recall 90% sau drift là có thể,
# nhưng tốn khoảng một phần tư khối lượng giao dịch**; với ngưỡng 0,5, khối lượng chỉ 2,6% nhưng recall 0,38.
#
# **B. Xác suất trung bình đúng, nhưng vùng giữa bị lệch.** Trước drift XGB tĩnh có xác suất trung bình 8,9% so với tỉ lệ thật 9,4%, ECE 0,012; sau drift
# đoán thấp (1,3% so với 2,6%), ECE 0,029. XGB online giữ ECE khoảng 0,01 ở mọi giai đoạn. ECE nhỏ vì phần lớn giao dịch có điểm gần 0; đường hiệu chỉnh
# (hình 36B) cho thấy XGB tĩnh (học trên SMOTE) **quá tự tin ở vùng 0,3–0,5** (tỉ lệ thật chỉ khoảng 0,1), còn XGB online thì ngược lại, thiếu tự tin. Hệ quả:
# ngưỡng Bayes 1/(1 + R) chỉ đáng tin với mô hình online.
#
# **C. Chi phí trên 1 000 giao dịch có nhãn (điều tra = 1, bỏ sót = R):**
#
# | R | Mô hình · giai đoạn | Không mô hình | Ngưỡng 0,5 | Bayes | Chọn trên dev |
# |---|---|---|---|---|---|
# | 10 | XGB tĩnh · sau drift | 256 | 257 | 270 | 285 |
# | 10 | XGB online · sau drift | 256 | 169 | 112 | **103** |
# | 50 | XGB tĩnh · sau drift | 1 000 | 1 258 | 1 142 | 970 |
# | 50 | XGB online · sau drift | 1 000 | 802 | 267 | **256** |
# | 200 | XGB tĩnh · sau drift | 1 000 | 5 015 | 3 731 | 2 713 |
# | 200 | XGB online · sau drift | 1 000 | 3 174 | 452 | **357** |
#
# - Sau drift, **mô hình tĩnh không đáng dùng về chi phí**: ở R = 10 ngang với không dùng mô hình; ở R ≥ 50 còn đắt hơn điều tra toàn bộ giao dịch.
# - Với mô hình online, ngưỡng 0,5 xa tối ưu khi bỏ sót đắt: ngưỡng chọn trên dev giảm chi phí 40% (R = 10) đến 89% (R = 200). Ngưỡng dev rất thấp
#   (0,035 ở R = 10; khoảng 0,002 ở R = 50; chạm đáy lưới 0,001 ở R = 200), tức gần như "điều tra mọi giao dịch có điểm không quá thấp".
# - Trước drift (bảng đầy đủ ở `step24_cost_table.csv`), ngưỡng chọn trên dev tốt hơn 0,5 ở mọi R, trừ XGB tĩnh ở R = 10 (221 so với 215). Tỉ lệ R thật phải lấy từ nghiệp vụ; ba mức ở đây
#   chỉ minh họa hướng thay đổi.
#
# **D. Bootstrap theo step cho khoảng tin cậy rộng gấp 2–4 lần, nhưng kết luận chính đứng vững.**
#
# | So sánh (PR-AUC) | Giai đoạn | Chênh lệch | CI theo giao dịch | CI theo step |
# |---|---|---|---|---|
# | XGB online − tĩnh | 43–49 | +0,638 | [0,572; 0,700] | [0,265; 0,797] |
# | XGB online − tĩnh | 35–42 | +0,014 | [0,009; 0,020] | [0,001; 0,026] |
# | XGB tĩnh − GraphSAGE | 35–49 | +0,068 | [0,053; 0,082] | [0,030; 0,127] |
# | XGB tĩnh − GraphSAGE | 43–49 | +0,005 | [−0,011; 0,020] | [−0,050; 0,034] |
#
# Lợi ích của huấn luyện lại sau drift và khoảng cách XGB − GraphSAGE trên toàn test vẫn có ý nghĩa khi lấy mẫu lại cả step; lợi ích của huấn luyện lại trước
# drift chỉ vừa đủ (cận dưới 0,001). Các khoảng tin cậy theo giao dịch ở bước 10 nên đọc là cận dưới của độ bất định.
