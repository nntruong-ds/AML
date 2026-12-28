# -*- coding: utf-8 -*-
"""Bước 23 — Mở rộng: gộp hàng xóm theo lớp dự đoán (hybrid cây × đồ thị) và conformal khuếch tán DAPS + ACI

Bước bổ sung (phần GNN). Chạy từ bất kỳ đâu: ``python steps/s23_graph_hybrid_conformal.py`` (cần đã chạy bước 6, 19 và 22).
Đầu ra ghi vào ``outputs/``.
"""
# %%
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import matplotlib
matplotlib.use('Agg')
import elliptic_utils as U
import gnn_utils as G
from elliptic_utils import show as display


# %% [markdown]
# # Bước 23 — Hai mở rộng dùng đồ thị theo cách khác
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## A. Gộp hàng xóm theo lớp dự đoán (cây × đồ thị)
# GADBench (NeurIPS 2023) cho thấy cây cộng gộp hàng xóm là mạnh nhất trên các bộ dữ liệu gian lận, nhưng trên Elliptic chỉ thêm dưới 1 điểm AUPRC, vì 72
# đặc trưng aggregate đã là thống kê hàng xóm. Ý tưởng của GAGA (WWW 2023), PMP (ICLR 2024) và GHRN (WWW 2023) là gộp hàng xóm **tách theo lớp** để hàng
# xóm khác lớp không làm loãng tín hiệu; trên đồ thị này nút test không có hàng xóm có nhãn (không có cạnh giữa các step), nên dùng **lớp dự đoán**:
#
# 1. **Tầng 1:** XGB (công thức bước 6) cho điểm p̂ của **mọi nút**, kể cả không nhãn. Với các step train, p̂ là dự đoán **ngoài fold**: chia các step train
#    thành 5 khối liên tiếp, mỗi khối được chấm bằng mô hình huấn luyện trên 4 khối còn lại, nên nhãn của một nút không bao giờ lọt vào đặc trưng của chính nó
#    hay của hàng xóm cùng step. Các step đánh giá được chấm bằng mô hình huấn luyện trên toàn bộ step train.
# 2. **Đặc trưng mới (không dùng nhãn):** TB và lớn nhất của p̂ trên hàng xóm vào, hàng xóm ra; số hàng xóm có p̂ ≥ 0,5; p̂ lớn nhất trong 2 bước; TB của 10 đặc
#    trưng quan trọng nhất trên **hàng xóm dự đoán illicit** và trên **hàng xóm dự đoán licit**, tách riêng.
# 3. **Tầng 2:** XGB trên 183 đặc trưng + 27 đặc trưng mới. Quy tắc dự án: chỉ chấp nhận nếu PR-AUC dev tăng ≥ 0,005 so với XGB.
#
# ## B. Conformal khuếch tán (DAPS) kết hợp ACI
# DAPS (Zargarbashi et al., ICML 2023) làm mượt điểm không phù hợp qua cạnh trước khi tính ngưỡng conformal, để tập dự đoán gọn hơn, dựa trên giả định **đồng
# loại**. Chưa có công trình nào kết hợp conformal trên đồ thị với ACI (Gibbs & Candès 2021). Ở đây: điểm ŝ = (1 − λ)·p + λ·TB(p của hàng xóm) trên dòng điểm
# online của bước 22 (XGB và GraphSAGE, đủ điểm cho cả nút không nhãn), rồi áp **ACI giống bước 17** (mục tiêu recall 90%, hiệu chỉnh trên illicit của 5 step
# gần nhất đã có nhãn, γ = 0,005 như bước 17 chọn). λ ∈ {0; 0,25; 0,5; 0,75} chọn trên dev (step 25–34): trong các λ có recall dev ≥ 0,88, lấy λ có tỉ lệ cảnh
# báo dev thấp nhất. Giả thuyết: khuếch tán giúp lúc đồ thị còn đồng loại nhưng hại sau drift, khi hàng xóm của giao dịch gian lận chủ yếu là giao dịch hợp pháp.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
import scipy.sparse as sp
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
SEEDS = U.seeds(5); MIN_GAIN = 0.005
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
COLS_ALL = groups['local'] + groups['aggregate'] + groups['augmented'] + ['aug_missing']
N_BLOCKS, TOP_K = 5, 10
GA = G.Graph(np.arange(N), edges, N)
A_in = (sp.coo_matrix((np.ones(edges.shape[1]), (edges[1], edges[0])), shape=(N, N)).tocsr() > 0).astype(np.float32)   # hàng v: các u có u → v
A_out = A_in.T.tocsr()
A_und = GA.undirected().tocsr()
A2 = ((A_und @ A_und + A_und) > 0).astype(np.float32); A2.setdiag(0); A2.eliminate_zeros(); A2 = A2.tocsr()

def nb_mean(A, v):
    deg = np.asarray(A.sum(1)).ravel()
    return np.divide(A @ v, deg if v.ndim == 1 else deg[:, None], out=np.zeros_like(A @ v), where=(deg > 0) if v.ndim == 1 else (deg > 0)[:, None])

def nb_max(A, v):
    return np.asarray(A.multiply(v[None, :]).max(axis=1).todense()).ravel()

def stage2_features(p, Z, top):
    pred = (p >= 0.5).astype(np.float32)
    A_ill, A_lic = A_und.multiply(pred[None, :]).tocsr(), A_und.multiply(1 - pred[None, :]).tocsr()
    F = [nb_mean(A_in, p), nb_max(A_in, p), nb_mean(A_out, p), nb_max(A_out, p), A_und @ pred, nb_max(A2, p)]
    return np.column_stack(F + [nb_mean(A_ill, Z[:, top]), nb_mean(A_lic, Z[:, top])]).astype(np.float32)

# %% [markdown]
# ## A. Gộp hàng xóm theo lớp dự đoán

# %%
CACHE = OUT / 'step23_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step22_cache.pkl', ROOT / 'gnn_utils.py']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for sp_ in SPLITS:
    todo = [s for s in SEEDS if ('hybrid', sp_, s) not in store]
    if not todo: continue
    (a, b), (c, d) = SPLITS[sp_]
    Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (a, b))]).transform(X)[COLS_ALL].to_numpy(np.float32)
    trl, evl = np.where(U.tabular_mask(nodes, (a, b)))[0], np.where(U.tabular_mask(nodes, (c, d)))[0]
    blocks = np.array_split(np.arange(a, b + 1), N_BLOCKS)
    for seed in todo:
        p = np.zeros(N, dtype=np.float32)
        for blk in blocks:                                            # tầng 1: dự đoán ngoài fold cho các step train
            inb = np.isin(st, blk)
            fit_rows = trl[~inb[trl]]
            m1 = U.fit_model('XGB', TECH, Z[fit_rows], y[fit_rows], seed)
            p[inb] = m1.predict_proba(Z[inb])[:, 1]
        m_full = U.fit_model('XGB', TECH, Z[trl], y[trl], seed)
        ev_all = U.steps_mask(nodes, (c, d))
        p[ev_all] = m_full.predict_proba(Z[ev_all])[:, 1]
        top = np.argsort(-m_full.feature_importances_)[:TOP_K]
        F2 = np.hstack([Z, stage2_features(p, Z, top)])
        store[('hybrid', sp_, seed)] = {'scores': U.fit_predict('XGB', TECH, F2[trl], y[trl], F2[evl], seed), 'stage1': p[evl]}
    U.cache_save(CACHE, store, __file__, DEPS)
    print(f'hybrid · {sp_}: xong ({time.time() - t0:.0f}s)', flush=True)

c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
rows = []
for name, get in [('XGB (bước 6)', lambda sp_, s: c6[(sp_, 'XGB', TECH, s)]), ('XGB + gộp theo lớp dự đoán', lambda sp_, s: store[('hybrid', sp_, s)]['scores'])]:
    for s in SEEDS:
        r = {'Cách': name, 'seed': s, 'PR-AUC dev': np.mean([U.evaluate(y[IDX6[f]], get(f, s))['pr_auc'] for f in FOLDS])}
        sc, stt, yt = get('final', s), st[IDX6['final']], y[IDX6['final']]
        for per, (lo, hi) in PERIODS.items():
            k = (stt >= lo) & (stt <= hi)
            ev = U.evaluate(yt[k], sc[k], 0.5)
            r[f'PR-AUC {per}'], r[f'F1 {per}'] = ev['pr_auc'], ev['f1']
        rows.append(r)
HYB = pd.DataFrame(rows)
HTAB = HYB.groupby('Cách', sort=False).mean().drop(columns='seed')
gain = HTAB.loc['XGB + gộp theo lớp dự đoán', 'PR-AUC dev'] - HTAB.loc['XGB (bước 6)', 'PR-AUC dev']
HYB_ADOPT = bool(gain >= MIN_GAIN)
display(HTAB.round(4))
print(f'PR-AUC dev: {gain:+.4f} → {"chấp nhận" if HYB_ADOPT else "không chấp nhận"} theo quy tắc +0,005')

# %% [markdown]
# ## B. Conformal khuếch tán DAPS + ACI

# %%
S22 = pickle.load(open(OUT / 'step22_cache.pkl', 'rb'))
SEEDS22 = sorted({k[2] for k in S22 if k[0] == 'online'})
ALPHA, K_CAL, GAMMA = 0.10, 5, 0.005
LAMS = [0.0, 0.25, 0.5, 0.75]
START, DEV_EVAL = 20, (25, 34)
STEP_G = {t: G.Graph(np.where(st == t)[0], edges, N) for t in range(START, 50)}
LAB = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(START, 50)}

def conformal_thr(cal, alpha):
    n = len(cal)
    if n == 0: return 0.5
    k = int(np.floor(alpha * (n + 1)))
    return -np.inf if k < 1 else float(np.sort(cal)[min(k, n) - 1])

def run_aci(raw, lam):
    """Điểm khuếch tán theo từng step (chỉ dùng điểm, không dùng nhãn), rồi ACI như bước 17."""
    sc = np.full(N, np.nan)
    for t, g in STEP_G.items():
        sc[g.idx] = G.diffuse_scores(raw[g.idx], g, lam)
    thr, a_t, rows = {}, ALPHA, []
    for t in range(START, 50):
        hist = [h for h in range(t - K_CAL, t) if h >= START]
        cal = np.concatenate([sc[LAB[h]][y[LAB[h]] == 1] for h in hist]) if hist else np.array([])
        if t - 1 >= START:
            ih = LAB[t - 1][y[LAB[t - 1]] == 1]
            if len(ih): a_t = a_t + GAMMA * (ALPHA - np.mean(sc[ih] < thr[t - 1]))
        thr[t] = conformal_thr(cal, a_t) if a_t < 1 else np.inf
        lab = LAB[t]; flag = sc[lab] >= thr[t]; ill = y[lab] == 1
        rows.append({'step': t, 'n': len(lab), 'illicit': int(ill.sum()), 'flagged': int(flag.sum()), 'tp': int((flag & ill).sum())})
    return pd.DataFrame(rows).set_index('step')

def pooled(ps, a, b):
    q = ps.loc[a:b]
    tp, fl, ill, n = q.tp.sum(), q.flagged.sum(), q.illicit.sum(), q.n.sum()
    return {'recall': tp / ill, 'tỉ lệ cảnh báo (%)': 100 * fl / n, 'precision': tp / fl if fl else np.nan}

rows = []
for m in ['XGB', 'SAGE']:
    for lam in LAMS:
        for s in SEEDS22:
            ps = run_aci(S22[('online', m, s)].astype(np.float64), lam)
            for per, (a, b) in {'Dev (25–34)': DEV_EVAL, **PERIODS}.items():
                rows.append({'Dòng điểm': f'{m} online', 'λ': lam, 'seed': s, 'period': per, **pooled(ps, a, b)})
CP = pd.DataFrame(rows); CP.to_csv(OUT / 'step23_conformal_results.csv', index=False)
CTAB = CP.groupby(['Dòng điểm', 'λ', 'period'], sort=False)[['recall', 'tỉ lệ cảnh báo (%)', 'precision']].mean().unstack('period')
display(CTAB.round(3))
LAM_SEL = {}
for stream in CTAB.index.get_level_values(0).unique():
    dv = CTAB.loc[stream]
    okl = dv[dv[('recall', 'Dev (25–34)')] >= 0.88]
    LAM_SEL[stream] = float(okl[('tỉ lệ cảnh báo (%)', 'Dev (25–34)')].idxmin()) if len(okl) else 0.0
print('λ chọn trên dev:', LAM_SEL)

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={'width_ratios': [1, 1.2, 1.2]})
cols = ['PR-AUC dev', 'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)']
xs = np.arange(len(cols))
for j, (name, color) in enumerate([('XGB (bước 6)', '#eb6834'), ('XGB + gộp theo lớp dự đoán', '#8f1d4a')]):
    ax[0].bar(xs + (j - 0.5) * 0.35, HTAB.loc[name, cols], 0.35, color=color, label=name)
ax[0].set_xticks(xs); ax[0].set_xticklabels(['Dev', 'Trước drift', 'Sau drift']); ax[0].set_ylabel('PR-AUC')
ax[0].set_title('A. Gộp hàng xóm theo lớp dự đoán', loc='left'); ax[0].legend(frameon=False, fontsize=8); ax[0].grid(alpha=0.25, axis='y')
for a_, metric, title in [(ax[1], 'recall', 'B. Recall (mục tiêu 90%)'), (ax[2], 'tỉ lệ cảnh báo (%)', 'B. % giao dịch bị cảnh báo')]:
    for stream, mk in [('XGB online', 'o'), ('SAGE online', 's')]:
        for per, color in [('Test đầu (35–42)', '#2a78d6'), ('Test cuối (43–49)', '#d6336c')]:
            vals = [CTAB.loc[(stream, lam), (metric, per)] for lam in LAMS]
            a_.plot(LAMS, vals, marker=mk, color=color, lw=1.8, ls='-' if stream.startswith('XGB') else '--', label=f'{stream} · {per.split(" (")[0]}')
    a_.set_xlabel('λ (0 = không khuếch tán)'); a_.set_title(title, loc='left'); a_.grid(alpha=0.25)
ax[1].axhline(0.9, color='#52514e', ls=':', lw=1); ax[1].legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig(OUT / 'fig35_graph_hybrid_conformal.png', bbox_inches='tight'); plt.close('all')

HTAB.to_csv(OUT / 'step23_hybrid_table.csv'); CTAB.to_csv(OUT / 'step23_conformal_table.csv')
(OUT / 'step23_summary.json').write_text(json.dumps({
    'hybrid_gain_dev': round(float(gain), 4), 'hybrid_adopted': HYB_ADOPT,
    'hybrid': {n: {c: round(float(v), 4) for c, v in row.items()} for n, row in HTAB.iterrows()},
    'lambda_selected': LAM_SEL,
    'conformal': {f'{s} · λ={l}': {f'{p} · {c}': round(float(v), 4) for (c, p), v in row.items()} for (s, l), row in CTAB.iterrows()}},
    ensure_ascii=False, indent=1))
print('Đã lưu step23_hybrid_table.csv, step23_conformal_table.csv, step23_conformal_results.csv, step23_summary.json, fig35')

# %% [markdown]
# ### Đọc kết quả 23 (lần chạy đầy đủ)
# **A. Gộp hàng xóm theo lớp dự đoán (5 seed)**
#
# | Cách | PR-AUC dev | PR-AUC test (35–49) | F1 test | Trước drift | Sau drift |
# |---|---|---|---|---|---|
# | XGB (bước 6) | 0,9510 | 0,8147 | 0,8133 | 0,9268 | 0,0646 |
# | XGB + gộp theo lớp dự đoán | 0,9529 | 0,8217 | 0,8205 | 0,9276 | 0,0748 |
#
# **B. DAPS + ACI, mục tiêu recall 90%** (λ = 0: không khuếch tán; λ chọn trên dev 25–34)
#
# | Dòng điểm | λ | Recall dev | Recall test | Recall sau drift | % cảnh báo test | % cảnh báo sau drift | Precision sau drift |
# |---|---|---|---|---|---|---|---|
# | **XGB online** | **0** | 0,930 | 0,881 | **0,917** | **11,7** | **11,1** | **0,21** |
# | XGB online | 0,25 | 0,916 | 0,880 | 0,913 | 13,8 | 13,4 | 0,18 |
# | XGB online | 0,75 | 0,918 | 0,863 | 0,888 | 16,8 | 15,6 | 0,15 |
# | SAGE online | 0 | 0,924 | 0,862 | 0,759 | 20,2 | 25,0 | 0,08 |
# | SAGE online | 0,25 | 0,926 | 0,840 | 0,706 | 24,3 | 30,7 | 0,06 |
#
# **1. Hybrid cây × đồ thị là cách dùng đồ thị duy nhất có lợi, nhưng chưa đủ để chọn.** Gộp hàng xóm theo lớp dự đoán ngoài fold (không cần nhãn của
# hàng xóm, vốn 56–63% không có, bước 19) thêm +0,0019 PR-AUC dev, dưới ngưỡng +0,005 nên **không được chọn**. Trên test lợi ích lớn hơn (+0,007; sau
# drift +0,010), nhưng chọn theo test là đúng kiểu thổi phồng số liệu mà dự án tránh; chỉ báo như một kết quả phụ. Đây vẫn là cấu hình dùng đồ thị
# tốt nhất của cả phần GNN, hơn mọi GNN 0,07 PR-AUC test.
#
# **2. Khuếch tán điểm kiểu DAPS làm hại dưới dị loại; dev chọn λ = 0 cho cả hai dòng điểm.** Tăng λ làm tăng tỉ lệ cảnh báo (XGB: 11,7% → 16,8%) mà recall
# lại giảm, vì DAPS giả định hàng xóm có điểm giống nhau: illicit sau drift có 29% hàng xóm licit và đồng loại chỉ 0,26 (bước 19), nên khuếch tán kéo điểm
# của illicit xuống và đẩy điểm của licit quanh đó lên. Cùng cơ chế làm GCN thua MLP ở bước 20.
#
# **3. ACI giữ được mục tiêu recall dưới drift khi đi với mô hình tốt.** XGB online + ACI: recall sau drift 0,917 với 11,1% giao dịch bị cảnh báo (bước 17,
# cài đặt khác: 0,91 với khoảng 10%). Trên cả test recall 0,881, hơi dưới 90%, do những step đầu sau drift ACI cần thời gian điều chỉnh. Với dòng điểm
# SAGE, ACI phải cảnh báo 25% giao dịch mà recall vẫn chỉ 0,76: conformal không bù được mô hình kém, chỉ đổi điểm kém thành nhiều cảnh báo hơn.
#
# **Kết luận phần đồ thị (bước 19–23):** đồ thị của Elliptic++ có thông tin, nhưng phần lớn đã nằm trong các đặc trưng aggregate; GNN thua cây khi so sánh
# không rò rỉ, không cứu được giai đoạn sau drift, và các kỹ thuật đồ thị dựa trên đồng loại (GCN, DAPS) làm hại khi gian lận ngày càng nằm lẫn giữa giao
# dịch hợp pháp. Dùng đồ thị tốt nhất là đưa thông tin hàng xóm vào cây (XGB-Graph, gộp theo lớp dự đoán), và giải pháp cho drift vẫn là huấn luyện lại
# với nhãn mới (bước 9, 18) kèm ACI (bước 17).
