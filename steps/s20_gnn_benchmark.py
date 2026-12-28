# -*- coding: utf-8 -*-
"""Bước 20 — GNN so với mô hình dạng bảng: so sánh chống rò rỉ và đồ thị giúp ở đâu

Bước bổ sung (phần GNN). Chạy từ bất kỳ đâu: ``python steps/s20_gnn_benchmark.py`` (cần đã chạy bước 6 và 19).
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
# # Bước 20 — GNN so với mô hình dạng bảng
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# Các công bố trên Elliptic cùng cho một kết quả khi chia theo thời gian: mô hình cây thắng GNN (Weber et al. 2019: RF 0,788 so với GCN 0,628;
# GADBench, NeurIPS 2023: AUPRC của RF 78,4 so với GNN tốt nhất là GraphSAGE 57,8; Maganti 2026). Bước này không lặp lại câu hỏi "GNN có thắng
# XGB không" mà hỏi **đồ thị giúp ở đâu và vì sao**, với giao thức chặt hơn các bài đó:
#
# - **Cùng giao thức với bước 6–8:** 3 fold dev (train 1–19/1–24/1–29, val 20–24/25–29/30–34), test 35–49 tách trước/sau drift, 5 seed, cùng tập nút
#   đánh giá (``in_tabular``). Số vòng huấn luyện chọn bằng dừng sớm trên val của từng fold (PR-AUC, kiên nhẫn 30 vòng); lần huấn luyện cuối trên 1–34
#   dùng **trung vị số vòng tốt nhất của 3 fold**; ngưỡng chọn theo "F1 từng fold" trên dev. Không có lựa chọn nào nhìn test.
# - **Quy nạp và chống rò rỉ:** huấn luyện trên đồ thị con của các step train (nút không nhãn vẫn tham gia truyền tin, chỉ nút có nhãn tính mất mát),
#   rồi chạy trên đồ thị con của các step đánh giá. Không có BatchNorm. Kiểm tra bằng code: dự đoán khi chạy từng step riêng phải trùng dự đoán khi chạy
#   cả khoảng test (mục 20.4).
# - **Đầu vào của mạng nơ-ron:** cùng tiền xử lý với bước 6, rồi cắt đuôi mỗi cột ở phân vị 0,1% / 99,9% của train (``G.Clipper``). Lý do: 36 cột
#   local/aggregate có giá trị vượt 50 độ lệch chuẩn (lớn nhất 289) trong khi phân vị 99,9% chỉ khoảng 4–6; cây không bị ảnh hưởng nhưng mạng nơ-ron thì có.
#   Áp dụng như nhau cho MLP và mọi GNN; XGB dùng dữ liệu như bước 6.
# - **Mô hình** (2 lớp ẩn 64 chiều, dropout 0,5, Adam 0,01, trọng số lớp trong mất mát; siêu tham số đặt trước, không chỉnh):
#
# | Mô hình | Cách dùng hàng xóm | Vai trò |
# |---|---|---|
# | MLP | Không dùng | Đối chứng quan trọng nhất: tách tác dụng của đồ thị khỏi tác dụng của mạng nơ-ron |
# | GCN (Kipf & Welling 2017) | Trộn nút với hàng xóm, chuẩn hoá đối xứng | Bộ lọc thông thấp; tái hiện Weber 2019 |
# | GraphSAGE có hướng | Trọng số riêng cho nút / hàng xóm vào / hàng xóm ra | Tách bản thân khỏi hàng xóm, hợp đồ thị dị loại; GNN tốt nhất trong các công bố |
# | GPR-GNN (Chien et al. 2021) | Lan truyền K = 10 bước, trọng số bước nhảy γ học được (có thể âm) | Học được cả bộ lọc thông cao; cùng ý với AGDN và ADGNN trong tài liệu tham khảo |
# | XGB, XGB-Graph | XGB-Graph thêm TB hàng xóm 1 và 2 bước vào đặc trưng (công thức của GADBench) | Đối chứng dạng bảng |
#
# **Ba câu hỏi về cơ chế:**
# 1. **Đặc trưng:** 72 đặc trưng "aggregate" của Elliptic vốn là thống kê hàng xóm 1 bước. So bộ **Đầy đủ (183)** với **Không aggregate (111)** (93 local +
#    17 augmented + cờ thiếu): nếu GNN chủ yếu học lại những gì aggregate đã có, khoảng cách GNN − MLP sẽ lớn khi bỏ aggregate và gần 0 khi có.
# 2. **Cấu trúc:** thay cạnh thật bằng cạnh **xáo trộn giữ nguyên bậc** trong từng step. Nếu GNN vẫn tốt như cũ thì lợi ích không đến từ "ai nối với ai".
# 3. **Đồng loại:** khoảng cách GNN − MLP theo từng step có đi theo mức đồng loại của illicit (bước 19) không; GNN bắt được illicit có hàng xóm illicit tốt hơn
#    illicit không có không.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
import torch
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
SEEDS = U.seeds(5)
EPOCHS, PATIENCE = (40, 8) if U.QUICK else (300, 30)
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
COLS_ALL = groups['local'] + groups['aggregate'] + groups['augmented'] + ['aug_missing']
FEATS = {'Đầy đủ': COLS_ALL, 'Không aggregate': groups['local'] + groups['augmented'] + ['aug_missing']}
MODELS = ['MLP', 'GCN', 'SAGE', 'GPR']
CONFIGS = [(m, fs, 'thật') for fs in FEATS for m in MODELS] + [(m, 'Không aggregate', 'xáo trộn') for m in ['GCN', 'SAGE']]
TABULAR = [('XGB', fs) for fs in FEATS] + [('XGB-Graph', fs) for fs in FEATS]
print('Công thức XGB:', TECH, '| số seed:', len(SEEDS), '| số vòng tối đa / kiên nhẫn:', EPOCHS, PATIENCE)

# %%
def build_split(sp):
    """Tiền xử lý fit trên các step train của cách chia (như bước 6), đồ thị con train / đánh giá, vị trí các nút có nhãn."""
    (a, b), (c, d) = SPLITS[sp]
    Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (a, b))]).transform(X)[COLS_ALL].to_numpy(np.float32)
    tr_nodes, ev_nodes = np.where(U.steps_mask(nodes, (a, b)))[0], np.where(U.steps_mask(nodes, (c, d)))[0]
    tr_lab, ev_lab = np.where(U.tabular_mask(nodes, (a, b)))[0], np.where(U.tabular_mask(nodes, (c, d)))[0]
    Zn = G.Clipper().fit(Z[tr_nodes]).transform(Z)                    # cắt đuôi cho mạng nơ-ron (cây dùng Z gốc)
    return {'Z': Z, 'Zn': Zn, 'tr_nodes': tr_nodes, 'ev_nodes': ev_nodes, 'tr_lab': tr_lab, 'ev_lab': ev_lab,
            'tr_pos': np.searchsorted(tr_nodes, tr_lab), 'ev_pos': np.searchsorted(ev_nodes, ev_lab)}

def graphs(D, variant, seed):
    E = edges if variant == 'thật' else G.shuffle_edges(edges, st, seed=100 + seed)
    return G.Graph(D['tr_nodes'], E, N), G.Graph(D['ev_nodes'], E, N)

def tensor(D, nodes_idx, fs):
    cols = [COLS_ALL.index(c) for c in FEATS[fs]]
    return torch.from_numpy(np.ascontiguousarray(D['Zn'][nodes_idx][:, cols]))

CACHE = OUT / 'step20_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step6_cache.pkl', ROOT / 'gnn_utils.py']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
TEST_STEP_NODES = {t: np.where(st == t)[0] for t in range(35, 50)}
t0 = time.time()
for sp in list(SPLITS):
    D = None
    for (m, fs, var) in CONFIGS:
        for seed in SEEDS:
            key = (m, fs, var, seed, sp)
            if key in store: continue
            D = D or build_split(sp)
            g_tr, g_ev = graphs(D, var, seed)
            x_tr, x_ev = tensor(D, D['tr_nodes'], fs), tensor(D, D['ev_nodes'], fs)
            model = G.make_model(m, x_tr.shape[1], seed)
            if sp == 'final':                                         # số vòng = trung vị số vòng tốt nhất của 3 fold dev
                ep = int(np.median([store[(m, fs, var, seed, f)]['ep'] for f in FOLDS]))
                model, ep, _ = G.fit(model, x_tr, g_tr, D['tr_pos'], y[D['tr_lab']], epochs=ep, seed=seed)
            else:
                model, ep, _ = G.fit(model, x_tr, g_tr, D['tr_pos'], y[D['tr_lab']], epochs=EPOCHS, patience=PATIENCE, seed=seed,
                                     val=(x_ev, g_ev, D['ev_pos'], y[D['ev_lab']]))
            p_ev = G.predict(model, x_ev, g_ev)
            rec = {'scores': p_ev[D['ev_pos']], 'ep': ep}
            if sp == 'final' and var == 'thật' and fs == 'Đầy đủ' and seed == SEEDS[0]:
                # kiểm tra rò rỉ: chạy riêng từng step test phải cho đúng dự đoán như chạy cả khoảng 35–49
                diff = 0.0
                for t, idx in TEST_STEP_NODES.items():
                    p_t = G.predict(model, tensor(D, idx, fs), G.Graph(idx, edges, N))
                    diff = max(diff, float(np.abs(p_t - p_ev[np.searchsorted(D['ev_nodes'], idx)]).max()))
                rec['leak_max_diff'] = diff
            store[key] = rec
        print(f'{sp} · {m} · {fs} · cạnh {var}: xong ({time.time() - t0:.0f}s)', flush=True)
    G_ALL = G.Graph(np.arange(N), edges, N)                           # cạnh chỉ nằm trong từng step, nên gộp hàng xóm không trộn các step
    for (m, fs) in TABULAR:
        todo = [s for s in SEEDS if (m, fs, '-', s, sp) not in store]
        if not todo: continue
        if m == 'XGB' and fs == 'Đầy đủ':                             # dùng lại dự đoán đã lưu ở bước 6
            for seed in todo:
                store[(m, fs, '-', seed, sp)] = {'scores': c6[(sp, 'XGB', TECH, seed)], 'ep': None}
            continue
        D = D or build_split(sp)
        F = D['Z'][:, [COLS_ALL.index(c) for c in FEATS[fs]]]
        if m == 'XGB-Graph':                                          # x‖TB hàng xóm 1 bước‖TB 2 bước (công thức của GADBench)
            F = np.hstack([F, G.neighbor_means(F, G_ALL, hops=2)])
        for seed in todo:
            store[(m, fs, '-', seed, sp)] = {'scores': U.fit_predict('XGB', TECH, F[D['tr_lab']], y[D['tr_lab']], F[D['ev_lab']], seed), 'ep': None}
        print(f'{sp} · {m} · {fs}: xong ({time.time() - t0:.0f}s)', flush=True)
    U.cache_save(CACHE, store, __file__, DEPS)

# %% [markdown]
# ## 20.1 Kết quả chính

# %%
EV = {sp: np.where(U.tabular_mask(nodes, SPLITS[sp][1]))[0] for sp in SPLITS}
assert all(np.array_equal(EV[sp], IDX6[sp]) for sp in SPLITS)        # cùng tập nút đánh giá với bước 6
ALL_CFG = [(m, fs, var) for (m, fs, var) in CONFIGS] + [(m, fs, '-') for (m, fs) in TABULAR]
label = lambda m, fs, var: f'{m} · {fs}' + (' · cạnh xáo trộn' if var == 'xáo trộn' else '')

THR = {}
rows = []
for (m, fs, var) in ALL_CFG:
    for seed in SEEDS:
        ys = [y[EV[f]] for f in FOLDS]; ss = [store[(m, fs, var, seed, f)]['scores'] for f in FOLDS]
        thr = THR[(m, fs, var, seed)] = U.choose_threshold('F1 từng fold', ys, ss)
        r = {'Mô hình': m, 'Đặc trưng': fs, 'Cạnh': var, 'seed': seed, 'PR-AUC dev': np.mean([U.evaluate(a, b)['pr_auc'] for a, b in zip(ys, ss)]),
             'Số vòng': store[(m, fs, var, seed, 'final')]['ep'], 'Ngưỡng': thr}
        sc = store[(m, fs, var, seed, 'final')]['scores']; stt = st[EV['final']]
        for per, (a, b) in PERIODS.items():
            k = (stt >= a) & (stt <= b)
            ev = U.evaluate(y[EV['final']][k], sc[k], thr)
            r[f'PR-AUC {per}'], r[f'F1 {per}'] = ev['pr_auc'], ev['f1']
        rows.append(r)
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step20_results.csv', index=False)
COLS = ['PR-AUC dev', 'PR-AUC Test (35–49)', 'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)', 'F1 Test (35–49)', 'F1 Test cuối (43–49)', 'Số vòng']
TAB = RES.groupby(['Đặc trưng', 'Cạnh', 'Mô hình'], sort=False)[COLS].mean()
TAB['± PR-AUC test (độ lệch chuẩn seed)'] = RES.groupby(['Đặc trưng', 'Cạnh', 'Mô hình'], sort=False)['PR-AUC Test (35–49)'].std()
display(TAB.round(3))

best_gnn = TAB.xs(('Đầy đủ', 'thật'), level=[0, 1]).loc[['GCN', 'SAGE', 'GPR'], 'PR-AUC dev'].idxmax()
gap_dev = TAB.loc[('Đầy đủ', 'thật', best_gnn), 'PR-AUC dev'] - TAB.loc[('Đầy đủ', '-', 'XGB'), 'PR-AUC dev']
print(f'GNN tốt nhất trên dev (đặc trưng đầy đủ): {best_gnn}; so với XGB: {gap_dev:+.4f} PR-AUC dev → '
      f'{"vượt" if gap_dev >= 0.005 else "không vượt"} quy tắc +0,005')

# %% [markdown]
# ## 20.2 Cơ chế 1 và 2: đặc trưng aggregate và cạnh xáo trộn

# %%
def gap(m, fs, var, col):
    return TAB.loc[(fs, var, m), col] - TAB.loc[(fs, 'thật', 'MLP'), col]
MECH = pd.DataFrame({label(m, fs, var): {c: gap(m, fs, var, c) for c in ['PR-AUC dev', 'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)']}
                     for (m, fs, var) in CONFIGS if m != 'MLP'}).T
MECH.columns = [f'GNN − MLP: {c}' for c in MECH.columns]
display(MECH.round(3))

# %% [markdown]
# ## 20.3 Cơ chế 3: đồng loại theo step và illicit có / không có hàng xóm illicit

# %%
H19 = pd.read_csv(OUT / 'step19_homophily_by_step.csv', index_col=0)
stt, yt = st[EV['final']], y[EV['final']]
REL = [t for t in range(35, 50) if yt[stt == t].sum() >= 10]
per_step = {}
for (m, fs, var) in ALL_CFG:
    if var == 'xáo trộn': continue
    per_step[label(m, fs, var)] = {t: np.mean([U.evaluate(yt[stt == t], store[(m, fs, var, s, 'final')]['scores'][stt == t])['pr_auc'] for s in SEEDS])
                                   for t in range(35, 50)}
BYSTEP = pd.DataFrame(per_step)
BYSTEP['đồng loại của illicit'] = H19.loc[BYSTEP.index, 'đồng loại của illicit']
BYSTEP['số illicit'] = [int(yt[stt == t].sum()) for t in BYSTEP.index]
BYSTEP.to_csv(OUT / 'step20_by_step.csv')
CORR = {}
for fs in FEATS:
    for m in ['GCN', 'SAGE', 'GPR']:
        gaps = BYSTEP.loc[REL, label(m, fs, 'thật')] - BYSTEP.loc[REL, label('MLP', fs, 'thật')]
        rho, pval = spearmanr(gaps, BYSTEP.loc[REL, 'đồng loại của illicit'])
        CORR[label(m, fs, 'thật')] = {'Spearman ρ (khoảng cách GNN − MLP theo step, đồng loại)': rho, 'p': pval, 'số step': len(REL)}
display(pd.DataFrame(CORR).T.round(3))

A = G.Graph(np.arange(N), edges, N).undirected().tocsr()
has_ill_nb = (A @ (y == 1).astype(np.float32)) > 0
grp = has_ill_nb[EV['final']]
rows = []
for (m, fs, var) in ALL_CFG:
    if var == 'xáo trộn': continue
    for seed in SEEDS:
        sc, thr = store[(m, fs, var, seed, 'final')]['scores'], THR[(m, fs, var, seed)]
        for per, (a, b) in [('Trước drift (35–42)', (35, 42)), ('Sau drift (43–49)', (43, 49))]:
            for gname, gm in [('có hàng xóm illicit', grp), ('không có', ~grp)]:
                k = (stt >= a) & (stt <= b) & (yt == 1) & gm
                rows.append({'Mô hình': label(m, fs, var), 'seed': seed, 'Giai đoạn': per, 'Nhóm illicit': gname, 'số illicit': int(k.sum()),
                             'Recall': (sc[k] >= thr).mean() if k.any() else np.nan})
NBR = pd.DataFrame(rows).groupby(['Mô hình', 'Giai đoạn', 'Nhóm illicit'], sort=False)[['Recall', 'số illicit']].mean().unstack(['Giai đoạn', 'Nhóm illicit'])
NBR.to_csv(OUT / 'step20_neighbor_recall.csv')
display(NBR.round(3))

# %% [markdown]
# ## 20.4 Kiểm tra rò rỉ

# %%
LEAK = {m: store[(m, 'Đầy đủ', 'thật', SEEDS[0], 'final')]['leak_max_diff'] for m in MODELS}
print('Chênh lệch lớn nhất giữa chạy từng step riêng và chạy cả khoảng test:', {m: f'{v:.1e}' for m, v in LEAK.items()})
assert max(LEAK.values()) < 1e-4, 'Dự đoán phụ thuộc vào các step khác: có rò rỉ'

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={'width_ratios': [1.4, 1, 1]})
COL = {'MLP': '#c3c2b7', 'GCN': '#9b8fe8', 'SAGE': '#2a78d6', 'GPR': '#1baf7a', 'XGB': '#eb6834', 'XGB-Graph': '#8f1d4a'}
order = MODELS + ['XGB', 'XGB-Graph']
pers = ['PR-AUC dev', 'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)']
w = 0.13
for j, m in enumerate(order):
    for k, fs in enumerate(FEATS):
        var = '-' if m.startswith('XGB') else 'thật'
        vals = [TAB.loc[(fs, var, m), c] for c in pers]
        xs = np.arange(len(pers)) * 2 + k + (j - 2.5) * w
        ax[0].bar(xs, vals, w, color=COL[m], alpha=1 if fs == 'Đầy đủ' else 0.45, label=m if k == 0 else None)
ax[0].set_xticks([0.5, 2.5, 4.5]); ax[0].set_xticklabels(['Dev (20–34)', 'Test trước drift', 'Test sau drift'])
ax[0].set_ylabel('PR-AUC'); ax[0].legend(frameon=False, fontsize=8, ncol=3, loc='upper right')
ax[0].set_title('PR-AUC (đậm: đủ đặc trưng · nhạt: không aggregate)', loc='left'); ax[0].grid(alpha=0.25, axis='y')
for fs, mk in [('Không aggregate', 'o'), ('Đầy đủ', 's')]:
    for m in ['GCN', 'SAGE', 'GPR']:
        gp = BYSTEP.loc[REL, label(m, fs, 'thật')] - BYSTEP.loc[REL, label('MLP', fs, 'thật')]
        ax[1].scatter(BYSTEP.loc[REL, 'đồng loại của illicit'], gp, color=COL[m], marker=mk, s=28, alpha=0.8,
                      label=f'{m} · {fs}')
ax[1].axhline(0, color='#52514e', lw=1, ls=':'); ax[1].set_xlabel('Đồng loại của illicit trong step (bước 19)')
ax[1].set_ylabel('PR-AUC GNN − MLP theo step'); ax[1].set_title('Lợi ích của đồ thị theo mức đồng loại', loc='left')
ax[1].legend(frameon=False, fontsize=7, ncol=2); ax[1].grid(alpha=0.25)
sub = NBR['Recall']
labs = [label(m, 'Đầy đủ', 'thật') for m in order]
xs = np.arange(len(labs))
for k, (per, gname, color) in enumerate([('Trước drift (35–42)', 'có hàng xóm illicit', '#eb6834'), ('Trước drift (35–42)', 'không có', '#f2b391'),
                                          ('Sau drift (43–49)', 'có hàng xóm illicit', '#2a78d6'), ('Sau drift (43–49)', 'không có', '#9cc1ec')]):
    ax[2].bar(xs + (k - 1.5) * 0.2, [sub.loc[l, (per, gname)] for l in labs], 0.2, color=color, label=f'{per.split(" (")[0]} · {gname}')
ax[2].set_xticks(xs); ax[2].set_xticklabels(order, fontsize=8.5); ax[2].set_ylabel('Recall illicit (ngưỡng chọn trên dev)')
ax[2].set_title('Recall theo hàng xóm (đủ đặc trưng)', loc='left'); ax[2].legend(frameon=False, fontsize=7.5); ax[2].grid(alpha=0.25, axis='y')
plt.tight_layout(); plt.savefig(OUT / 'fig32_gnn_benchmark.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step20_summary_table.csv')
EPOCHS_FINAL = RES[RES['Cạnh'] == 'thật'].groupby(['Mô hình', 'Đặc trưng'])['Số vòng'].median()
(OUT / 'step20_summary.json').write_text(json.dumps({
    'best_gnn_dev': best_gnn, 'gap_dev_vs_xgb': round(float(gap_dev), 4), 'leak_max_diff': LEAK,
    'threshold_mean': {f'{m} · {fs}': round(float(np.mean([THR[(m, fs, var, s)] for s in SEEDS])), 4) for (m, fs, var) in ALL_CFG if var != 'xáo trộn'},
    'epochs_final_median': {f'{m} · {fs}': (None if pd.isna(v) else int(v)) for (m, fs), v in EPOCHS_FINAL.items()},
    'table': {' · '.join(k): {c: (None if pd.isna(v) else round(float(v), 4)) for c, v in row.items()} for k, row in TAB.iterrows()},
    'spearman': {k: {kk: (None if pd.isna(vv) else round(float(vv), 4)) for kk, vv in v.items()} for k, v in CORR.items()}},
    ensure_ascii=False, indent=1))
print('Đã lưu step20_results.csv, step20_summary_table.csv, step20_by_step.csv, step20_neighbor_recall.csv, step20_summary.json, fig32')

# %% [markdown]
# ### Đọc kết quả 20 (lần chạy đầy đủ, 5 seed)
# | Đặc trưng | Mô hình | PR-AUC dev | PR-AUC test (35–49) | Trước drift | Sau drift | F1 test | ± seed |
# |---|---|---|---|---|---|---|---|
# | Đầy đủ | MLP | 0,885 | 0,690 | 0,844 | 0,052 | 0,727 | 0,007 |
# | Đầy đủ | GCN | 0,851 | 0,680 | 0,815 | 0,057 | 0,643 | 0,022 |
# | Đầy đủ | **SAGE** | **0,900** | **0,747** | 0,862 | 0,059 | 0,717 | 0,006 |
# | Đầy đủ | GPR | 0,894 | 0,654 | 0,876 | 0,049 | 0,708 | 0,049 |
# | Không aggregate | MLP | 0,911 | 0,629 | 0,882 | 0,032 | 0,661 | 0,027 |
# | Không aggregate | SAGE | 0,904 | 0,745 | 0,876 | 0,047 | 0,690 | 0,006 |
# | Không aggregate | GCN · cạnh xáo trộn | 0,622 | 0,410 | 0,546 | 0,028 | 0,389 | 0,021 |
# | Không aggregate | SAGE · cạnh xáo trộn | 0,845 | 0,662 | 0,810 | 0,030 | 0,574 | 0,012 |
# | Đầy đủ | **XGB** | **0,951** | **0,815** | 0,927 | 0,065 | 0,805 | 0,002 |
# | Đầy đủ | XGB-Graph | 0,950 | 0,816 | 0,926 | 0,066 | 0,815 | 0,008 |
# | Không aggregate | XGB | 0,941 | 0,787 | 0,911 | 0,056 | 0,759 | 0,006 |
# | Không aggregate | XGB-Graph | 0,944 | 0,804 | 0,921 | 0,056 | 0,779 | 0,004 |
#
# **0. Không rò rỉ.** Dự đoán khi chạy từng step riêng và khi chạy cả khoảng 35–49 lệch nhau tối đa 5,7·10⁻⁷ (sai số float32) cho cả 4 mô hình.
#
# **1. GNN tốt nhất (GraphSAGE có hướng) vẫn thua XGB 0,051 PR-AUC dev và 0,068 PR-AUC test,** nên theo quy tắc chọn trên dev không có GNN nào được
# chọn. Khoảng cách khớp với GADBench (GraphSAGE 57,8 so với RF 78,4 AUPRC) và Maganti 2026 (0,688 so với 0,821), nhưng ở đây có thêm 5 seed, dừng sớm
# và ngưỡng trên dev, và kiểm tra rò rỉ bằng code. GCN, mô hình được dẫn nhiều nhất, còn thua cả MLP (0,680 so với 0,690).
#
# **2. Đồ thị có thông tin, nhưng các đặc trưng aggregate đã chứa phần lớn thông tin đó.**
# - Xáo trộn cạnh (giữ bậc, giữ step) làm GCN tụt 0,24 PR-AUC test và SAGE tụt 0,08: cạnh thật không phải nhiễu.
# - Với XGB, gộp hàng xóm (XGB-Graph) chỉ thêm +0,002 khi đã có 72 cột aggregate, nhưng thêm +0,017 khi bỏ chúng (0,787 → 0,804), lấp gần hết khoảng
#   cách với XGB đủ đặc trưng. Các cột aggregate của Elliptic (thống kê một bước của hàng xóm) gần như là một lớp GNN viết tay; GNN chỉ còn ít chỗ để thêm.
#
# **3. Cách gộp quan trọng hơn việc có gộp hay không.** SAGE (tách nút khỏi hàng xóm, tách cạnh vào/ra) hơn MLP +0,015 dev và +0,018 trước drift; GCN (trộn
# nút với hàng xóm qua chuẩn hoá đối xứng) kém MLP −0,034. Đúng như dự đoán từ bước 19: đồng loại của illicit chỉ 0,41–0,55, nên trộn thẳng nút với hàng
# xóm làm loãng tín hiệu của illicit.
#
# **4. GNN giúp đúng nhóm có hàng xóm illicit, nhưng trả giá ở nhóm còn lại.** Trước drift, illicit có hàng xóm illicit (211 nút) lại khó bắt hơn illicit
# đứng riêng (703 nút) với mọi mô hình. SAGE và GPR nâng recall nhóm đầu so với MLP (0,563 → 0,610 / 0,613) nhưng giảm nhóm sau (0,866 → 0,787 / 0,828).
# XGB-Graph giữ được cả hai (0,632 và 0,932). Sau drift recall của mọi mô hình ở cả hai nhóm gần 0.
#
# **5. Lợi ích theo step có xu hướng tăng theo đồng loại nhưng chưa có ý nghĩa thống kê:** Spearman ρ = 0,20–0,38, p = 0,20–0,52 với 13 step có đủ
# illicit. Chỉ nên viết là "xu hướng".
#
# **6. Cảnh báo về dev.** MLP bỏ aggregate có dev cao nhất trong nhóm mạng nơ-ron (0,911) nhưng test thấp hơn bản đủ đặc trưng (0,629 so với 0,690); GPR
# dev 0,894 nhưng test chỉ 0,654 và dao động mạnh giữa các seed (±0,049) dù trước drift đạt 0,876. Mạng nơ-ron trên Elliptic nhạy với chọn mô hình hơn
# cây nhiều; XGB dao động chỉ ±0,002.
