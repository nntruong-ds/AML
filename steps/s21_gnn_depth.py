# -*- coding: utf-8 -*-
"""Bước 21 — Độ sâu và oversmoothing: bộ lọc thông thấp so với bộ lọc học được

Bước bổ sung (phần GNN). Chạy từ bất kỳ đâu: ``python steps/s21_gnn_depth.py`` (cần đã chạy bước 2).
Chỉ dùng 3 fold dev, không đụng test. Đầu ra ghi vào ``outputs/``.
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
# # Bước 21 — Độ sâu và oversmoothing
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# Các tài liệu tham khảo của dự án về GNN xoay quanh một vấn đề: lấy thông tin ở xa trong đồ thị mà không làm mọi nút giống nhau.
# - **Oversmoothing:** Rusch, Bronstein & Mishra (2023) định nghĩa là sự hội tụ theo cấp số mũ của độ giống nhau giữa các nút khi tăng độ sâu, đo bằng
#   năng lượng Dirichlet; Wu et al. (NeurIPS 2023) chứng minh cơ chế attention cũng không tránh được; Roth & Liebig (2023) gọi đúng hơn là sụp hạng
#   (rank collapse); Chen et al. (AAAI 2020) cho rằng nguyên nhân là thông điệp từ hàng xóm có tỉ lệ thông tin trên nhiễu thấp.
# - **Khuếch tán:** GRAND (Chamberlain et al., ICML 2021) và ADGNN (Jiang 2025) xem GNN là quá trình khuếch tán nhiệt, tức làm mượt; AGDN (Sun et al. 2025)
#   học trọng số theo từng bước nhảy nên học được bộ lọc bất kỳ, kể cả thông cao.
#
# Bước 19 cho thấy hàng xóm của giao dịch gian lận phần lớn là giao dịch hợp pháp hoặc không nhãn. Giả thuyết: **bộ lọc thông thấp càng sâu càng kéo
# điểm của giao dịch gian lận về phía hàng xóm hợp pháp**, còn thiết kế tách nút khỏi hàng xóm hoặc bộ lọc học được thì bền hơn.
#
# | Mô hình | Độ sâu thử | Loại bộ lọc |
# |---|---|---|
# | GCN | 1, 2, 4, 8 lớp | Thông thấp, mỗi lớp trộn nút với hàng xóm |
# | GraphSAGE có hướng | 1, 2, 4, 8 lớp | Tách trọng số nút / hàng xóm |
# | APPNP (γ cố định theo PageRank) | K = 1, 2, 4, 8, 16 | Thông thấp, cùng họ khuếch tán với GRAND/ADGNN |
# | GPR-GNN (γ học được) | K = 1, 2, 4, 8, 16 | Học được, có thể thông cao (như AGDN) |
#
# Đo trên val của 3 fold dev, 3 seed, đủ 183 đặc trưng, cùng cách huấn luyện với bước 20:
# - **PR-AUC val**;
# - **năng lượng Dirichlet chuẩn hoá của logit** trên đồ thị val (nhỏ = điểm của các nút kề nhau gần như nhau, đã bị làm mượt);
# - **độ tách illicit–licit** (Cohen's d của logit trên các nút có nhãn của val);
# - với GPR-GNN: **dạng của γ đã học** (γ âm ở bước lẻ nghĩa là bộ lọc thông cao).

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, warnings
import torch
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); N = len(y)
SEEDS = U.seeds(3)
EPOCHS, PATIENCE = (40, 8) if U.QUICK else (300, 30)
FOLDS = list(SPL['folds'])
COLS_ALL = groups['local'] + groups['aggregate'] + groups['augmented'] + ['aug_missing']
DEPTH = {'GCN': [1, 2, 4, 8], 'SAGE': [1, 2, 4, 8], 'APPNP': [1, 2, 4, 8, 16], 'GPR': [1, 2, 4, 8, 16]}
CONFIGS = [(m, k) for m, ks in DEPTH.items() for k in ks]

def make(m, k, d, seed):
    return G.make_model(m, d, seed, **({'layers': k} if m in ('GCN', 'SAGE') else {'K': k}))

def cohen_d(z, lab):
    a, b = z[lab == 1], z[lab == 0]
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sd if sd > 0 else np.nan

CACHE = OUT / 'step21_cache.pkl'
DEPS = U.DATA_DEPS + [ROOT / 'gnn_utils.py']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for f in FOLDS:
    D = None
    for (m, k) in CONFIGS:
        for seed in SEEDS:
            key = (m, k, f, seed)
            if key in store: continue
            if D is None:
                (a, b), (c, d) = SPL['folds'][f]['train'], SPL['folds'][f]['val']
                Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (a, b))]).transform(X)[COLS_ALL].to_numpy(np.float32)
                trn, evn = np.where(U.steps_mask(nodes, (a, b)))[0], np.where(U.steps_mask(nodes, (c, d)))[0]
                trl, evl = np.where(U.tabular_mask(nodes, (a, b)))[0], np.where(U.tabular_mask(nodes, (c, d)))[0]
                Z = G.Clipper().fit(Z[trn]).transform(Z)                # cắt đuôi cho mạng nơ-ron, như bước 20
                D = dict(g_tr=G.Graph(trn, edges, N), g_ev=G.Graph(evn, edges, N), x_tr=torch.from_numpy(Z[trn]), x_ev=torch.from_numpy(Z[evn]),
                         tr_pos=np.searchsorted(trn, trl), ev_pos=np.searchsorted(evn, evl), y_tr=y[trl], y_ev=y[evl])
            model = make(m, k, D['x_tr'].shape[1], seed)
            model, ep, _ = G.fit(model, D['x_tr'], D['g_tr'], D['tr_pos'], D['y_tr'], epochs=EPOCHS, patience=PATIENCE, seed=seed,
                                 val=(D['x_ev'], D['g_ev'], D['ev_pos'], D['y_ev']))
            z = G.logits(model, D['x_ev'], D['g_ev'])
            store[key] = {'pr_auc': U.evaluate(D['y_ev'], 1 / (1 + np.exp(-z[D['ev_pos']])))['pr_auc'], 'ep': ep,
                          'energy': G.dirichlet_energy(z, D['g_ev']), 'sep': cohen_d(z[D['ev_pos']], D['y_ev']),
                          'gamma': model.gamma.detach().numpy().copy() if m in ('APPNP', 'GPR') else None}
        print(f'{f} · {m} · độ sâu {k}: xong ({time.time() - t0:.0f}s)', flush=True)
    U.cache_save(CACHE, store, __file__, DEPS)

# %% [markdown]
# ## 21.1 Kết quả theo độ sâu

# %%
RES = pd.DataFrame([{'Mô hình': m, 'Độ sâu': k, 'fold': f, 'seed': s, 'PR-AUC val': v['pr_auc'], 'Năng lượng Dirichlet (logit)': v['energy'],
                     'Độ tách illicit–licit': v['sep'], 'Số vòng': v['ep']} for (m, k, f, s), v in store.items()])
RES.to_csv(OUT / 'step21_results.csv', index=False)
TAB = RES.groupby(['Mô hình', 'Độ sâu'], sort=False)[['PR-AUC val', 'Năng lượng Dirichlet (logit)', 'Độ tách illicit–licit', 'Số vòng']].mean()
display(TAB.round(4))

GAMMA = pd.DataFrame({k: np.mean([store[('GPR', k, f, s)]['gamma'] for f in FOLDS for s in SEEDS], 0).tolist() + [np.nan] * (16 - k)
                      for k in DEPTH['GPR']}).T
GAMMA.columns = [f'γ_{i}' for i in range(17)]
GAMMA.index.name = 'K'
GAMMA.to_csv(OUT / 'step21_gpr_gamma.csv')
print('γ của GPR-GNN đã học (trung bình fold, seed), K = 16:', np.round(GAMMA.loc[16].dropna().to_numpy(), 3))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
COL = {'GCN': '#9b8fe8', 'SAGE': '#2a78d6', 'APPNP': '#c3c2b7', 'GPR': '#1baf7a'}
for m in DEPTH:
    t = TAB.loc[m]
    for a_, col in zip(ax[:2], ['PR-AUC val', 'Năng lượng Dirichlet (logit)']):
        a_.plot(t.index, t[col], 'o-', color=COL[m], lw=2, label=m)
for a_, title in zip(ax[:2], ['PR-AUC val theo độ sâu', 'Năng lượng Dirichlet của logit (nhỏ = bị làm mượt)']):
    a_.set_xscale('log', base=2); a_.set_xlabel('Số lớp / số bước lan truyền K'); a_.set_title(title, loc='left'); a_.grid(alpha=0.25)
ax[1].set_yscale('log'); ax[0].legend(frameon=False, fontsize=8.5)
g16 = GAMMA.loc[16].dropna().to_numpy()
ppr = 0.1 * 0.9 ** np.arange(17); ppr[-1] = 0.9 ** 16
ax[2].bar(np.arange(17) - 0.2, ppr, 0.4, color='#c3c2b7', label='APPNP (γ cố định, PageRank)')
ax[2].bar(np.arange(17) + 0.2, g16, 0.4, color='#1baf7a', label='GPR-GNN (γ đã học)')
ax[2].axhline(0, color='#52514e', lw=0.8); ax[2].set_xlabel('Bước lan truyền k'); ax[2].set_ylabel('γ_k')
ax[2].set_title('Bộ lọc đã học (K = 16)', loc='left'); ax[2].legend(frameon=False, fontsize=8.5); ax[2].grid(alpha=0.25, axis='y')
plt.tight_layout(); plt.savefig(OUT / 'fig33_gnn_depth.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step21_summary_table.csv')
(OUT / 'step21_summary.json').write_text(json.dumps({
    'table': {f'{m} · {k}': {c: round(float(v), 4) for c, v in row.items()} for (m, k), row in TAB.iterrows()},
    'gpr_gamma_K16': [round(float(v), 4) for v in g16]}, ensure_ascii=False, indent=1))
print('Đã lưu step21_results.csv, step21_summary_table.csv, step21_gpr_gamma.csv, step21_summary.json, fig33')

# %% [markdown]
# ### Đọc kết quả 21 (lần chạy đầy đủ, 3 seed × 3 fold dev)
# | Mô hình | Độ sâu | PR-AUC val | Năng lượng Dirichlet (logit) | Độ tách illicit–licit (Cohen's d) |
# |---|---|---|---|---|
# | GCN | 1 / 2 / 4 / 8 | 0,829 / **0,851** / 0,836 / 0,713 | 0,086 / 0,048 / 0,024 / 0,103 | 1,05 / 1,01 / 1,55 / 1,34 |
# | SAGE | 1 / 2 / 4 / 8 | 0,898 / **0,902** / 0,899 / 0,849 | 0,173 / 0,138 / 0,131 / 0,082 | 1,06 / 0,95 / 1,11 / 1,57 |
# | APPNP | K = 1 / 4 / 16 | 0,870 / 0,869 / 0,868 | 0,083 / 0,043 / 0,037 | 1,09 / 1,76 / 1,96 |
# | GPR-GNN | K = 1 / 4 / 16 | 0,879 / 0,891 / **0,899** | 0,130 / 0,104 / 0,103 | 1,00 / 1,43 / 1,79 |
#
# **1. Mạng chồng lớp (GCN, SAGE) tốt nhất ở 2 lớp và sụp ở 8 lớp** (GCN −0,14, SAGE −0,05). Với GCN, năng lượng Dirichlet giảm 3,5 lần từ 1 đến 4 lớp
# (0,086 → 0,024): dấu hiệu làm mượt rõ. Nhưng ở 8 lớp năng lượng lại tăng (0,103) trong khi PR-AUC tụt mạnh nhất, nên cú sụp ở 8 lớp chủ yếu do khó
# huấn luyện (nhiều tham số, dừng sớm hơn: 107 vòng so với 158), không chỉ do oversmoothing. Viết đúng là: oversmoothing **góp phần** từ 2 đến 4 lớp,
# còn độ sâu 8 thêm vấn đề tối ưu.
#
# **2. Tách "lan truyền" khỏi "biến đổi" thì không còn sụp theo độ sâu.** APPNP giữ PR-AUC gần như không đổi từ K = 1 đến 16 (0,870 → 0,868) dù năng
# lượng giảm hơn một nửa; GPR-GNN còn tăng đều (0,879 → 0,899) và ở K = 16 gần bằng SAGE tốt nhất. Năng lượng thấp **không đồng nghĩa** với kém: độ tách
# illicit–licit của APPNP và GPR tăng theo K (1,1 → 2,0 và 1,0 → 1,8). Logit mượt hơn trong từng vùng đồ thị nhưng hai lớp xa nhau hơn, nên năng lượng
# Dirichlet một mình không đủ để chẩn đoán oversmoothing; cần đọc cùng hiệu năng và độ tách lớp (đúng như cảnh báo của Rusch và cộng sự 2023).
#
# **3. Bộ lọc GPR-GNN học được nói lên cấu trúc của bài toán.** Với K = 16, γ₀ = 0,91 (so với 0,1 của PageRank): mô hình giữ gần như nguyên đặc trưng
# của chính nút, rồi đặt trọng số đáng kể cho bước 2 (γ₂ = 0,34, gấp đôi γ₁ = 0,17); các bước 5–15 chỉ ~0,06. Hai điều khớp với kết quả trước:
# - γ₀ lớn: đồng loại của illicit thấp (bước 19), nên tín hiệu chính nằm ở chính nút, đúng lý do SAGE thắng GCN ở bước 20;
# - γ₂ > γ₁: hàng xóm 2 bước có ích hơn hàng xóm trực tiếp, khớp với XGB-Graph dùng x‖Ax‖A²x của GADBench.
# γ₁₆ = 0,25 lớn bất thường (APPNP cũng dồn 0,19 vào bước cuối theo cách định nghĩa); nó tương ứng với trung bình gần như trên cả thành phần liên thông.
