# -*- coding: utf-8 -*-
"""Bước 19 — Cấu trúc đồ thị và mức đồng loại (homophily) theo thời gian

Bước bổ sung, mở đầu phần GNN. Chạy từ bất kỳ đâu: ``python steps/s19_graph_structure.py`` (cần đã chạy bước 2).
Không huấn luyện mô hình. Đầu ra ghi vào ``outputs/``.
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
# # Bước 19 — Cấu trúc đồ thị và mức đồng loại theo thời gian
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# GNN cập nhật biểu diễn của một giao dịch bằng cách trộn nó với các giao dịch kề. Cách làm đó chỉ có lợi khi hàng xóm mang thông tin về
# nhãn của nút, tức đồ thị **đồng loại** (homophily). Chen và cộng sự (AAAI 2020) gọi đây là **tỉ lệ thông tin trên nhiễu** của thông điệp từ
# hàng xóm: khi tỉ lệ này thấp, việc trộn làm biểu diễn các lớp giống nhau dần (oversmoothing). Rusch, Bronstein và Mishra (2023) cũng chỉ ra
# oversmoothing gây hại nặng nhất trên đồ thị dị loại (heterophily).
#
# Bước này đo các đại lượng đó trên đồ thị giao dịch, **theo từng step**, trước khi xây GNN, để có giả thuyết cụ thể cho bước 20–23:
#
# | Đại lượng | Định nghĩa (hàng xóm = vô hướng, không tính chính nút) |
# |---|---|
# | Đồng loại cạnh | Trong các cạnh có nhãn ở cả hai đầu, tỉ lệ cạnh nối hai nút cùng lớp |
# | Đồng loại của illicit | Với mỗi nút illicit, tỉ lệ hàng xóm **có nhãn** là illicit; lấy trung bình qua các nút illicit |
# | Thành phần hàng xóm của illicit | Tỉ lệ hàng xóm illicit / licit / không nhãn (tính gộp mọi cạnh của nút illicit) |
# | % illicit có ≥ 1 hàng xóm illicit | Nút illicit có thể "nhận tín hiệu" từ một hàng xóm cùng lớp |
#
# Đây là phân tích dùng nhãn thật để mô tả dữ liệu, không dùng để huấn luyện hay chọn mô hình.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, warnings
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
g = G.Graph(np.arange(N), edges, N)
A = g.undirected().tocsr()
deg = np.asarray(A.sum(1)).ravel()
cross = int((st[edges[0]] != st[edges[1]]).sum())
print(f'Nút {N:,} · cạnh có hướng {edges.shape[1]:,} · cạnh nối hai step khác nhau: {cross}')
print(f'Bậc vô hướng: trung vị {np.median(deg):.0f}, trung bình {deg.mean():.2f}, lớn nhất {deg.max():.0f}; nút cô lập {int((deg == 0).sum())}')

# %% [markdown]
# ## 19.1 Đồng loại theo từng step

# %%
r, c = A.nonzero()                                   # mỗi cạnh vô hướng xuất hiện hai lần (i→j và j→i)
def stats(mask_nodes):
    m = mask_nodes[r]
    rr, cc = r[m], c[m]
    lab = (y[rr] >= 0) & (y[cc] >= 0)
    out = {'nút': int(mask_nodes.sum()), 'illicit': int(((y == 1) & mask_nodes).sum()),
           'cạnh (vô hướng)': int(m.sum() // 2),
           'đồng loại cạnh': (y[rr][lab] == y[cc][lab]).mean() if lab.any() else np.nan}
    ill = (y[rr] == 1)
    nb = y[cc][ill]
    out['illicit: % hàng xóm illicit'] = 100 * (nb == 1).mean() if len(nb) else np.nan
    out['illicit: % hàng xóm licit'] = 100 * (nb == 0).mean() if len(nb) else np.nan
    out['illicit: % hàng xóm không nhãn'] = 100 * (nb < 0).mean() if len(nb) else np.nan
    # đồng loại của illicit: TB theo nút của (số hàng xóm illicit / số hàng xóm có nhãn)
    df = pd.DataFrame({'i': rr[ill], 'is_ill': nb == 1, 'lab': nb >= 0})
    per = df.groupby('i')[['is_ill', 'lab']].sum()
    per = per[per.lab > 0]
    out['đồng loại của illicit'] = (per.is_ill / per.lab).mean() if len(per) else np.nan
    n_ill = out['illicit']
    out['% illicit có ≥ 1 hàng xóm illicit'] = 100 * (df.groupby('i').is_ill.any().sum()) / n_ill if n_ill else np.nan
    lic = (y[rr] == 0)
    nbl = y[cc][lic]
    out['licit: % hàng xóm có nhãn cùng lớp'] = 100 * (nbl[nbl >= 0] == 0).mean() if (nbl >= 0).any() else np.nan
    return out

BY_STEP = pd.DataFrame({t: stats(st == t) for t in range(1, 50)}).T
BY_STEP.index.name = 'step'
PERIODS = {'Train (1–34)': (1, 34), 'Test trước drift (35–42)': (35, 42), 'Test sau drift (43–49)': (43, 49)}
BY_PERIOD = pd.DataFrame({p: stats((st >= a) & (st <= b)) for p, (a, b) in PERIODS.items()}).T
display(BY_PERIOD.round(3))

# %%
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
steps = BY_STEP.index.to_numpy()
ok = BY_STEP['illicit'] >= 10
ax[0].plot(steps, BY_STEP['đồng loại của illicit'], color='#c3c2b7', lw=1, label='_')
ax[0].plot(steps[ok], BY_STEP.loc[ok, 'đồng loại của illicit'], 'o-', color='#eb6834', lw=2, ms=4, label='Đồng loại của illicit (step ≥ 10 illicit)')
ax[0].plot(steps[ok], BY_STEP.loc[ok, '% illicit có ≥ 1 hàng xóm illicit'] / 100, 's--', color='#6250d6', lw=1.4, ms=3.5, label='% illicit có ≥ 1 hàng xóm illicit')
ax[0].plot(steps, BY_STEP['licit: % hàng xóm có nhãn cùng lớp'] / 100, color='#1baf7a', lw=1.4, label='Đồng loại của licit')
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel('Tỉ lệ'); ax[0].legend(frameon=False, fontsize=8.5, loc='lower left')
ax[0].set_title('Hàng xóm của giao dịch gian lận ngày càng là giao dịch hợp pháp', loc='left')
comp = BY_STEP[['illicit: % hàng xóm illicit', 'illicit: % hàng xóm licit', 'illicit: % hàng xóm không nhãn']].fillna(0)
bottom = np.zeros(len(steps))
for col, color in zip(comp.columns, ['#eb6834', '#1baf7a', '#c3c2b7']):
    ax[1].bar(steps, comp[col], bottom=bottom, color=color, width=0.8, label=col.replace('illicit: ', ''))
    bottom += comp[col].to_numpy()
ax[1].set_ylabel('% hàng xóm của illicit'); ax[1].set_xlabel('Time step'); ax[1].legend(frameon=False, fontsize=8.5, ncol=3, loc='upper left')
for a in ax: a.axvline(42.5, color='#52514e', ls=':', lw=1.2); a.axvline(34.5, color='#52514e', ls=':', lw=0.8)
ax[1].set_ylim(0, 115)
plt.tight_layout(); plt.savefig(OUT / 'fig31_graph_homophily.png', bbox_inches='tight'); plt.close('all')

BY_STEP.to_csv(OUT / 'step19_homophily_by_step.csv'); BY_PERIOD.to_csv(OUT / 'step19_homophily_by_period.csv')
(OUT / 'step19_summary.json').write_text(json.dumps({
    'nodes': N, 'edges_directed': int(edges.shape[1]), 'cross_step_edges': cross, 'degree_median': float(np.median(deg)),
    'degree_mean': round(float(deg.mean()), 3), 'isolated': int((deg == 0).sum()),
    'by_period': {p: {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in row.items()} for p, row in BY_PERIOD.iterrows()}},
    ensure_ascii=False, indent=1))
print('Đã lưu step19_homophily_by_step.csv, step19_homophily_by_period.csv, step19_summary.json, fig31')

# %% [markdown]
# ### Đọc kết quả 19 (lần chạy đầy đủ)
# | Giai đoạn | Nút | Illicit | Đồng loại cạnh | Đồng loại của illicit | % illicit có ≥ 1 hàng xóm illicit | Hàng xóm của illicit: illicit / licit / không nhãn (%) |
# |---|---|---|---|---|---|---|
# | Train (1–34) | 136 265 | 3 462 | 0,947 | **0,549** | 32,2 | 23,9 / 17,2 / 58,9 |
# | Test trước drift (35–42) | 37 820 | 914 | 0,954 | **0,413** | 23,1 | 15,1 / 21,6 / 63,2 |
# | Test sau drift (43–49) | 29 684 | 169 | 0,979 | **0,265** | 23,1 | 14,6 / 29,1 / 56,3 |
#
# **1. Không có cạnh nào nối hai step khác nhau (0/234 355).** Đồ thị là 49 thành phần rời nhau theo thời gian, nên một GNN chạy trên step t không
# thể nhìn thấy step khác: điều kiện để giao thức inductive của bước 20 không rò rỉ. Bậc trung vị chỉ 2 (trung bình 2,3): đồ thị rất thưa, mỗi lớp
# lan truyền chỉ thêm vài nút.
#
# **2. "Đồng loại cạnh" 0,95–0,98 là con số đánh lừa.** Nó do licit quyết định (97–99% hàng xóm có nhãn của licit cũng là licit). Với lớp cần bắt, đồng
# loại của illicit giảm đều từ 0,55 (train) xuống 0,41 rồi 0,26 sau drift, và chỉ khoảng một phần tư số illicit ở test có ít nhất một hàng xóm illicit.
# Phần hàng xóm licit của illicit tăng từ 17% lên 29%: gian lận sau drift **nằm lẫn giữa giao dịch hợp pháp**. Với GNN, nghĩa là gộp hàng xóm ngày càng
# kéo điểm của illicit về phía licit.
#
# **3. Quá nửa hàng xóm của illicit không có nhãn (56–63%).** Phương pháp nào cần nhãn của hàng xóm (gộp theo nhãn kiểu GAGA, lan truyền nhãn) sẽ
# thiếu thông tin ngay từ đầu. Đây là lý do bước 23 gộp theo **lớp dự đoán** thay vì nhãn thật.
#
# **Hệ quả cho các bước sau:** đồ thị có tín hiệu cho illicit (0,55 lớn hơn nhiều so với tỉ lệ illicit ~2,5%), nhưng tín hiệu yếu dần theo thời gian.
# Dự đoán: GNN giúp ít ở test và gần như không giúp sau drift; khuếch tán điểm (DAPS, bước 23) có nguy cơ làm hại.
