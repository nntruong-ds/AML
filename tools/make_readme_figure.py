"""Vẽ hình tổng kết (tiếng Anh) cho README từ kết quả đã lưu của bước 20 và 22.

Chạy sau ``python run_all.py``:  ``python tools/make_readme_figure.py``  →  ``docs/figures/headline.png``
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
DST = ROOT / 'docs' / 'figures'
DST.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = '#2a78d6', '#eb6834'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE})

by_step = pd.read_csv(OUT / 'step22_by_step.csv', index_col=0)
tab20 = pd.read_csv(OUT / 'step20_summary_table.csv')

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1.45, 1]})

# Trái: PR-AUC theo step, XGB huấn luyện một lần so với huấn luyện lại mỗi step (bỏ step có < 10 illicit vì quá nhiễu)
s = by_step[by_step['số illicit'] >= 10]
a.axvspan(42.5, 49.5, color=GRID, alpha=0.6, lw=0)
a.text(46, 1.04, 'after the drift (steps 43–49)', ha='center', color=INK2, fontsize=9)
for col, color, label in [('XGB online', BLUE, 'retrained every step'), ('XGB tĩnh (bước 6)', ORANGE, 'trained once')]:
    a.plot(s.index, s[col], color=color, lw=2, marker='o', ms=5, mec=SURFACE, mew=1.5)
    a.annotate(label, (s.index[-1], s[col].iloc[-1]), xytext=(6, 0), textcoords='offset points', color=INK, fontsize=9, va='center')
a.set_xlim(34.5, 52.5); a.set_ylim(-0.03, 1.1); a.set_xticks(range(35, 50, 2))
a.set_xlabel('Time step (≈ 2 weeks each; steps with ≥ 10 illicit shown)'); a.set_ylabel('PR-AUC per step')
a.set_title('XGBoost: trained once vs retrained every step', loc='left', color=INK, fontsize=11)
a.grid(axis='y', color=GRID, lw=0.8); a.set_axisbelow(True)

# Phải: PR-AUC test (35–49) của GNN so với XGBoost, cùng giao thức, đủ đặc trưng
full = tab20[(tab20['Đặc trưng'] == 'Đầy đủ')].set_index('Mô hình')['PR-AUC Test (35–49)']
order = [('GCN', 'GCN'), ('MLP', 'MLP (no graph)'), ('GPR', 'GPR-GNN'), ('SAGE', 'GraphSAGE (directed)'), ('XGB', 'XGBoost'), ('XGB-Graph', 'XGBoost + neighbour means')]
vals = [full[k] for k, _ in order]
b.barh(range(len(order)), vals, color=BLUE, height=0.6)
for i, v in enumerate(vals):
    b.text(v + 0.01, i, f'{v:.3f}', va='center', color=INK, fontsize=9)
b.set_yticks(range(len(order))); b.set_yticklabels([n for _, n in order])
b.set_xlim(0, 1); b.set_xlabel('PR-AUC on test steps 35–49 (mean of 5 seeds)')
b.set_title('GNNs vs gradient boosting, leakage-checked', loc='left', color=INK, fontsize=11)
b.grid(axis='x', color=GRID, lw=0.8); b.set_axisbelow(True)

plt.tight_layout()
plt.savefig(DST / 'headline.png', dpi=150, bbox_inches='tight')
print('Đã lưu', DST / 'headline.png')
