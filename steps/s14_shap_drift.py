# -*- coding: utf-8 -*-
"""Bước 14 — Giải thích concept drift bằng SHAP

Bước bổ sung: vì sao mô hình tĩnh sụp từ step 43? Chạy từ bất kỳ đâu: ``python steps/s14_shap_drift.py``
(cần đã chạy bước 6; dùng thêm bước 11 nếu có). Đầu ra ghi vào ``outputs/``.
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
# # Bước 14 — Giải thích concept drift bằng SHAP
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 5 đo drift trên **đặc trưng** (KS, PSI, domain classifier). Bước này nhìn từ phía **mô hình**: mô hình dựa vào đặc trưng nào để gắn cờ
# một giao dịch illicit, và sau step 42 các đặc trưng đó đẩy giao dịch illicit về phía nào.
#
# Công cụ: SHAP (TreeSHAP chính xác) có sẵn trong XGBoost qua ``Booster.predict(..., pred_contribs=True)``, không cần cài thêm thư viện.
# Mỗi giao dịch có một vector đóng góp φ (đơn vị log-odds), tổng các đóng góp cộng hệ số tự do đúng bằng margin của mô hình.
# Ba phân tích, theo tài liệu:
#
# 1. **Mức dựa vào đặc trưng theo giai đoạn:** trung bình |φ| và trung bình φ có dấu của giao dịch illicit ở train (1–34), test trước drift
#    (35–42) và test sau drift (43–49).
# 2. **Đóng góp vào hàm mất mát theo step** (theo Lundberg và cộng sự 2020, *Nature Machine Intelligence*: theo dõi SHAP của loss để phát hiện
#    sự cố khi triển khai). Dùng xấp xỉ bậc nhất: đóng góp của đặc trưng j vào logloss ≈ (p − y)·φ_j.
# 3. **Explanation shift** (Mougan và cộng sự, TMLR, thư viện ``skshift``): một bộ phân loại có phân biệt được vector SHAP trước và sau drift không,
#    so với cùng bộ phân loại trên đặc trưng thô. Không cần nhãn của giai đoạn mới.
#
# Mô hình: công thức XGB của bước 6, huấn luyện trên 1–34 (giao thức tĩnh), trung bình φ qua các seed.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, warnings
from xgboost import DMatrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
TECH = U.load_recipes(OUT)['XGB']['technique']
SEEDS = U.seeds(3)
trr, ter = SPL['final']['train'], SPL['final']['test']
pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, trr)]); Zdf = pp.transform(X); F = list(Zdf.columns); Z = Zdf.to_numpy()
trm, tem = U.tabular_mask(nodes, trr), U.tabular_mask(nodes, ter)
short = lambda c: c.replace('Local_feature_', 'L').replace('Aggregate_feature_', 'A')

ev = np.where(trm | tem)[0]                                   # train (trong mẫu) + test
phi = np.zeros((len(ev), len(F) + 1)); prob = np.zeros(len(ev))
for seed in SEEDS:
    m = U.fit_model('XGB', TECH, Z[trm], y[trm], seed)
    c = m.get_booster().predict(DMatrix(Z[ev], feature_names=m.get_booster().feature_names), pred_contribs=True)
    assert np.allclose(c.sum(1), m.predict(Z[ev], output_margin=True), atol=1e-3)
    phi += c / len(SEEDS); prob += m.predict_proba(Z[ev])[:, 1] / len(SEEDS)
PHI = pd.DataFrame(phi[:, :-1], columns=F, index=ev)
yy, ss = y[ev], st[ev]
GROUP = np.select([ss <= 34, ss <= 42], ['Train (1–34)', 'Test trước drift (35–42)'], 'Test sau drift (43–49)')
print('Công thức:', TECH, '| số giao dịch được giải thích:', len(ev))

# %% [markdown]
# ## 14.1 Mô hình dựa vào đặc trưng nào, và điều đó đổi ra sao sau drift?

# %%
G = ['Train (1–34)', 'Test trước drift (35–42)', 'Test sau drift (43–49)']
ill = yy == 1
abs_tab = pd.DataFrame({g: PHI[ill & (GROUP == g)].abs().mean() for g in G})
sgn_tab = pd.DataFrame({g: PHI[ill & (GROUP == g)].mean() for g in G})
margin = pd.Series({g: phi[ill & (GROUP == g)].sum(1).mean() for g in G})
lic_margin = pd.Series({g: phi[(yy == 0) & (GROUP == g)].sum(1).mean() for g in G})
print('Margin trung bình (log-odds) — illicit:', margin.round(2).to_dict(), '| licit:', lic_margin.round(2).to_dict())
print('Tổng |φ| trung bình của illicit:', abs_tab.sum().round(2).to_dict())
TOP = list(abs_tab['Train (1–34)'].sort_values(ascending=False).index[:15])
tab = pd.concat({'mean |φ| (illicit)': abs_tab.loc[TOP], 'mean φ có dấu (illicit)': sgn_tab.loc[TOP]}, axis=1)
tab.index = [short(c) for c in TOP]
display(tab.round(3))

delta = (sgn_tab['Test sau drift (43–49)'] - sgn_tab['Test trước drift (35–42)']).sort_values()
print('\n10 đặc trưng kéo giao dịch illicit sau drift về phía licit mạnh nhất (Δ φ có dấu, sau − trước):')
display(delta.head(10).rename(index=short).round(3).to_frame('Δ φ'))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={'width_ratios': [1.25, 1]})
yv = np.arange(len(TOP))[::-1]; w = 0.27
for i, (g, col) in enumerate(zip(G, ['#c3c2b7', '#2a78d6', '#eb6834'])):
    ax[0].barh(yv + (1 - i) * w, sgn_tab.loc[TOP, g], w, color=col, label=g)
ax[0].axvline(0, color='#52514e', lw=0.8)
ax[0].set_yticks(yv); ax[0].set_yticklabels([short(c) for c in TOP], fontsize=8.5)
ax[0].set_xlabel('Trung bình φ của GD illicit (log-odds; > 0 = đẩy về illicit)'); ax[0].legend(frameon=False, fontsize=8.5, loc='lower right')
ax[0].set_title('15 đặc trưng mô hình dựa vào nhiều nhất (theo train)', loc='left', fontsize=10)
d10 = delta.head(12)[::-1]
ax[1].barh(range(len(d10)), d10.values, color='#eb6834')
ax[1].set_yticks(range(len(d10))); ax[1].set_yticklabels([short(c) for c in d10.index], fontsize=8.5)
ax[1].axvline(0, color='#52514e', lw=0.8); ax[1].set_xlabel('Δ φ: sau drift − trước drift')
ax[1].set_title('Đặc trưng làm GD illicit sau drift "trông hợp pháp"', loc='left', fontsize=10)
for a in ax: a.grid(axis='x', alpha=0.25)
plt.tight_layout(); plt.savefig(OUT / 'fig25_shap_periods.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Cách đọc:** nếu sau drift tổng |φ| của giao dịch illicit vẫn lớn nhưng φ có dấu đổi sang âm ở chính các đặc trưng hàng đầu, thì mô hình vẫn
# "nhìn" những đặc trưng đó nhưng giá trị của chúng ở gian lận kiểu mới giống licit, khớp với KS ở bước 5. Hình phải chỉ ra những đặc trưng
# chịu trách nhiệm chính cho việc bỏ sót.
#
# Lần chạy đầy đủ (3 seed; chế độ nhanh cho kết quả gần như trùng):
#
# - Margin trung bình của illicit: +9,2 (train) → +5,8 (trước drift) → **−6,4 (sau drift)**: mô hình tự tin gắn nhãn licit. Licit gần như không đổi
#   (−10,7 → −8,7).
# - Tổng |φ| của illicit **không giảm** (16,0 → 16,5 → 16,8): mô hình vẫn dùng đúng các đặc trưng cũ, chỉ có **dấu** đóng góp bị lật.
# - `size` là thủ phạm lớn nhất: φ từ +2,1 (trước drift) thành −1,1 (Δ −3,1, gấp gần 4 lần đặc trưng kế tiếp), rồi tới L58, L53, L8, L52. Khớp với bước 1
#   (mức tách biệt của `size` và L53 đổi dấu ở test cuối) và bước 5.

# %% [markdown]
# ## 14.2 Đóng góp vào hàm mất mát theo step (xấp xỉ bậc nhất)

# %%
test = ss >= 35
resid = prob - yy                                             # dL/d(margin) của logloss
LOSS = PHI[test].mul(resid[test], axis=0).assign(step=ss[test]).groupby('step').mean()
TOP_LOSS = list(LOSS.loc[43:].mean().sort_values(ascending=False).index[:10])
display(LOSS[TOP_LOSS].rename(columns=short).round(3).T)
fig, ax = plt.subplots(figsize=(11, 3.8))
im = ax.imshow(LOSS[TOP_LOSS].T.values, aspect='auto', cmap='Oranges', vmin=0)
ax.set_yticks(range(len(TOP_LOSS))); ax.set_yticklabels([short(c) for c in TOP_LOSS], fontsize=8.5)
ax.set_xticks(range(len(LOSS))); ax.set_xticklabels(LOSS.index, fontsize=8.5); ax.axvline(7.5, color='#2a78d6', lw=2)
ax.set_xlabel('Time step (test)'); plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label='(p − y)·φ trung bình')
ax.set_title('10 đặc trưng đóng góp nhiều nhất vào loss sau drift (đường xanh: ranh giới step 42/43)', loc='left', fontsize=10)
plt.tight_layout(); plt.savefig(OUT / 'fig26_loss_shap_by_step.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ## 14.3 Explanation shift: SHAP có tách được trước và sau drift không?
# Logistic regression, kiểm định chéo 5 phần, AUC phân biệt step 35–42 với 43–49. Làm riêng cho illicit và licit (đối chứng).

# %%
rows = {}
for lab, name in [(1, 'Illicit'), (0, 'Licit')]:
    k = test & (yy == lab); target = (ss[k] >= 43).astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    rows[name] = {'số GD': int(k.sum()), 'AUC trên vector SHAP': cross_val_score(clf, phi[k, :-1], target, cv=5, scoring='roc_auc').mean(),
                  'AUC trên đặc trưng thô': cross_val_score(clf, Z[ev][k], target, cv=5, scoring='roc_auc').mean()}
SHIFT = pd.DataFrame(rows).T
display(SHIFT.round(3))

# %% [markdown]
# **Cách đọc:** AUC gần 0,5 là không phân biệt được. Nếu AUC trên SHAP của illicit cao rõ rệt hơn của licit, thì thay đổi tập trung ở lớp illicit
# và nằm đúng trên những hướng mô hình dùng để quyết định, tức concept drift chứ không chỉ covariate shift. So với đặc trưng thô: đặc trưng thô
# chứa cả các thay đổi mô hình không quan tâm (ví dụ các feature "đồng hồ" ở bước 5), nên AUC thô cao không có nghĩa là mô hình bị ảnh hưởng.
#
# Lần chạy đầy đủ: đặc trưng thô tách được trước/sau drift gần như hoàn hảo ở **cả hai lớp** (AUC 0,99 và 0,999), nên giám sát
# phân phối đặc trưng không biết lớp nào đáng lo. Vector SHAP thì khác hẳn: **illicit 0,97 nhưng licit chỉ 0,64**. Thay đổi mà mô hình
# "cảm nhận" được tập trung ở lớp gian lận, đúng định nghĩa concept drift. Lưu ý: tách SHAP theo lớp cần biết nhãn, nên đây là công cụ chẩn đoán
# sau khi có nhãn, không phải chuông báo không cần nhãn.
#
# Ở mục 14.2, phần loss tăng tập trung ở step 47–49 (số illicit ở 43–46 rất ít), dẫn đầu vẫn là `size`, L58, L8, L52.

# %% [markdown]
# ## 14.4 Ca HARD (bước 11) nhìn qua SHAP

# %%
cases_file = OUT / 'step11_cases.csv'
if cases_file.exists():
    cs = pd.read_csv(cases_file); cs = cs[cs.split == 'final']
    pos = pd.Series(np.arange(len(ev)), index=ev)
    prof = {}
    for case in ['EASY', 'AVERAGE', 'HARD']:
        nodes_c = cs.loc[cs.case == case, 'node'].to_numpy()
        prof[f'{case} (n={len(nodes_c)})'] = PHI.loc[nodes_c, TOP[:10]].mean()
    hard = pd.DataFrame(prof); hard.index = [short(c) for c in hard.index]
    display(hard.round(3))
else:
    hard = None; print('Chưa có step11_cases.csv — bỏ qua mục này.')

# %% [markdown]
# **Cách đọc:** lần chạy đầy đủ cho thấy ca HARD có hồ sơ SHAP giống hệt giao dịch illicit sau drift (`size` −1,0; L58 −0,6; L53 −0,3), trong khi
# EASY và AVERAGE giống illicit trong train. Ca HARD chính là "gian lận kiểu mới" theo đúng những đặc trưng mô hình dựa vào.

# %%
pd.concat({'abs': abs_tab, 'signed': sgn_tab}, axis=1).rename(index=short).to_csv(OUT / 'step14_shap_by_period.csv')
LOSS.rename(columns=short).to_csv(OUT / 'step14_loss_shap_by_step.csv'); SHIFT.to_csv(OUT / 'step14_explanation_shift.csv')
(OUT / 'step14_summary.json').write_text(json.dumps({
    'technique': TECH, 'mean_margin_illicit': margin.round(3).to_dict(), 'mean_margin_licit': lic_margin.round(3).to_dict(),
    'top_features_train': [short(c) for c in TOP], 'top_negative_shift_after_drift': {short(k): round(float(v), 3) for k, v in delta.head(10).items()},
    'explanation_shift_auc': SHIFT.round(3).to_dict(orient='index')}, ensure_ascii=False, indent=1))
print('Đã lưu step14_*.csv, step14_summary.json, fig25, fig26')

# %% [markdown]
# ## Tổng kết bước 14
# | Câu hỏi | Trả lời ở |
# |---|---|
# | Mô hình dựa vào đặc trưng nào, và sau drift chúng đẩy gian lận về phía nào? | 14.1, hình 25 |
# | Đặc trưng nào gây ra phần lỗi tăng vọt từ step 43? | 14.2, hình 26 |
# | Thay đổi nằm trên hướng mô hình dùng (concept drift) hay chỉ ở đặc trưng (covariate shift)? | 14.3 |
# | Ca HARD khác ca EASY ở đâu trong mắt mô hình? | 14.4 |
