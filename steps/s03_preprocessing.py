# -*- coding: utf-8 -*-
"""Bước 3 — Tiền xử lý (chỉ học từ train)

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s03_preprocessing.py``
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
# # Bước 3 — Tiền xử lý (chỉ học từ train)
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ kết hợp mô hình đồ thị (ADGNN)
#
# Đầu vào là dữ liệu đã chuẩn bị ở bước 0 và các tập chia ở bước 2. Bước này làm 3 việc với **17 feature augmented**:
#
# 1. **Điền giá trị thiếu** (965 dòng) bằng median **của train**.
# 2. **Đưa về thang log**: các cột đơn vị BTC đổi sang satoshi rồi lấy `log1p`; các cột đếm (số cạnh, số địa chỉ, kích thước) lấy `log1p` trực tiếp.
# 3. **MinMax** theo min/max **của train**.
#
# Ngoài ra thêm cột `aug_missing` (0/1). 165 feature gốc giữ nguyên, vì bước 0 đã cho thấy Elliptic chuẩn hoá sẵn chúng.
#
# **Nguyên tắc chống rò rỉ:** mọi tham số (median, min, max) chỉ tính trên các step của train, và **fit lại riêng cho từng fold**. Tham số được tính trên *mọi nút* của các step train, kể cả nút unknown. Cách này hợp lệ vì chỉ dùng feature, không dùng nhãn, và đều thuộc giai đoạn quá khứ.
#
# Toàn bộ logic nằm trong lớp `Preprocessor` của `elliptic_utils.py` để các bước sau gọi lại, không phải viết lại.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, inspect
from pathlib import Path
pd.set_option('display.width', 200)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits()
AUG = groups['augmented']; y = nodes.y.to_numpy()
print(X.shape, '| augmented:', len(AUG), '| cột đơn vị BTC:', sum(c.startswith(U.BTC_PREFIXES) for c in AUG))

# %% [markdown]
# ## 3.1 Vì sao cần log trước khi MinMax?
# Bài báo dùng MinMax trực tiếp. Vấn đề là 17 cột này **lệch cực mạnh**: phần lớn giá trị nhỏ, nhưng có vài giá trị khổng lồ. MinMax chia theo giá trị lớn nhất, nên gần như toàn bộ dữ liệu bị dồn sát về 0. Mô hình tuyến tính và mạng nơ-ron (LR, MLP, GNN, ADGNN) khi đó gần như không phân biệt được các giao dịch với nhau.
#
# Riêng các cột BTC có giá trị rất nhỏ (phí thường chỉ khoảng 0,0001 BTC), mà `log1p` gần như không làm thay đổi số nhỏ. Vì vậy cần **đổi sang satoshi (×10⁸) trước**, để log phát huy tác dụng. Đây chỉ là đổi đơn vị, không thay đổi thông tin.

# %%
tr = U.steps_mask(nodes, SPL['main']['train'])
raw = X.loc[tr, AUG].dropna()
mm_only = (raw - raw.min()) / (raw.max() - raw.min())
pp = U.Preprocessor(groups).fit(X[tr]); ours = pp.transform(X[tr])[AUG]

show = ['size', 'fees', 'total_BTC']
fig, ax = plt.subplots(2, len(show), figsize=(11, 5))
for j, c in enumerate(show):
    ax[0, j].hist(mm_only[c], bins=60, color='#c3c2b7'); ax[0, j].set_title(f'{c}\nchỉ MinMax (như bài báo)', fontsize=9.5, loc='left')
    ax[1, j].hist(ours[c], bins=60, color='#2a78d6'); ax[1, j].set_title('satoshi + log1p + MinMax' if c != 'size' else 'log1p + MinMax', fontsize=9.5, loc='left')
    for a in ax[:, j]: a.set_xlim(-0.02, 1.02)
ax[0, 0].set_ylabel('Số giao dịch (train)'); ax[1, 0].set_ylabel('Số giao dịch (train)')
plt.tight_layout(); plt.savefig(OUT / 'fig4_log_vs_minmax.png', bbox_inches='tight'); plt.close('all')

q = pd.DataFrame({'chỉ MinMax': (mm_only < 0.01).mean(), 'log + MinMax': (ours < 0.01).mean()}).mul(100).round(1)
print('% giá trị bị dồn vào [0; 0.01) — càng cao càng mất thông tin:')
display(q.loc[['size', 'fees', 'total_BTC', 'in_BTC_total', 'num_output_addresses', 'in_txs_degree']])

# %% [markdown]
# **Đọc kết quả:** với MinMax trực tiếp, hầu hết giá trị của `size`, `fees`, `total_BTC` dồn vào một cột sát 0 (hàng trên). Sau khi lấy log, giá trị trải ra trên cả khoảng [0, 1] (hàng dưới), nên mô hình phân biệt được giao dịch nhỏ, vừa và lớn.
#
# Các cột đếm như `in_txs_degree` vẫn còn nhiều giá trị ở 0. Điều đó là bình thường: phần lớn giao dịch có đúng 1 cạnh vào, nên sau log1p chúng nhận cùng một giá trị nhỏ nhất. Đây là dữ liệu rời rạc thật, không phải mất thông tin.
#
# **Mô hình cây (RF, XGB) không bị ảnh hưởng** bởi log hay MinMax. Cây chỉ quan tâm thứ tự giá trị, và phép biến đổi đơn điệu không đổi thứ tự. Bước này quan trọng cho LR, MLP và các mô hình đồ thị.

# %% [markdown]
# ## 3.2 Bộ tiền xử lý

# %%
print(inspect.getsource(U.Preprocessor))

# %%
Z = pp.transform(X)                      # áp dụng cho mọi nút, tham số học từ train (step 1–29)
print('Kích thước sau tiền xử lý:', Z.shape, '(165 gốc + 17 augmented + aug_missing)')
print('Còn giá trị thiếu:', int(Z.isna().sum().sum()))
display(pp.params().round(3).head(8))

# %% [markdown]
# ## 3.3 Kiểm tra chống rò rỉ
# Hai kiểm tra:
#
# 1. Tham số học từ train phải **khác** tham số học từ toàn bộ dữ liệu. Nếu giống hệt, rất có thể ta đã vô tình fit trên cả test.
# 2. Mỗi fold phải có **tham số riêng**.

# %%
pp_all = U.Preprocessor(groups).fit(X)
diff = pd.DataFrame({'max (train 1–29)': pp.max_, 'max (toàn bộ)': pp_all.max_, 'median (train)': pp.median_, 'median (toàn bộ)': pp_all.median_})
print('Số cột có max khác nhau giữa fit-train và fit-toàn-bộ:', int((pp.max_ != pp_all.max_).sum()), '/ 17')
display(diff.loc[['size', 'total_BTC', 'num_output_addresses', 'fees']].round(3))

fits = {k: U.Preprocessor(groups).fit(X[U.steps_mask(nodes, f['train'])]) for k, f in SPL['folds'].items()}
fits['final (1–34)'] = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, SPL['final']['train'])])
per_fold = pd.concat({'median': pd.DataFrame({k: v.median_ for k, v in fits.items()}),
                      'max (sau log)': pd.DataFrame({k: v.max_ for k, v in fits.items()})})
varying = per_fold[per_fold.nunique(axis=1) > 1]
print(f'{len(varying)} / {len(per_fold)} tham số thay đổi giữa các fold. Ví dụ:')
display(varying.round(3).head(8))

# %% [markdown]
# **Đọc kết quả:** tham số fit trên train khác với fit trên toàn bộ dữ liệu (ví dụ median của `size` là 258 so với 226), và nhiều tham số thay đổi theo fold. Một số max trùng nhau giữa các fold là bình thường: giá trị lớn nhất đã xuất hiện ngay từ các step đầu. Kết luận: thông tin của val và test không lọt vào bước tiền xử lý.

# %% [markdown]
# ## 3.4 Giá trị ngoài khoảng ở val và test
# Vì min và max lấy từ train, val và test có thể có giá trị **nhỏ hơn 0 hoặc lớn hơn 1** (giao dịch lớn hơn mọi giao dịch từng thấy). **Quyết định: không cắt về [0, 1].** Một giao dịch lớn bất thường chính là tín hiệu đáng giữ lại; cắt đi sẽ làm nó trông như giao dịch lớn nhất của train.

# %%
pf = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, SPL['final']['train'])]); Zf = pf.transform(X)
te = U.steps_mask(nodes, SPL['final']['test'])
oor = ((Zf.loc[te, AUG] > 1) | (Zf.loc[te, AUG] < 0))
print(f'Tỉ lệ ô ngoài [0,1] ở test (fit trên 1–34): {oor.values.mean():.4%}')
print('Cột có nhiều giá trị ngoài khoảng nhất:'); print((oor.mean() * 100).sort_values(ascending=False).head(5).round(3).to_string())
print(f"Giá trị lớn nhất ở test: {Zf.loc[te, AUG].max().max():.3f} | nhỏ nhất: {Zf.loc[te, AUG].min().min():.3f}")

# %% [markdown]
# **Đọc kết quả:** chỉ một phần rất nhỏ giá trị ở test nằm ngoài [0, 1], và chúng vượt ra không xa. Nhờ thang log, một giao dịch lớn gấp 10 lần max của train cũng chỉ vượt khỏi 1 một chút, không làm mô hình nơ-ron bị sốc. Giữ nguyên các giá trị này là an toàn.

# %% [markdown]
# ## 3.5 Kiểm chứng nhanh: tiền xử lý mới có tốt hơn không?
# Dùng **Logistic Regression** (nhạy với thang đo, nên thấy rõ tác động), cùng cấu hình, chỉ đổi cách tiền xử lý. Đo **PR-AUC lớp illicit** trên val của 3 fold. Đây chưa phải thí nghiệm chính, chỉ để xác nhận lựa chọn ở bước này:
#
# - **(a) Như bài báo:** MinMax fit trên toàn bộ dữ liệu, không log.
# - **(b) MinMax fit trên train**, không log.
# - **(c) Của mình:** satoshi + log1p + MinMax fit trên train, kèm cờ thiếu.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

def prep_minmax(fit_rows, use_log):
    p = U.Preprocessor(groups, use_log=use_log).fit(X[fit_rows]); return p.transform(X)

rows = []
for k, f in SPL['folds'].items():
    trm, vam = U.tabular_mask(nodes, f['train']), U.tabular_mask(nodes, f['val'])
    tr_steps = U.steps_mask(nodes, f['train'])
    variants = {'(a) bài báo: MinMax toàn bộ, không log': prep_minmax(np.ones(len(X), bool), False).drop(columns='aug_missing'),
                '(b) MinMax train, không log':          prep_minmax(tr_steps, False).drop(columns='aug_missing'),
                '(c) log + MinMax train (của mình)':    prep_minmax(tr_steps, True)}
    for name, M in variants.items():
        lr = LogisticRegression(max_iter=1000).fit(M[trm], y[trm])
        rows.append({'fold': k, 'cách xử lý': name, 'PR-AUC': average_precision_score(y[vam], lr.predict_proba(M[vam])[:, 1])})
res = pd.DataFrame(rows).pivot(index='cách xử lý', columns='fold', values='PR-AUC')
res['trung bình'] = res.mean(axis=1)
display(res.round(3))

# %% [markdown]
# **Đọc kết quả:**
#
# - So sánh **(a) và (b)** cho thấy tác động của việc chỉ fit trên train. Chênh lệch nhỏ, đúng như dự kiến vì đây chỉ là khác biệt về min/max.
# - So sánh **(b) và (c)** cho thấy tác động của log: **PR-AUC tăng rõ rệt và nhất quán ở cả 3 fold**. Lý do: 17 feature augmented giờ được trải đều, mô hình tuyến tính khai thác được chúng.
# - Kết quả này xác nhận lựa chọn tiền xử lý cho mọi mô hình không phải cây ở các bước sau. Với RF và XGB, kết quả không đổi vì cây không nhạy với phép biến đổi đơn điệu.

# %% [markdown]
# ## Tổng kết bước 3
#
# | Việc | Cách làm | Lý do |
# |---|---|---|
# | Điền thiếu | Median của train (17 cột augmented) + cột cờ `aug_missing` | Không dùng thông tin test; giữ được nút trong đồ thị |
# | Đổi thang | Cột BTC → satoshi → `log1p`; cột đếm → `log1p` | Dữ liệu lệch cực mạnh; MinMax trực tiếp dồn hầu hết giá trị về sát 0 |
# | Chuẩn hoá | MinMax theo min/max của train, **không cắt** | Giữ tín hiệu của giao dịch bất thường ở test |
# | 165 feature gốc | Giữ nguyên | Elliptic đã chuẩn hoá sẵn |
# | Phạm vi fit | Mọi nút thuộc step train (kể cả unknown), **fit lại cho từng fold** | Chỉ dùng feature, không dùng nhãn; đúng thời gian |
#
# **Cách dùng ở các bước sau** (trong mỗi fold):
# ```python
# pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, fold['train'])])
# Z  = pp.transform(X)          # 183 cột, dùng cho cả mô hình bảng lẫn đồ thị
# ```
#
# **Bước 4 tiếp theo:** tái hiện baseline RF của bài báo, trước với cách chia gốc (train 1–34) để đối chiếu số liệu, sau đó với cách chia và tiền xử lý của mình.
