# -*- coding: utf-8 -*-
"""Bước 1 — Khảo sát nhãn theo time step (EDA)

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s01_eda.py``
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
# # Bước 1 — Khảo sát nhãn theo time step (EDA)
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ kết hợp mô hình đồ thị (ADGNN)
#
# Mục tiêu của bước này là trả lời 5 câu hỏi trước khi huấn luyện bất kỳ mô hình nào:
#
# 1. Nhãn illicit / licit / unknown phân bố thế nào qua 49 time step?
# 2. Cách chia **train 1–29 / val 30–34 / test 35–49** có làm lệch tỉ lệ nhãn giữa các tập không?
# 3. Dữ liệu thiếu (0.5% giao dịch) rơi vào đâu, bỏ đi có ảnh hưởng gì?
# 4. Cấu trúc đồ thị theo step ra sao (kích thước, cạnh có vượt step không, mức "đồng loại" giữa hàng xóm)?
# 5. Các feature quan trọng có giữ nguyên hành vi theo thời gian không (dấu hiệu sớm của drift)?
#
# > Bước này **chỉ quan sát**, không fit gì cả, nên được phép nhìn cả tập test. Mọi quyết định mô hình hoá ở các bước sau vẫn chỉ dựa trên train/val.

# %%
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

DATA = Path('data')            # thư mục chứa dữ liệu, đặt cạnh notebook
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)

# Màu: licit = xanh, illicit = cam, unknown = xám trung tính
COL = {'licit': '#2a78d6', 'illicit': '#eb6834', 'unknown': '#c3c2b7'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

SPLIT = {'train': (1, 29), 'val': (30, 34), 'test': (35, 49)}
def shade(ax):
    # Tô nền vùng val và test để dễ nhìn ranh giới chia dữ liệu
    ax.axvspan(29.5, 34.5, color='#9ec5f4', alpha=0.25, lw=0)
    ax.axvspan(34.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0)
    for x, t in [(15, 'train'), (32, 'val'), (42, 'test')]:
        ax.text(x, 1.0, t, transform=ax.get_xaxis_transform(), ha='center', va='bottom', color='#52514e', fontsize=9)

# %% [markdown]
# ## 1. Nạp dữ liệu và kiểm tra tính toàn vẹn
# Ba file gốc: `txs_features.csv` (183 feature + time step), `txs_classes.csv` (nhãn 1 = illicit, 2 = licit, 3 = unknown), `txs_edgelist.csv` (cạnh dòng tiền giữa hai giao dịch). File feature đã được chuyển sang Parquet để đọc nhanh hơn; nội dung giữ nguyên.

# %%
# Tự tải dữ liệu nếu chưa có (khoảng 700 MB, chỉ tải một lần)
import urllib.request
BASE = 'https://media.githubusercontent.com/media/git-disl/EllipticPlusPlus/main/Transactions%20Dataset/'
(DATA / 'raw').mkdir(parents=True, exist_ok=True)
need = ['txs_classes.csv', 'txs_edgelist.csv'] + ([] if (DATA / 'txs_features.parquet').exists() else ['txs_features.csv'])
for f in need:
    if not (DATA / 'raw' / f).exists():
        # tải vào tệp tạm rồi mới đổi tên, để lần tải bị ngắt giữa chừng không để lại tệp hỏng
        print('Đang tải', f); tmp = DATA / 'raw' / (f + '.part')
        urllib.request.urlretrieve(BASE + f, tmp); tmp.replace(DATA / 'raw' / f)
if not (DATA / 'txs_features.parquet').exists():
    pd.read_csv(DATA / 'raw' / 'txs_features.csv').to_parquet(DATA / 'txs_features.parquet')

feat = pd.read_parquet(DATA / 'txs_features.parquet')
cls = pd.read_csv(DATA / 'raw' / 'txs_classes.csv')
edges = pd.read_csv(DATA / 'raw' / 'txs_edgelist.csv')

LABEL = {1: 'illicit', 2: 'licit', 3: 'unknown'}
df = feat.merge(cls, on='txId', how='left')
df['label'] = df['class'].map(LABEL)

print('Số giao dịch:', len(df), '| Số cạnh:', len(edges), '| Số cột feature:', feat.shape[1] - 1, '(Time step + 182 feature)')
print('txId trùng lặp:', df.txId.duplicated().sum(), '| Thiếu nhãn trong file classes:', df['class'].isna().sum())
print('Time step từ', df['Time step'].min(), 'đến', df['Time step'].max())
display(df['label'].value_counts().to_frame('số lượng').assign(tỉ_lệ=lambda t: (t['số lượng'] / len(df)).round(4)))

# %% [markdown]
# **Đọc kết quả:** khớp đúng số liệu bài báo (203.769 giao dịch, 234.355 cạnh; 4.545 illicit, 42.019 licit, 157.205 unknown). Không có txId trùng, không giao dịch nào thiếu nhãn trong file classes. Khoảng **77% giao dịch là unknown**: đây chính là bài toán thiếu nhãn.

# %% [markdown]
# ## 2. Phân bố nhãn theo từng time step

# %%
tab = pd.crosstab(df['Time step'], df['label'])[['illicit', 'licit', 'unknown']]
tab['labeled'] = tab.illicit + tab.licit
tab['illicit_rate'] = tab.illicit / tab.labeled            # tỉ lệ illicit trong số GD có nhãn
tab['labeled_frac'] = tab.labeled / tab[['illicit', 'licit', 'unknown']].sum(axis=1)
tab['split'] = pd.cut(tab.index, [0, 29, 34, 49], labels=['train', 'val', 'test'])
tab.to_csv(OUT / 'label_stats_by_step.csv')

fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
x = tab.index
bottom = np.zeros(len(tab))
for lab in ['licit', 'illicit', 'unknown']:
    ax[0].bar(x, tab[lab], bottom=bottom, color=COL[lab], width=0.8, label=lab, edgecolor='white', linewidth=0.6)
    bottom += tab[lab].values
ax[0].set_ylabel('Số giao dịch'); ax[0].legend(ncol=3, loc='upper right', frameon=False); shade(ax[0])
ax[0].set_title('Số giao dịch theo time step và nhãn', loc='left', pad=16)

ax[1].plot(x, tab.illicit_rate * 100, color=COL['illicit'], lw=2, marker='o', ms=4)
for name, (a, b) in SPLIT.items():
    s = tab.loc[a:b]; r = s.illicit.sum() / s.labeled.sum() * 100
    ax[1].hlines(r, a - 0.4, b + 0.4, color='#52514e', ls='--', lw=1.2)
    ax[1].text(b + 0.4, r, f' {r:.1f}%', va='center', fontsize=9, color='#52514e')
ax[1].set_ylabel('% illicit trong GD có nhãn'); ax[1].set_xlabel('Time step'); shade(ax[1])
ax[1].set_title('Tỉ lệ illicit theo step (nét đứt = trung bình từng tập)', loc='left', pad=16)
plt.tight_layout(); plt.savefig(OUT / 'fig1_labels_by_step.png', bbox_inches='tight'); plt.close('all')

# %%
def summary(a, b):
    s = tab.loc[a:b]
    return pd.Series({'illicit': s.illicit.sum(), 'licit': s.licit.sum(), 'unknown': s.unknown.sum(),
                      'illicit_rate_%': round(s.illicit.sum() / s.labeled.sum() * 100, 2),
                      'labeled_frac_%': round(s.labeled.sum() / s[['illicit', 'licit', 'unknown']].values.sum() * 100, 1),
                      'tỉ lệ licit:illicit': f'{s.licit.sum() / s.illicit.sum():.0f} : 1'})

seg = {'train (1–29)': (1, 29), 'val (30–34)': (30, 34), 'test (35–49)': (35, 49),
       '  test đầu (35–42)': (35, 42), '  test cuối (43–49)': (43, 49)}
split_tab = pd.DataFrame({k: summary(*v) for k, v in seg.items()}).T
display(split_tab)

# %%
print('5 step có tỉ lệ illicit cao nhất:'); print(tab.illicit_rate.nlargest(5).mul(100).round(1).to_string())
print('\n5 step có tỉ lệ illicit thấp nhất:'); print(tab.illicit_rate.nsmallest(5).mul(100).round(1).to_string())

# %% [markdown]
# **Đọc kết quả — đây là phát hiện quan trọng nhất của bước 1:**
#
# - **Tỉ lệ illicit dao động cực mạnh giữa các step**: từ khoảng 0,3% (step 46) lên tới 36% (step 13). Độ mất cân bằng *không cố định* mà thay đổi theo thời gian.
# - **Ba tập có tỉ lệ illicit rất khác nhau**: train khoảng 10,9%, val khoảng 16,8%, test khoảng 6,5%. Riêng **test cuối (43–49) chỉ khoảng 2,5%** (licit:illicit khoảng 39:1), trong khi train là khoảng 8:1.
# - Hiện tượng này gọi là **dịch chuyển phân phối nhãn (label shift / prior shift)**, một dạng drift xảy ra ngay cả khi hành vi của giao dịch không đổi.
#
# **Hệ quả trực tiếp cho các bước sau:**
#
# 1. **Bước 6 (chọn ngưỡng):** ngưỡng tối ưu F1 trên val (nơi illicit chiếm khoảng 17%) sẽ *quá dễ dãi* với test cuối (khoảng 2,5%), dẫn tới nhiều báo động giả và precision tụt. Cần báo cáo thêm PR-AUC (không phụ thuộc ngưỡng), và trong giao thức online có thể hiệu chỉnh lại ngưỡng theo tỉ lệ nhãn mới.
# 2. **Bước 6 (class weight):** tính trọng số từ tập train (khoảng 8:1), không lấy từ toàn bộ dữ liệu.
# 3. **Bước 10 (đánh giá):** F1 và precision của các step 43–49 sẽ tự nhiên thấp hơn, một phần chỉ vì có ít illicit hơn. Phải tách được "mô hình kém đi" khỏi "bài toán khó hơn". Đây là lý do cần đánh giá theo step.
# 4. Val (30–34) **không đại diện tốt** cho test cuối. Có thể cân nhắc nới val thành 25–34 để ổn định hơn; ghi chú lại để quyết định ở bước 2.

# %% [markdown]
# ## 3. Dữ liệu thiếu (giao dịch không khử ẩn danh được)

# %%
aug_cols = feat.columns[-17:]                       # 17 feature bổ sung của Elliptic++
df['has_nan'] = df[aug_cols].isna().any(axis=1)
print('Số dòng thiếu:', df.has_nan.sum(), f'({df.has_nan.mean():.2%})')
print('Thiếu ở cột nào ngoài 17 cột bổ sung:', int(df.drop(columns=list(aug_cols)).isna().any(axis=1).sum()))
nan_tab = pd.crosstab(df.label, df.has_nan).rename(columns={False: 'đủ', True: 'thiếu'})
display(nan_tab)
top_nan = df[df.has_nan].groupby('Time step').size().nlargest(5)
print('Step có nhiều dòng thiếu nhất:', top_nan.to_dict())

# %% [markdown]
# **Đọc kết quả:** 965 dòng (0,47%) thiếu đúng 17 feature bổ sung, và **không có dòng nào là illicit**. Bỏ chúng đi (như bài báo làm) không làm mất mẫu gian lận nào, nên an toàn cho bài toán phân loại bằng mô hình dạng bảng.
#
# Với mô hình đồ thị thì khác: nếu xoá các nút này sẽ làm **đứt cạnh** của hàng xóm. Đề xuất cho bước 3: **giữ nút trong đồ thị**, điền giá trị thiếu bằng median của train cộng một cột cờ `aug_missing = 1`, và không tính các nút đó vào loss nếu chúng thuộc loại unknown.

# %% [markdown]
# ## 4. Cấu trúc đồ thị theo time step

# %%
step_of = df.set_index('txId')['Time step']; lab_of = df.set_index('txId')['label']
e = edges.assign(s1=edges.txId1.map(step_of), s2=edges.txId2.map(step_of),
                 l1=edges.txId1.map(lab_of), l2=edges.txId2.map(lab_of))
print('Cạnh trỏ tới txId không tồn tại:', int(e[['s1', 's2']].isna().any(axis=1).sum()))
print('Cạnh nối hai step khác nhau:', int((e.s1 != e.s2).sum()))

g = pd.DataFrame({'nodes': df.groupby('Time step').size(), 'edges': e.groupby('s1').size()})
g['avg_degree'] = (2 * g.edges / g.nodes).round(2)
deg = pd.concat([edges.txId1, edges.txId2]).value_counts()
print('Nút cô lập (bậc 0):', len(set(df.txId) - set(deg.index)))
print(f"Step lớn nhất: {g.nodes.max()} nút (step {g.nodes.idxmax()}) | nhỏ nhất: {g.nodes.min()} nút | bậc trung bình ≈ {(2*len(edges)/len(df)):.2f}")
display(g.describe().round(1).loc[['mean', 'min', 'max']])

# %% [markdown]
# **Đọc kết quả, có 2 điểm rất có lợi cho dự án:**
#
# 1. **Không có cạnh nào nối hai step khác nhau.** Toàn bộ dữ liệu thực chất là **49 đồ thị con độc lập**, mỗi step một đồ thị. Hệ quả:
#    - Chia train/val/test theo step **không làm rò rỉ thông tin qua cạnh**: mô hình đồ thị ở test không "nhìn thấy" hàng xóm thuộc train.
#    - Ngược lại, mô hình cũng **không truyền được thông tin xuyên thời gian** qua cạnh. Muốn dùng lịch sử thì phải dùng cách khác (cửa sổ trượt, retrain ở bước 9).
# 2. **Mỗi đồ thị con khá nhỏ** (lớn nhất khoảng 7.900 nút). Trước đó mình lo ADGNN không tính nổi ma trận nghịch đảo $(I-\delta\hat A)^{-1}$ trên 203k nút. Thực tế chỉ cần tính **riêng cho từng step**: ma trận cỡ 7.900 × 7.900 tốn khoảng 250 MB, nên **tính chính xác được, không cần xấp xỉ Neumann**.

# %%
# Mức "đồng loại" giữa hàng xóm có nhãn (xét đồ thị vô hướng)
und = pd.concat([e[['l1', 'l2']], e[['l2', 'l1']].set_axis(['l1', 'l2'], axis=1)], ignore_index=True)
pair = pd.crosstab(und.l1, und.l2)
display(pair)
lab_only = und[(und.l1 != 'unknown') & (und.l2 != 'unknown')]
print(f"Edge homophily (chỉ cạnh nối 2 nút có nhãn): {(lab_only.l1 == lab_only.l2).mean():.3f}")
for c in ['illicit', 'licit']:
    s = lab_only[lab_only.l1 == c]
    print(f"  Hàng xóm có nhãn của nút {c:7s}: {(s.l2 == c).mean():.1%} cùng lớp")
nb = und.groupby(und.l1).l2.value_counts(normalize=True).unstack().round(3)
print('\nPhân bố nhãn của toàn bộ hàng xóm (kể cả unknown):'); display(nb)

# Nút illicit có ít nhất 1 hàng xóm illicit?
ill = set(df.txId[df.label == 'illicit'])
ill_edges = pd.concat([edges.rename(columns={'txId1': 'a', 'txId2': 'b'}), edges.rename(columns={'txId2': 'a', 'txId1': 'b'})], ignore_index=True)
ill_edges = ill_edges[ill_edges.a.isin(ill)]
has_ill_nb = ill_edges.groupby('a').b.apply(lambda s: s.isin(ill).any())
print(f"Nút illicit có ≥1 hàng xóm illicit: {has_ill_nb.mean():.1%}")

# %% [markdown]
# **Đọc kết quả, cần điều chỉnh lại một nhận định trước đó:**
#
# - Xét chung, đồ thị **khá đồng loại (homophily khoảng 0,95)**, nhưng con số này bị kéo lên bởi các cạnh licit–licit, vốn chiếm đa số.
# - Riêng **lớp illicit, chỉ khoảng 54% hàng xóm có nhãn cũng là illicit** (so với khoảng 98% ở lớp licit). Khoảng 60% hàng xóm của nút illicit là unknown, và **chỉ 30% nút illicit có ít nhất một hàng xóm illicit**.
# - Vì vậy, nói "đồ thị gian lận là heterophily" (như mình nói lúc trước) là **chưa chính xác với dữ liệu này**. Chính xác hơn: đồ thị **homophily ở lớp đa số, lẫn lộn ở lớp thiểu số**. Đây vẫn là trường hợp các GNN thông thường dễ "làm mờ" nút illicit vào đám hàng xóm licit/unknown, nên lợi thế của ADGNN (giữ đặc trưng riêng của nút qua source term) vẫn có cơ sở. Chỉ cần lập luận đúng là "lớp thiểu số lẫn lộn", không phải "heterophily".
# - **Hàng xóm unknown rất nhiều**, nên việc giữ nút unknown trong đồ thị (đã đề xuất cho phần thiếu nhãn) là cần thiết để không làm đồ thị thưa đi đáng kể.

# %% [markdown]
# ## 5. Hành vi feature theo thời gian (xem trước drift)
# Chọn 4 feature được bài báo xếp vào nhóm quan trọng nhất (Local 53, Local 55, Aggregate 39, `size`) và 1 feature bị xếp vào nhóm kém nhất (Local 15). Với mỗi step, vẽ **median** của lớp illicit và licit. Median được dùng thay cho mean vì các feature bị lệch rất mạnh.

# %%
FEATS = ['Local_feature_53', 'Local_feature_55', 'Aggregate_feature_39', 'size', 'Local_feature_15']
lab = df[df.label.isin(['illicit', 'licit'])]
med = lab.groupby(['Time step', 'label'])[FEATS].median().unstack('label')

fig, axes = plt.subplots(len(FEATS), 1, figsize=(11, 2.1 * len(FEATS)), sharex=True)
for ax, f in zip(axes, FEATS):
    for c in ['licit', 'illicit']:
        ax.plot(med.index, med[(f, c)], color=COL[c], lw=2, marker='o', ms=3, label=c)
    if f == 'size': ax.set_yscale('log')   # có 1 điểm cực lớn ở step 46 (chỉ 2 GD illicit)
    ax.set_title(f + (' (thang log)' if f == 'size' else ''), loc='left', fontsize=10, pad=12); shade(ax)
axes[0].legend(ncol=2, loc='upper right', frameon=False, bbox_to_anchor=(1, 1.45))
axes[-1].set_xlabel('Time step')
plt.tight_layout(); plt.savefig(OUT / 'fig2_feature_trends.png', bbox_inches='tight'); plt.close('all')

# %%
# Định lượng: khoảng cách median illicit−licit (chuẩn hoá theo IQR) ở từng tập — càng gần 0 càng khó phân biệt
def sep(sub, f):
    iqr = sub[f].quantile(.75) - sub[f].quantile(.25) or 1e-9
    return (sub.loc[sub.label == 'illicit', f].median() - sub.loc[sub.label == 'licit', f].median()) / iqr
rows = {}
for name, (a, b) in {**SPLIT, 'test đầu (35–42)': (35, 42), 'test cuối (43–49)': (43, 49)}.items():
    sub = lab[lab['Time step'].between(a, b)]
    rows[name] = {f: round(sep(sub, f), 2) for f in FEATS}
display(pd.DataFrame(rows).T)

# %% [markdown]
# **Đọc kết quả, đây là phát hiện quan trọng thứ hai của bước 1:**
#
# - Ở **Local 53 và Local 55** (hai feature quan trọng nhất theo bài báo), suốt step 1–42 median của illicit gần như **dính ở mức sàn khoảng −0,5**, trong khi licit nằm cao hơn rõ rệt. Đây là tín hiệu rất mạnh để bắt gian lận.
# - **Từ step 43 trở đi, đường illicit đi lên và gần chạm đường licit.** Trong bảng định lượng, mức tách biệt của cả 4 feature quan trọng **đổi dấu ở test cuối (43–49)**: Local 53 từ khoảng −0,5 thành +0,2, `size` từ khoảng −0,5 thành +0,66.
# - Nghĩa là các giao dịch illicit cuối kỳ **trông giống licit** theo đúng những feature mô hình dựa vào nhiều nhất. Đây là **concept drift** (quan hệ feature → nhãn thay đổi), xảy ra **cùng lúc** với label shift ở mục 2.
# - Điều này giải thích vì sao trong bài báo, các ca HARD (mọi mô hình đều sai) dồn vào step 43–49. Gian lận ở đó có thể là **một kiểu mới**, khớp với khả năng "kiểu gian lận mới" trong bảng chẩn đoán ca HARD.
# - **Thận trọng:** test cuối chỉ có 169 GD illicit (step 45 có 5, step 46 có 2), nên median ở từng step lẻ dao động mạnh. Ví dụ điểm vọt của `size` ở step 46 chỉ do 2 giao dịch. Bước 5 phải kiểm tra lại bằng kiểm định có ý nghĩa thống kê.
# - **Local 15** gần như hằng số (median trùng nhau ở mọi step), nên không mang thông tin. Điều này khớp với việc bài báo xếp nó vào nhóm kém nhất.

# %% [markdown]
# ## 6. Tổng kết bước 1 và việc cần mang sang các bước sau
#
# | # | Phát hiện | Ảnh hưởng tới bước |
# |---|---|---|
# | 1 | 77% giao dịch unknown; tỉ lệ có nhãn mỗi step chỉ khoảng 10–30% | Bước 0/8: giữ nút unknown trong đồ thị, loss chỉ tính trên nút có nhãn |
# | 2 | Tỉ lệ illicit dao động 0,3%–36% theo step; train khoảng 11%, val khoảng 17%, test cuối khoảng 2,5% | Bước 2: cân nhắc nới val; bước 6: class weight lấy từ train, ngưỡng có thể lệch; bước 10: báo cáo PR-AUC và theo step |
# | 3 | 965 dòng thiếu 17 feature bổ sung, **không có dòng illicit** | Bước 3: mô hình bảng có thể bỏ; mô hình đồ thị giữ nút, điền median + cờ thiếu |
# | 4 | **Không có cạnh nối khác step**: 49 đồ thị con độc lập, lớn nhất khoảng 7.900 nút | Không rò rỉ qua cạnh; ADGNN tính **nghịch đảo chính xác theo từng step** |
# | 5 | Homophily chung khoảng 0,95 nhưng lớp illicit chỉ khoảng 54% hàng xóm có nhãn cùng lớp; 70% nút illicit không có hàng xóm illicit nào | Lập luận cho ADGNN: "lớp thiểu số lẫn lộn", không phải "heterophily" |
# | 6 | Từ step 43: illicit vừa ít đi (label shift) vừa **giống licit hơn** ở các feature quan trọng nhất (concept drift) | Bước 5: kiểm định drift có hệ thống; bước 7: ưu tiên feature bền vững; bước 9 & 11: đây là nguồn chính của ca HARD |
#
# File xuất ra trong `outputs/`: `label_stats_by_step.csv` (dùng lại cho bước 2, 6, 10), `fig1_labels_by_step.png`, `fig2_feature_trends.png`.
