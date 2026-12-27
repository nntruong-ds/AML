# -*- coding: utf-8 -*-
"""Bước 0 + Bước 2 — Chuẩn bị dữ liệu và chia theo thời gian

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s02_prepare_split.py``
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
# # Bước 0 + Bước 2 — Chuẩn bị dữ liệu và chia theo thời gian
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ kết hợp mô hình đồ thị (ADGNN)
#
# Notebook này làm hai việc nối tiếp nhau:
#
# - **Bước 0 — Chuẩn bị dữ liệu:** biến 3 file CSV thô thành một bộ dữ liệu sạch, dùng chung cho mọi mô hình về sau. Bộ dữ liệu có hai "góc nhìn": dạng bảng (cho RF, XGB, MLP) và dạng đồ thị (cho GCN, ADGNN...).
# - **Bước 2 — Chia dữ liệu:** định nghĩa chính xác tập train, val, test và các fold kiểm định, rồi kiểm tra không có rò rỉ.
#
# Các quyết định ở đây dựa trên phát hiện của bước 1 (EDA). Bước này **chưa fit** bất cứ thứ gì từ dữ liệu (chưa scaler, chưa điền giá trị thiếu). Những việc đó thuộc bước 3, vì phải làm sau khi đã chia tập.

# %%
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
pd.set_option('display.width', 200)
DATA = Path('data'); PROC = DATA / 'processed'; PROC.mkdir(parents=True, exist_ok=True)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
COL = {'licit': '#2a78d6', 'illicit': '#eb6834', 'unknown': '#c3c2b7'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

feat = pd.read_parquet(DATA / 'txs_features.parquet')   # tạo ở bước 1 (tự tải nếu chưa có)
cls = pd.read_csv(DATA / 'raw' / 'txs_classes.csv')
edges_raw = pd.read_csv(DATA / 'raw' / 'txs_edgelist.csv')
print(feat.shape, cls.shape, edges_raw.shape)

# %% [markdown]
# ---
# # BƯỚC 0 — CHUẨN BỊ DỮ LIỆU
#
# ## 0.1 Mã hoá nhãn
# Đổi nhãn gốc (1, 2, 3) sang dạng thuận tiện cho huấn luyện: **illicit = 1** (lớp dương, thứ ta cần bắt), **licit = 0**, **unknown = −1**. Giá trị −1 là dấu hiệu "không tính vào loss nhưng vẫn giữ trong đồ thị".

# %%
df = feat.merge(cls, on='txId', how='left', validate='one_to_one')
df['y'] = df['class'].map({1: 1, 2: 0, 3: -1}).astype('int8')
df = df.rename(columns={'Time step': 'step'})
# Sắp xếp theo step để mỗi step là một khối liền mạch (tiện cắt đồ thị con theo step)
df = df.sort_values(['step', 'txId'], kind='stable').reset_index(drop=True)
df['node_idx'] = np.arange(len(df), dtype='int64')
display(df['y'].value_counts().rename({1: 'illicit (1)', 0: 'licit (0)', -1: 'unknown (−1)'}))

# %% [markdown]
# ## 0.2 Chọn feature — và loại `Time step` ra
# Có 3 nhóm feature: 93 **local** (thông tin của chính giao dịch), 72 **aggregate** (tổng hợp từ hàng xóm 1 bước), 17 **augmented** (do Elliptic++ bổ sung).
#
# **`Time step` không được dùng làm feature.** Lý do: tập test gồm các step 35–49 mà mô hình chưa từng thấy khi huấn luyện. Nếu dùng step làm feature, mô hình có thể học kiểu "step càng lớn thì càng ít gian lận". Quy luật đó chỉ đúng ngẫu nhiên trên dữ liệu này và sẽ không đúng khi áp dụng thực tế. `step` chỉ được dùng để **chia tập**, không để **dự đoán**.

# %%
local = [c for c in df.columns if c.startswith('Local_feature_')]
aggregate = [c for c in df.columns if c.startswith('Aggregate_feature_')]
augmented = list(feat.columns[-17:])
FEATURES = local + aggregate + augmented
groups = {'local': local, 'aggregate': aggregate, 'augmented': augmented}
print({k: len(v) for k, v in groups.items()}, '→ tổng', len(FEATURES))
assert 'Time step' not in FEATURES and 'step' not in FEATURES

# Kiểm tra: 165 feature gốc của Elliptic đã được chuẩn hoá sẵn chưa?
orig = local + aggregate
print('Mean trung bình toàn bộ dữ liệu: %.4f | Std trung bình: %.4f' % (df[orig].mean().abs().mean(), df[orig].std().mean()))
print('Mean trung bình riêng step 1–29: %.4f' % df.loc[df.step <= 29, orig].mean().abs().mean())

# %% [markdown]
# **Đọc kết quả:** 165 feature gốc của Elliptic **đã được chuẩn hoá sẵn trên toàn bộ dữ liệu**: trung bình bằng 0 và độ lệch chuẩn bằng 1 khi tính trên cả 49 step. Nghĩa là nhà cung cấp dữ liệu đã dùng thống kê của cả tập test để chuẩn hoá.
#
# - Đây là một **rò rỉ nhỏ có sẵn trong dữ liệu**, ta không sửa được vì không có số liệu gốc. Mức ảnh hưởng thấp: đây chỉ là phép dời và co giãn giống nhau cho mọi dòng, không làm lộ nhãn. Với mô hình cây (RF, XGB) thì hoàn toàn không ảnh hưởng.
# - Cần **ghi rõ trong báo cáo** như một giới hạn của bộ dữ liệu (bài báo gốc không nhắc tới).
# - Vì vậy ở bước 3, scaler chỉ thực sự cần cho **17 feature augmented** (đơn vị BTC, byte...). 165 feature gốc có thể giữ nguyên.

# %% [markdown]
# ## 0.3 Dữ liệu thiếu: gắn cờ, chưa điền
# Theo bước 1: 965 giao dịch thiếu đúng 17 feature augmented, không có cái nào là illicit.
#
# Quyết định:
#
# - Thêm cột cờ `aug_missing` (True nếu thiếu).
# - **Chưa điền giá trị** ở bước này. Điền bằng median phải lấy median **của train**, nên phải làm sau khi chia tập (bước 3). Điền ngay bây giờ bằng median toàn bộ dữ liệu sẽ dùng thông tin của test.

# %%
df['aug_missing'] = df[augmented].isna().any(axis=1)
assert df.loc[df.aug_missing, FEATURES].drop(columns=augmented).notna().all().all(), 'Chỉ 17 cột augmented được phép thiếu'
display(pd.crosstab(df.y.map({1: 'illicit', 0: 'licit', -1: 'unknown'}), df.aug_missing.map({False: 'đủ', True: 'thiếu'})))

# %% [markdown]
# ## 0.4 Hai góc nhìn dữ liệu
# | Góc nhìn | Dùng cho | Gồm những nút nào |
# |---|---|---|
# | **Bảng** | RF, XGB, MLP, LR | Chỉ nút **có nhãn** và **không thiếu feature** (giống bài báo) |
# | **Đồ thị** | GCN, GAT, GraphSAGE, H2GCN, GRAND++, SGFormer, ADGNN | **Tất cả 203.769 nút**, kể cả unknown và nút thiếu feature. Loss chỉ tính trên nút có nhãn |
#
# Cả hai góc nhìn dùng chung một bảng nút; khác nhau ở **mặt nạ** (mask) chọn dòng. Nhờ vậy so sánh giữa mô hình bảng và mô hình đồ thị luôn được **đánh giá trên cùng một tập nút có nhãn**.

# %%
df['in_tabular'] = (df.y >= 0) & ~df.aug_missing
print('Góc nhìn bảng :', int(df.in_tabular.sum()), 'nút  (bài báo: 46.045 → khớp)' if df.in_tabular.sum() == 46045 else '')
print('Góc nhìn đồ thị:', len(df), 'nút, trong đó có nhãn:', int((df.y >= 0).sum()))
lab_missing = int(((df.y >= 0) & df.aug_missing).sum())
print(f'Nút có nhãn nhưng thiếu feature (chỉ có mặt ở góc nhìn đồ thị): {lab_missing} — đều là licit')

# %% [markdown]
# **Lưu ý khi so sánh:** góc nhìn đồ thị có thêm 519 nút licit bị thiếu feature. Khi báo cáo kết quả, **chỉ đánh giá trên tập nút của góc nhìn bảng** (46.045 nút) cho mọi mô hình, để so sánh công bằng. Các nút thiếu feature vẫn tham gia truyền thông tin trong đồ thị nhưng không được chấm điểm.

# %% [markdown]
# ## 0.5 Chuyển cạnh sang chỉ số nút
# Đổi `txId` trong danh sách cạnh thành `node_idx` (0 … 203.768), dạng mà PyTorch Geometric và ADGNN cần. Lưu thêm `step_ptr`: vị trí bắt đầu và kết thúc của mỗi step, để cắt ra đúng đồ thị con của từng step (bước 1 đã cho thấy không có cạnh nào nối hai step).

# %%
idx = pd.Series(df.node_idx.values, index=df.txId.values)
src = edges_raw.txId1.map(idx).to_numpy(); dst = edges_raw.txId2.map(idx).to_numpy()
assert not np.isnan(src.astype(float)).any() and not np.isnan(dst.astype(float)).any()
edges = np.vstack([src, dst]).astype('int64')

step_arr = df.step.to_numpy()
print('Self-loop:', int((src == dst).sum()), '| Cạnh trùng:', int(edges_raw.duplicated().sum()),
      '| Cạnh nối khác step:', int((step_arr[src] != step_arr[dst]).sum()))

counts = df.groupby('step').size().reindex(range(1, 50)).to_numpy()
step_ptr = np.concatenate([[0], np.cumsum(counts)]).astype('int64')   # nút của step s: [step_ptr[s-1], step_ptr[s])
assert all((step_arr[step_ptr[s - 1]:step_ptr[s]] == s).all() for s in range(1, 50))
print('step_ptr (5 phần tử đầu):', step_ptr[:5], '… tổng', step_ptr[-1])

# %% [markdown]
# **Đọc kết quả:** không có self-loop, không có cạnh trùng, không có cạnh nối hai step. Cạnh giữ nguyên **chiều dòng tiền** (txId1 → txId2). Mô hình nào cần đồ thị vô hướng (GCN, ADGNN) sẽ tự đối xứng hoá khi nạp. Giữ chiều gốc để sau này có thể thử các mô hình có hướng, khắc phục điểm yếu "mất hướng dòng tiền" đã nêu từ đầu.

# %% [markdown]
# ## 0.6 Lưu dữ liệu đã xử lý

# %%
nodes = df[['node_idx', 'txId', 'step', 'y', 'aug_missing', 'in_tabular']]
nodes.to_parquet(PROC / 'nodes.parquet', index=False)
df[FEATURES].astype('float32').to_parquet(PROC / 'X.parquet', index=False)
np.save(PROC / 'edges.npy', edges); np.save(PROC / 'step_ptr.npy', step_ptr)
(PROC / 'feature_groups.json').write_text(json.dumps(groups, indent=1))
for p in sorted(PROC.iterdir()): print(f'{p.name:22s} {p.stat().st_size/1e6:8.1f} MB')

# %% [markdown]
# ---
# # BƯỚC 2 — CHIA DỮ LIỆU THEO THỜI GIAN
#
# ## 2.1 Nguyên tắc
# - **Chia theo step, không xáo trộn**: học từ quá khứ, dự đoán tương lai, giống cách hệ thống chạy thực tế.
# - **Test (35–49) giữ nguyên như bài báo** để so sánh được với kết quả đã công bố.
# - **Mọi lựa chọn** (tham số, ngưỡng, đặc trưng) chỉ dựa trên train/val. Test chỉ mở một lần, ở cuối.
#
# ## 2.2 Có nên nới tập val không?
# Ở bước 1, mình đề xuất cân nhắc nới val thành 25–34 cho ổn định hơn. Kiểm tra bằng số liệu:

# %%
def stats(a, b):
    s = df[df.step.between(a, b) & df.in_tabular]
    n1, n0 = int((s.y == 1).sum()), int((s.y == 0).sum())
    return {'steps': f'{a}–{b}', 'số step': b - a + 1, 'illicit': n1, 'licit': n0, '% illicit': round(100 * n1 / (n1 + n0), 1)}

options = {
    'A: train':          (1, 29), 'A: val (30–34)':   (30, 34),
    'B: train':          (1, 24), 'B: val (25–34)':   (25, 34),
    'Test (35–49)':      (35, 49), 'Test cuối (43–49)': (43, 49),
}
display(pd.DataFrame({k: stats(*v) for k, v in options.items()}).T)

# %% [markdown]
# **Đọc kết quả, cần sửa lại đề xuất của bước 1:** nới val thành 25–34 (phương án B) **làm tình hình tệ hơn**. Tỉ lệ illicit của val tăng lên khoảng 19,9%, càng xa test (6,6%) và test cuối (2,6%), vì step 25–29 có rất nhiều gian lận. Đồng thời train mất 5 step.
#
# Vấn đề gốc là: **không có đoạn nào trong 1–34 có tỉ lệ illicit thấp như test.** Chọn val kiểu nào cũng không giải quyết được label shift. Vì vậy cách đúng không phải là tìm val "giống test", mà là:
#
# 1. **Giữ phương án A** (val 30–34) làm tập val chính.
# 2. **Thêm kiểm định trượt (rolling-origin) 3 fold** để lựa chọn tham số và ngưỡng không phụ thuộc vào một đoạn thời gian duy nhất.
# 3. **Ưu tiên chỉ số không phụ thuộc ngưỡng (PR-AUC)** khi chọn mô hình, và báo cáo riêng test đầu / test cuối.

# %% [markdown]
# ## 2.3 Kiểm định trượt 3 fold
# Mỗi fold huấn luyện trên **toàn bộ quá khứ** rồi kiểm tra trên **5 step kế tiếp**:
#
# | Fold | Train | Val |
# |---|---|---|
# | F1 | 1–19 | 20–24 |
# | F2 | 1–24 | 25–29 |
# | F3 | 1–29 | 30–34 (= val chính) |
#
# Chọn tham số và ngưỡng theo **trung bình 3 fold**. Ba fold có tỉ lệ illicit khác nhau, nên lựa chọn nào tốt đều trên cả ba sẽ ít bị "khớp" vào một mức tỉ lệ cụ thể.

# %%
FOLDS = {'F1': {'train': [1, 19], 'val': [20, 24]},
         'F2': {'train': [1, 24], 'val': [25, 29]},
         'F3': {'train': [1, 29], 'val': [30, 34]}}
rows = []
for k, v in FOLDS.items():
    tr, va = stats(*v['train']), stats(*v['val'])
    rows.append({'fold': k, 'train': tr['steps'], 'train illicit': tr['illicit'], 'train %': tr['% illicit'],
                 'val': va['steps'], 'val illicit': va['illicit'], 'val %': va['% illicit']})
display(pd.DataFrame(rows).set_index('fold'))

# %% [markdown]
# **Đọc kết quả:** fold nào cũng có ít nhất khoảng 590 mẫu illicit ở val, đủ để ước lượng recall và F1 tương đối ổn định. Tỉ lệ illicit ở val dao động 12,7%–23,6%, đều cao hơn test. Đây là giới hạn cố hữu của dữ liệu và cần ghi rõ trong báo cáo.

# %% [markdown]
# ## 2.4 Ba giao thức đánh giá
# | Giao thức | Huấn luyện trên | Đánh giá trên | Dùng ở bước |
# |---|---|---|---|
# | **Phát triển** | train của từng fold | val của fold | 6, 7, 8 (chọn tham số, ngưỡng, đặc trưng) |
# | **Tĩnh (cuối cùng)** | **1–34** (gộp train + val, với tham số đã chọn) | 35–49, chia theo step và test đầu / test cuối | 10, 11 |
# | **Online** | mọi step **≤ t−1** | step t, lần lượt t = 35 … 49 | 9 |
#
# - Giao thức **tĩnh** huấn luyện lại trên 1–34 giống bài báo, nên số liệu **so sánh trực tiếp** được với bài báo.
# - Giao thức **online** được dùng nhãn của các step test trước đó, nên **không so trực tiếp** với giao thức tĩnh. Hai bảng kết quả phải tách riêng.
# - Với mô hình đồ thị, nút unknown ở step test chỉ dùng khi suy luận. **Không** dùng chúng cho self-training ở giao thức tĩnh, vì làm vậy là học trên đặc trưng của tập test.

# %%
SPLITS = {
    'main':        {'train': [1, 29], 'val': [30, 34], 'test': [35, 49]},
    'folds':       FOLDS,
    'final':       {'train': [1, 34], 'test': [35, 49]},
    'test_periods': {'test_early': [35, 42], 'test_late': [43, 49]},
    'online':      {'first_test_step': 35, 'last_test_step': 49, 'train_on': 'all steps < t'},
    'eval_mask':   'in_tabular (nút có nhãn, đủ feature) — dùng chung cho mọi mô hình',
    'excluded_features': ['Time step'],
}
(PROC / 'splits.json').write_text(json.dumps(SPLITS, indent=1, ensure_ascii=False))
for k, v in SPLITS.items(): print(f'{k:18s}', v)

# %% [markdown]
# ## 2.5 Kiểm tra rò rỉ

# %%
def mask(r): return df.step.between(*r).to_numpy()
checks = {}
for name, sp in [('main', SPLITS['main']), ('final', SPLITS['final'])] + [(k, v) for k, v in FOLDS.items()]:
    parts = {p: mask(r) for p, r in sp.items()}
    keys = list(parts)
    overlap = any((parts[a] & parts[b]).any() for i, a in enumerate(keys) for b in keys[i + 1:])
    order = all(sp[keys[i]][1] < sp[keys[i + 1]][0] for i in range(len(keys) - 1))   # tập trước kết thúc trước khi tập sau bắt đầu
    part_of = np.full(len(df), -1)
    for i, p in enumerate(keys): part_of[parts[p]] = i
    cross = int(((part_of[edges[0]] != part_of[edges[1]]) & (part_of[edges[0]] >= 0) & (part_of[edges[1]] >= 0)).sum())
    checks[name] = {'trùng nút giữa các tập': overlap, 'đúng thứ tự thời gian': order, 'cạnh nối giữa hai tập': cross}
res = pd.DataFrame(checks).T
assert not res['trùng nút giữa các tập'].any() and res['đúng thứ tự thời gian'].all() and (res['cạnh nối giữa hai tập'] == 0).all()
display(res)

# %% [markdown]
# **Đọc kết quả:** ở mọi cách chia, không tập nào trùng nút với tập khác, các tập nối tiếp đúng thứ tự thời gian, và không có cạnh nào nối hai tập. Mô hình đồ thị khi huấn luyện **không thể "nhìn thấy" hàng xóm thuộc val hoặc test**.

# %% [markdown]
# ## 2.6 Sơ đồ chia dữ liệu

# %%
rate = df[df.in_tabular].groupby('step').y.mean() * 100
fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
lanes = [('F1', FOLDS['F1']), ('F2', FOLDS['F2']), ('F3 / main', FOLDS['F3']), ('Final', SPLITS['final'])]
for i, (name, sp) in enumerate(lanes):
    yv = len(lanes) - 1 - i
    for part, color in [('train', '#2a78d6'), ('val', '#86b6ef'), ('test', '#eb6834')]:
        if part in sp:
            a, b = sp[part]; a0.barh(yv, b - a + 1, left=a - 0.5, color=color, height=0.6, edgecolor='white')
            a0.text((a + b) / 2, yv, part, ha='center', va='center', color='white', fontsize=8.5)
a0.set_yticks(range(len(lanes))); a0.set_yticklabels([l[0] for l in lanes][::-1]); a0.spines['left'].set_visible(False)
a0.set_title('Các cách chia dữ liệu (test 35–49 chỉ mở ở giao thức cuối)', loc='left')
a1.bar(rate.index, rate.values, color=COL['illicit'], width=0.75)
a1.axvline(42.5, color='#52514e', ls='--', lw=1); a1.text(42.7, rate.max() * 0.9, 'test cuối', fontsize=9, color='#52514e')
a1.set_ylabel('% illicit'); a1.set_xlabel('Time step'); a1.grid(axis='y', alpha=0.25)
a1.set_title('Tỉ lệ illicit theo step (nút có nhãn, đủ feature)', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig3_splits.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ## Tổng kết bước 0 và bước 2
#
# **Bước 0: dữ liệu đã chuẩn bị** (thư mục `data/processed/`)
#
# | File | Nội dung |
# |---|---|
# | `nodes.parquet` | 203.769 nút sắp theo step: `node_idx`, `txId`, `step`, `y` (1/0/−1), `aug_missing`, `in_tabular` |
# | `X.parquet` | 182 feature (93 local + 72 aggregate + 17 augmented), **không có Time step**; 17 cột augmented còn NaN ở 965 dòng |
# | `edges.npy` | 234.355 cạnh có hướng theo `node_idx` |
# | `step_ptr.npy` | Vị trí từng step, để cắt đồ thị con theo step |
# | `feature_groups.json`, `splits.json` | Nhóm feature và định nghĩa các cách chia |
#
# **Bước 2: quyết định chia**
#
# - Val chính 30–34; **không nới val** (số liệu cho thấy nới ra còn lệch hơn so với test).
# - Thêm **3 fold kiểm định trượt** để chọn tham số và ngưỡng ổn định hơn.
# - Ba giao thức: **phát triển** (theo fold), **tĩnh** (huấn luyện 1–34, test 35–49, so được với bài báo), **online** (cho bước 9).
# - **Chấm điểm mọi mô hình trên cùng tập nút** `in_tabular`.
#
# **Ghi chú cho báo cáo:** (1) 165 feature gốc đã được nhà cung cấp chuẩn hoá trên toàn bộ dữ liệu, nên có rò rỉ nhỏ có sẵn mà ta không sửa được. (2) Mọi tập val đều có tỉ lệ illicit cao hơn test.
#
# **Bước 3 tiếp theo:** điền giá trị thiếu bằng median của train, MinMaxScaler cho 17 feature augmented (fit trên train của từng fold), thêm cột `aug_missing` làm feature.
#
# File `elliptic_utils.py` cung cấp sẵn `load_processed()`, `load_splits()`, `tabular_mask()` và `step_subgraph()` để các bước sau dùng lại.
