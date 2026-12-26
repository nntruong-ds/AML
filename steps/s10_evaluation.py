# -*- coding: utf-8 -*-
"""Bước 10 — Đánh giá tổng hợp theo step và trước/sau drift

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s10_evaluation.py``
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
# # Bước 10 — Đánh giá tổng hợp theo step và trước/sau drift
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Mục tiêu
# Bước này **không huấn luyện mô hình mới**. Nó gom dự đoán đã lưu từ bước 6, 8 và 9 để trả lời bốn câu hỏi:
#
# 1. Các mô hình so với nhau thế nào, **tính cả độ bất định** (seed và mẫu)?
# 2. **Trước và sau drift** (step 35–42 so với 43–49), mỗi mô hình mất bao nhiêu?
# 3. Khác biệt nào **có ý nghĩa thống kê**, khác biệt nào chỉ là nhiễu?
# 4. Con số tổng mà bài báo dùng (gộp toàn bộ test) **che giấu** điều gì?
#
# ## Các mô hình được đánh giá
# | Nhóm | Mô hình | Nguồn | Seed |
# |---|---|---|---|
# | Tĩnh (huấn luyện 1 lần trên 1–34) | LR (SMOTE, ngưỡng ≈ 0,92) · RF (bài báo) · **XGB (SMOTE, mô hình được chọn)** · MLP · Ensemble RF+MLP+XGB (bỏ phiếu cứng) | bước 6, 8 | 5 |
# | Online (cập nhật mỗi step) | XGB với độ trễ nhãn d = 1, 3, 5 · RF với d = 1 | bước 9 | 2 |
#
# ## Các chỉ số (đều cho lớp illicit)
# | Chỉ số | Ý nghĩa đơn giản |
# |---|---|
# | **Precision** | Trong số giao dịch bị gắn cờ, bao nhiêu % là gian lận thật (ít báo động nhầm) |
# | **Recall** | Trong số gian lận thật, bắt được bao nhiêu % (ít bỏ sót) |
# | **F1** | Trung bình điều hòa của precision và recall |
# | **PR-AUC** | Khả năng xếp gian lận lên trên, **không phụ thuộc ngưỡng**. Mức đoán ngẫu nhiên bằng tỉ lệ gian lận |
# | **MCC** | Tương quan giữa dự đoán và thực tế, từ −1 đến 1; ổn định khi hai lớp lệch nhau |
# | **Recall @ 5%** | Nếu điều tra viên mỗi step chỉ kiểm tra **5% giao dịch có điểm cao nhất**, bắt được bao nhiêu % gian lận. Đây là thước đo thực tế, không phụ thuộc ngưỡng (ngân sách 5% đặt trước, gần tỉ lệ gian lận chung khoảng 6,6%) |

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, warnings
from pathlib import Path
from sklearn.metrics import average_precision_score, f1_score
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 40)
OUT = U.OUT
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
IDX = {sp: np.where(U.tabular_mask(nodes, te))[0] for sp, (tr, te) in SPLITS.items()}
TEST = IDX['final']; yT = y[TEST]; sT = st[TEST]
PERIODS = {'Toàn bộ (35–49)': (35, 49), 'Trước drift (35–42)': (35, 42), 'Sau drift (43–49)': (43, 49)}
BUDGET = 0.05
print('Số giao dịch test:', len(TEST), '| illicit:', int(yT.sum()))

# %% [markdown]
# ## 10.1 Gom dự đoán
# Mỗi mô hình được biểu diễn bằng danh sách `(xác suất, nhãn dự đoán)` cho từng seed trên 16.346 giao dịch test. Ngưỡng và công thức giữ đúng như đã chọn ở các bước trước.

# %%
c6, _ = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
s8 = pickle.load(open(OUT / 'step8_cache.pkl', 'rb'))
s9 = pickle.load(open(OUT / 'step9_cache.pkl', 'rb'))
S9 = json.loads((OUT / 'step9_summary.json').read_text()); SEEDS9 = range(S9['n_seeds'])   # số seed online của bước 9

# Công thức (kỹ thuật + cách chọn ngưỡng) đọc từ bước 6 và 8 thay vì ghi cứng; bản đầy đủ: LR SMOTE + "F1 từng fold",
# XGB SMOTE + 0,5, MLP không xử lý + 0,5. RF giữ đúng cấu hình bài báo (không xử lý, 0,5) làm mốc.
REC = U.load_recipes(OUT); REC['RF'] = {'technique': 'none', 'threshold_method': '0,5'}
def static_runs(m):
    return [(U.recipe_scores(m, 'final', s, REC, c6, s8), U.recipe_threshold(m, s, REC, c6, s8, y, IDX, FOLDS)) for s in U.seeds(5)]

M = {}
M['LR (tĩnh)']  = static_runs('LR')
M['RF (tĩnh, như bài báo)'] = static_runs('RF')
M['XGB (tĩnh)'] = static_runs('XGB')
M['MLP (tĩnh)'] = static_runs('MLP')
MODELS = {k: [(sc, (sc >= t).astype(int)) for sc, t in v] for k, v in M.items()}
ens = []
for s in U.seeds(5):
    parts = [MODELS[m][s] for m in ['RF (tĩnh, như bài báo)', 'MLP (tĩnh)', 'XGB (tĩnh)']]
    ens.append((np.mean([p[0] for p in parts], axis=0), (np.sum([p[1] for p in parts], axis=0) >= 2).astype(int)))
MODELS['Ensemble RF+MLP+XGB (tĩnh)'] = ens
for d in [1, 3, 5]:
    MODELS[f'XGB online (d = {d})'] = [(s9[('XGB', S9['chosen_config'], s, d)][TEST], None) for s in SEEDS9]
MODELS['RF online (d = 1)'] = [(s9[('RF', 'Mở rộng', s, 1)][TEST], None) for s in SEEDS9]
for k in MODELS:
    if MODELS[k][0][1] is None: MODELS[k] = [(sc, (sc >= 0.5).astype(int)) for sc, _ in MODELS[k]]
STATIC = [k for k in MODELS if 'tĩnh' in k]; ONLINE = [k for k in MODELS if 'online' in k]
display(pd.DataFrame({k: {'Số seed': len(v), 'Nhóm': 'Tĩnh' if k in STATIC else 'Online'} for k, v in MODELS.items()}).T)

# %% [markdown]
# ## 10.2 Bảng chính theo giai đoạn
# Các chỉ số tính **gộp** trên mọi giao dịch của giai đoạn (giống cách bài báo báo cáo), trung bình ± độ lệch chuẩn giữa các seed.

# %%
def recall_at_budget(score, mask):
    caught = total = 0
    for t in np.unique(sT[mask]):
        m = mask & (sT == t); k = max(1, int(np.ceil(BUDGET * m.sum())))
        top = np.argsort(-score[m])[:k]; caught += yT[m][top].sum(); total += yT[m].sum()
    return caught / total if total else np.nan

def metrics(score, lab, mask):
    r = U.evaluate(yT[mask], lab[mask].astype(float), 0.5); r['pr_auc'] = U.evaluate(yT[mask], score[mask])['pr_auc']
    r['recall@5%'] = recall_at_budget(score, mask); return r

MET = ['precision', 'recall', 'f1', 'pr_auc', 'mcc', 'recall@5%']
rows = []
for name, runs in MODELS.items():
    for i, (sc, lab) in enumerate(runs):
        for per, (a, b) in PERIODS.items():
            rows.append({'Mô hình': name, 'seed': i, 'Giai đoạn': per, **metrics(sc, lab, (sT >= a) & (sT <= b))})
R = pd.DataFrame(rows); R.to_csv(OUT / 'step10_metrics_by_period.csv', index=False)
fmt = lambda g: pd.Series({c: f'{g[c].mean():.3f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.3f}' for c in MET})
main = R.groupby(['Giai đoạn', 'Mô hình'], sort=False).apply(fmt)
display(main)

# %% [markdown]
# ### Đọc kết quả 10.2
# **Trước drift (35–42):** các mô hình mạnh gần như ngang nhau (F1 khoảng 0,90–0,92): RF, XGB, ensemble và các bản online. LR (0,58) và MLP (0,77) kém rõ.
#
# **Sau drift (43–49):**
# - **Mọi mô hình tĩnh** chỉ đạt F1 0,02–0,04 và PR-AUC 0,03–0,07. Mức đoán ngẫu nhiên là khoảng 0,026 (bằng tỉ lệ gian lận), nên các mô hình tĩnh **chỉ nhỉnh hơn đoán bừa một chút**.
# - **XGB online (d = 1)**: F1 0,534, PR-AUC 0,711, MCC 0,577.
#
# **Recall @ 5% (thước đo vận hành):**
# - **Trước drift, chỉ số này bị giới hạn ở khoảng 0,49.** Tỉ lệ gian lận khoảng 9,4%, lớn hơn ngân sách 5%, nên ngay cả mô hình hoàn hảo cũng chỉ bắt được khoảng một nửa.
# - **Sau drift, tỉ lệ gian lận chỉ 2,6% (nhỏ hơn ngân sách)**, nên về lý thuyết có thể bắt được tất cả. Nếu đội điều tra kiểm tra 5% giao dịch có điểm cao nhất mỗi step:
#   - XGB online (d = 1) tìm ra **59%** gian lận kiểu mới; d = 5 vẫn tìm ra **42%**.
#   - XGB tĩnh chỉ tìm ra **13%**; RF tĩnh (như bài báo) chỉ **3%**.
# - XGB tĩnh có thứ hạng ít "hỏng" hơn RF tĩnh sau drift. Điều này khớp với việc XGB có PR-AUC cao hơn.
#
# **Độ ổn định giữa các seed:** với các mô hình mạnh, độ lệch chuẩn ≤ 0,01. Riêng MLP (khoảng 0,03–0,06) và XGB online d = 3 và d = 5 sau drift (khoảng 0,04–0,05) dao động nhiều hơn.

# %% [markdown]
# ## 10.3 Con số gộp che giấu điều gì?
# Có hai cách tính một chỉ số cho cả giai đoạn:
# - **Gộp (micro):** dồn mọi giao dịch lại rồi tính một lần, như bài báo. Step nào có nhiều gian lận sẽ chi phối kết quả.
# - **Trung bình theo step (macro):** tính riêng từng step, rồi lấy trung bình. Mỗi step (khoảng 2 tuần) có trọng số như nhau, giống câu hỏi "hệ thống hoạt động tốt trong bao nhiêu % thời gian?". Chỉ tính các step có **ít nhất 10 giao dịch illicit**, để tránh các step quá nhiễu (step 45: 5; step 46: 2).

# %%
RELIABLE = [t for t in range(35, 50) if yT[sT == t].sum() >= 10]
print('Step đủ tin cậy (≥ 10 illicit):', RELIABLE)
rows = []
for name, runs in MODELS.items():
    for i, (sc, lab) in enumerate(runs):
        for t in range(35, 50):
            m = sT == t
            r = U.evaluate(yT[m], lab[m].astype(float), 0.5); r['pr_auc'] = U.evaluate(yT[m], sc[m])['pr_auc']
            rows.append({'Mô hình': name, 'seed': i, 'step': t, 'illicit': int(yT[m].sum()), **r})
PS = pd.DataFrame(rows); PS.to_csv(OUT / 'step10_metrics_by_step.csv', index=False)
ps_mean = PS.groupby(['Mô hình', 'step'], sort=False)[['f1', 'pr_auc', 'recall', 'precision']].mean()
micro = R[R['Giai đoạn'] == 'Toàn bộ (35–49)'].groupby('Mô hình', sort=False)[['f1', 'pr_auc']].mean()
macro = ps_mean[ps_mean.index.get_level_values('step').isin(RELIABLE)].groupby('Mô hình', sort=False)[['f1', 'pr_auc']].mean()
good = ps_mean['f1'].unstack('step')[RELIABLE].ge(0.5).sum(axis=1)
cmpm = pd.DataFrame({'F1 gộp (như bài báo)': micro['f1'], 'F1 TB theo step': macro['f1'], 'Chênh': micro['f1'] - macro['f1'],
                     'PR-AUC gộp': micro['pr_auc'], 'PR-AUC TB theo step': macro['pr_auc'],
                     f'Số step F1 ≥ 0,5 (trên {len(RELIABLE)})': good}).loc[list(MODELS)]
display(cmpm.round(3))

# %% [markdown]
# ### Đọc kết quả 10.3
# **Con số gộp kiểu bài báo phóng đại rõ hiệu năng.**
# - XGB tĩnh: F1 gộp **0,813**, nhưng F1 trung bình theo step chỉ **0,563**. Các mô hình tĩnh mạnh đều chênh khoảng 0,25.
# - Lý do: **84% giao dịch illicit của test nằm ở 35–42** (914/1.083). Giai đoạn mô hình làm tốt chiếm phần lớn trọng số.
# - Đếm theo thời gian: mô hình tĩnh chỉ đạt F1 ≥ 0,5 ở **8/13 step** đáng tin, đúng bằng 8 step trước drift. Nghĩa là trong khoảng **3 tháng sau drift**, hệ thống gần như không phát hiện được gì, nhưng con số tổng 0,81 không cho thấy điều đó.
# - XGB online (d = 1) đạt F1 ≥ 0,5 ở **10/13 step**, F1 trung bình theo step **0,712** (so với 0,563 khi tĩnh).
#
# **Khuyến nghị cho báo cáo:** luôn báo cáo **theo giai đoạn hoặc theo step** bên cạnh con số gộp. Chỉ một con số tổng thì che mất thất bại kéo dài nhiều tháng.

# %% [markdown]
# ## 10.4 Theo từng step
# Bản đồ nhiệt F1 theo step (trung bình seed). Cột có dấu * là step có dưới 10 giao dịch illicit; kết quả ở đó rất nhiễu.

# %%
H = ps_mean['f1'].unstack('step').loc[list(MODELS)]
fig, ax = plt.subplots(figsize=(11.5, 4.6))
im = ax.imshow(H.values, aspect='auto', cmap='Blues', vmin=0, vmax=1)
ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index, fontsize=9)
cols = [f'{t}*' if t not in RELIABLE else str(t) for t in H.columns]
ax.set_xticks(range(len(H.columns))); ax.set_xticklabels(cols, fontsize=9)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5, color='white' if v > 0.6 else '#0b0b0b')
ax.axvline(7.5, color='#eb6834', lw=2); ax.axhline(len(STATIC) - 0.5, color='#52514e', lw=1, ls='--')
ill = [int(yT[sT == t].sum()) for t in H.columns]
ax2 = ax.secondary_xaxis('top'); ax2.set_xticks(range(len(H.columns))); ax2.set_xticklabels(ill, fontsize=8, color='#52514e')
ax.set_title('F1 theo step. Trên đường đứt: tĩnh; dưới: online. Đường cam: điểm drift. Số phía trên: số GD illicit', loc='left', fontsize=10, pad=22)
plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label='F1')
plt.tight_layout(); plt.savefig(OUT / 'fig18_f1_heatmap.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ## 10.5 Trước và sau drift
# **Xác nhận điểm drift bằng số liệu:** với XGB tĩnh, PR-AUC theo step ở 35–42 thấp nhất là khoảng 0,8. Từ step 43, PR-AUC rơi xuống dưới 0,3 và không hồi lại, trừ step 46 chỉ có 2 giao dịch illicit. Điểm gãy rõ ràng ở **step 43**, khớp với phát hiện ở bước 1 và 5.

# %%
xs = ps_mean.loc['XGB (tĩnh)']['pr_auc']
print('PR-AUC theo step của XGB tĩnh:', xs.round(2).to_dict())
pre, post = (35, 42), (43, 49)
rows = []
for name in MODELS:
    g = R[R['Mô hình'] == name].set_index(['Giai đoạn', 'seed'])
    for met in ['f1', 'pr_auc', 'recall@5%']:
        a = g.loc['Trước drift (35–42)'][met].mean(); b = g.loc['Sau drift (43–49)'][met].mean()
        rows.append({'Mô hình': name, 'Chỉ số': met, 'Trước drift': a, 'Sau drift': b, 'Giữ lại (%)': 100 * b / a})
drift = pd.DataFrame(rows).pivot(index='Mô hình', columns='Chỉ số').loc[list(MODELS)]
drift = drift.reorder_levels([1, 0], axis=1)[[(m, c) for m in ['f1', 'pr_auc', 'recall@5%'] for c in ['Trước drift', 'Sau drift', 'Giữ lại (%)']]]
display(drift.round(3))

# %% [markdown]
# **Cột "Giữ lại (%)"**: chỉ số sau drift bằng bao nhiêu phần trăm so với trước drift. 100% nghĩa là không bị ảnh hưởng.

# %% [markdown]
# ### Đọc kết quả 10.4 – 10.5
# **Điểm drift được xác nhận ở step 43.** PR-AUC theo step của XGB tĩnh ở 35–42 luôn ≥ 0,77; từ 43 trở đi ≤ 0,25 (trừ step 46 chỉ có 2 illicit).
#
# **Mức giữ lại sau drift:**
#
# | | F1 giữ lại | PR-AUC giữ lại |
# |---|---|---|
# | Các mô hình tĩnh | 2–6% | 4–11% |
# | XGB online d = 1 | **59%** | **76%** |
# | XGB online d = 3 / d = 5 | 19% / 13% | 34% / 30% |
# | RF online d = 1 | 25% | 52% |
#
# Cột Recall@5% "giữ lại > 100%" của bản online **không có nghĩa là tốt hơn trước drift**. Đó là hệ quả của giới hạn ngân sách đã giải thích ở 10.2: trước drift chỉ số này bị chặn ở khoảng 0,49, sau drift thì không.
#
# **Bản đồ nhiệt (10.4):**
# - Ngay cả bản online cũng yếu ở **step 43–44** (F1 khoảng 0,2). Đây là những step đầu của kiểu gian lận mới; chưa có nhãn nào để học.
# - Với d = 1, mô hình hồi phục từ step 47 (0,12) → 48 (0,60) → 49 (0,82). Với d = 3 và d = 5, đến step 49 vẫn chưa hồi phục rõ (F1 khoảng 0,1–0,2).
# - Giá trị cao ở **step 46*** (2 giao dịch illicit) ở mọi mô hình là **nhiễu**, không nên diễn giải.

# %% [markdown]
# ## 10.6 Khác biệt nào là thật? Khoảng tin cậy 95% bằng bootstrap
# Độ lệch giữa các seed chỉ đo **một nguồn** bất định (ngẫu nhiên khi huấn luyện). Nguồn thứ hai là **mẫu test hữu hạn**: chỉ có 1.083 giao dịch illicit, riêng sau drift chỉ 169. Nếu "rút" một tập test khác cùng điều kiện, kết quả sẽ hơi khác.
#
# **Bootstrap ghép cặp:**
# 1. Lấy mẫu lại có hoàn lại các giao dịch test, theo từng step để giữ cấu trúc thời gian. Lặp 1.000 lần.
# 2. Mỗi lần, tính **chênh lệch** chỉ số giữa hai mô hình trên **cùng một mẫu**.
# 3. Khoảng chứa 95% chênh lệch ở giữa là khoảng tin cậy 95%. Nếu khoảng **không chứa 0**, khác biệt có ý nghĩa thống kê.
#
# Mỗi mô hình dùng xác suất trung bình các seed, và nhãn theo đa số seed.

# %%
B = 1000; rng = np.random.default_rng(0)
def agg(name):
    runs = MODELS[name]
    return np.mean([r[0] for r in runs], axis=0), (np.mean([r[1] for r in runs], axis=0) >= 0.5).astype(int)
def boot_idx(mask):
    groups = [np.where(mask & (sT == t))[0] for t in np.unique(sT[mask])]
    return [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(B)]
BOOT = {per: boot_idx((sT >= a) & (sT <= b)) for per, (a, b) in PERIODS.items()}

def stat(met, sc, lab, ii):
    if met == 'F1': return f1_score(yT[ii], lab[ii], zero_division=0)
    return average_precision_score(yT[ii], sc[ii]) if yT[ii].sum() else np.nan

COMPARE = [('XGB (tĩnh)', 'RF (tĩnh, như bài báo)'), ('Ensemble RF+MLP+XGB (tĩnh)', 'XGB (tĩnh)'),
           ('XGB online (d = 1)', 'XGB (tĩnh)'), ('XGB online (d = 5)', 'XGB (tĩnh)'), ('XGB online (d = 1)', 'RF online (d = 1)')]
rows = []
for A, Bm in COMPARE:
    (sa, la), (sb, lb) = agg(A), agg(Bm)
    for per in PERIODS:
        for met in ['F1', 'PR-AUC']:
            d = np.array([stat(met, sa, la, ii) - stat(met, sb, lb, ii) for ii in BOOT[per]])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append({'So sánh': f'{A} − {Bm}', 'Giai đoạn': per, 'Chỉ số': met, 'Chênh lệch': np.nanmean(d), 'CI 2,5%': lo, 'CI 97,5%': hi,
                         'Có ý nghĩa?': 'Có' if (lo > 0 or hi < 0) else 'Không'})
BT = pd.DataFrame(rows); BT.to_csv(OUT / 'step10_bootstrap.csv', index=False)
display(BT.set_index(['So sánh', 'Giai đoạn', 'Chỉ số']).round(3))

# %%
sub = BT[BT['Chỉ số'] == 'PR-AUC'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10.5, 5.2))
colors = {'Toàn bộ (35–49)': '#2a78d6', 'Trước drift (35–42)': '#1baf7a', 'Sau drift (43–49)': '#eb6834'}
ypos = []
for i, row in sub.iterrows():
    yv = -i; ypos.append(yv)
    ax.plot([row['CI 2,5%'], row['CI 97,5%']], [yv, yv], color=colors[row['Giai đoạn']], lw=2.2)
    ax.plot(row['Chênh lệch'], yv, 'o', color=colors[row['Giai đoạn']], ms=6)
ax.axvline(0, color='#52514e', lw=1)
ax.set_yticks(ypos); ax.set_yticklabels([f"{r['So sánh']}  ·  {r['Giai đoạn']}" for _, r in sub.iterrows()], fontsize=8)
ax.set_xlabel('Chênh lệch PR-AUC (mô hình trước − mô hình sau), khoảng tin cậy 95%'); ax.grid(axis='x', alpha=0.25)
ax.set_title('So sánh ghép cặp bằng bootstrap: khoảng cắt qua 0 = không khác biệt có ý nghĩa', loc='left', fontsize=10)
plt.tight_layout(); plt.savefig(OUT / 'fig19_bootstrap_forest.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 10.6
# Khoảng tin cậy ở đây đo độ bất định do **mẫu test hữu hạn**. Độ bất định do seed (đã thấy ở 10.2) nhỏ hơn nhiều với các mô hình mạnh.
#
# 1. **XGB so với RF (tĩnh):**
#    - F1 **không khác biệt có ý nghĩa** ở giai đoạn nào.
#    - PR-AUC thì XGB **tốt hơn có ý nghĩa ở mọi giai đoạn** (+0,014 tới +0,027).
#    - Ở ngưỡng 0,5 hai mô hình ngang nhau, nhưng XGB xếp hạng tốt hơn. Điều này củng cố việc chọn XGB theo PR-AUC ở bước 8.
# 2. **Ensemble RF+MLP+XGB so với XGB (tĩnh), có một sự đánh đổi:**
#    - Ensemble có F1 cao hơn có ý nghĩa nhưng **rất nhỏ** (+0,012 toàn bộ, +0,006 trước drift).
#    - PR-AUC lại **thấp hơn có ý nghĩa** (−0,025).
#    - Bỏ phiếu cứng tăng precision ở ngưỡng cố định nhưng làm thứ hạng kém đi. Sau drift, không bên nào hơn bên nào về F1. Nếu tiêu chí vận hành là F1 ở ngưỡng cố định, ensemble nhỉnh hơn khoảng 0,01. Báo cáo cần nói rõ sự đánh đổi này.
# 3. **XGB online (d = 1) so với tĩnh:**
#    - Sau drift chênh lệch **rất lớn và chắc chắn**: F1 +0,53 [0,45; 0,61], PR-AUC +0,69 [0,62; 0,75].
#    - Trước drift, F1 không khác biệt; PR-AUC chỉ tăng nhỏ (+0,014).
# 4. **XGB online (d = 5) so với tĩnh:**
#    - Sau drift **vẫn tốt hơn có ý nghĩa** (F1 +0,08, PR-AUC +0,24).
#    - Trước drift lại **hơi kém** (F1 −0,005, chưa có ý nghĩa; PR-AUC −0,005, có ý nghĩa). Ở các step test đầu, mô hình d = 5 chỉ được dùng dữ liệu tới step t−5, tức **cũ hơn** mô hình tĩnh vốn đã có đủ tới step 34.
#    - Kết quả là trên toàn bộ test, F1 không khác biệt có ý nghĩa.
# 5. **XGB online so với RF online (d = 1):** sau drift XGB tốt hơn rõ (F1 +0,32, PR-AUC +0,24), xác nhận XGB thích nghi nhanh hơn.

# %% [markdown]
# ## 10.7 Bảng tổng hợp cho báo cáo

# %%
def cell(name, per, met):
    g = R[(R['Mô hình'] == name) & (R['Giai đoạn'] == per)][met]
    return f'{g.mean():.3f}' + (f' ± {g.std(ddof=1):.3f}' if len(g) > 1 else '')
final = pd.DataFrame({name: {'F1 toàn bộ': cell(name, 'Toàn bộ (35–49)', 'f1'), 'PR-AUC toàn bộ': cell(name, 'Toàn bộ (35–49)', 'pr_auc'),
                             'F1 trước drift': cell(name, 'Trước drift (35–42)', 'f1'), 'F1 sau drift': cell(name, 'Sau drift (43–49)', 'f1'),
                             'PR-AUC sau drift': cell(name, 'Sau drift (43–49)', 'pr_auc'), 'Recall@5% sau drift': cell(name, 'Sau drift (43–49)', 'recall@5%')}
                      for name in MODELS}).T
final.to_csv(OUT / 'step10_summary_table.csv'); display(final)

# %% [markdown]
# ## Tổng kết bước 10
# **Bảng 10.7** là bảng tổng hợp đề xuất đưa vào báo cáo.
#
# **Năm thông điệp chính, đều có khoảng tin cậy hỗ trợ:**
# 1. **Trước drift, mọi mô hình mạnh ngang nhau** (F1 khoảng 0,91). Chọn mô hình gần như không quan trọng ở giai đoạn này.
# 2. **Sau drift, mọi mô hình tĩnh gần như vô dụng** (PR-AUC 0,03–0,07, xấp xỉ đoán ngẫu nhiên 0,026), và trạng thái này kéo dài khoảng 3 tháng.
# 3. **Con số gộp của bài báo che giấu điều đó.** F1 gộp khoảng 0,81 nhưng trung bình theo step chỉ khoảng 0,56. Nên báo cáo theo giai đoạn hoặc theo step.
# 4. **Cập nhật mô hình (online) là cải thiện duy nhất có ý nghĩa lớn sau drift:** F1 +0,53, PR-AUC +0,69 khi nhãn có sau 1 step. Lợi ích giảm mạnh khi nhãn đến chậm, nhưng vẫn có ý nghĩa với độ trễ 5 step.
# 5. **XGB tốt hơn RF về khả năng xếp hạng** (PR-AUC, có ý nghĩa) và **thích nghi nhanh hơn rõ rệt** khi cập nhật. Ensemble chỉ nhỉnh hơn khoảng 0,01 F1 trước drift, đổi lại PR-AUC thấp hơn.
#
# **Mang sang bước 11:** phân tích EASY / HARD / AVERAGE theo step, dùng 4 mô hình tĩnh (bước 8) để phân loại ca, rồi đo **bản online (bước 9) cứu được bao nhiêu ca HARD**.
#
# File đã lưu: `step10_metrics_by_period.csv`, `step10_metrics_by_step.csv`, `step10_bootstrap.csv`, `step10_summary_table.csv`.
