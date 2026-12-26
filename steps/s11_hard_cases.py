# -*- coding: utf-8 -*-
"""Bước 11 — Ca EASY / HARD / AVERAGE theo step và cách xử lý ca HARD

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s11_hard_cases.py``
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
# # Bước 11 — Ca EASY / HARD / AVERAGE theo step và cách xử lý ca HARD
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Khái niệm (theo bài báo)
# Xét **từng giao dịch gian lận thật**, đếm xem bao nhiêu mô hình bắt được nó:
# - **EASY:** mọi mô hình đều bắt được.
# - **HARD:** **không mô hình nào** bắt được.
# - **AVERAGE:** một số mô hình bắt được.
#
# Bài báo (Bảng 8) báo cáo trên test: EASY 49, AVERAGE 791, HARD 243, và nhận xét ca HARD dồn vào cuối kỳ. Nhưng bài báo dừng ở mô tả. Bước này đi tiếp theo thiết kế đã thống nhất từ đầu dự án:
#
# 1. **Định nghĩa trên dữ liệu phát triển trước** (val của 3 fold), để mọi lựa chọn không dựa vào test.
# 2. **Chẩn đoán nguyên nhân** ca HARD: (a) kiểu gian lận mới, (b) có tín hiệu đồ thị mà feature không thấy, (c) có thể là nhiễu nhãn.
# 3. **Thử các cách cứu ca HARD** tương ứng: cập nhật online (bước 9), phát hiện bất thường (Isolation Forest), lan truyền điểm qua hàng xóm trong đồ thị. Đo bằng **recall trên ca HARD**.
#
# ## Quy tắc (đặt trước)
# - Ca được xác định bằng **4 mô hình tĩnh của bước 8** (LR, RF, XGB, MLP, công thức đã chọn). Nhãn của mỗi mô hình là đa số qua 5 seed.
# - So sánh các cách cứu ở **cùng ngân sách cảnh báo**: mỗi step chỉ gắn cờ **5% giao dịch có điểm cao nhất** (như Recall@5% ở bước 10). Nhờ vậy mọi cách có cùng số cảnh báo, so sánh mới công bằng.
# - Một cách cứu **tĩnh** chỉ được chấp nhận nếu trên dev nó **tăng recall trên ca HARD** mà **không làm recall chung giảm quá 0,01**. Nghĩa là cứu ca khó không được trả giá bằng việc bỏ sót ca dễ.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
from pathlib import Path
import scipy.sparse as sps
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
IDX = {sp: np.where(U.tabular_mask(nodes, te))[0] for sp, (tr, te) in SPLITS.items()}
c6, _ = pickle.load(open(OUT / 'step6_cache.pkl', 'rb')); s8 = pickle.load(open(OUT / 'step8_cache.pkl', 'rb')); s9 = pickle.load(open(OUT / 'step9_cache.pkl', 'rb'))
S9 = json.loads((OUT / 'step9_summary.json').read_text()); SEEDS9 = range(S9['n_seeds'])   # số seed online của bước 9
BUDGET, MAX_DROP = 0.05, 0.01
CASE_COL = {'EASY': '#1baf7a', 'AVERAGE': '#86b6ef', 'HARD': '#eb6834'}

# %% [markdown]
# ## 11.1 Phân loại ca trên dev (val 20–34) và test (35–49)

# %%
# Cùng 4 mô hình và công thức như bước 10 (đọc từ bước 6 và 8; RF giữ cấu hình bài báo)
REC = U.load_recipes(OUT); REC['RF'] = {'technique': 'none', 'threshold_method': '0,5'}
THR = {(m, s): U.recipe_threshold(m, s, REC, c6, s8, y, IDX, FOLDS) for m in ['LR', 'RF', 'XGB', 'MLP'] for s in U.seeds(5)}
def model_labels(sp):
    return {m: np.mean([U.recipe_scores(m, sp, s, REC, c6, s8) >= THR[(m, s)] for s in U.seeds(5)], 0) >= 0.5
            for m in ['LR', 'RF', 'XGB', 'MLP']}

CASES = []
for sp in SPLITS:
    L = model_labels(sp); idx = IDX[sp]; nc = sum(v.astype(int) for v in L.values())
    df = pd.DataFrame({'node': idx, 'step': st[idx], 'y': y[idx], 'n_correct': nc, 'split': sp})
    df = df[df.y == 1]
    df['case'] = np.select([df.n_correct == 4, df.n_correct == 0], ['EASY', 'HARD'], 'AVERAGE')
    df['phase'] = 'dev (20–34)' if sp != 'final' else np.where(df.step <= 42, 'test trước drift', 'test sau drift')
    CASES.append(df)
CASES = pd.concat(CASES, ignore_index=True)
summary = pd.crosstab(CASES.phase, CASES.case)[['EASY', 'AVERAGE', 'HARD']].reindex(['dev (20–34)', 'test trước drift', 'test sau drift'])
summary.loc['test (35–49)'] = summary.loc[['test trước drift', 'test sau drift']].sum()
summary['tổng illicit'] = summary.sum(axis=1); summary['% HARD'] = (100 * summary.HARD / summary['tổng illicit']).round(1)
print('Bài báo (Bảng 8, test, 5 mô hình gồm cả LSTM): EASY 49 · AVERAGE 791 · HARD 243')
display(summary)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={'width_ratios': [1, 1]}, sharey=False)
for a, (title, mask) in zip(ax, [('Dev (val của 3 fold)', CASES.split != 'final'), ('Test (35–49)', CASES.split == 'final')]):
    ct = pd.crosstab(CASES[mask].step, CASES[mask].case).reindex(columns=['EASY', 'AVERAGE', 'HARD'], fill_value=0)
    bottom = np.zeros(len(ct))
    for c in ct.columns:
        a.bar(ct.index, ct[c], bottom=bottom, color=CASE_COL[c], width=0.75, label=c, edgecolor='white', linewidth=0.5); bottom += ct[c].values
    a.set_title(title, loc='left'); a.set_xlabel('Time step'); a.grid(axis='y', alpha=0.25)
    if title.startswith('Test'): a.axvline(42.5, color='#52514e', ls='--', lw=1)
ax[0].set_ylabel('Số giao dịch illicit'); ax[0].legend(frameon=False, ncol=3, loc='upper right')
plt.tight_layout(); plt.savefig(OUT / 'fig20_cases_by_step.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 11.1
# **Trên test: EASY 581, AVERAGE 236, HARD 266** (bài báo: 49 / 791 / 243).
# - Số ca HARD gần với bài báo (266 so với 243).
# - Bài báo có ít ca EASY hơn nhiều vì dùng thêm LSTM, một mô hình rất yếu (recall khoảng 0,22). Khi một mô hình yếu tham gia, hiếm có ca nào "mọi mô hình đều đúng".
#
# **Ca HARD phân bố rất khác nhau giữa các giai đoạn:**
# - **Dev (20–34):** 9,3% ca illicit là HARD, tập trung ở vài step. Riêng **step 24 có 96 ca HARD**, khoảng một nửa số HARD của dev.
# - **Test trước drift:** 11,8% là HARD, tập trung ở step 40 và 42.
# - **Test sau drift: 96% là HARD** (162/169). Gần như mọi giao dịch gian lận sau step 43 đều bị **mọi** mô hình tĩnh bỏ sót.
#
# Như vậy có **hai loại ca HARD**:
# 1. **Ca HARD "rải rác" trước drift:** thường thành cụm trong một step (step 24, 40, 42).
# 2. **Ca HARD "hàng loạt" sau drift:** do kiểu gian lận mới.

# %% [markdown]
# ## 11.2 Chẩn đoán nguyên nhân ca HARD
# Bốn thước đo cho mỗi giao dịch illicit:
#
# | Thước đo | Câu hỏi | Dùng nhãn của ai? |
# |---|---|---|
# | **% láng giềng illicit (kNN)** | Trong 10 giao dịch có nhãn **giống nhất trong train** (theo feature), bao nhiêu là illicit? Thấp nghĩa là "trông như giao dịch hợp pháp" → **kiểu gian lận mới** | Nhãn train (hợp lệ) |
# | **Có hàng xóm illicit trong đồ thị** | Giao dịch có nối trực tiếp với một giao dịch illicit khác không? | Nhãn **cùng step** → **chỉ để phân tích**, lúc dự đoán chưa có |
# | **Hàng xóm illicit có bị phát hiện không** | Nếu có hàng xóm illicit, mô hình (XGB) có bắt được hàng xóm đó không? Nếu có, lan truyền điểm qua đồ thị sẽ giúp được | Chỉ để phân tích |
# | **Mức bất thường (Isolation Forest)** | Giao dịch có "lạ" so với phần lớn giao dịch trong quá khứ không? | Không dùng nhãn |

# %%
# Điểm XGB (công thức bước 6, 5 seed) cho MỌI nút của các step đánh giá (cả unknown) – cần cho lan truyền qua đồ thị
A = sps.coo_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(float).tocsr()
CACHE = OUT / 'step11_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step8_summary.json', OUT / 'step6_cache.pkl', OUT / 'step8_cache.pkl']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for sp, (tr, te) in SPLITS.items():
    if sp in store: continue
    Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, tr)]).transform(X).to_numpy()
    trm, ev = U.tabular_mask(nodes, tr), U.steps_mask(nodes, te)
    s = np.zeros(N)
    for seed in U.seeds(5):
        s[ev] += U.fit_predict('XGB', REC['XGB']['technique'], Z[trm], y[trm], Z[ev], seed) / len(U.seeds(5))
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(Z[U.steps_mask(nodes, tr)][::3])
    anomaly = np.zeros(N); anomaly[ev] = -iso.score_samples(Z[ev])
    nb_max = np.asarray(A.multiply(s[None, :]).tocsr().max(axis=1).todense()).ravel()
    knn = NearestNeighbors(n_neighbors=10).fit(Z[trm]); q = np.where(ev & (y == 1))[0]
    knn_frac = np.full(N, np.nan); knn_frac[q] = y[trm][knn.kneighbors(Z[q], return_distance=False)].mean(axis=1)
    store[sp] = {'xgb': s, 'anomaly': anomaly, 'nb_max': nb_max, 'knn_frac': knn_frac}
    U.cache_save(CACHE, store, __file__, DEPS); print(f'{sp}: xong ({time.time() - t0:.0f}s)')

ill_set = y == 1
def nbr_info(i, s):
    nb = A.indices[A.indptr[i]:A.indptr[i + 1]]; il = nb[ill_set[nb]]
    return len(il) > 0, bool((s[il] >= 0.5).any()) if len(il) else False
rows = []
for _, r in CASES.iterrows():
    S = store[r.split]; has, det = nbr_info(r.node, S['xgb'])
    rows.append({'knn_frac': S['knn_frac'][r.node], 'has_ill_nbr': has, 'ill_nbr_detected': det})
CASES = pd.concat([CASES, pd.DataFrame(rows)], axis=1)
CASES['phase_case'] = CASES.phase + ' · ' + CASES.case
diag = CASES.groupby(['phase', 'case'], sort=False).agg(**{
    'số ca': ('case', 'size'),
    '% láng giềng feature là illicit': ('knn_frac', lambda s: 100 * s.mean()),
    '% có hàng xóm illicit': ('has_ill_nbr', lambda s: 100 * s.mean()),
    '% hàng xóm illicit bị phát hiện': ('ill_nbr_detected', lambda s: 100 * s.mean())}).round(1)
display(diag.loc[[(p, c) for p in ['dev (20–34)', 'test trước drift', 'test sau drift'] for c in ['EASY', 'AVERAGE', 'HARD'] if (p, c) in diag.index]])

# %%
idx = IDX['final']; late = U.tabular_mask(nodes, (43, 49)); early = U.tabular_mask(nodes, (35, 42))
an = store['final']['anomaly']
print(f"Isolation Forest – AUC phân biệt illicit/licit: test trước drift {roc_auc_score(y[early], an[early]):.3f} · test sau drift {roc_auc_score(y[late], an[late]):.3f} (0,5 = ngẫu nhiên; < 0,5 = illicit còn ÍT bất thường hơn licit)")

H = CASES[(CASES.split == 'final') & (CASES.case == 'HARD')]
cause = pd.Series({
    '(a) Kiểu gian lận mới: láng giềng feature chủ yếu licit (< 50%)': (H.knn_frac < 0.5).mean(),
    '   … trong đó có hàng xóm illicit trong đồ thị': ((H.knn_frac < 0.5) & H.has_ill_nbr).mean(),
    '   … và hàng xóm illicit đó được XGB phát hiện': ((H.knn_frac < 0.5) & H.ill_nbr_detected).mean(),
    '(c) Giống gian lận đã biết (láng giềng ≥ 50% illicit) nhưng vẫn bị bỏ sót → nghi nhiễu nhãn / ca biên': (H.knn_frac >= 0.5).mean()}).mul(100).round(1)
print(f'Số ca HARD trên test: {len(H)}'); display(cause.to_frame('% ca HARD (test)'))

# %% [markdown]
# ### Đọc kết quả 11.2
# **(a) Kiểu gian lận mới là nguyên nhân chính: 98,1% ca HARD trên test** có láng giềng (theo feature) trong train chủ yếu là licit. Tỉ lệ illicit trong láng giềng của ca HARD chỉ 4–11%, so với khoảng 89% ở ca EASY. Nói cách khác, ca HARD **trông giống hệt giao dịch hợp pháp** trong quá khứ. Chỉ **2,3%** ca HARD "giống gian lận đã biết mà vẫn bị bỏ sót"; đây là nhóm nghi nhiễu nhãn hoặc ca biên, rất nhỏ.
#
# **(b) Ca HARD đi thành cụm trong đồ thị, nhưng cả cụm cùng bị bỏ sót.**
# - Ở dev, **91% ca HARD có hàng xóm illicit**; trước drift ở test là 65%; sau drift là 23%.
# - Nhưng các hàng xóm illicit đó **gần như cũng không bị phát hiện** (dev 15%, test trước drift 3%, sau drift 0%). Đây là các **"đường dây" gian lận**: một nhóm giao dịch liên kết, cùng một kiểu mới, cùng bị bỏ sót.
# - Hệ quả: **lan truyền điểm qua hàng xóm sẽ không giúp được**, vì không có hàng xóm nào bị gắn cờ để lan truyền. Mục 11.3 xác nhận điều này.
#
# **(c) Phát hiện bất thường đi ngược kỳ vọng.** Isolation Forest cho AUC chỉ **0,12** trước drift: giao dịch gian lận còn **ít bất thường hơn** giao dịch hợp pháp. Gian lận trên Elliptic có dạng **đồng dạng, lặp lại theo khuôn mẫu**, không phải các giao dịch lạ lẫm. Sau drift AUC khoảng 0,48, tức ngang ngẫu nhiên.

# %% [markdown]
# ## 11.3 Thử các cách cứu ca HARD (cùng ngân sách cảnh báo 5% mỗi step)
#
# | Cách | Điểm dùng để xếp hạng | Ứng với nguyên nhân |
# |---|---|---|
# | **XGB tĩnh** (mốc) | Xác suất XGB | — |
# | **Isolation Forest** | Mức bất thường | (a) kiểu mới, nếu kiểu mới "lạ" |
# | **XGB + bất thường** | 0,8 × hạng XGB + 0,2 × hạng bất thường (trong từng step) | (a) |
# | **Hàng xóm (max)** | Điểm XGB cao nhất trong các hàng xóm | (b) tín hiệu đồ thị |
# | **XGB + hàng xóm** | Điểm XGB + 0,3 × điểm hàng xóm cao nhất | (b) |
# | **XGB online d = 1 / d = 5** | Xác suất XGB cập nhật mỗi step (bước 9) | (a), bằng nhãn mới |
#
# Hai thước đo chính: **recall chung** (bắt được bao nhiêu % gian lận) và **recall trên ca HARD**. Kèm **precision của cảnh báo** để thấy cái giá.

# %%
def step_rank(v, idx):
    r = np.zeros(len(idx))
    for t in np.unique(st[idx]):
        m = st[idx] == t; r[m] = rankdata(v[idx][m]) / m.sum()
    return r
def budget_eval(score, idx, hard_nodes):
    sel = np.zeros(len(idx), bool)
    for t in np.unique(st[idx]):
        m = np.where(st[idx] == t)[0]; k = max(1, int(np.ceil(BUDGET * len(m)))); sel[m[np.argsort(-score[m])[:k]]] = True
    yy = y[idx]; hmask = np.isin(idx, hard_nodes)
    return {'Recall chung': sel[yy == 1].mean(), 'Recall trên HARD': sel[hmask].mean() if hmask.any() else np.nan, 'Precision cảnh báo': yy[sel].mean()}

def techniques(sp):
    idx = IDX[sp]; S = store[sp]
    T = {'XGB tĩnh (mốc)': S['xgb'][idx], 'Isolation Forest': S['anomaly'][idx],
         'XGB + bất thường': 0.8 * step_rank(S['xgb'], idx) + 0.2 * step_rank(S['anomaly'], idx),
         'Hàng xóm (max)': S['nb_max'][idx], 'XGB + hàng xóm': S['xgb'][idx] + 0.3 * S['nb_max'][idx]}
    for d in [1, 5]:
        T[f'XGB online d = {d}'] = np.mean([s9[('XGB', S9['chosen_config'], s, d)] for s in SEEDS9], 0)[idx]
    return T

rows = []
for sp in SPLITS:
    hard_nodes = CASES[(CASES.split == sp) & (CASES.case == 'HARD')].node.to_numpy()
    for name, score in techniques(sp).items():
        rows.append({'split': sp, 'Cách': name, **budget_eval(score, IDX[sp], hard_nodes)})
RES = pd.DataFrame(rows)
dev = RES[RES.split != 'final'].groupby('Cách', sort=False).mean(numeric_only=True)
base = dev.loc['XGB tĩnh (mốc)']
dev['Δ recall HARD'] = dev['Recall trên HARD'] - base['Recall trên HARD']; dev['Δ recall chung'] = dev['Recall chung'] - base['Recall chung']
static_names = ['Isolation Forest', 'XGB + bất thường', 'Hàng xóm (max)', 'XGB + hàng xóm']
dev['Chấp nhận? (cách tĩnh)'] = ['—' if n not in static_names else ('Có' if (r['Δ recall HARD'] > 0 and r['Δ recall chung'] >= -MAX_DROP) else 'Không') for n, r in dev.iterrows()]
print('DEV (trung bình 3 fold, val 20–34):'); display(dev.round(3))

# %%
test = RES[RES.split == 'final'].set_index('Cách').drop(columns='split')
hard_test = CASES[(CASES.split == 'final') & (CASES.case == 'HARD')]
for per, mask in [('HARD trước drift', hard_test.step <= 42), ('HARD sau drift', hard_test.step >= 43)]:
    hn = hard_test[mask].node.to_numpy()
    test[f'Recall {per} (n={len(hn)})'] = [budget_eval(sc, IDX['final'], hn)['Recall trên HARD'] for sc in techniques('final').values()]
print('TEST (35–49):'); display(test.round(3))

# %%
names = list(test.index)
fig, ax = plt.subplots(figsize=(11, 3.8))
xx = np.arange(len(names)); w = 0.38
ax.bar(xx - w / 2, test['Recall chung'], w, color='#2a78d6', label='Recall chung')
ax.bar(xx + w / 2, test['Recall trên HARD'], w, color='#eb6834', label='Recall trên ca HARD')
for i, (a_, b_) in enumerate(zip(test['Recall chung'], test['Recall trên HARD'])):
    ax.text(i - w / 2, a_ + 0.01, f'{a_:.2f}', ha='center', fontsize=8); ax.text(i + w / 2, b_ + 0.01, f'{b_:.2f}', ha='center', fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels([n.replace(' (mốc)', '\n(mốc)').replace('XGB online', 'XGB online\n') for n in names], fontsize=8.5)
ax.set_ylabel('Recall ở ngân sách 5%/step'); ax.set_ylim(0, 0.62); ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False)
ax.set_title(f'Test 35–49: các cách cứu ca HARD ở cùng ngân sách cảnh báo ({len(hard_test)} ca HARD)', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig21_hard_rescue_tabular.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 11.3
# **Trên dev, không cách cứu tĩnh nào đạt quy tắc:**
# - **Isolation Forest** không bắt được giao dịch gian lận nào trong top 5% (đúng như chẩn đoán 11.2c).
# - **XGB + bất thường** tăng recall trên HARD (+0,139) nhưng làm **recall chung giảm 0,05**, vượt mức cho phép 0,01. Cứu được vài ca khó nhưng bỏ sót nhiều ca dễ hơn.
# - **Hàng xóm (max)** và **XGB + hàng xóm** không giúp, đúng như chẩn đoán 11.2b: hàng xóm của ca HARD cũng không bị phát hiện.
#
# **Trên test, kết quả xác nhận dev:**
# - **XGB online d = 1 là cách duy nhất cứu được nhiều ca HARD: 36% tổng số, và 60% ca HARD sau drift.** Đồng thời recall chung tăng (0,43 → 0,51) và precision tăng (0,57 → 0,67). Không phải đánh đổi gì.
# - Với d = 5 (nhãn chậm 10 tuần) vẫn cứu được **42% ca HARD sau drift**.
# - **XGB + bất thường** cứu thêm khoảng 5% ca HARD (recall HARD 0,06 → 0,11) nhưng **recall chung giảm một nửa** (0,43 → 0,23), không đáng.
#
# **Lưu ý:** cập nhật online **không cứu được ca HARD nào trước drift** (0/104). Những ca này không phải kiểu mới xuất hiện từ một thời điểm, mà là các cụm gian lận trông hợp pháp **ngay từ đầu**. Thêm nhãn của các step trước không giúp nhận ra chúng.

# %% [markdown]
# ## 11.4 Phần còn lại: những ca HARD chưa cứu được
# Với cách tốt nhất (XGB online, d = 1), ca HARD nào vẫn bị bỏ sót ở ngân sách 5%?

# %%
sc = techniques('final')['XGB online d = 1']; idx = IDX['final']
sel = np.zeros(len(idx), bool)
for t in np.unique(st[idx]):
    m = np.where(st[idx] == t)[0]; k = max(1, int(np.ceil(BUDGET * len(m)))); sel[m[np.argsort(-sc[m])[:k]]] = True
caught = set(idx[sel])
hard_test = hard_test.assign(rescued=hard_test.node.isin(caught))
left = hard_test.groupby('step').agg(**{'Ca HARD': ('rescued', 'size'), 'Được cứu (online d = 1)': ('rescued', 'sum')})
left['Còn lại'] = left['Ca HARD'] - left['Được cứu (online d = 1)']
display(left.T)
rem = hard_test[~hard_test.rescued]
print(f"Còn lại {len(rem)} / {len(hard_test)} ca HARD. Trong đó: {100 * (rem.step <= 42).mean():.0f}% ở trước drift, {100 * rem.step.isin([43, 44]).mean():.0f}% ở 2 step đầu của drift (43–44), "
      f"{100 * (rem.step >= 45).mean():.0f}% ở 45–49; {100 * (rem.knn_frac < 0.5).mean():.0f}% trông như giao dịch hợp pháp (kNN); {100 * rem.has_ill_nbr.mean():.0f}% có hàng xóm illicit")

# %% [markdown]
# ### Đọc kết quả 11.4
# **Còn 172/266 ca HARD chưa cứu được**, chia làm hai nhóm:
# 1. **62% nằm trước drift** (step 37, 40, 42…): các cụm gian lận "trông hợp pháp" mà cả mô hình tĩnh lẫn online đều không nhận ra.
# 2. **Khoảng 38% nằm sau drift**, phần lớn ở step 49 (32 ca) và 48 (13 ca). Đây là nơi mô hình online đang trong quá trình học kiểu mới.
#
# 98% ca còn lại **trông như giao dịch hợp pháp** theo feature, và khoảng một nửa có hàng xóm illicit.
#
# **Ý nghĩa:**
# - Với các mô hình chỉ nhìn vào **feature của từng giao dịch** (tất cả mô hình trong dự án), các ca này **về bản chất không thể phân biệt** được với giao dịch hợp pháp.
# - Hy vọng còn lại là **cấu trúc đồ thị**: ca HARD đi thành cụm có liên kết với nhau. Đó chính là thứ GNN/ADGNN (bước 8 phần B) có thể khai thác. Nhưng cần kỳ vọng thực tế: vì cả cụm trông hợp pháp, GNN phải học được **hình dạng của cụm** (ví dụ chuỗi giao dịch nối tiếp), chứ không thể chỉ "mượn" điểm từ hàng xóm.
# - Một nguồn tín hiệu khác là **gom cụm ví** (tập dữ liệu ví của Elliptic++). Nhiều giao dịch của cùng một chủ ví có thể giúp liên kết các ca HARD với gian lận đã biết. Phần này cần làm khi chuyển sang tập dữ liệu ví.

# %%
CASES.to_csv(OUT / 'step11_cases.csv', index=False); RES.to_csv(OUT / 'step11_rescue_results.csv', index=False)
print('Đã lưu step11_cases.csv và step11_rescue_results.csv')

# %% [markdown]
# ## Tổng kết bước 11
# | Câu hỏi | Kết luận |
# |---|---|
# | Có bao nhiêu ca HARD? | 270 trên test (24,9% gian lận), gần bài báo (243). **96% gian lận sau drift là HARD** |
# | Nguyên nhân chính? | **Kiểu gian lận mới / trông hợp pháp (98%)**. Nhiễu nhãn chỉ khoảng 2% |
# | Ca HARD có đặc điểm gì? | **Đi thành cụm** trong đồ thị (đường dây gian lận), và **cả cụm cùng bị bỏ sót**. Gian lận còn **ít bất thường** hơn giao dịch hợp pháp |
# | Cách nào cứu được? | **Chỉ cập nhật online**: cứu 36% ca HARD, **60% ca HARD sau drift**, đồng thời tăng cả recall chung và precision |
# | Cách nào không cứu được? | Isolation Forest (0%); lan truyền điểm qua hàng xóm (hàng xóm cũng bị bỏ sót); kết hợp với bất thường (cứu thêm ít, mất nhiều ca dễ) |
# | Còn lại gì? | 172 ca, chủ yếu là các cụm gian lận "trông hợp pháp" trước drift. Hướng tiếp theo: **GNN học hình dạng cụm** và **gom cụm ví** |
#
# File đã lưu: `step11_cases.csv` (phân loại và chẩn đoán từng ca), `step11_rescue_results.csv`.

# %% [markdown]
# ## Tổng kết toàn bộ flow (bước 0 – 11)
# | Bước | Nội dung | Kết quả chính |
# |---|---|---|
# | 0 | Chuẩn bị dữ liệu | 46.045 giao dịch có nhãn và đủ feature (khớp bài báo); đồ thị gồm **49 đồ thị con độc lập**, không có cạnh nối khác step |
# | 1 | EDA theo step | Tỉ lệ gian lận dao động 0,3–36% theo step; sau step 43 chỉ khoảng 2,6% (**label shift**) |
# | 2 | Chia dữ liệu | Train 1–29 · val 30–34 · test 35–49 · 3 fold trượt; kiểm tra không rò rỉ |
# | 3 | Tiền xử lý | Log + MinMax cho 17 feature augmented: PR-AUC của LR 0,719 → 0,798 |
# | 4 | Tái hiện bài báo | RF: recall/F1 khớp; **precision 0,975 không tái hiện được** (30 seed: 0,946) |
# | 5 | Phát hiện drift | Nguyên nhân sụp ở step 43–49 là **concept drift** (gian lận đổi kiểu), không phải phân phối feature |
# | 6 | Lệch nhãn | Cải thiện nhỏ (XGB + SMOTE: F1 0,794 → 0,814); **ngưỡng chọn trên val bị lệch** do label shift |
# | 7 | Chọn đặc trưng | Không cải thiện đo được; loại bỏ mạnh tay làm giảm precision; giữ đủ 183 feature (kết quả âm tính) |
# | 8A | Mô hình + ensemble | XGB được chọn (F1 0,814); ensemble 0,828; self-training trên unknown không giúp |
# | 9 | Thích nghi drift | **Cập nhật online: F1 sau drift 0,04 → 0,53, PR-AUC 0,07 → 0,71**; hiệu quả giảm khi nhãn đến chậm |
# | 10 | Đánh giá tổng hợp | F1 gộp (0,81) che giấu thất bại khoảng 3 tháng (TB theo step 0,56); các cải thiện chính có ý nghĩa thống kê |
# | 11 | Ca HARD | 98% là kiểu gian lận mới; ca HARD đi thành cụm; chỉ online cứu được (60% ca HARD sau drift) |
#
# **Thông điệp tổng thể:** trên Elliptic++, các tinh chỉnh kinh điển (xử lý lệch nhãn, chọn đặc trưng, chọn mô hình, ensemble) chỉ thay đổi kết quả khoảng 0,01–0,02 F1. Thách thức thật là **concept drift**, và biện pháp hiệu quả nhất là **cập nhật mô hình bằng nhãn mới**, với tốc độ có nhãn là yếu tố quyết định.
#
# **Phần còn lại của dự án:**
# 1. **Bước 8 phần B — GNN/ADGNN:** so với mốc XGB (F1 tĩnh 0,813; online 0,868). Bước 11 cho thấy ca HARD đi thành cụm, nên đây là hướng có lý do để kỳ vọng, nhưng cần học được hình dạng cụm.
# 2. **Tập dữ liệu ví (actors):** chạy lại cùng quy trình bước 0–11; thêm gom cụm ví như một nguồn tín hiệu.
# 3. **Viết báo cáo:** các bảng `step10_summary_table.csv`, `step11_cases.csv` và các hình `fig1`–`fig21` đã sẵn sàng.
