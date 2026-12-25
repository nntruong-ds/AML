# -*- coding: utf-8 -*-
"""Bước 7 — Chọn đặc trưng bền vững

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s07_feature_selection.py``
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
# # Bước 7 — Chọn đặc trưng bền vững
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Mục tiêu
# Bộ dữ liệu có 183 cột feature. Bước này trả lời ba câu hỏi:
# 1. **Có cần dùng hết 183 cột không?** Bỏ bớt feature ít giá trị có giữ (hoặc tăng) được hiệu năng không?
# 2. **Có nên bỏ các feature "đồng hồ" không?** Bước 5 phát hiện vài feature aggregate gần như chỉ phản ánh thời gian.
# 3. **Ưu tiên feature "bền vững" có giúp mô hình chịu được drift tốt hơn không?** Bền vững ở đây nghĩa là quan hệ với nhãn ổn định qua thời gian.
#
# ## Khác biệt so với bài báo
# Bài báo chọn đặc trưng bằng 3 cách đo độ quan trọng, nhưng **đánh giá trên tập test**, rồi chạy lại trên chính tập test đó. Cách làm này dễ cho kết quả lạc quan. Ở đây:
# - Mọi thống kê dùng để chọn feature được tính **chỉ trên train của từng fold**. Ngay cả val của fold cũng không được dùng để xếp hạng feature.
# - Thứ được đánh giá là **quy tắc chọn**, không phải một danh sách cố định. Mỗi fold áp quy tắc lên train của chính nó, rồi đo trên val. Danh sách cuối cùng cho test được tạo bằng cùng quy tắc trên train 1–34.
# - **Quy tắc chọn bộ đặc trưng đặt sẵn trước khi xem kết quả:** chọn bộ có PR-AUC trung bình 3 fold cao nhất. Nếu có bộ **nhỏ hơn** mà kém không quá 0,005, chọn bộ nhỏ hơn (ưu tiên mô hình gọn).
# - Mô hình dùng **công thức của bước 6**: RF không xử lý, XGB + SMOTE, ngưỡng 0,5. Mỗi cấu hình chạy 5 seed.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, pickle, warnings
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); tab = nodes.in_tabular.to_numpy()
RECIPE = json.loads((OUT / 'step6_recipe.json').read_text())
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
SEEDS = U.seeds(5); MIN_GAIN = 0.005
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
print('Công thức từ bước 6:', {m: (r['technique_vi'], r['threshold_method']) for m, r in RECIPE.items()})

# %% [markdown]
# ## 7.1 Các thước đo cho từng feature
# Với **mỗi cách chia** (F1, F2, F3, final), tính trên **train của cách chia đó**:
#
# **a) Độ quan trọng**, ba cách đo như bài báo, rồi lấy **trung bình thứ hạng**:
#
# | Cách đo | Ý nghĩa | Điểm yếu |
# |---|---|---|
# | RF impurity | Feature giúp RF tách hai lớp được bao nhiêu khi xây cây | Thiên vị feature có nhiều giá trị khác nhau |
# | XGB gain | Mức giảm lỗi trung bình mỗi lần XGB dùng feature để chia | Thiên vị tương tự |
# | **Permutation** | Xáo trộn ngẫu nhiên feature, xem PR-AUC giảm bao nhiêu | Chính xác hơn nhưng chậm; feature tương quan cao có thể "che" nhau |
#
# Permutation được đo trên **5 step cuối của train** (holdout nội bộ), với RF huấn luyện trên các step trước đó. Như vậy không dùng tới val.
#
# **b) Độ bền vững**, ba thước đo:
# - **Feature "đồng hồ" (eta²):** tỉ lệ phương sai của feature do time step giải thích (như bước 5). eta² > 0,5 nghĩa là feature gần như chỉ phản ánh thời gian.
# - **PSI:** phân phối feature ở 5 step cuối của train so với các step trước (covariate drift). PSI > 0,25 coi là không ổn định.
# - **Độ nhất quán của quan hệ với nhãn (concept stability):** với mỗi step có ít nhất 10 giao dịch illicit, tính AUC đơn biến của feature (feature có xếp illicit cao hơn licit không). Đo **tỉ lệ step mà chiều của quan hệ giống chiều chung**. Giá trị 1,0 nghĩa là feature luôn phân biệt hai lớp theo cùng một kiểu qua thời gian. Đây là thước đo trực tiếp nhất cho **concept drift**, loại drift làm hỏng test cuối (bước 5).

# %%
def feature_stats(trr, seed_list=(0, 1, 2)):
    a, b = trr
    pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, trr)]); Z = pp.transform(X); F = list(Z.columns); V = Z.to_numpy()
    trm = U.tabular_mask(nodes, trr)
    # (a) độ quan trọng
    imp_rf = np.mean([RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1).fit(V[trm], y[trm]).feature_importances_ for s in seed_list], axis=0)
    imp_xgb = XGBClassifier(n_jobs=-1, verbosity=0, random_state=0).fit(V[trm], y[trm]).feature_importances_
    inner_tr, inner_ho = U.tabular_mask(nodes, (a, b - 5)), U.tabular_mask(nodes, (b - 4, b))
    rf_in = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(V[inner_tr], y[inner_tr])
    imp_perm = permutation_importance(rf_in, V[inner_ho], y[inner_ho], scoring='average_precision', n_repeats=3, random_state=0, n_jobs=-1).importances_mean
    S = pd.DataFrame({'imp_rf': imp_rf, 'imp_xgb': imp_xgb, 'imp_perm': imp_perm}, index=F)
    S['rank'] = S[['imp_rf', 'imp_xgb', 'imp_perm']].rank(ascending=False).mean(axis=1).rank(method='first')
    # (b) độ bền vững
    allm = U.steps_mask(nodes, trr); Zt = Z[allm].assign(step=st[allm]); sm = Zt.groupby('step')[F].transform('mean')
    S['eta2'] = (1 - (Zt[F] - sm).var() / Zt[F].var()).fillna(0)
    early, late = U.steps_mask(nodes, (a, b - 5)), U.steps_mask(nodes, (b - 4, b))
    S['psi'] = [U_psi(V[early, j], V[late, j]) for j in range(len(F))]
    S['auc'] = [roc_auc_score(y[trm], V[trm, j]) if V[trm, j].std() > 0 else 0.5 for j in range(len(F))]
    sign = np.sign(S['auc'] - 0.5).to_numpy(); per_step = []
    for s in range(a, b + 1):
        m = tab & (st == s)
        if y[m].sum() < 10: continue
        Vs, ys = V[m], y[m]
        per_step.append([np.sign(roc_auc_score(ys, Vs[:, j]) - 0.5) if Vs[:, j].std() > 0 else 0 for j in range(len(F))])
    S['consistency'] = (np.array(per_step) == sign).mean(axis=0)
    S['n_steps'] = len(per_step)
    return S

def U_psi(ref, cur, bins=10):
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(q) < 3: return 0.0
    q[0], q[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, q)[0] / len(ref), 1e-4, None); c = np.clip(np.histogram(cur, q)[0] / len(cur), 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())

CACHE = OUT / 'step7_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
if 'stats' not in store:
    store['stats'] = {sp: feature_stats(trr) for sp, (trr, _) in SPLITS.items()}
    U.cache_save(CACHE, store, __file__, DEPS)
STATS = store['stats']
print(f'Xong sau {time.time() - t0:.0f}s')
display(STATS['final'].sort_values('rank').head(15).round(4))

# %% [markdown]
# **Bảng:** 15 feature quan trọng nhất theo train 1–34 (cách chia final). `rank` là thứ hạng tổng hợp từ 3 cách đo (1 = quan trọng nhất). `consistency` là tỉ lệ step mà quan hệ với nhãn giữ đúng chiều.

# %%
S = STATS['final']
print('Mức đồng thuận giữa 3 cách đo độ quan trọng (Spearman, train 1–34):')
print(S[['imp_rf', 'imp_xgb', 'imp_perm']].corr(method='spearman').round(2).to_string())
print(f"\nFeature 'đồng hồ' (eta² > 0,5): {list(S.index[S.eta2 > 0.5])}")
print(f"Feature có PSI > 0,25: {int((S.psi > 0.25).sum())}")
print(f"Feature có quan hệ nhất quán (consistency ≥ 0,8 và |AUC − 0,5| ≥ 0,05): {int(((S.consistency >= 0.8) & ((S.auc - 0.5).abs() >= 0.05)).sum())} / {len(S)}")
top20 = S.sort_values('rank').head(20)
print(f"Trong top 20 quan trọng nhất: consistency trung vị = {top20.consistency.median():.2f}, có {int((top20.consistency >= 0.9).sum())} feature ≥ 0,9")

# %% [markdown]
# ### Đọc kết quả 7.1
# - **Feature quan trọng nhất:** `size`, Local 52, 53, 5, 49, Aggregate 70… Danh sách này khớp với nhóm quan trọng trong bài báo (Local 53, 55, `size`…).
# - **Ba cách đo độ quan trọng chỉ đồng thuận ở mức vừa phải** (Spearman 0,27–0,50). Ví dụ, riêng XGB gain dồn khoảng 34% tổng độ quan trọng vào một feature `size`. Đây là lý do nên lấy **trung bình thứ hạng** của cả ba thay vì tin một cách đo duy nhất.
# - **Feature "đồng hồ":** Aggregate 7, 8, 10, 43, 46. Khớp với bước 5 (Aggregate 44 không còn vượt ngưỡng vì ở đây tính trên train 1–34, không phải toàn bộ dữ liệu).
# - **22 feature có PSI > 0,25**, tức phân phối thay đổi đáng kể ngay trong giai đoạn train.
# - **Concept stability:** 93/183 feature có quan hệ với nhãn nhất quán. Đáng chú ý, **các feature quan trọng nhất cũng là những feature ổn định nhất trong quá khứ**: trong top 20, consistency trung vị là 0,97, có 14 feature ≥ 0,9.
# - **Ngoại lệ:** Local 2 xếp hạng 11 nhưng consistency chỉ 0,38 và PSI 1,52. Feature này "quan trọng" với mô hình nhưng quan hệ với nhãn không đáng tin; đây đúng là loại feature mà bộ V3 loại bỏ.

# %% [markdown]
# ## 7.2 Cần bao nhiêu feature? Đường cong top-K
# Với mỗi fold, xếp hạng feature trên train của fold, giữ **K feature đầu**, huấn luyện và đo PR-AUC trên val. Thử K ∈ {10, 20, 30, 50, 75, 100, 140, 183}.
#
# **Quy tắc chọn K:** K nhỏ nhất mà PR-AUC dev kém K tốt nhất không quá 0,005.

# %%
def fit_predict(model, Xtr, ytr, Xte, seed):
    # công thức bước 6 (kể cả focal loss nếu bước 6 chọn focal cho XGB)
    return U.fit_predict(model, RECIPE[model]['technique'], Xtr, ytr, Xte, seed)

ZS, IDX = {}, {}
for sp, (trr, ter) in SPLITS.items():
    ZS[sp] = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, trr)]).transform(X)
    IDX[sp] = (U.tabular_mask(nodes, trr), U.tabular_mask(nodes, ter))

def run(sp, model, cols, seed):
    trm, tem = IDX[sp]; Z = ZS[sp][cols].to_numpy()
    return fit_predict(model, Z[trm], y[trm], Z[tem], seed)

K_LIST = [10, 20, 30, 50, 75, 100, 140, 183]
if 'kcurve' not in store:
    rows = []
    for model in ['RF', 'XGB']:
        for K in K_LIST:
            for f in FOLDS:
                cols = list(STATS[f].sort_values('rank').index[:K])
                for seed in U.seeds(3):
                    rows.append({'model': model, 'K': K, 'fold': f, 'seed': seed, 'pr_auc': U.evaluate(y[IDX[f][1]], run(f, model, cols, seed))['pr_auc']})
    store['kcurve'] = pd.DataFrame(rows); U.cache_save(CACHE, store, __file__, DEPS)
kc = store['kcurve']
kcurve = kc.groupby(['model', 'K', 'seed']).pr_auc.mean().groupby(['model', 'K']).agg(['mean', 'std'])
BEST_K = {}
for model in ['RF', 'XGB']:
    c = kcurve.loc[model]['mean']; BEST_K[model] = int(c[c >= c.max() - MIN_GAIN].index.min())
print('K được chọn:', BEST_K)
display(kcurve['mean'].unstack('model').round(4))

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
for model, col in [('RF', '#2a78d6'), ('XGB', '#eb6834')]:
    c = kcurve.loc[model]
    ax.plot(c.index, c['mean'], marker='o', ms=5, lw=2, color=col, label=model)
    ax.fill_between(c.index, c['mean'] - c['std'], c['mean'] + c['std'], color=col, alpha=0.15, lw=0)
    ax.axvline(BEST_K[model], color=col, ls=':', lw=1.2)
    ax.text(BEST_K[model], c['mean'].min(), f' K={BEST_K[model]}', color=col, fontsize=9, va='bottom')
ax.set_xscale('log'); ax.set_xticks(K_LIST); ax.set_xticklabels(K_LIST)
ax.set_xlabel('Số feature giữ lại (K, theo thứ hạng tổng hợp)'); ax.set_ylabel('PR-AUC trung bình 3 fold')
ax.set_title('Đường cong top-K (dải mờ = ± độ lệch chuẩn giữa seed; nét chấm = K được chọn)', loc='left'); ax.grid(alpha=0.25); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / 'fig14_topk_curve.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 7.2
# - **PR-AUC trên 3 fold bão hoà rất nhanh:**
#   - RF: với 30 feature đã đạt 0,938, gần bằng 0,9405 của 183 feature.
#   - XGB: với 50 feature đạt 0,951, bằng bộ đầy đủ.
#   - Từ khoảng 50 feature trở lên, thêm feature không cải thiện gì trên dev.
# - Theo quy tắc, K được chọn là **30 cho RF** và **50 cho XGB**.
# - **Lưu ý:** với K ≥ 30, các điểm trên đường cong chỉ chênh nhau khoảng 0,003, ngang mức dao động giữa các seed. Nghĩa là **dữ liệu phát triển gần như không phân biệt được** các lựa chọn K trong khoảng này.

# %% [markdown]
# ## 7.3 Các bộ đặc trưng
# Mỗi bộ được định nghĩa bằng một **quy tắc**, áp lên thống kê của train trong từng cách chia:
#
# | Bộ | Quy tắc |
# |---|---|
# | **V0. Đầy đủ** | Cả 183 cột |
# | **EC. Chỉ feature gốc** | 165 feature gốc của Elliptic (không có 17 augmented), để so với bài báo |
# | **V1. Bỏ "đồng hồ"** | Bỏ feature có eta² > 0,5 |
# | **V2. Top-K** | K feature quan trọng nhất (K theo mục 7.2, riêng cho từng mô hình) |
# | **V3. Top-K bền vững** | V2, bỏ thêm "đồng hồ", feature có PSI > 0,25, và feature có consistency < 0,7 |
# | **V4. Chỉ bền vững** | Mọi feature có consistency ≥ 0,8 và \|AUC − 0,5\| ≥ 0,05, bỏ "đồng hồ" (không xét độ quan trọng) |

# %%
def feature_set(name, sp, model):
    S = STATS[sp]; proxy = set(S.index[S.eta2 > 0.5]); allf = list(S.index)
    if name == 'V0. Đầy đủ': return allf
    if name == 'EC. Chỉ feature gốc': return groups['local'] + groups['aggregate']
    if name == 'V1. Bỏ "đồng hồ"': return [c for c in allf if c not in proxy]
    topk = list(S.sort_values('rank').index[:BEST_K[model]])
    if name == 'V2. Top-K': return topk
    if name == 'V3. Top-K bền vững': return [c for c in topk if c not in proxy and S.psi[c] <= 0.25 and S.consistency[c] >= 0.7]
    if name == 'V4. Chỉ bền vững': return [c for c in allf if c not in proxy and S.consistency[c] >= 0.8 and abs(S.auc[c] - 0.5) >= 0.05]
SET_NAMES = ['V0. Đầy đủ', 'EC. Chỉ feature gốc', 'V1. Bỏ "đồng hồ"', 'V2. Top-K', 'V3. Top-K bền vững', 'V4. Chỉ bền vững']
display(pd.DataFrame({m: {s: f"{len(feature_set(s, 'final', m))} (fold: " + ', '.join(str(len(feature_set(s, f, m))) for f in FOLDS) + ')' for s in SET_NAMES} for m in ['RF', 'XGB']}))

# %% [markdown]
# **Bảng:** số feature của mỗi bộ trên train 1–34, và trong ngoặc là số feature ở F1, F2, F3. Số lượng thay đổi chút ít giữa các fold vì mỗi fold tự xếp hạng trên train của mình.

# %%
if 'sets' not in store:
    preds = {}
    for sp in SPLITS:
        for model in ['RF', 'XGB']:
            for sname in SET_NAMES:
                cols = feature_set(sname, sp, model)
                for seed in SEEDS:
                    preds[(sp, model, sname, seed)] = run(sp, model, cols, seed)
        print(sp, 'xong')
    store['sets'] = preds; U.cache_save(CACHE, store, __file__, DEPS)
P = store['sets']

rows = []
for model in ['RF', 'XGB']:
    for sname in SET_NAMES:
        for seed in SEEDS:
            dev = np.mean([U.evaluate(y[IDX[f][1]], P[(f, model, sname, seed)])['pr_auc'] for f in FOLDS])
            rows.append({'model': model, 'set': sname, 'seed': seed, 'dev_pr_auc': dev})
dev = pd.DataFrame(rows)
dev_tab = dev.groupby(['model', 'set'], sort=False).dev_pr_auc.agg(['mean', 'std'])
dev_tab['n feature (final)'] = [len(feature_set(s, 'final', m)) for m, s in dev_tab.index]
dev_tab['so với V0'] = dev_tab['mean'] - dev_tab.groupby(level=0)['mean'].transform(lambda s: s.loc[(s.name, 'V0. Đầy đủ')])
display(dev_tab.round(4))

# %% [markdown]
# ### Chọn bộ đặc trưng theo quy tắc đặt sẵn

# %%
CHOSEN = {}
for model in ['RF', 'XGB']:
    d = dev_tab.loc[model]; best = d['mean'].max()
    ok = d[d['mean'] >= best - MIN_GAIN]
    CHOSEN[model] = ok['n feature (final)'].idxmin()
    print(f"{model}: PR-AUC dev tốt nhất = {best:.4f} ({d['mean'].idxmax()}); các bộ trong vòng 0,005: {list(ok.index)} → chọn bộ nhỏ nhất: {CHOSEN[model]}")

# %% [markdown]
# ### Đọc kết quả 7.3
# - **Mọi bộ đều nằm trong khoảng ±0,003 so với V0** trên dev, nhỏ hơn hoặc ngang mức dao động giữa các seed (0,001–0,004). Không bộ nào tốt hơn hay kém hơn rõ rệt.
# - **EC so với V0:** RF bằng hệt nhau, XGB kém 0,0009. 17 feature augmented gần như không thêm gì cho mô hình cây, xác nhận lại kết luận của bước 4.
# - Vì **mọi bộ đều nằm trong vòng 0,005 của bộ tốt nhất**, quy tắc "ưu tiên bộ nhỏ" quyết định tất cả: chọn **V3. Top-K bền vững** cho cả hai mô hình (RF 29 feature, XGB 45 feature).

# %% [markdown]
# ## 7.4 Kết quả trên test (35–49)
# So sánh bộ được chọn với V0 (đầy đủ). Danh sách feature cho test được tạo bằng quy tắc của bộ đó trên train 1–34.

# %%
MET = ['precision', 'recall', 'f1', 'pr_auc', 'mcc']
def test_eval(model, sname):
    out = []; tem = IDX['final'][1]; idx = np.where(tem)[0]
    for seed in SEEDS:
        s = P[('final', model, sname, seed)]
        for per, (a, b) in PERIODS.items():
            mm = (st[idx] >= a) & (st[idx] <= b)
            out.append({'period': per, 'seed': seed, **U.evaluate(y[idx][mm], s[mm])})
    return pd.DataFrame(out)
fmt = lambda g: pd.Series({c: f'{g[c].mean():.3f} ± {g[c].std():.3f}' for c in MET})
blocks = {}
for model in ['RF', 'XGB']:
    for sname in dict.fromkeys(['V0. Đầy đủ', CHOSEN[model]]):
        tag = sname + (' ← được chọn' if sname == CHOSEN[model] else '')
        blocks[(model, tag)] = test_eval(model, sname)
res = pd.concat({k: v.groupby('period', sort=False).apply(fmt) for k, v in blocks.items()})
res.index.names = ['Mô hình', 'Bộ đặc trưng', 'Giai đoạn']
display(res)

# %% [markdown]
# ### Đọc kết quả 7.4
# **Test cho thấy một cái giá mà dev không thấy được.**
#
# - **F1 giảm mạnh:** RF 0,820 → 0,755; XGB 0,814 → 0,753.
# - **Nguyên nhân là precision:** RF 0,950 → 0,804; XGB 0,922 → 0,779. Recall gần như không đổi (khoảng 0,71–0,73). Mô hình với ít feature hơn **gắn cờ nhầm nhiều giao dịch licit hơn**.
# - **PR-AUC giảm ít hơn nhiều** (RF 0,786 → 0,771; XGB 0,814 → 0,808). Khả năng *xếp hạng* gần như giữ nguyên; vấn đề nằm ở *ngưỡng 0,5*. Khi chỉ còn ít feature, nhiều giao dịch licit ở test "trông giống" illicit trên các feature còn lại, nên điểm của chúng vượt 0,5. Tỉ lệ gian lận thấp ở test khuếch đại hiệu ứng này: precision rất nhạy với tỉ lệ lớp, như đã thấy ở bước 6.
# - **Test cuối vẫn thất bại** (F1 khoảng 0,03–0,05). Chọn feature "bền vững" không giúp được; mục 7.5 giải thích vì sao.

# %% [markdown]
# ## 7.5 Phân tích: độ bền vững đo trên quá khứ có báo trước được drift ở cuối kỳ không?
# Bước 5 đã đo mức thay đổi của lớp illicit giữa train và test cuối (thống kê KS). Ở đây so sánh với **consistency đo trên train 1–34** cho 30 feature quan trọng nhất. Nếu consistency trên quá khứ báo trước được drift, feature có consistency thấp phải là feature bị drift mạnh. Phần này **chỉ để phân tích**, không dùng để chọn.

# %%
from scipy.stats import ks_2samp
S = STATS['final']; Zf = ZS['final']
TR, LATE = U.tabular_mask(nodes, (1, 34)), U.tabular_mask(nodes, (43, 49))
top30 = list(S.sort_values('rank').index[:30])
ks = pd.Series({c: ks_2samp(Zf.loc[TR & (y == 1), c], Zf.loc[LATE & (y == 1), c]).statistic for c in top30})
ana = pd.DataFrame({'thứ hạng': S.loc[top30, 'rank'].astype(int), 'consistency (train 1–34)': S.loc[top30, 'consistency'],
                    'KS illicit train↔cuối (bước 5)': ks})
rho, pv = spearmanr(ana['consistency (train 1–34)'], ana['KS illicit train↔cuối (bước 5)'])
print(f'Tương quan Spearman giữa consistency và mức drift ở cuối kỳ: rho = {rho:.2f} (p = {pv:.2f})')
print(f"Trong 30 feature quan trọng nhất: {int((ana['consistency (train 1–34)'] >= 0.9).sum())} feature có consistency ≥ 0,9; trong số đó {int(((ana['consistency (train 1–34)'] >= 0.9) & (ana['KS illicit train↔cuối (bước 5)'] >= 0.5)).sum())} feature bị drift mạnh (KS ≥ 0,5) ở cuối kỳ")
display(ana.sort_values('thứ hạng').head(12).round(3))

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(ana['consistency (train 1–34)'], ana['KS illicit train↔cuối (bước 5)'], s=45, color='#2a78d6', edgecolor='white', linewidth=0.8)
for c in ana.sort_values('thứ hạng').index[:6]:
    ax.annotate(c.replace('Local_feature_', 'L').replace('Aggregate_feature_', 'A'), (ana.loc[c].iloc[1], ana.loc[c].iloc[2]), xytext=(4, 3), textcoords='offset points', fontsize=8.5, color='#52514e')
ax.set_xlabel('Consistency của quan hệ với nhãn trên train 1–34 (cao = ổn định trong quá khứ)')
ax.set_ylabel('KS illicit: train ↔ test cuối\n(cao = drift mạnh ở cuối kỳ)')
ax.set_title(f'30 feature quan trọng nhất: ổn định trong quá khứ không bảo đảm ổn định ở tương lai (rho = {rho:.2f})', loc='left', fontsize=10)
ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(OUT / 'fig15_stability_vs_drift.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 7.5
# - **Tương quan gần như bằng 0** (rho khoảng −0,02): việc một feature ổn định trong quá khứ **không cho biết gì** về việc nó có bị drift ở cuối kỳ hay không.
# - 20/30 feature quan trọng nhất có consistency ≥ 0,9 trên train, nhưng **14 feature trong số đó đổi hành vi mạnh ở cuối kỳ** (KS ≥ 0,5). Ví dụ: `size` (consistency 1,00 → KS 0,81), Local 53 (0,97 → 0,78), Local 47 (1,00 → 0,68).
# - **Kết luận:** drift ở step 43–49 là một **thay đổi đột ngột** (kiểu gian lận mới), không phải sự bất ổn dần dần có thể nhận ra từ trước. **Không phương pháp chọn feature nào dựa trên dữ liệu quá khứ có thể phòng ngừa nó.** Chỉ có nhãn mới (retrain online, bước 9) hoặc một nguồn tín hiệu khác (cấu trúc đồ thị, bước 8) mới có cơ hội giúp.

# %%
final_lists = {m: {'set_by_predeclared_rule': CHOSEN[m], 'K': BEST_K[m], 'features_predeclared': feature_set(CHOSEN[m], 'final', m),
                   'recommended_for_step8': 'V0. Đầy đủ', 'features_recommended': feature_set('V0. Đầy đủ', 'final', m),
                   'note': 'Khuyến nghị V0 dựa trên quy tắc chung của dự án (bước 6: chỉ đổi mặc định khi tăng >= 0,005); quyết định này được đưa ra SAU khi đã xem kết quả test của bước 7, cần ghi rõ trong báo cáo.'}
               for m in ['RF', 'XGB']}
(OUT / 'step7_feature_sets.json').write_text(json.dumps(final_lists, indent=1, ensure_ascii=False))
STATS['final'].to_csv(OUT / 'step7_feature_stats.csv')
pd.concat(blocks).to_csv(OUT / 'step7_test_results.csv')
print({m: (v['set_by_predeclared_rule'], len(v['features_predeclared']), '→ khuyến nghị', v['recommended_for_step8']) for m, v in final_lists.items()})

# %% [markdown]
# ## 7.6 Phụ lục và đánh giá lại quy tắc chọn
# Mục 7.4 cho thấy bộ được chọn **kém hơn trên test**, dù trên 3 fold nó không kém. Để hiểu vì sao, xem kết quả của **mọi bộ** (chỉ để minh bạch, không dùng để chọn lại).
#
# **a) Mọi bộ trên test (35–49):**

# %%
rows = []
idx = np.where(IDX['final'][1])[0]
for model in ['RF', 'XGB']:
    for sname in SET_NAMES:
        for seed in SEEDS:
            s = P[('final', model, sname, seed)]
            for per, (a, b) in PERIODS.items():
                mm = (st[idx] >= a) & (st[idx] <= b)
                rows.append({'model': model, 'set': sname, 'period': per, **U.evaluate(y[idx][mm], s[mm])})
allt = pd.DataFrame(rows).groupby(['model', 'set', 'period'], sort=False)[['precision', 'f1', 'pr_auc']].mean().unstack('period')
allt = allt.reorder_levels([1, 0], axis=1)[[(p_, c) for p_ in PERIODS for c in ['precision', 'f1', 'pr_auc']]]
display(allt.round(3))

# %% [markdown]
# **b) Trên 3 fold, F1 và precision ở ngưỡng 0,5 có báo trước được không?**

# %%
rows = []
for model in ['RF', 'XGB']:
    for sname in SET_NAMES:
        for f in FOLDS:
            for seed in SEEDS:
                rows.append({'model': model, 'set': sname, 'fold': f, **U.evaluate(y[IDX[f][1]], P[(f, model, sname, seed)])})
devf = pd.DataFrame(rows).groupby(['model', 'set'], sort=False)[['precision', 'f1']].mean()
devf.columns = ['Precision dev (TB 3 fold)', 'F1 dev (TB 3 fold)']
display(devf.round(3))

# %% [markdown]
# ### Đọc kết quả 7.6 — và một sai sót trong thiết kế quy tắc
# **Bảng a (test):** loại bỏ **nhẹ** gần như không thay đổi gì: V1 (bỏ 5 feature "đồng hồ"), EC (bỏ 17 augmented), V4 (giữ 91 feature bền vững). RF với V1 còn nhỉnh hơn V0 một chút (F1 0,824). Loại bỏ **mạnh** (V2, V3: chỉ giữ 30–50 feature) mới làm precision tụt. Riêng XGB với V2 có PR-AUC test cao nhất (0,822) nhưng F1 lại thấp hơn. Điều này xác nhận vấn đề nằm ở ngưỡng, không ở khả năng xếp hạng.
#
# **Bảng b (dev):** trên 3 fold, F1 và precision ở ngưỡng 0,5 của mọi bộ **gần như bằng nhau** (precision khoảng 0,94–0,99). Không thước đo nào trên dev báo trước được sự sụt giảm. Lý do: val có tỉ lệ gian lận cao (13–24%) nên báo động giả ít ảnh hưởng tới precision. Ở test (khoảng 7%, cuối kỳ khoảng 2,6%) mỗi báo động giả "đắt" hơn nhiều.
#
# **Sai sót trong thiết kế quy tắc (cần nói rõ):**
# - Ở bước 6, quy tắc là *"giữ mặc định trừ khi cải thiện ≥ 0,005"*.
# - Ở bước 7, mình đặt quy tắc *"ưu tiên bộ nhỏ hơn nếu kém không quá 0,005"*.
#
# Hai quy tắc **không nhất quán**. Khi mọi khác biệt đều nhỏ hơn mức nhiễu, quy tắc thứ hai để cho tiêu chí "càng gọn càng tốt" quyết định, và nó chọn bộ rủi ro nhất. Nếu dùng quy tắc chung của bước 6, **V0 sẽ được giữ**, vì không bộ nào vượt V0 tới 0,005.
#
# **Khuyến nghị cho bước 8:** dùng **V0 (đầy đủ 183 cột)**, theo quy tắc chung của dự án. Cần ghi rõ trong báo cáo rằng quyết định này được đưa ra **sau khi** đã xem kết quả test của bước 7. Do đó bước 7 nên được trình bày như một **kết quả âm tính** có giá trị:
# 1. Chọn feature không mang lại cải thiện nào đo được trên dữ liệu phát triển.
# 2. Loại bỏ mạnh tay làm giảm precision khi tỉ lệ gian lận thay đổi.
# 3. Độ bền vững trong quá khứ không báo trước được drift đột ngột.
#
# V1 (bỏ 5 feature "đồng hồ") là lựa chọn thay thế tương đương. Nó có lý do về nguyên tắc (không dựa vào biến thời gian), và kết quả dev lẫn test đều ngang V0.

# %% [markdown]
# ## Tổng kết bước 7
# | Câu hỏi | Kết luận |
# |---|---|
# | Có cần dùng hết 183 feature? | Trên dev, **30–50 feature đã đủ**. Nhưng trên test, chỉ giữ ít feature làm **precision giảm mạnh** (F1 giảm khoảng 0,06) |
# | Bỏ feature "đồng hồ"? | **Không mất gì** (dev và test đều ngang V0). Có thể bỏ vì lý do nguyên tắc |
# | 17 feature augmented có giúp? | **Gần như không** với mô hình cây (xác nhận bước 4) |
# | Feature "bền vững" có chống được drift? | **Không.** Feature ổn định nhất trong quá khứ vẫn đổi hành vi mạnh ở step 43–49 (tương quan khoảng 0) |
# | So với bài báo | Bài báo báo cáo chọn feature cải thiện khoảng 1%. Khi chọn **không nhìn test** và chạy nhiều seed, không có cải thiện nào vượt mức nhiễu |
#
# **Mang sang bước 8:**
# - **Bộ feature:** V0 (đầy đủ), theo quy tắc chung "giữ mặc định trừ khi cải thiện ≥ 0,005". Ghi chú minh bạch: quyết định được đưa ra sau khi xem kết quả test của bước 7.
# - **Bài học về thiết kế đánh giá:** ở các bước sau, luôn báo cáo **cả PR-AUC lẫn precision/F1 ở ngưỡng cố định**, và luôn áp dụng **một quy tắc chọn thống nhất**. Hai thước đo có thể cho kết luận khác nhau khi tỉ lệ gian lận thay đổi.
# - **Hướng có triển vọng cho test cuối:** không nằm ở chọn feature. Hướng khả thi là **tín hiệu đồ thị** (bước 8, GNN/ADGNN) và **cập nhật bằng nhãn mới** (bước 9).
#
# File đã lưu: `step7_feature_sets.json` (danh sách feature theo quy tắc đặt trước và theo khuyến nghị), `step7_feature_stats.csv` (thống kê của 183 feature), `step7_test_results.csv`.
