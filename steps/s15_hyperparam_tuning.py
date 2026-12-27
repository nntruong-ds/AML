# -*- coding: utf-8 -*-
"""Bước 15 — Tinh chỉnh siêu tham số bằng Optuna

Bước bổ sung: cấu hình mặc định của bài báo có đang kìm mô hình lại không? Chạy từ bất kỳ đâu:
``python steps/s15_hyperparam_tuning.py`` (cần đã chạy bước 6). Đầu ra ghi vào ``outputs/``.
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
# # Bước 15 — Tinh chỉnh siêu tham số bằng Optuna
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 4–14 dùng **siêu tham số mặc định** (RF 50 cây như bài báo Elliptic++, XGB mặc định của thư viện). Câu hỏi tự nhiên của người phản biện:
# kết quả, đặc biệt là sự sụp đổ sau step 42, có phải do mô hình chưa được tinh chỉnh không?
#
# ## Thiết kế
# - **Công cụ:** Optuna (bộ lấy mẫu TPE, seed cố định) với **MedianPruner**: sau mỗi fold, nếu trung bình PR-AUC tới lúc đó kém hơn trung vị
#   của các lần thử trước ở cùng thời điểm thì dừng sớm. Lần thử đầu tiên luôn là **cấu hình mặc định**, nên TPE xuất phát từ mốc so sánh.
# - **Mục tiêu:** PR-AUC trung bình trên **3 fold dev** (giống bước 6–8), seed 0, kỹ thuật xử lý lệch nhãn theo công thức bước 6. Test không được
#   dùng trong lúc tìm.
# - **Quy tắc chọn (giống mọi bước):** đánh giá lại cấu hình tốt nhất và cấu hình mặc định với **5 seed** trên 3 fold. Chỉ chấp nhận cấu hình mới nếu
#   PR-AUC dev tăng ≥ 0,005. Lưu ý: điểm dev của cấu hình được chọn bị **lạc quan** (cấu hình thắng trong nhiều lần thử trên cùng 3 fold), nên ngưỡng
#   0,005 đóng vai trò hàng rào chống chọn nhầm do may mắn.
# - **Test chỉ để báo cáo**, cho cả hai cấu hình, tách trước/sau drift. Ngưỡng theo công thức bước 6, chọn lại trên fold của chính cấu hình đó.
# - Kết quả **không đổi các bước 6–14**, để chúng vẫn so sánh được với bài báo. Nếu cấu hình mới được chấp nhận, siêu tham số được ghi vào
#   ``step15_best_params.json`` và có thể truyền vào ``U.fit_predict(..., params=...)``.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.ticker, json, time, warnings
import optuna
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
FOLDS = list(SPL['folds'])
REC = U.load_recipes(OUT)
SEEDS = U.seeds(5); MIN_GAIN = 0.005
N_TRIALS = {'XGB': 8, 'RF': 5} if U.QUICK else {'XGB': 60, 'RF': 30}
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}

SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
DATA = {}
for sp, (trr, ter) in SPLITS.items():                         # tiền xử lý fit lại trên train của từng cách chia, như bước 6
    Z = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, trr)]).transform(X).to_numpy()
    trm, tem = U.tabular_mask(nodes, trr), U.tabular_mask(nodes, ter)
    DATA[sp] = (Z[trm], y[trm], Z[tem], y[tem], np.where(tem)[0])
print('Công thức:', {m: REC[m]['technique'] for m in ['XGB', 'RF']}, '| số lần thử:', N_TRIALS)

# %% [markdown]
# ## 15.1 Không gian tìm kiếm
# | Mô hình | Siêu tham số | Khoảng | Mặc định |
# |---|---|---|---|
# | XGB | `n_estimators` | 100–600 (log) | 100 |
# | | `max_depth` | 3–10 | 6 |
# | | `learning_rate` | 0,01–0,3 (log) | 0,3 |
# | | `subsample`, `colsample_bytree` | 0,5–1 | 1 |
# | | `min_child_weight` | 1–20 (log) | 1 |
# | | `reg_lambda` | 0,01–10 (log) | 1 |
# | | `gamma` | 0–5 | 0 |
# | RF | `n_estimators` | 50–300 (log) | 50 |
# | | `max_depth` | không giới hạn, 10, 20, 30 | không giới hạn |
# | | `max_features` | sqrt, log2, 0,2, 0,35, 0,5 | sqrt |
# | | `min_samples_leaf` | 1–10 | 1 |

# %%
DEFAULTS = {'XGB': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3, 'subsample': 1.0, 'colsample_bytree': 1.0,
                    'min_child_weight': 1.0, 'reg_lambda': 1.0, 'gamma': 0.0},
            'RF': {'n_estimators': 50, 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1}}

def suggest(model, trial):
    if model == 'XGB':
        return {'n_estimators': trial.suggest_int('n_estimators', 100, 600, log=True),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'min_child_weight': trial.suggest_float('min_child_weight', 1.0, 20.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 10.0, log=True),
                'gamma': trial.suggest_float('gamma', 0.0, 5.0)}
    return {'n_estimators': trial.suggest_int('n_estimators', 50, 300, log=True),
            'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30]),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.2, 0.35, 0.5]),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10)}

def scores(model, params, sp, seed):
    Ztr, ytr, Zte, _, _ = DATA[sp]
    return U.fit_predict(model, REC[model]['technique'], Ztr, ytr, Zte, seed, params=params)

def pr_auc(sp, s):
    return U.evaluate(DATA[sp][3], s)['pr_auc']

def objective(model):
    def f(trial):
        params, vals = suggest(model, trial), []
        for i, fold in enumerate(FOLDS):
            vals.append(pr_auc(fold, scores(model, params, fold, 0)))
            trial.report(np.mean(vals), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return np.mean(vals)
    return f

# %% [markdown]
# ## 15.2 Tìm kiếm trên 3 fold dev

# %%
CACHE = OUT / 'step15_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json']
store = U.cache_load(CACHE, __file__, DEPS, default=lambda: {'trials': {}, 'best': {}, 'importance': {}, 'scores': {}})
t0 = time.time()
for model in ['XGB', 'RF']:
    if model in store['best']: print(f'{model}: dùng kết quả đã lưu'); continue
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.enqueue_trial(DEFAULTS[model])
    study.optimize(objective(model), n_trials=N_TRIALS[model])
    store['trials'][model] = study.trials_dataframe(attrs=('number', 'value', 'state', 'params', 'duration'))
    store['best'][model] = {**DEFAULTS[model], **study.best_params}
    try:
        store['importance'][model] = optuna.importance.get_param_importances(study)
    except Exception as e:                                    # cần ít nhất vài lần thử hoàn tất
        print('Không tính được mức quan trọng:', e); store['importance'][model] = {}
    U.cache_save(CACHE, store, __file__, DEPS)
    done = (store['trials'][model].state == 'COMPLETE').sum()
    print(f'{model}: {done}/{N_TRIALS[model]} lần thử chạy đủ 3 fold, {N_TRIALS[model] - done} bị dừng sớm, {time.time() - t0:.0f}s')

for model in ['XGB', 'RF']:
    print(f'\n{model} — cấu hình tốt nhất (seed 0):', store['best'][model])
    if store['importance'][model]:
        print('Mức quan trọng của siêu tham số (fANOVA):', {k: round(v, 3) for k, v in store['importance'][model].items()})

# %% [markdown]
# ## 15.3 Đánh giá lại với 5 seed và áp dụng quy tắc chọn

# %%
VARIANTS = {'Mặc định': DEFAULTS, 'Optuna': store['best']}
for model in ['XGB', 'RF']:
    for vname, P in VARIANTS.items():
        for sp in SPLITS:
            for seed in SEEDS:
                key = (vname, model, sp, seed)
                if key not in store['scores']:
                    store['scores'][key] = scores(model, P[model], sp, seed)
    U.cache_save(CACHE, store, __file__, DEPS)
print(f'Đánh giá lại: xong ({time.time() - t0:.0f}s)')

S = store['scores']
dev = pd.DataFrame([{'Mô hình': m, 'Cấu hình': v, 'seed': s, **{f: pr_auc(f, S[(v, m, f, s)]) for f in FOLDS}}
                    for m in ['XGB', 'RF'] for v in VARIANTS for s in SEEDS])
dev['PR-AUC dev'] = dev[FOLDS].mean(1)
dev_tab = dev.groupby(['Mô hình', 'Cấu hình'], sort=False)[FOLDS + ['PR-AUC dev']].mean()
ADOPT = {m: bool(dev_tab.loc[(m, 'Optuna'), 'PR-AUC dev'] - dev_tab.loc[(m, 'Mặc định'), 'PR-AUC dev'] >= MIN_GAIN) for m in ['XGB', 'RF']}
display(dev_tab.round(4))
print('Chấp nhận cấu hình Optuna:', ADOPT)

# %% [markdown]
# ## 15.4 Kết quả trên test (chỉ báo cáo)

# %%
def threshold(model, vname, seed):
    ys = [DATA[f][3] for f in FOLDS]; ss = [S[(vname, model, f, seed)] for f in FOLDS]
    return U.choose_threshold(REC[model]['threshold_method'], ys, ss)

ST_TEST = st[DATA['final'][4]]; Y_TEST = DATA['final'][3]
rows = []
for m in ['XGB', 'RF']:
    for v in VARIANTS:
        for s in SEEDS:
            sc, thr = S[(v, m, 'final', s)], threshold(m, v, s)
            for per, (a, b) in PERIODS.items():
                k = (ST_TEST >= a) & (ST_TEST <= b)
                rows.append({'Mô hình': m, 'Cấu hình': v, 'seed': s, 'period': per, **U.evaluate(Y_TEST[k], sc[k], thr)})
res = pd.DataFrame(rows); res.to_csv(OUT / 'step15_results.csv', index=False)
test_tab = res.groupby(['Mô hình', 'Cấu hình', 'period'], sort=False)[['f1', 'pr_auc']].mean().unstack('period')
test_tab = test_tab.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS for c in ['f1', 'pr_auc']]]
display(test_tab.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1.25, 1]})
COL = {'XGB': '#eb6834', 'RF': '#1baf7a'}
for m in ['XGB', 'RF']:
    tr = store['trials'][m]; ok = tr[tr.state == 'COMPLETE']
    ax[0].scatter(ok.number, ok.value, s=14, color=COL[m], alpha=0.45)
    ax[0].plot(ok.number, ok.value.cummax(), color=COL[m], lw=2, label=f'{m}: tốt nhất tới lần thử')
    ax[0].axhline(ok.value.iloc[0], color=COL[m], ls=':', lw=1.2)
ax[0].set_xlabel('Lần thử (lần 0 = cấu hình mặc định, chấm = lần thử hoàn tất)'); ax[0].set_ylabel('PR-AUC dev (3 fold, seed 0)')
ax[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax[0].set_title('Quá trình tìm kiếm của Optuna', loc='left'); ax[0].legend(frameon=False, fontsize=8.5); ax[0].grid(alpha=0.25)
pa = res.groupby(['Mô hình', 'Cấu hình', 'period'], sort=False)['pr_auc'].mean()
xs = np.arange(len(PERIODS)); w = 0.2
for i, (m, v) in enumerate([(m, v) for m in ['XGB', 'RF'] for v in VARIANTS]):
    ax[1].bar(xs + (i - 1.5) * w, [pa[(m, v, p)] for p in PERIODS], w, color=COL[m], alpha=1 if v == 'Optuna' else 0.4, label=f'{m} – {v}')
ax[1].set_xticks(xs); ax[1].set_xticklabels(list(PERIODS), fontsize=9); ax[1].set_ylabel('PR-AUC test'); ax[1].set_ylim(0, 1.25)
ax[1].set_title('Test: mặc định và Optuna', loc='left'); ax[1].legend(frameon=False, fontsize=8, ncol=2, loc='upper center'); ax[1].grid(alpha=0.25, axis='y')
plt.tight_layout(); plt.savefig(OUT / 'fig27_hyperparam_tuning.png', bbox_inches='tight'); plt.close('all')

for m in ['XGB', 'RF']:
    store['trials'][m].to_csv(OUT / f'step15_trials_{m}.csv', index=False)
(OUT / 'step15_best_params.json').write_text(json.dumps({m: {'params': store['best'][m], 'adopted': ADOPT[m]} for m in ['XGB', 'RF']}, ensure_ascii=False, indent=1))
summary = {'n_trials': N_TRIALS, 'adopt': ADOPT,
           'dev_pr_auc': {f'{m} – {v}': round(float(dev_tab.loc[(m, v), 'PR-AUC dev']), 4) for m in ['XGB', 'RF'] for v in VARIANTS},
           'test': {f'{m} – {v}': {p: {c: round(float(test_tab.loc[(m, v), (p, c)]), 4) for c in ['f1', 'pr_auc']} for p in PERIODS}
                    for m in ['XGB', 'RF'] for v in VARIANTS},
           'importance': {m: {k: round(float(x), 4) for k, x in store['importance'][m].items()} for m in ['XGB', 'RF']}}
(OUT / 'step15_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print('Đã lưu step15_results.csv, step15_trials_*.csv, step15_best_params.json, step15_summary.json, fig27')

# %% [markdown]
# ### Đọc kết quả 15 (lần chạy đầy đủ: 60 lần thử XGB, 30 lần thử RF; đánh giá lại với 5 seed)
# - **XGB: mặc định đã gần trần.** Cấu hình tốt nhất của Optuna chỉ hơn +0,0026 PR-AUC dev (0,9536 so với 0,9510), dưới mức 0,005, nên **giữ mặc
#   định**. Trên test hai cấu hình gần như trùng (F1 0,812 so với 0,813).
# - **RF: được chấp nhận, nhưng vừa chạm ngưỡng** (+0,0050: 0,9443 so với 0,9393). Gần như toàn bộ lợi ích đến từ **số cây** (mức quan trọng
#   fANOVA 0,95; tốt nhất 289 cây so với 50 cây của bài báo): 50 cây là hơi ít để trung bình hóa. Trên test, F1 tăng nhẹ 0,821 → 0,828. RF đã
#   tinh chỉnh **vẫn kém XGB** trên dev (0,944 so với 0,951), nên lựa chọn mô hình chính ở bước 8 không đổi. Các bước 6–14 vẫn dùng RF 50 cây
#   để giữ so sánh với bài báo; ``step15_best_params.json`` ghi cấu hình mới nếu muốn dùng.
# - **Sau drift, tinh chỉnh không cứu được gì** ở cả hai mô hình (PR-AUC test cuối: XGB 0,059 so với 0,065; RF 0,044 so với 0,042). Tinh chỉnh tối ưu
#   cho phân phối cũ, nên không thể bù cho concept drift: chỉ có nhãn mới (bước 9, 13) làm được việc đó.
# - Chế độ nhanh (8 và 5 lần thử, 1 seed) cho cùng kết luận về drift, nhưng chưa tìm đủ sâu để RF vượt ngưỡng (+0,004).
#
# **Thông điệp cho báo cáo:** tinh chỉnh siêu tham số là kiểm tra độ vững (robustness check) cho kết luận chính, không phải nguồn cải thiện.
