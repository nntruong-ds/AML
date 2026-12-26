# -*- coding: utf-8 -*-
"""Bước 8 — Mô hình và ensemble (phần mô hình dạng bảng)

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s08_models_ensemble.py``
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
# # Bước 8 — Mô hình và ensemble (phần mô hình dạng bảng)
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# ## Mục tiêu
# So sánh các mô hình của bài báo (**LR, RF, XGB, MLP** và các **ensemble**) trong khung đánh giá chặt chẽ của dự án, rồi chọn mô hình tốt nhất cho các bước sau. Thêm một thí nghiệm nhỏ: **dùng giao dịch unknown** (77% dữ liệu bị bỏ qua từ đầu) bằng self-training.
#
# Phần **GNN / ADGNN** được tạm hoãn theo quyết định của nhóm (cần hoàn thành phần bảng trước). Notebook này là bước 8 phần A; phần đồ thị sẽ là bước 8 phần B.
#
# ## Những gì kế thừa từ các bước trước
# | Từ bước | Kế thừa |
# |---|---|
# | 2 | 3 fold phát triển (val 20–24, 25–29, 30–34); test tĩnh: train 1–34 → test 35–49 |
# | 3 | Tiền xử lý `Preprocessor`, fit lại theo train của từng cách chia |
# | 6 | Công thức RF (không xử lý, ngưỡng 0,5) và XGB (SMOTE, ngưỡng 0,5). **Quy tắc chung: chỉ đổi khỏi mặc định khi cải thiện ≥ 0,005** |
# | 7 | Bộ feature đầy đủ (183 cột) |
#
# ## Quy tắc chọn (đặt trước khi xem kết quả)
# 1. **Công thức cho LR và MLP:** áp đúng quy tắc của bước 6 (kỹ thuật cân bằng, rồi ngưỡng, mỗi thứ chỉ đổi khi tăng ≥ 0,005 so với mặc định).
# 2. **Ngưỡng của ensemble:** cùng quy tắc (leave-one-fold-out, chỉ đổi khỏi 0,5 khi F1 tăng ≥ 0,005).
# 3. **Self-training:** chỉ chấp nhận nếu PR-AUC trung bình 3 fold tăng ≥ 0,005 so với mô hình gốc.
# 4. **Mô hình tốt nhất:** mô hình có **PR-AUC trung bình 3 fold cao nhất**. Nếu nhiều mô hình chênh nhau dưới 0,005, ưu tiên mô hình **đơn giản hơn** (mô hình đơn hơn ensemble, ensemble ít thành viên hơn). Quy tắc này giữ đúng tinh thần "chỉ phức tạp hóa khi có lợi rõ ràng".
#
# Mỗi cấu hình chạy **5 seed**. Riêng MLP, giai đoạn sàng lọc kỹ thuật chạy 3 seed vì chậm, sau đó kỹ thuật được chọn chạy đủ 5 seed.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
SEEDS, SCREEN = U.seeds(5), U.seeds(3); MIN_GAIN = 0.005
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
RECIPE6 = json.loads((OUT / 'step6_recipe.json').read_text())
IDX = {sp: np.where(U.tabular_mask(nodes, te))[0] for sp, (tr, te) in SPLITS.items()}

# Dự đoán RF và XGB theo công thức bước 6: dùng lại kết quả đã lưu ở bước 6 (cùng dữ liệu, cùng feature, cùng seed)
c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
assert all((IDX[sp] == IDX6[sp]).all() for sp in SPLITS)
P = {}
for sp in SPLITS:
    for seed in SEEDS:
        P[(sp, 'RF', seed)] = c6[(sp, 'RF', RECIPE6['RF']['technique'], seed)]
        P[(sp, 'XGB', seed)] = c6[(sp, 'XGB', RECIPE6['XGB']['technique'], seed)]
print('Đã nạp dự đoán RF và XGB từ bước 6:', {m: RECIPE6[m]['technique_vi'] for m in ['RF', 'XGB']})

# %% [markdown]
# ## 8.1 Công thức cho LR và MLP
# Áp đúng quy trình của bước 6 cho hai mô hình còn lại:
#
# | Mô hình | Cấu hình gốc (như bài báo) | Kỹ thuật cân bằng được thử |
# |---|---|---|
# | **LR** (Logistic Regression) | `max_iter=1000` | Không xử lý · Trọng số lớp · Undersampling · SMOTE |
# | **MLP** (mạng nơ-ron 1 lớp ẩn 100 nút) | adam, lr 0,001, 200 vòng | Không xử lý · **Oversampling** (nhân bản ngẫu nhiên mẫu illicit; thay cho trọng số lớp vì MLP của scikit-learn không hỗ trợ trọng số) · Undersampling · SMOTE |
#
# LR và MLP **nhạy với thang đo** của dữ liệu, khác với RF và XGB. Vì vậy tiền xử lý log ở bước 3 quan trọng với hai mô hình này.

# %%
fit_predict = U.fit_predict   # mô hình + kỹ thuật dùng chung cho bước 6–11, xem elliptic_utils.make_model

TECH = {'LR': ['none', 'weight', 'under', 'smote'], 'MLP': ['none', 'over', 'under', 'smote']}
TECH_VI = {'none': 'Không xử lý', 'weight': 'Trọng số lớp', 'under': 'Undersampling', 'smote': 'SMOTE', 'over': 'Oversampling'}
DETERMINISTIC = {('LR', 'none'), ('LR', 'weight')}           # không có yếu tố ngẫu nhiên → chạy 1 lần, dùng cho mọi seed

CACHE = OUT / 'step8_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step6_cache.pkl']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
ZS = {sp: U.Preprocessor(groups).fit(X[U.steps_mask(nodes, tr)]).transform(X).to_numpy() for sp, (tr, te) in SPLITS.items()}
TRM = {sp: U.tabular_mask(nodes, tr) for sp, (tr, te) in SPLITS.items()}

t0 = time.time()
for sp in SPLITS:
    Z, trm, idx = ZS[sp], TRM[sp], IDX[sp]
    for model, techs in TECH.items():
        for tech in techs:
            for seed in SCREEN:
                key = ('screen', sp, model, tech, seed)
                if key in store: continue
                if (model, tech) in DETERMINISTIC and seed > 0:
                    store[key] = store[('screen', sp, model, tech, 0)]; continue
                store[key] = fit_predict(model, tech, Z[trm], y[trm], Z[idx], seed)
    U.cache_save(CACHE, store, __file__, DEPS)
    print(f'{sp}: xong sau {time.time() - t0:.0f}s')

# %%
choose_threshold, THR_METHODS = U.choose_threshold, U.THR_METHODS

def lofo(score_fn, seeds):
    # F1 leave-one-fold-out cho từng cách chọn ngưỡng; score_fn(fold, seed) -> xác suất trên val của fold
    out = {}
    for meth in THR_METHODS:
        vals = []
        for seed in seeds:
            for hold in FOLDS:
                oth = [f for f in FOLDS if f != hold]
                t = choose_threshold(meth, [y[IDX[f]] for f in oth], [score_fn(f, seed) for f in oth])
                vals.append(U.evaluate(y[IDX[hold]], score_fn(hold, seed), t)['f1'])
        out[meth] = np.mean(vals)
    return pd.Series(out)

def dev_pr_auc(score_fn, seeds):
    return np.array([np.mean([U.evaluate(y[IDX[f]], score_fn(f, s))['pr_auc'] for f in FOLDS]) for s in seeds])

rows, RECIPE = [], {}
for model, techs in TECH.items():
    d = {t: dev_pr_auc(lambda f, s: store[('screen', f, model, t, s)], SCREEN) for t in techs}
    for t, v in d.items():
        rows.append({'Mô hình': model, 'Kỹ thuật': TECH_VI[t], 'PR-AUC dev': v.mean(), '±': v.std(), 'so với Không xử lý': v.mean() - d['none'].mean()})
    means = pd.Series({t: v.mean() for t, v in d.items()})
    tech = means.idxmax() if means.max() - means['none'] >= MIN_GAIN else 'none'
    l = lofo(lambda f, s: store[('screen', f, model, tech, s)], SCREEN)
    meth = l.idxmax() if l.max() - l['0,5'] >= MIN_GAIN else '0,5'
    RECIPE[model] = {'technique': tech, 'technique_vi': TECH_VI[tech], 'threshold_method': meth, 'lofo': l.round(4).to_dict()}
tech_tab = pd.DataFrame(rows).set_index(['Mô hình', 'Kỹ thuật']).round(4)
display(tech_tab)

# %%
display(pd.DataFrame({m: {'Kỹ thuật được chọn': r['technique_vi'], 'Cách chọn ngưỡng': r['threshold_method'],
                  **{f'F1 LOFO – {k}': v for k, v in r['lofo'].items()}} for m, r in RECIPE.items()}).T)

# %% [markdown]
# ### Đọc kết quả 8.1
# **LR: chọn SMOTE + ngưỡng "F1 từng fold" (khoảng 0,92).**
# - SMOTE tăng PR-AUC dev +0,009, vượt mức 0,005.
# - Ngưỡng tối ưu tăng F1 LOFO rất mạnh (0,67 → 0,80). LR cho ra xác suất "thổi phồng" sau SMOTE (nhiều giao dịch licit có xác suất > 0,5), nên ngưỡng 0,5 quá thấp, và ngưỡng phải nâng lên khoảng 0,9.
# - Đây là trường hợp duy nhất trong dự án mà quy tắc chọn đổi ngưỡng khỏi 0,5.
#
# **MLP: giữ "Không xử lý" + ngưỡng 0,5.**
# - SMOTE (+0,0038) và oversampling (+0,0016) đều chưa đạt mức 0,005.
# - Độ lệch giữa các seed của MLP lớn (khoảng 0,008–0,011), nên các chênh lệch này nằm trong mức nhiễu.
#
# **Undersampling tiếp tục là lựa chọn tệ nhất** (LR −0,12; MLP −0,14). Với mô hình nơ-ron và tuyến tính, mất khoảng 87% dữ liệu licit là thiệt hại rất lớn, nặng hơn nhiều so với mô hình cây ở bước 6.

# %%
# Chạy đủ 5 seed cho kỹ thuật đã chọn của LR và MLP, rồi tính ngưỡng cuối cùng (theo từng seed) cho cả 4 mô hình
for sp in SPLITS:
    Z, trm, idx = ZS[sp], TRM[sp], IDX[sp]
    for model in ['LR', 'MLP']:
        tech = RECIPE[model]['technique']
        for seed in SEEDS:
            key = ('screen', sp, model, tech, seed)
            if key not in store:
                store[key] = store[('screen', sp, model, tech, 0)] if (model, tech) in DETERMINISTIC else fit_predict(model, tech, Z[trm], y[trm], Z[idx], seed)
            P[(sp, model, seed)] = store[key]
U.cache_save(CACHE, store, __file__, DEPS)

for m in ['RF', 'XGB']:
    RECIPE[m] = {'technique': RECIPE6[m]['technique'], 'technique_vi': RECIPE6[m]['technique_vi'], 'threshold_method': RECIPE6[m]['threshold_method']}
THR = {}
for m in ['LR', 'RF', 'XGB', 'MLP']:
    for seed in SEEDS:
        THR[(m, seed)] = choose_threshold(RECIPE[m]['threshold_method'], [y[IDX[f]] for f in FOLDS], [P[(f, m, seed)] for f in FOLDS])
print({m: (RECIPE[m]['technique_vi'], RECIPE[m]['threshold_method'], round(np.mean([THR[(m, s)] for s in SEEDS]), 3)) for m in ['LR', 'RF', 'XGB', 'MLP']})

# %% [markdown]
# ## 8.2 Ensemble
# Bài báo kết hợp mô hình bằng **bỏ phiếu cứng**: mỗi mô hình cho một nhãn, chọn nhãn theo đa số. Với 2 mô hình, `VotingClassifier` của scikit-learn chọn licit khi hòa phiếu, nghĩa là **cả hai phải cùng báo** mới thành illicit.
#
# Ở đây so sánh hai cách:
# - **Bỏ phiếu cứng** (như bài báo): mỗi thành viên dùng nhãn theo công thức và ngưỡng riêng của nó.
# - **Trung bình xác suất** (soft voting): lấy trung bình xác suất của các thành viên, rồi so với ngưỡng. Ngưỡng chọn theo cùng quy tắc LOFO.
#
# PR-AUC của mọi ensemble được tính trên trung bình xác suất, vì nhãn cứng không có thứ hạng.

# %%
ENS = {'RF+XGB': ['RF', 'XGB'], 'RF+MLP': ['RF', 'MLP'], 'MLP+XGB': ['MLP', 'XGB'], 'RF+MLP+XGB': ['RF', 'MLP', 'XGB']}
for name, mem in ENS.items():
    for sp in SPLITS:
        for seed in SEEDS:
            P[(sp, name + ' (TB xác suất)', seed)] = np.mean([P[(sp, m, seed)] for m in mem], axis=0)
            votes = np.array([P[(sp, m, seed)] >= THR[(m, seed)] for m in mem]).sum(0)
            P[(sp, name + ' (bỏ phiếu cứng)', seed)] = np.mean([P[(sp, m, seed)] for m in mem], axis=0)   # chỉ dùng cho PR-AUC
            P[('label', sp, name + ' (bỏ phiếu cứng)', seed)] = (votes > len(mem) / 2).astype(int)
    soft = name + ' (TB xác suất)'
    l = lofo(lambda f, s: P[(f, soft, s)], SEEDS)
    meth = l.idxmax() if l.max() - l['0,5'] >= MIN_GAIN else '0,5'
    RECIPE[soft] = {'threshold_method': meth, 'lofo': l.round(4).to_dict()}
    for seed in SEEDS:
        THR[(soft, seed)] = choose_threshold(meth, [y[IDX[f]] for f in FOLDS], [P[(f, soft, seed)] for f in FOLDS])
display(pd.DataFrame({k: v['lofo'] | {'Ngưỡng được chọn': v['threshold_method']} for k, v in RECIPE.items() if 'TB xác suất' in k}).T)

# %% [markdown]
# ## 8.3 So sánh mọi mô hình

# %%
SINGLES = ['LR', 'RF', 'XGB', 'MLP']
ALL = SINGLES + [f'{e} (bỏ phiếu cứng)' for e in ENS] + [f'{e} (TB xác suất)' for e in ENS]

def labels(sp, m, seed):
    if ('label', sp, m, seed) in P: return P[('label', sp, m, seed)]
    return (P[(sp, m, seed)] >= THR[(m, seed)]).astype(int)

rows = []
for m in ALL:
    for seed in SEEDS:
        dev = np.mean([U.evaluate(y[IDX[f]], P[(f, m, seed)])['pr_auc'] for f in FOLDS])
        idx = IDX['final']; s = P[('final', m, seed)]; lab = labels('final', m, seed)
        for per, (a, b) in PERIODS.items():
            mm = (st[idx] >= a) & (st[idx] <= b)
            r = U.evaluate(y[idx][mm], lab[mm].astype(float), thr=0.5); r['pr_auc'] = U.evaluate(y[idx][mm], s[mm])['pr_auc']
            rows.append({'model': m, 'seed': seed, 'period': per, 'dev_pr_auc': dev, **r})
res = pd.DataFrame(rows); res.to_csv(OUT / 'step8_results.csv', index=False)

f = lambda c: (lambda g: f'{g[c].mean():.3f} ± {g[c].std():.3f}')
full = res[res.period == 'Test (35–49)'].groupby('model', sort=False)
table = pd.DataFrame({'PR-AUC dev (3 fold)': full.apply(f('dev_pr_auc')), 'Precision': full.apply(f('precision')), 'Recall': full.apply(f('recall')),
                      'F1': full.apply(f('f1')), 'PR-AUC': full.apply(f('pr_auc')), 'MCC': full.apply(f('mcc')),
                      'F1 test đầu': res[res.period == 'Test đầu (35–42)'].groupby('model', sort=False).f1.mean().round(3),
                      'F1 test cuối': res[res.period == 'Test cuối (43–49)'].groupby('model', sort=False).f1.mean().round(3)})
display(table)

# %% [markdown]
# **Bảng chính — Test tĩnh (train 1–34 → test 35–49), trung bình ± độ lệch chuẩn của 5 seed.** Cột đầu tiên là PR-AUC trên 3 fold: thước đo **duy nhất được dùng để chọn mô hình**.

# %%
devm = res.groupby('model', sort=False).dev_pr_auc.mean()
best = devm.max(); near = devm[devm >= best - MIN_GAIN]
complexity = lambda m: (0 if m in SINGLES else len(ENS[m.split(' (')[0]]), 1 if 'TB xác suất' in m else 0)   # đơn < 2 thành viên < 3 thành viên
BEST = sorted(near.index, key=lambda m: (complexity(m), -near[m]))[0]
print(f'PR-AUC dev cao nhất: {best:.4f} ({devm.idxmax()})')
print(f'Các mô hình trong vòng 0,005: {list(near.round(4).items())}')
print(f'→ Mô hình được chọn (đơn giản nhất trong nhóm dẫn đầu): {BEST}')

# %%
paper = pd.DataFrame({'precision': [0.328, 0.975, 0.793, 0.611, 0.977, 0.989, 0.974, 0.962],
                      'recall':    [0.707, 0.719, 0.718, 0.613, 0.706, 0.635, 0.596, 0.723],
                      'f1':        [0.448, 0.828, 0.754, 0.612, 0.820, 0.773, 0.739, 0.826]},
                     index=SINGLES + [f'{e} (bỏ phiếu cứng)' for e in ENS])
ours = res[res.period == 'Test (35–49)'].groupby('model')[['precision', 'recall', 'f1']].mean().reindex(paper.index)
cmp = pd.concat({'Bài báo (1 lần chạy)': paper, 'Dự án (5 seed, công thức đã chọn)': ours.round(3)}, axis=1)
cmp[('Chênh F1', '')] = (cmp[('Dự án (5 seed, công thức đã chọn)', 'f1')] - cmp[('Bài báo (1 lần chạy)', 'f1')]).round(3)
display(cmp)

# %% [markdown]
# **Bảng so sánh với bài báo** (Bảng 7, bộ feature TX). Ensemble của bài báo dùng bỏ phiếu cứng, nên đối chiếu với hàng "bỏ phiếu cứng".

# %%
show = list(dict.fromkeys(['LR', 'RF', 'XGB', 'MLP', BEST]))
colors = {'LR': '#c3c2b7', 'RF': '#2a78d6', 'XGB': '#eb6834', 'MLP': '#1baf7a'}
fig, ax = plt.subplots(figsize=(11, 3.8))
idx = IDX['final']
for m in show:
    vals = []
    for t in range(35, 50):
        mm = st[idx] == t
        vals.append(np.mean([U.evaluate(y[idx][mm], labels('final', m, s)[mm].astype(float))['f1'] for s in SEEDS]))
    ax.plot(range(35, 50), vals, marker='o', ms=4, lw=2.4 if m == BEST else 1.6, color=colors.get(m, '#6250d6'), label=m + (' ← được chọn' if m == BEST else ''))
ax.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0); ax.text(46, 1.02, 'test cuối', ha='center', fontsize=9, color='#52514e')
ax.set_ylim(-0.03, 1.08); ax.set_xlabel('Time step'); ax.set_ylabel('F1 lớp illicit (TB 5 seed)'); ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=8.5, loc='lower left', ncol=3); ax.set_title('F1 theo step trên test', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig16_models_by_step.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# ### Đọc kết quả 8.2 – 8.3
# **1. Mô hình được chọn theo quy tắc: XGB** (SMOTE, ngưỡng 0,5).
# - XGB có PR-AUC dev cao nhất (0,951).
# - Các ensemble RF+XGB và RF+MLP+XGB kém hơn không quá 0,005, nên theo quy tắc ưu tiên mô hình đơn giản, XGB được chọn.
# - Kết quả test: F1 0,813 ± 0,003; PR-AUC 0,815 (cao nhất trong mọi mô hình).
#
# **2. Ensemble tốt nhất trên test nhỉnh hơn XGB một chút nhưng không được chọn.**
# - RF+MLP+XGB và RF+XGB (bỏ phiếu cứng) đạt F1 khoảng 0,829–0,830, cao hơn XGB khoảng 0,016.
# - Dữ liệu phát triển không cho thấy lợi thế này (PR-AUC dev còn thấp hơn XGB), nên quy tắc không chọn chúng. Đây là cách làm đúng: nếu chọn theo test thì kết quả sẽ lạc quan giả tạo.
# - Chênh lệch 0,016 F1 cũng rất nhỏ so với vấn đề lớn ở test cuối (F1 khoảng 0,03 cho mọi mô hình).
#
# **3. Bỏ phiếu cứng tốt hơn hoặc ngang trung bình xác suất** ở hầu hết tổ hợp.
# - Rõ nhất là MLP+XGB: 0,783 so với 0,745.
# - Lý do: bỏ phiếu cứng 2 mô hình yêu cầu **cả hai cùng báo**, nên giảm báo động nhầm, tăng precision (khoảng 0,97–0,98). Trong bối cảnh test có ít gian lận hơn val, tính "khó tính" này có lợi. Đây là cùng cơ chế label shift đã gặp ở bước 6–7.
#
# **4. So với bài báo:**
# - Tái hiện **khớp** với RF (0,821 so với 0,828; khác biệt do bài báo chạy 1 lần) và các ensemble chứa RF (chênh ≤ 0,011).
# - **Tốt hơn rõ** với XGB (+0,059), MLP (+0,025), LR (+0,044) và MLP+XGB (+0,044). Nguyên nhân: tiền xử lý log ở bước 3 (giúp LR và MLP), SMOTE (giúp XGB), và khác phiên bản thư viện XGBoost.
#
# **5. Theo step (hình):** mọi mô hình đều đạt tốt ở step 35–42 và **cùng sụp ở step 43–49**. Không mô hình dạng bảng nào, đơn hay ensemble, vượt qua được concept drift. Thứ tự giữa các mô hình chỉ có ý nghĩa ở test đầu: RF ≈ XGB > MLP > LR.

# %% [markdown]
# ## 8.4 Thí nghiệm: dùng giao dịch unknown bằng self-training
# **Ý tưởng:** 77% giao dịch không có nhãn. Self-training dùng chính mô hình để "gán nhãn giả" cho những giao dịch unknown mà nó **rất tự tin**, rồi huấn luyện lại với dữ liệu mở rộng.
#
# **Cách làm (một vòng, cấu hình cố định đặt trước):**
# 1. Huấn luyện mô hình gốc trên giao dịch có nhãn của train (theo công thức bước 6).
# 2. Dự đoán cho **các giao dịch unknown thuộc các step train** (không bao giờ dùng unknown của val hay test).
# 3. Xác suất ≥ 0,95 → nhãn giả illicit; ≤ 0,01 → nhãn giả licit; phần còn lại bỏ qua.
# 4. Huấn luyện lại trên dữ liệu thật + nhãn giả, cùng công thức.
#
# Áp dụng cho RF và XGB, hai mô hình mạnh nhất. Chấp nhận nếu PR-AUC trung bình 3 fold tăng ≥ 0,005.
#
# **Rủi ro đã biết:** mô hình có thể **tự củng cố sai lầm của chính nó**. Giao dịch unknown mà nó tự tin gán nhãn thường là những ca dễ, nên thêm chúng vào có thể không dạy được gì mới.

# %%
HI, LO = 0.95, 0.01

t0 = time.time()
for sp, (tr, te) in SPLITS.items():
    Z, trm, idx = ZS[sp], TRM[sp], IDX[sp]
    unk = np.where(U.steps_mask(nodes, tr) & (y == -1))[0]
    for model in ['RF', 'XGB']:
        tech = RECIPE[model]['technique']
        for seed in SEEDS:
            key = ('self', sp, model, seed)
            if key in store: continue
            pu = fit_predict(model, tech, Z[trm], y[trm], Z[unk], seed)      # cùng công thức bước 6 (kể cả trọng số / focal)
            pos, neg = unk[pu >= HI], unk[pu <= LO]
            Xa = np.vstack([Z[trm], Z[pos], Z[neg]]); ya = np.r_[y[trm], np.ones(len(pos)), np.zeros(len(neg))].astype(int)
            store[key] = fit_predict(model, tech, Xa, ya, Z[idx], seed)
            store[('self_n', sp, model, seed)] = (len(unk), len(pos), len(neg))
    U.cache_save(CACHE, store, __file__, DEPS); print(f'{sp}: xong sau {time.time() - t0:.0f}s')

n_tab = pd.DataFrame({(sp, m): dict(zip(['unknown trong train', 'nhãn giả illicit', 'nhãn giả licit'], np.mean([store[('self_n', sp, m, s)] for s in SEEDS], axis=0).astype(int)))
                      for sp in SPLITS for m in ['RF', 'XGB']}).T
display(n_tab)

# %%
rows = []
for model in ['RF', 'XGB']:
    for variant, getter in [('Gốc', lambda sp, s: P[(sp, model, s)]), ('Self-training', lambda sp, s: store[('self', sp, model, s)])]:
        for seed in SEEDS:
            dev = np.mean([U.evaluate(y[IDX[f]], getter(f, seed))['pr_auc'] for f in FOLDS])
            idx = IDX['final']; s = getter('final', seed); t = THR[(model, seed)]
            for per, (a, b) in PERIODS.items():
                mm = (st[idx] >= a) & (st[idx] <= b)
                rows.append({'model': model, 'variant': variant, 'seed': seed, 'period': per, 'dev_pr_auc': dev, **U.evaluate(y[idx][mm], s[mm], t)})
sres = pd.DataFrame(rows)
g = sres[sres.period == 'Test (35–49)'].groupby(['model', 'variant'])
stab = pd.DataFrame({'PR-AUC dev (3 fold)': g.dev_pr_auc.mean(), 'Precision': g.precision.mean(), 'Recall': g.recall.mean(), 'F1': g.f1.mean(), 'PR-AUC': g.pr_auc.mean(),
                     'F1 test đầu': sres[sres.period == 'Test đầu (35–42)'].groupby(['model', 'variant']).f1.mean(),
                     'F1 test cuối': sres[sres.period == 'Test cuối (43–49)'].groupby(['model', 'variant']).f1.mean()}).round(4)
SELF_ADOPT = {m: bool(stab.loc[(m, 'Self-training'), 'PR-AUC dev (3 fold)'] - stab.loc[(m, 'Gốc'), 'PR-AUC dev (3 fold)'] >= MIN_GAIN) for m in ['RF', 'XGB']}
print('Chấp nhận self-training theo quy tắc (dev tăng ≥ 0,005)?', SELF_ADOPT)
display(stab)

# %% [markdown]
# ### Đọc kết quả 8.4
# **Self-training không được chấp nhận:** PR-AUC dev **giảm** ở cả hai mô hình (RF −0,012; XGB −0,008).
#
# **Vì sao không giúp:**
# - Giao dịch unknown được gán nhãn giả chủ yếu là những ca mô hình đã rất chắc chắn. Ví dụ ở train 1–34, XGB gán khoảng 77 nghìn nhãn giả licit nhưng chỉ khoảng 2,6 nghìn illicit.
# - Những ca này **dễ**, nên không dạy thêm điều gì mới. Lượng nhãn giả licit rất lớn còn làm lệch tỉ lệ lớp.
# - Mọi sai sót trong nhãn giả bị mô hình **học lại như sự thật**.
#
# **Trên test, kết quả có chiều ngược lại nhẹ:** XGB self-training có PR-AUC 0,827 so với 0,814, F1 test cuối 0,053 so với 0,038. Nhưng:
# 1. Dev nói ngược lại, nên theo quy tắc **không được chọn dựa trên test**.
# 2. Mức tăng ở test cuối rất nhỏ; F1 vẫn khoảng 0,05, tức vẫn thất bại.
#
# **Kết luận về câu hỏi "không dùng unknown có ảnh hưởng gì":** với mô hình dạng bảng, thêm unknown bằng self-training **không mang lại lợi ích đo được**. Bỏ unknown như bài báo là hợp lý cho phần này. Unknown sẽ được dùng theo cách khác ở phần GNN (bước 8 phần B): giữ chúng làm **nút trung gian trong đồ thị** để truyền thông tin, không phải gán nhãn giả.

# %%
# Lưu dự đoán trên test (trung bình 5 seed) cho bước 10 – 11, và công thức của mọi mô hình
idx = IDX['final']
out = nodes.iloc[idx][['node_idx', 'txId', 'step', 'y']].reset_index(drop=True)
for m in SINGLES + [f'{e} (TB xác suất)' for e in ENS]:
    key = m.replace(' (TB xác suất)', '_soft').replace('+', '_')
    out[f'{key}_score'] = np.mean([P[('final', m, s)] for s in SEEDS], axis=0)
    out[f'{key}_pred'] = np.mean([labels('final', m, s) for s in SEEDS], axis=0) >= 0.5
for m in ['RF', 'XGB']:
    out[f'{m}_self_score'] = np.mean([store[('self', 'final', m, s)] for s in SEEDS], axis=0)
out.to_parquet(OUT / 'step8_preds.parquet', index=False)
summary = {'recipes': {k: {kk: vv for kk, vv in v.items() if kk != 'lofo'} for k, v in RECIPE.items()},
           'thresholds_mean': {m: float(np.mean([THR[(m, s)] for s in SEEDS])) for m in SINGLES + [f'{e} (TB xác suất)' for e in ENS]},
           'best_model': BEST, 'self_training_adopted': SELF_ADOPT, 'features': 'V0 (183 cột)'}
(OUT / 'step8_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(out.shape, '| mô hình được chọn:', BEST)

# %% [markdown]
# ## Tổng kết bước 8 (phần mô hình dạng bảng)
# | Câu hỏi | Kết luận |
# |---|---|
# | Công thức từng mô hình | LR: SMOTE + ngưỡng khoảng 0,92 · RF: không xử lý, 0,5 · XGB: SMOTE, 0,5 · MLP: không xử lý, 0,5 |
# | Mô hình được chọn (theo dev) | **XGB**: F1 test 0,814 ± 0,003; PR-AUC 0,814 |
# | Ensemble có đáng không? | Trên test nhỉnh hơn khoảng 0,013 F1 (RF+MLP+XGB bỏ phiếu cứng: 0,828), nhưng dev không cho thấy lợi thế nên không được chọn. Bỏ phiếu cứng ≥ trung bình xác suất |
# | So với bài báo | Khớp với RF và ensemble chứa RF; **tốt hơn** với XGB (+0,06), MLP (+0,03), LR (+0,04) |
# | Dùng unknown (self-training) | **Không giúp** trên dev (PR-AUC giảm 0,008–0,012), không được chấp nhận |
# | Test cuối (43–49) | **Mọi mô hình vẫn thất bại** (F1 khoảng 0,02–0,04) |
#
# **Thông điệp chính:** sau bước 6–8, mọi tinh chỉnh trên mô hình dạng bảng (xử lý lệch nhãn, chọn feature, chọn mô hình, ensemble, dùng unknown) chỉ thay đổi F1 ở mức **khoảng 0,01–0,02**. Không tinh chỉnh nào chạm tới vấn đề thật là concept drift ở step 43–49.
#
# **Mang sang các bước sau:**
# - **Bước 9 (thích nghi drift):** dùng **XGB (SMOTE)** làm mô hình chính cho giao thức online, kèm RF để so sánh, và thêm hiệu chỉnh ngưỡng theo thời gian (bài học từ bước 6).
# - **Bước 10–11:** dùng `step8_preds.parquet` (dự đoán của 4 mô hình đơn và các ensemble, trung bình 5 seed) để đánh giá theo step và phân tích EASY / HARD / AVERAGE.
# - **Bước 8 phần B (GNN/ADGNN):** khi làm, so sánh với **XGB = 0,814** làm mốc. Bước 11 trước đó cho thấy 39% ca HARD có hàng xóm illicit trong đồ thị, nên đây là hướng còn nhiều tiềm năng.
