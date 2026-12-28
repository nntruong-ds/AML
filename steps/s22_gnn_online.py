# -*- coding: utf-8 -*-
"""Bước 22 — GNN trong vòng lặp cập nhật và thích nghi không cần nhãn kiểu Matcha

Bước bổ sung (phần GNN). Chạy từ bất kỳ đâu: ``python steps/s22_gnn_online.py`` (cần đã chạy bước 6 và 20).
Đầu ra ghi vào ``outputs/``.
"""
# %%
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import matplotlib
matplotlib.use('Agg')
import elliptic_utils as U
import gnn_utils as G
from elliptic_utils import show as display


# %% [markdown]
# # Bước 22 — GNN trong vòng lặp cập nhật
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++
#
# Bước 9 cho thấy huấn luyện lại XGB mỗi step bằng nhãn mới là cách duy nhất cứu được giai đoạn sau drift. Trong các công bố về GNN trên Elliptic
# mà dự án tra cứu, **chưa bài nào huấn luyện lại GNN liên tục** bằng nhãn mới: EvolveGCN (Pareja et al. 2020) chỉ cập nhật trọng số bằng RNN mà không
# dùng nhãn mới và về gần 0 sau step 43. Bước này đặt GNN vào đúng vòng lặp của bước 9 và hỏi hai câu:
#
# 1. **Khi được cập nhật, đồ thị có giúp theo kịp kiểu gian lận mới không?** So GraphSAGE và GPR-GNN với MLP (cùng kích thước, không dùng đồ thị) và XGB,
#    tất cả huấn luyện lại từ đầu ở mỗi step t trên mọi nhãn của step 1 … t − 1 (độ trễ nhãn d = 1), chạy liên tục từ step 20 tới 49, 3 seed.
#    Số vòng huấn luyện cố định = trung vị số vòng tốt nhất trên các fold dev ở bước 20; ngưỡng F1 lấy từ bước 20 (XGB dùng 0,5 như bước 9).
# 2. **Trong khoảng trễ nhãn, có cải thiện được mà không cần nhãn không?** Matcha (Bao et al., ICLR 2025) chỉnh trọng số bước nhảy của GPR-GNN lúc dự đoán khi
#    mức đồng loại thay đổi, đúng hiện tượng ở bước 19 (0,55 → 0,27). Ở đây cài bản rút gọn: với mỗi step mới, giữ nguyên phần MLP của GPR-GNN tĩnh (huấn luyện
#    trên 1–34), chỉ cập nhật γ bằng 20 bước tối ưu mất mát phân cụm theo dự đoán (PIC, không cần nhãn). Tốc độ học chọn trên dev (mô hình huấn luyện trên
#    1–29, áp lên step 30–34); chỉ dùng nếu PR-AUC dev tăng ≥ 0,005 so với không thích nghi.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
import torch
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
S20 = json.loads((OUT / 'step20_summary.json').read_text())
SEEDS = U.seeds(3); MIN_GAIN = 0.005
START = 20
ONLINE = ['XGB', 'MLP', 'SAGE', 'GPR']
EP = {m: S20['epochs_final_median'][f'{m} · Đầy đủ'] for m in ONLINE if m != 'XGB'}
THR = {m: (0.5 if m == 'XGB' else S20['threshold_mean'][f'{m} · Đầy đủ']) for m in ONLINE}
TTA_STEPS, TTA_LRS = 20, [0.005, 0.02, 0.05]
COLS_ALL = groups['local'] + groups['aggregate'] + groups['augmented'] + ['aug_missing']
PERIODS = {'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
STEP_NODES = {t: np.where(st == t)[0] for t in range(1, 50)}
print('Số vòng cố định (từ bước 20):', EP, '| ngưỡng:', {m: round(v, 3) for m, v in THR.items()})

# %%
def prepare(last, extra):
    """Tiền xử lý fit trên step 1 … last; trả về đặc trưng của các nút train (mọi nút của 1 … last) và của ``extra``."""
    trn = np.where(U.steps_mask(nodes, (1, last)))[0]
    pp = U.Preprocessor(groups).fit(X.iloc[trn])
    tr = pp.transform(X.iloc[trn])[COLS_ALL].to_numpy(np.float32)
    ex = pp.transform(X.iloc[extra])[COLS_ALL].to_numpy(np.float32)
    trl = np.where(U.tabular_mask(nodes, (1, last)))[0]
    clip = G.Clipper().fit(tr)                                         # cắt đuôi cho mạng nơ-ron, như bước 20
    return trn, tr, ex, clip.transform(tr), clip.transform(ex), trl, np.searchsorted(trn, trl)

def train_gnn(m, seed, trn, Ztr, trl, pos, epochs):
    model = G.make_model(m, Ztr.shape[1], seed)
    model, _, _ = G.fit(model, torch.from_numpy(Ztr), G.Graph(trn, edges, N), pos, y[trl], epochs=epochs, seed=seed)
    return model

CACHE = OUT / 'step22_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step20_summary.json', ROOT / 'gnn_utils.py']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for m in ONLINE:
    for seed in SEEDS:
        key = ('online', m, seed)
        if key in store: continue
        sc = np.full(N, np.nan, dtype=np.float32)
        for t in range(START, 50):
            te = STEP_NODES[t]
            trn, Ztr, Zte, Ntr, Nte, trl, pos = prepare(t - 1, te)
            if m == 'XGB':
                sc[te] = U.fit_predict('XGB', TECH, Ztr[pos], y[trl], Zte, seed)
            else:
                model = train_gnn(m, seed, trn, Ntr, trl, pos, EP[m])
                sc[te] = G.predict(model, torch.from_numpy(Nte), G.Graph(te, edges, N))
        store[key] = sc
        U.cache_save(CACHE, store, __file__, DEPS)
        print(f'online · {m} · seed {seed}: xong ({time.time() - t0:.0f}s)', flush=True)

thr_logit = float(np.log(THR['GPR'] / (1 - THR['GPR'])))
for phase, last, steps in [('dev', 29, range(30, 35)), ('test', 34, range(35, 50))]:
    for seed in SEEDS:
        key = ('tta', phase, seed)
        if key in store: continue
        idx_all = np.concatenate([STEP_NODES[t] for t in steps])
        trn, _, _, Ntr, Nall, trl, pos = prepare(last, idx_all)
        model = train_gnn('GPR', seed, trn, Ntr, trl, pos, EP['GPR'])
        res = {lr: np.full(N, np.nan, dtype=np.float32) for lr in [0.0] + TTA_LRS}
        off = 0
        for t in steps:
            te = STEP_NODES[t]; x = torch.from_numpy(Nall[off:off + len(te)]); off += len(te)
            g = G.Graph(te, edges, N)
            res[0.0][te] = G.predict(model, x, g)
            for lr in TTA_LRS:
                res[lr][te] = G.predict(G.adapt_gamma(model, x, g, steps=TTA_STEPS, lr=lr, thr_logit=thr_logit), x, g)
        store[key] = res
        U.cache_save(CACHE, store, __file__, DEPS)
        print(f'thích nghi kiểu Matcha · {phase} · seed {seed}: xong ({time.time() - t0:.0f}s)', flush=True)

# %% [markdown]
# ## 22.1 Chọn tốc độ học cho thích nghi trên dev

# %%
dev_lab = np.where(U.tabular_mask(nodes, (30, 34)))[0]
DEV = pd.Series({lr: np.mean([U.evaluate(y[dev_lab], store[('tta', 'dev', s)][lr][dev_lab])['pr_auc'] for s in SEEDS]) for lr in [0.0] + TTA_LRS},
                name='PR-AUC dev (step 30–34)')
best_lr = float(DEV.drop(0.0).idxmax())
ADOPT = bool(DEV[best_lr] - DEV[0.0] >= MIN_GAIN)
display(DEV.round(4).to_frame())
print(f'Tốc độ học tốt nhất {best_lr}: {DEV[best_lr] - DEV[0.0]:+.4f} so với không thích nghi → {"dùng" if ADOPT else "không dùng"}')

# %% [markdown]
# ## 22.2 Kết quả trên test

# %%
c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
lab = np.where(U.tabular_mask(nodes, (35, 49)))[0]
assert np.array_equal(lab, IDX6['final'])
stl, yl = st[lab], y[lab]
VARIANTS = {'XGB tĩnh (bước 6)': (lambda s: c6[('final', 'XGB', TECH, s)], 0.5)}
for m in ONLINE:
    VARIANTS[f'{m} online'] = ((lambda s, m=m: store[('online', m, s)][lab]), THR[m])
VARIANTS['GPR tĩnh'] = ((lambda s: store[('tta', 'test', s)][0.0][lab]), THR['GPR'])
for lr in TTA_LRS:
    tag = ' (chọn trên dev)' if lr == best_lr else ''
    VARIANTS[f'GPR tĩnh + thích nghi lr = {lr}{tag}'] = ((lambda s, lr=lr: store[('tta', 'test', s)][lr][lab]), THR['GPR'])
rows = []
for name, (fn, thr) in VARIANTS.items():
    for s in SEEDS:
        sc = fn(s)
        for per, (a, b) in PERIODS.items():
            k = (stl >= a) & (stl <= b)
            ev = U.evaluate(yl[k], sc[k], thr)
            rows.append({'Cách': name, 'seed': s, 'period': per, 'pr_auc': ev['pr_auc'], 'f1': ev['f1'], 'recall': ev['recall'], 'precision': ev['precision']})
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step22_results.csv', index=False)
TAB = RES.groupby(['Cách', 'period'], sort=False)[['pr_auc', 'f1']].mean().unstack('period')
TAB = TAB.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS for c in ['pr_auc', 'f1']]]
display(TAB.round(3))

BYSTEP = pd.DataFrame({name: {t: np.mean([U.evaluate(yl[stl == t], fn(s)[stl == t])['pr_auc'] for s in SEEDS]) for t in range(35, 50)}
                       for name, (fn, _) in VARIANTS.items()})
BYSTEP['số illicit'] = [int(yl[stl == t].sum()) for t in BYSTEP.index]
BYSTEP.to_csv(OUT / 'step22_by_step.csv')
display(BYSTEP.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={'width_ratios': [1.6, 1]})
STY = {'XGB tĩnh (bước 6)': ('#c3c2b7', '--'), 'XGB online': ('#eb6834', '-'), 'MLP online': ('#52514e', '-'), 'SAGE online': ('#2a78d6', '-'),
       'GPR online': ('#1baf7a', '-'), 'GPR tĩnh': ('#1baf7a', ':')}
sel = f'GPR tĩnh + thích nghi lr = {best_lr} (chọn trên dev)'
STY[sel] = ('#8f1d4a', ':')
ok = BYSTEP['số illicit'] >= 10
for name, (color, ls) in STY.items():
    ax[0].plot(BYSTEP.index[ok], BYSTEP.loc[ok, name], marker='o', ms=3.5, lw=2 if 'online' in name else 1.4, ls=ls, color=color,
               label=name.replace(' (chọn trên dev)', ''))
ax[0].axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0); ax[0].set_ylim(-0.03, 1.05); ax[0].grid(alpha=0.25)
ax[0].set_xlabel('Time step (chỉ step có ≥ 10 illicit)'); ax[0].set_ylabel('PR-AUC theo step')
ax[0].set_title('Huấn luyện lại mỗi step: XGB, MLP và GNN', loc='left'); ax[0].legend(frameon=False, fontsize=8, loc='lower left')
names = ['XGB tĩnh (bước 6)', 'GPR tĩnh', sel, 'MLP online', 'SAGE online', 'GPR online', 'XGB online']
vals = [TAB.loc[n, ('Test cuối (43–49)', 'pr_auc')] for n in names]
ax[1].barh(range(len(names)), vals, color=[STY[n][0] for n in names])
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels([n.replace(' (chọn trên dev)', '') for n in names], fontsize=8.5)
ax[1].set_xlabel('PR-AUC sau drift (43–49)'); ax[1].set_title('Giai đoạn sau drift', loc='left'); ax[1].grid(alpha=0.25, axis='x')
plt.tight_layout(); plt.savefig(OUT / 'fig34_gnn_online.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step22_summary_table.csv')
(OUT / 'step22_summary.json').write_text(json.dumps({
    'epochs': EP, 'thresholds': THR, 'tta_dev_pr_auc': {str(k): round(float(v), 4) for k, v in DEV.items()}, 'tta_best_lr': best_lr, 'tta_adopted': ADOPT,
    'table': {n: {f'{p} · {c}': round(float(v), 4) for (p, c), v in row.items()} for n, row in TAB.iterrows()}}, ensure_ascii=False, indent=1))
print('Đã lưu step22_results.csv, step22_summary_table.csv, step22_by_step.csv, step22_summary.json, fig34')

# %% [markdown]
# ### Đọc kết quả 22 (lần chạy đầy đủ, 3 seed)
# | Cách | PR-AUC test (35–49) | Trước drift (35–42) | Sau drift (43–49) | F1 sau drift |
# |---|---|---|---|---|
# | XGB tĩnh (bước 6) | 0,814 | 0,926 | 0,066 | 0,035 |
# | **XGB online** | **0,915** | **0,941** | **0,703** | **0,534** |
# | MLP online | 0,802 | 0,889 | 0,147 | 0,056 |
# | SAGE online | 0,793 | 0,890 | 0,099 | 0,035 |
# | GPR online | 0,771 | 0,910 | 0,127 | 0,055 |
# | GPR tĩnh | 0,629 | 0,875 | 0,049 | 0,018 |
# | GPR tĩnh + thích nghi lr = 0,005 | 0,633 | 0,878 | 0,052 | 0,019 |
#
# Thích nghi lúc dự đoán, PR-AUC dev (step 30–34): không thích nghi 0,938; lr = 0,005: 0,933; lr = 0,02: 0,393; lr = 0,05: 0,178.
#
# **1. Huấn luyện lại mỗi step cứu XGB nhưng không cứu GNN.** XGB online đạt 0,703 sau drift (khớp bước 9: 0,711 với 5 seed, cài đặt khác), trong khi
# GNN online chỉ 0,10–0,13, **thấp hơn cả MLP online (0,147)**. Theo step: ở step 48–49 XGB online đạt 0,88 và 0,995, MLP 0,58 và 0,76, SAGE 0,54 và
# 0,27. Khi kiểu gian lận mới xuất hiện, chỉ vài chục nhãn mới mỗi step: cây học được ngay từ ít mẫu, còn mạng nơ-ron (số vòng và ngưỡng cố định từ bước
# 20) cần nhiều mẫu hơn; GNN còn phải học cả cách gộp hàng xóm trong khi đồng loại của illicit đang giảm (bước 19).
#
# **2. Trước drift, online giúp mọi mô hình** (GPR 0,875 → 0,910), nhưng thứ hạng không đổi: XGB vẫn đứng đầu ở 7/8 step.
#
# **3. Thích nghi không cần nhãn kiểu Matcha không giúp được.** Chỉnh bộ lọc γ của GPR-GNN trên từng step test: lr = 0,005 làm dev giảm 0,004 (không được
# dùng), lr ≥ 0,02 phá hỏng mô hình (dev 0,39 và 0,18), vì mục tiêu không giám sát đẩy logit ra xa ngưỡng mà không biết hướng nào đúng. Trên test, bản
# lr = 0,005 chỉ nhích +0,004 và sau drift không đổi (0,049 → 0,052). Lý do cơ bản: thích nghi cấu trúc chỉ sửa được **dịch chuyển cấu trúc đồ thị**
# (trường hợp Matcha và GTrans thiết kế cho); drift ở step 43 là **concept drift**, quan hệ đặc trưng → nhãn đổi (bước 14: margin của illicit lật dấu),
# không có cách nào khôi phục mà không có nhãn mới.
#
# **Kết luận cho câu hỏi "GNN trong vòng online":** dưới drift, khả năng học lại nhanh từ ít nhãn quan trọng hơn kiến trúc; với Elliptic++, XGB huấn luyện
# lại mỗi step vẫn là lựa chọn tốt nhất, và GNN không thêm giá trị trong vòng này.
