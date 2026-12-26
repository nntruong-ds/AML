# -*- coding: utf-8 -*-
"""Bước 13 — Học chủ động: cần điều tra bao nhiêu giao dịch mỗi step?

Bước bổ sung, nối tiếp bước 9 (online) và hướng "rút ngắn độ trễ nhãn / học chủ động" ở Chương 5. Chạy từ bất kỳ đâu:
``python steps/s13_active_learning.py`` (cần đã chạy bước 6). Đầu ra ghi vào ``outputs/``.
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
# # Bước 13 — Học chủ động với ngân sách điều tra
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 9 cho thấy cập nhật mô hình mỗi step bằng **toàn bộ** nhãn mới là cách duy nhất cứu được giai đoạn sau drift. Giả định đó quá lạc quan:
# trong thực tế nhãn đến từ điều tra viên, và mỗi step chỉ điều tra được một phần nhỏ giao dịch. Câu hỏi của bước này:
#
# > Nếu mỗi step chỉ gán nhãn được k% giao dịch, nên chọn giao dịch nào, và k bao nhiêu thì đủ để mô hình theo kịp kiểu gian lận mới?
#
# **Tham khảo:** Lorenz và cộng sự (2020, Feedzai) cho thấy trên Elliptic học chủ động đạt mức có giám sát chỉ với khoảng 5% nhãn; Carcillo và
# cộng sự (2018) và Dal Pozzolo và cộng sự (2018) so sánh chiến lược "điều tra ca rủi ro cao nhất" (khai thác) với chọn ngẫu nhiên / bất định
# (khám phá) và các cách trộn hai loại, trong bài toán gian lận thẻ có phản hồi trễ.
#
# **Giao thức** (giống bước 9, cửa sổ mở rộng, độ trễ nhãn d = 1):
#
# - Giai đoạn lịch sử có đủ nhãn. Từ step bắt đầu, ở mỗi step t: huấn luyện công thức bước 6 trên mọi nhãn đang có, chấm điểm toàn bộ step t,
#   rồi **chỉ k% giao dịch của step t được gán nhãn** (chọn theo chiến lược) và dùng từ step t + 1.
# - Ứng viên để điều tra là các giao dịch có nhãn trong dữ liệu (để biết đáp án); mọi giao dịch của step t đều được chấm điểm khi đánh giá.
# - Bốn chiến lược: **Điểm cao nhất** (điều tra cảnh báo, như thực tế), **Bất định** (điểm gần ngưỡng 0,5 nhất), **Ngẫu nhiên**,
#   **Kết hợp** (một nửa điểm cao nhất, một nửa ngẫu nhiên). Hai mốc: **Không cập nhật** (k = 0) và **Toàn bộ nhãn** (k = 100%, như bước 9).
# - **Dev:** lịch sử 1–19, mô phỏng trên 20–34. **Test:** lịch sử 1–34, mô phỏng trên 35–49.
#
# **Quy tắc chọn đặt trước:** với mỗi ngân sách k, chọn chiến lược có PR-AUC dev cao nhất; các chiến lược kém không quá 0,005 coi như ngang nhau
# và ưu tiên "Điểm cao nhất", vì đó là việc điều tra viên vốn phải làm (kiểm tra cảnh báo).

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, time, warnings
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
SEEDS = U.seeds(3); MIN_GAIN = 0.005; BUDGET_ALERT = 0.05
TECH = U.load_recipes(OUT)['XGB']['technique']
STEP_IDX = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(1, 50)}
PHASES = {'dev': (20, 34), 'test': (35, 49)}
FRACS = [0.02, 0.05, 0.10]
STRATS = ['Điểm cao nhất', 'Bất định', 'Ngẫu nhiên', 'Kết hợp']
PRIORITY = {s: i for i, s in enumerate(STRATS)}          # thứ tự ưu tiên khi ngang nhau
print('Công thức XGB:', TECH, '| số giao dịch có nhãn trung bình mỗi step test:', int(np.mean([len(STEP_IDX[t]) for t in range(35, 50)])))

# %%
def select(strategy, s, k, rng):
    if strategy == 'Điểm cao nhất': return np.argsort(-s)[:k]
    if strategy == 'Bất định':      return np.argsort(np.abs(s - 0.5))[:k]
    if strategy == 'Ngẫu nhiên':    return rng.choice(len(s), k, replace=False)
    top = np.argsort(-s)[:k // 2]                                          # Kết hợp
    rest = np.setdiff1d(np.arange(len(s)), top)
    return np.r_[top, rng.choice(rest, k - len(top), replace=False)]

def simulate(strategy, frac, seed, phase):
    a, b = PHASES[phase]; rng = np.random.default_rng(10_000 + seed)
    labeled = list(np.where(U.tabular_mask(nodes, (1, a - 1)))[0])
    scores, found, asked = np.full(N, np.nan), 0, 0
    if frac == 0:                                                          # không cập nhật: một mô hình cho cả giai đoạn
        pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (1, a - 1))]); te = np.concatenate([STEP_IDX[t] for t in range(a, b + 1)])
        scores[te] = U.fit_predict('XGB', TECH, pp.transform(X.iloc[labeled]).to_numpy(), y[labeled], pp.transform(X.iloc[te]).to_numpy(), seed)
        return scores, 0, 0
    for t in range(a, b + 1):
        tr = np.array(labeled); te = STEP_IDX[t]
        pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (1, t - 1))])
        s = U.fit_predict('XGB', TECH, pp.transform(X.iloc[tr]).to_numpy(), y[tr], pp.transform(X.iloc[te]).to_numpy(), seed)
        scores[te] = s
        k = len(te) if frac >= 1 else int(np.ceil(frac * len(te)))
        sel = te[select(strategy, s, k, rng)]
        labeled.extend(sel); found += int(y[sel].sum()); asked += len(sel)
    return scores, found, asked

CONFIGS = [('Không cập nhật', 0.0), ('Toàn bộ nhãn', 1.0)] + [(s, f) for f in FRACS for s in STRATS]
CACHE = OUT / 'step13_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for phase in PHASES:
    for strat, frac in CONFIGS:
        for seed in SEEDS:
            key = (phase, strat, frac, seed)
            if key not in store:
                store[key] = simulate(strat, frac, seed, phase)
                U.cache_save(CACHE, store, __file__, DEPS)
        print(f'{phase} · {strat} · {frac:.0%}: xong ({time.time() - t0:.0f}s)', flush=True)

# %% [markdown]
# ## 13.1 Kết quả trên dev và chiến lược được chọn

# %%
def recall_at(scores, a, b):
    caught = total = 0
    for t in range(a, b + 1):
        te = STEP_IDX[t]; k = max(1, int(np.ceil(BUDGET_ALERT * len(te))))
        caught += y[te][np.argsort(-scores[te])[:k]].sum(); total += y[te].sum()
    return caught / total

def metrics(scores, a, b):
    idx = np.concatenate([STEP_IDX[t] for t in range(a, b + 1)])
    r = U.evaluate(y[idx], scores[idx], 0.5)
    return {'pr_auc': r['pr_auc'], 'f1': r['f1'], 'recall@5%': recall_at(scores, a, b)}

PERIODS = {'dev': {'Dev (20–34)': (20, 34)}, 'test': {'Toàn bộ (35–49)': (35, 49), 'Trước drift (35–42)': (35, 42), 'Sau drift (43–49)': (43, 49)}}
rows = []
for (phase, strat, frac, seed), (scores, found, asked) in store.items():
    for per, (a, b) in PERIODS[phase].items():
        rows.append({'phase': phase, 'Chiến lược': strat, 'Ngân sách': frac, 'seed': seed, 'Giai đoạn': per,
                     'GD illicit tìm được khi điều tra': found, 'GD được điều tra': asked, **metrics(scores, a, b)})
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step13_results.csv', index=False)

dev = RES[RES.phase == 'dev'].groupby(['Ngân sách', 'Chiến lược'], sort=False)[['pr_auc', 'f1', 'recall@5%']].mean()
display(dev.round(4))
CHOSEN = {}
for frac in FRACS:
    d = dev.loc[frac, 'pr_auc']; near = d[d >= d.max() - MIN_GAIN]
    CHOSEN[frac] = sorted(near.index, key=lambda s: PRIORITY[s])[0]
print('Chiến lược được chọn theo dev:', {f'{f:.0%}': s for f, s in CHOSEN.items()})

# %% [markdown]
# ## 13.2 Kết quả trên test

# %%
te = RES[RES.phase == 'test'].groupby(['Ngân sách', 'Chiến lược', 'Giai đoạn'], sort=False)[['pr_auc', 'f1', 'recall@5%']].mean().unstack('Giai đoạn')
te = te.reorder_levels([1, 0], axis=1)[[(p, c) for p in PERIODS['test'] for c in ['pr_auc', 'f1', 'recall@5%']]]
display(te.round(3))

late = RES[(RES.phase == 'test') & (RES['Giai đoạn'] == 'Sau drift (43–49)')].groupby(['Ngân sách', 'Chiến lược']).pr_auc.mean()
lo, hi = late.loc[(0.0, 'Không cập nhật')], late.loc[(1.0, 'Toàn bộ nhãn')]
summary_rows = []
for frac in FRACS:
    s = CHOSEN[frac]; v = late.loc[(frac, s)]
    inv = RES[(RES.phase == 'test') & (RES['Ngân sách'] == frac) & (RES['Chiến lược'] == s) & (RES['Giai đoạn'] == 'Toàn bộ (35–49)')]
    summary_rows.append({'Ngân sách': f'{frac:.0%}', 'Chiến lược (chọn trên dev)': s, 'PR-AUC sau drift': v,
                         '% khoảng cách được lấp (0 = không cập nhật, 100 = toàn bộ nhãn)': 100 * (v - lo) / (hi - lo),
                         'GD illicit tìm được khi điều tra (test)': inv['GD illicit tìm được khi điều tra'].mean(),
                         'GD được điều tra (test)': inv['GD được điều tra'].mean()})
SUMMARY = pd.DataFrame(summary_rows).set_index('Ngân sách')
print(f'Mốc PR-AUC sau drift: không cập nhật {lo:.3f} · toàn bộ nhãn {hi:.3f}')
display(SUMMARY.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
colors = {'Điểm cao nhất': '#eb6834', 'Bất định': '#2a78d6', 'Ngẫu nhiên': '#c3c2b7', 'Kết hợp': '#6250d6'}
for a_, per in zip(ax, ['Trước drift (35–42)', 'Sau drift (43–49)']):
    g = RES[(RES.phase == 'test') & (RES['Giai đoạn'] == per)].groupby(['Ngân sách', 'Chiến lược']).pr_auc.mean()
    for s in STRATS:
        a_.plot([f * 100 for f in FRACS], [g.loc[(f, s)] for f in FRACS], marker='o', lw=2, color=colors[s], label=s)
    a_.axhline(g.loc[(0.0, 'Không cập nhật')], color='#52514e', ls=':', lw=1.2, label='Không cập nhật')
    a_.axhline(g.loc[(1.0, 'Toàn bộ nhãn')], color='#52514e', ls='--', lw=1.2, label='Toàn bộ nhãn (bước 9)')
    a_.set_xticks([f * 100 for f in FRACS]); a_.set_xlabel('% giao dịch được điều tra mỗi step'); a_.grid(alpha=0.25)
    a_.set_title(f'Test · {per}: PR-AUC', loc='left')
ax[0].set_ylabel('PR-AUC'); ax[1].legend(frameon=False, fontsize=8.5, loc='center left', bbox_to_anchor=(1.01, 0.5))
plt.tight_layout(); plt.savefig(OUT / 'fig24_active_learning_budget.png', bbox_inches='tight'); plt.close('all')

(OUT / 'step13_summary.json').write_text(json.dumps({'technique': TECH, 'fracs': FRACS, 'chosen_strategy': {str(k): v for k, v in CHOSEN.items()},
                                                     'late_pr_auc_static': float(lo), 'late_pr_auc_full_labels': float(hi),
                                                     'late_pr_auc_chosen': {str(f): float(late.loc[(f, CHOSEN[f])]) for f in FRACS}},
                                                    ensure_ascii=False, indent=1))
SUMMARY.to_csv(OUT / 'step13_summary_table.csv')
print('Đã lưu step13_results.csv, step13_summary_table.csv, step13_summary.json, fig24')

# %% [markdown]
# ## Tổng kết bước 13
# Đọc bảng tóm tắt theo cột "% khoảng cách được lấp": nó cho biết với ngân sách điều tra k%, mô hình lấy lại được bao nhiêu phần lợi ích
# của việc có toàn bộ nhãn sau drift. Đây là con số trả lời trực tiếp câu hỏi vận hành "cần bao nhiêu điều tra viên". Cột "GD illicit tìm được"
# là lợi ích phụ: chiến lược điều tra cảnh báo vừa tạo nhãn, vừa trực tiếp chặn được gian lận.
#
# **Lần chạy đầy đủ (3 seed):**
#
# | Ngân sách | Chiến lược chọn trên dev | PR-AUC sau drift | % khoảng cách được lấp | Chiến lược tốt nhất trên test (nhìn đáp án) |
# |---|---|---|---|---|
# | 2% | Ngẫu nhiên | 0,08 | 3% | Bất định 0,20 (21%) |
# | 5% | Kết hợp | 0,28 | 35% | Bất định 0,46 (64%) |
# | 10% | Ngẫu nhiên | 0,16 | 15% | Bất định 0,54 (**77%**) |
#
# Mốc: không cập nhật 0,07; toàn bộ nhãn 0,68. (Chế độ nhanh 1 seed cho cùng bức tranh, chỉ khác là ở mức 10% dev chọn "Bất định".) Ba điều rút ra:
#
# 1. **Không cần toàn bộ nhãn, nếu chọn đúng giao dịch.** Điều tra 10% giao dịch mỗi step (khoảng 110 GD) theo "Bất định" lấy lại được khoảng 77%
#    lợi ích của việc có đủ nhãn sau drift. Trước drift, mọi chiến lược đều ngang mốc không cập nhật (PR-AUC 0,925–0,932): cập nhật chỉ có giá trị
#    khi có thay đổi.
# 2. **Sau drift, chọn giao dịch bất định (điểm gần ngưỡng) tốt nhất ở mọi ngân sách; chọn ngẫu nhiên tệ nhất.** Gian lận kiểu mới bị chấm điểm
#    thấp nên rất hiếm khi lọt vào mẫu ngẫu nhiên (ngẫu nhiên chỉ tìm được 107 GD illicit ở mức 10%).
# 3. **Dev xếp hạng ngược các chiến lược, nên quy tắc đặt trước chọn sai ở cả ba ngân sách.** Trên dev (20–34), chọn ngẫu nhiên tốt nhất
#    (ở mức 10%: PR-AUC 0,951 so với 0,858 của "Bất định"), giống nhận xét của Lorenz và cộng sự (2020) rằng ở tỉ lệ illicit khoảng 10% chọn ngẫu
#    nhiên không kém. Lý do: giai đoạn 20–34 chỉ thay đổi từ từ, nên mẫu ngẫu nhiên phủ đều phân phối là đủ; sau một cú drift đột ngột, thông tin
#    nằm ở vùng mô hình đang phân vân. Hệ quả: với ngân sách 10%, chiến lược chọn đúng quy trình chỉ lấp được 15% khoảng cách, so với 77% nếu chọn
#    "Bất định". Báo cáo phải ghi con số 15% là kết quả trung thực của giao thức, còn 77% là cận trên nhìn đáp án. **Chiến lược tốt nhất phụ
#    thuộc vào kiểu drift**, nên không thể chọn chỉ dựa vào giai đoạn ổn định; một giải pháp là đổi chiến lược khi bộ giám sát (bước 12) báo động.
#
# **Đánh đổi khai thác / khám phá** (Carcillo và cộng sự 2018): "Điểm cao nhất" tìm được nhiều gian lận nhất khi điều tra (ở mức 10%: 859 GD
# illicit so với 305 của "Bất định") nhưng giúp mô hình học ít hơn sau drift (PR-AUC 0,50 so với 0,54). Trong vận hành, một cách hợp lý là dành
# phần lớn ngân sách cho cảnh báo điểm cao và một phần cho giao dịch bất định; tỉ lệ trộn này là hướng tiếp theo nên thử.
