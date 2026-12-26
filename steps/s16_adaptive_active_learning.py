# -*- coding: utf-8 -*-
"""Bước 16 — Học chủ động thích nghi: trộn 80/20 và đổi chiến lược khi bộ giám sát báo động

Bước bổ sung, nối tiếp bước 13. Chạy từ bất kỳ đâu: ``python steps/s16_adaptive_active_learning.py``
(cần đã chạy bước 13). Đầu ra ghi vào ``outputs/``.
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
# # Bước 16 — Học chủ động thích nghi
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 13 để lại hai vấn đề:
#
# 1. **Đánh đổi khai thác / khám phá.** "Điểm cao nhất" bắt được nhiều gian lận nhất khi điều tra nhưng giúp mô hình học ít; "Bất định" thì ngược lại.
# 2. **Dev chọn sai chiến lược.** Giai đoạn dev (20–34) chỉ thay đổi từ từ nên "Ngẫu nhiên" thắng; sau cú drift ở step 43 thì "Bất định" tốt hơn hẳn.
#    Không có một chiến lược cố định nào tốt cho cả hai tình huống.
#
# Bước này thử hai chiến lược mới, với **đúng giao thức của bước 13** (cửa sổ mở rộng, độ trễ nhãn d = 1, cùng ngân sách 2/5/10%, 3 seed):
#
# | Chiến lược | Cách chọn k giao dịch để điều tra ở step t | Ý tưởng |
# |---|---|---|
# | **Trộn 80/20** | 80% là điểm cao nhất, 20% là bất định nhất trong phần còn lại | Vẫn dồn phần lớn công sức vào cảnh báo (bắt gian lận), dành một phần để mô hình học vùng đang phân vân (Carcillo và cộng sự 2018) |
# | **Đổi khi báo động** | Dùng chiến lược bước 13 đã chọn trên dev; ở step nào bộ giám sát **không cần nhãn** báo động thì chọn theo "Bất định" | Chọn chiến lược theo tình huống: ổn định thì giữ lựa chọn của dev, có dấu hiệu drift thì chuyển sang khám phá |
#
# **Bộ giám sát** dùng lại quy tắc của bước 12: F1 ước lượng không cần nhãn (kiểu CBPE, ``U.expected_metrics`` tại ngưỡng 0,5) của step t thấp hơn
# mốc quá 0,2 thì báo động. Mốc là trung bình F1 ước lượng của 3 step đầu giai đoạn mô phỏng. Bộ giám sát chỉ nhìn điểm số của step t, không cần nhãn,
# nên quyết định đổi chiến lược là hợp lệ tại thời điểm đó. Ở đây điểm số là xác suất thô của XGB (chưa hiệu chỉnh); quy tắc chỉ dựa vào **mức tụt
# tương đối** so với mốc nên không cần xác suất đúng tuyệt đối.
#
# **Lưu ý trung thực:** ý tưởng "đổi sang Bất định khi báo động" được gợi ý từ kết quả test của bước 13, nên đây là **phân tích sau (post-hoc)**.
# Dev không kiểm chứng được nó (dev không có cú drift đột ngột, nên nếu bộ giám sát không báo nhầm thì chiến lược này trùng lựa chọn của dev).
# Kết quả cần được xác nhận trên dữ liệu mới. Ngược lại, "Trộn 80/20" là một chiến lược cố định, được đưa vào quy tắc chọn trên dev như bốn chiến lược cũ.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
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
OLD = ['Điểm cao nhất', 'Bất định', 'Ngẫu nhiên', 'Kết hợp']                # chiến lược của bước 13
NEW = ['Trộn 80/20', 'Đổi khi báo động']
PRIORITY = {s: i for i, s in enumerate(OLD + ['Trộn 80/20'])}
S13 = json.loads((OUT / 'step13_summary.json').read_text())
BASE = {float(f): s for f, s in S13['chosen_strategy'].items()}              # chiến lược bước 13 chọn trên dev, theo ngân sách
ALARM_DROP, REF_STEPS = 0.2, 3
print('Công thức XGB:', TECH, '| chiến lược nền (bước 13):', BASE)

# %%
def select(strategy, s, k, rng):
    """Chọn k chỉ số trong điểm số s của một step (giống bước 13, thêm Trộn 80/20)."""
    if strategy == 'Điểm cao nhất': return np.argsort(-s)[:k]
    if strategy == 'Bất định':      return np.argsort(np.abs(s - 0.5))[:k]
    if strategy == 'Ngẫu nhiên':    return rng.choice(len(s), k, replace=False)
    if strategy == 'Trộn 80/20':
        top = np.argsort(-s)[:int(round(0.8 * k))]
        rest = np.setdiff1d(np.arange(len(s)), top)
        return np.r_[top, rest[np.argsort(np.abs(s[rest] - 0.5))[:k - len(top)]]]
    top = np.argsort(-s)[:k // 2]                                          # Kết hợp
    rest = np.setdiff1d(np.arange(len(s)), top)
    return np.r_[top, rng.choice(rest, k - len(top), replace=False)]

def simulate(strategy, frac, seed, phase):
    """Như bước 13. Trả thêm F1 ước lượng không cần nhãn từng step và các step bộ giám sát báo động."""
    a, b = PHASES[phase]; rng = np.random.default_rng(10_000 + seed)
    labeled = list(np.where(U.tabular_mask(nodes, (1, a - 1)))[0])
    scores, found, asked, est, alarms = np.full(N, np.nan), 0, 0, {}, []
    for t in range(a, b + 1):
        tr = np.array(labeled); te = STEP_IDX[t]
        pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (1, t - 1))])
        s = U.fit_predict('XGB', TECH, pp.transform(X.iloc[tr]).to_numpy(), y[tr], pp.transform(X.iloc[te]).to_numpy(), seed)
        scores[te] = s
        est[t] = U.expected_metrics(s, 0.5)['f1']
        ref = np.nanmean([est[h] for h in range(a, min(t, a + REF_STEPS - 1) + 1)])
        alarm = t >= a + REF_STEPS and est[t] < ref - ALARM_DROP
        if alarm: alarms.append(t)
        use = strategy if strategy != 'Đổi khi báo động' else ('Bất định' if alarm else BASE[frac])
        k = int(np.ceil(frac * len(te)))
        sel = te[select(use, s, k, rng)]
        labeled.extend(sel); found += int(y[sel].sum()); asked += len(sel)
    return scores, found, asked, est, alarms

CACHE = OUT / 'step16_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step13_summary.json']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for phase in PHASES:
    for strat in NEW:
        for frac in FRACS:
            for seed in SEEDS:
                key = (phase, strat, frac, seed)
                if key not in store:
                    store[key] = simulate(strat, frac, seed, phase)
                    U.cache_save(CACHE, store, __file__, DEPS)
            print(f'{phase} · {strat} · {frac:.0%}: xong ({time.time() - t0:.0f}s)', flush=True)

# %% [markdown]
# ## 16.1 Bộ giám sát báo động ở đâu?
# Bộ giám sát lý tưởng không báo động trên dev (không có cú drift) và báo động ngay từ step 43 trên test.

# %%
al = pd.DataFrame([{'phase': p, 'Ngân sách': f'{f:.0%}', 'seed': s, 'Step báo động': v[4]}
                   for (p, strat, f, s), v in store.items() if strat == 'Đổi khi báo động'])
for phase, (a, b) in PHASES.items():
    cnt = {t: 0 for t in range(a, b + 1)}
    for lst in al[al.phase == phase]['Step báo động']:
        for t in lst: cnt[t] += 1
    print(f'{phase}: số lần báo động theo step (trên {len(al[al.phase == phase])} lần mô phỏng):', {t: c for t, c in cnt.items() if c})
ALARM_STEPS = {p: sorted({t for lst in al[al.phase == p]['Step báo động'] for t in lst}) for p in PHASES}

# %% [markdown]
# ## 16.2 Kết quả: dev và test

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

s13 = pickle.load(open(OUT / 'step13_cache.pkl', 'rb'))                  # kết quả các chiến lược cũ (không chạy lại)
PERIODS = {'dev': {'Dev (20–34)': (20, 34)}, 'test': {'Toàn bộ (35–49)': (35, 49), 'Trước drift (35–42)': (35, 42), 'Sau drift (43–49)': (43, 49)}}
rows = []
for src, items in [('bước 13', s13.items()), ('bước 16', store.items())]:
    for (phase, strat, frac, seed), v in items:
        for per, (a, b) in PERIODS[phase].items():
            rows.append({'phase': phase, 'Chiến lược': strat, 'Ngân sách': frac, 'seed': seed, 'Giai đoạn': per, 'nguồn': src,
                         'GD illicit tìm được khi điều tra': v[1], 'GD được điều tra': v[2], **metrics(v[0], a, b)})
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step16_results.csv', index=False)

dev = RES[RES.phase == 'dev'].groupby(['Ngân sách', 'Chiến lược'], sort=False)['pr_auc'].mean()
CHOSEN = {}
for frac in FRACS:
    d = dev.loc[frac].drop('Đổi khi báo động'); near = d[d >= d.max() - MIN_GAIN]
    CHOSEN[frac] = sorted(near.index, key=lambda s: PRIORITY[s])[0]
print('Chọn lại trên dev khi có thêm Trộn 80/20:', {f'{f:.0%}': s for f, s in CHOSEN.items()})

late = RES[(RES.phase == 'test') & (RES['Giai đoạn'] == 'Sau drift (43–49)')].groupby(['Ngân sách', 'Chiến lược'])[
    ['pr_auc', 'GD illicit tìm được khi điều tra']].mean()
early = RES[(RES.phase == 'test') & (RES['Giai đoạn'] == 'Trước drift (35–42)')].groupby(['Ngân sách', 'Chiến lược']).pr_auc.mean()
found_all = RES[(RES.phase == 'test') & (RES['Giai đoạn'] == 'Toàn bộ (35–49)')].groupby(['Ngân sách', 'Chiến lược'])['GD illicit tìm được khi điều tra'].mean()
lo, hi = late.loc[(0.0, 'Không cập nhật'), 'pr_auc'], late.loc[(1.0, 'Toàn bộ nhãn'), 'pr_auc']
gap = lambda v: 100 * (v - lo) / (hi - lo)
rows = []
for frac in FRACS:
    for label, s in [('Chọn trên dev (bước 13)', BASE[frac]), ('Bất định (tốt nhất bước 13, nhìn đáp án)', 'Bất định'),
                     ('Điểm cao nhất', 'Điểm cao nhất'), ('Trộn 80/20', 'Trộn 80/20'), ('Đổi khi báo động', 'Đổi khi báo động')]:
        rows.append({'Ngân sách': f'{frac:.0%}', 'Cách': label, 'Chiến lược': s, 'PR-AUC dev': dev.loc[(frac, s)],
                     'PR-AUC trước drift': early.loc[(frac, s)], 'PR-AUC sau drift': late.loc[(frac, s), 'pr_auc'],
                     '% khoảng cách được lấp': gap(late.loc[(frac, s), 'pr_auc']), 'GD illicit tìm được (test)': found_all.loc[(frac, s)]})
TAB = pd.DataFrame(rows).set_index(['Ngân sách', 'Cách'])
print(f'Mốc PR-AUC sau drift: không cập nhật {lo:.3f} · toàn bộ nhãn {hi:.3f}')
display(TAB.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
COL = {'Ngẫu nhiên': '#c3c2b7', 'Kết hợp': '#6250d6', 'Bất định': '#2a78d6', 'Điểm cao nhất': '#eb6834',
       'Trộn 80/20': '#1baf7a', 'Đổi khi báo động': '#d6336c'}
xs = [f * 100 for f in FRACS]
for s in ['Điểm cao nhất', 'Bất định', 'Ngẫu nhiên', 'Kết hợp', 'Trộn 80/20', 'Đổi khi báo động']:
    new = s in NEW
    ax[0].plot(xs, [late.loc[(f, s), 'pr_auc'] for f in FRACS], marker='o', lw=2.4 if new else 1.4, ls='-' if new else '--', color=COL[s], label=s)
    xy = (found_all.loc[(0.10, s)], late.loc[(0.10, s), 'pr_auc'])
    ax[1].scatter(*xy, s=70 if new else 50, color=COL[s], marker='D' if new else 'o', zorder=3)
    ax[1].annotate(s, xy, fontsize=8.5, xytext=(6, -10 if s == 'Đổi khi báo động' else 4), textcoords='offset points')
ax[0].axhline(lo, color='#52514e', ls=':', lw=1.2, label='Không cập nhật'); ax[0].axhline(hi, color='#52514e', ls='-.', lw=1.2, label='Toàn bộ nhãn')
ax[0].set_xticks(xs); ax[0].set_xlabel('% giao dịch được điều tra mỗi step'); ax[0].set_ylabel('PR-AUC sau drift (43–49)')
ax[0].set_title('Test sau drift: PR-AUC theo ngân sách (nét liền = chiến lược mới)', loc='left'); ax[0].grid(alpha=0.25)
ax[0].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.16), ncol=4)
ax[1].set_xlabel('GD illicit tìm được khi điều tra (test, ngân sách 10%)'); ax[1].set_ylabel('PR-AUC sau drift (43–49)')
ax[1].set_title('Đánh đổi: bắt gian lận ngay ↔ giúp mô hình học (10%)', loc='left'); ax[1].grid(alpha=0.25)
plt.tight_layout(); plt.savefig(OUT / 'fig28_adaptive_active_learning.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step16_summary_table.csv')
(OUT / 'step16_summary.json').write_text(json.dumps({
    'base_strategy': {str(k): v for k, v in BASE.items()}, 'chosen_with_mix': {str(k): v for k, v in CHOSEN.items()},
    'alarm_steps': ALARM_STEPS, 'late_pr_auc_static': float(lo), 'late_pr_auc_full_labels': float(hi),
    'late_pr_auc': {f'{s} · {f:.0%}': round(float(late.loc[(f, s), 'pr_auc']), 4) for f in FRACS for s in OLD + NEW},
    'found_test': {f'{s} · {f:.0%}': round(float(found_all.loc[(f, s)]), 1) for f in FRACS for s in OLD + NEW}},
    ensure_ascii=False, indent=1))
print('Đã lưu step16_results.csv, step16_summary_table.csv, step16_summary.json, fig28')

# %% [markdown]
# ### Đọc kết quả 16 (lần chạy đầy đủ, 3 seed)
# **1. Bộ giám sát hoạt động đúng trong vòng lặp học chủ động.** Trên test nó báo động ở step 43–48 trong cả 9/9 lần mô phỏng (step 49: 5/9).
# Trên dev chỉ báo nhầm 2/9 lần, đều ở step 33.
#
# **2. Đổi khi báo động lấy lại phần lớn khoảng cách ở ngân sách lớn** (PR-AUC sau drift; trong ngoặc là % khoảng cách được lấp):
#
# | Ngân sách | Chọn trên dev (bước 13) | **Đổi khi báo động** | Bất định từ đầu (nhìn đáp án) |
# |---|---|---|---|
# | 2% | 0,08 (3%) | **0,11 (7%)** | 0,20 (21%) |
# | 5% | 0,28 (35%) | **0,34 (45%)** | 0,46 (64%) |
# | 10% | 0,16 (15%) | **0,45 (62%)** | 0,54 (77%) |
#
# - Ở mức 10%, chỉ riêng việc đổi chiến lược trong các step bị báo động đã nâng phần lợi ích lấy lại được từ 15% lên 62%. PR-AUC dev không đổi
#   (trùng chiến lược nền), nên đúng như dự kiến, dev không nói được gì về chiến lược này.
# - Ở các step 43–48, "Đổi khi báo động" chọn giao dịch giống hệt "Bất định". Vì vậy phần còn thiếu so với "Bất định từ đầu" (0,45 so với 0,54) đến từ
#   **các nhãn được chọn trước drift** (35–42) và step 49. Một giải thích khả dĩ: bước 11 cho thấy đã có 108 ca HARD trước drift (step 40, 42), trông như giao
#   dịch hợp pháp; chọn giao dịch bất định từ sớm có thể đưa một phần các ca đó vào tập nhãn, giúp mô hình sẵn sàng hơn khi kiểu gian lận mới bùng lên.
#
# **3. Trộn 80/20 chỉ có lợi khi ngân sách đủ lớn.**
# - Ở mức 10%: PR-AUC sau drift 0,51 (điểm cao nhất 0,50; bất định 0,54), trong khi vẫn bắt được 801 GD illicit khi điều tra, bằng 93% của "Điểm cao
#   nhất" (859) và gấp 2,6 lần "Bất định" (305). Đây là **thỏa hiệp tốt nhất** nếu đội điều tra vừa phải chặn gian lận, vừa phải giữ mô hình cập nhật.
# - Ở mức 2% và 5% lại kém "Điểm cao nhất" một chút (0,11 so với 0,13; 0,27 so với 0,31): 20% của một ngân sách nhỏ chỉ là vài giao dịch mỗi step,
#   quá ít để dạy mô hình, trong khi phải bỏ bớt cảnh báo điểm cao.
# - Trên dev, "Trộn 80/20" vẫn không được chọn (PR-AUC dev 0,81–0,83 so với 0,88–0,95 của chiến lược nền): cùng hạn chế với bước 13, vì dev không có
#   cú drift đột ngột.
#
# **Gợi ý vận hành (cần xác nhận trên dữ liệu khác, vì quy tắc đổi được thiết kế sau khi xem kết quả test của bước 13):** lúc ổn định, điều tra cảnh báo
# (điểm cao nhất, hoặc trộn 80/20 nếu ngân sách khoảng 10%); khi bộ giám sát không cần nhãn báo động, chuyển ngân sách sang các giao dịch mô hình đang phân vân.
