# -*- coding: utf-8 -*-
"""Bước 18 — Khi nào huấn luyện lại? Định kỳ so với theo bộ phát hiện drift

Bước bổ sung, nối tiếp bước 9. Chạy từ bất kỳ đâu: ``python steps/s18_retrain_triggers.py`` (cần đã chạy bước 9).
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
from elliptic_utils import show as display


# %% [markdown]
# # Bước 18 — Khi nào huấn luyện lại?
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 9 huấn luyện lại XGB **sau mọi step**. Trong vận hành, mỗi lần huấn luyện lại tốn công (chạy lại, kiểm định, triển khai), nên câu hỏi tự nhiên là:
# chỉ huấn luyện lại khi có dấu hiệu cần thiết có giữ được hiệu năng không? Bước này so sánh các **chính sách huấn luyện lại** với đúng giao thức
# của bước 9 (cửa sổ mở rộng, độ trễ nhãn d = 1, công thức XGB của bước 6, chạy liên tục từ step 15 tới 49):
#
# | Chính sách | Huấn luyện lại ở step t khi | Cần nhãn? |
# |---|---|---|
# | **Mỗi step** | Luôn luôn (= bước 9) | Có |
# | **Định kỳ 3 / 5** | (t − 15) chia hết cho 3 / 5 | Có |
# | **ADWIN** (Bifet & Gavaldà 2007) | ADWIN báo thay đổi trên chuỗi lỗi 0/1 (ngưỡng 0,5) của từng giao dịch vừa có nhãn | Có |
# | **Page-Hinkley** (Page 1954) | Page-Hinkley báo **tăng** trên chuỗi log-loss của từng giao dịch vừa có nhãn | Có |
# | **CBPE** | F1 ước lượng không cần nhãn của step t tụt quá 0,2 so với mốc (quy tắc bước 12); huấn luyện lại rồi chấm lại step t | Không |
# | **… + dồn 5** | Như bộ phát hiện tương ứng, nhưng sau mỗi lần báo động thì huấn luyện lại **ở cả 5 step tiếp theo**, rồi mới trở lại chế độ chờ | Như trên |
# | **Không huấn luyện lại** | Chỉ một lần ở step 15 (dữ liệu 1–14) | – |
#
# ADWIN và Page-Hinkley lấy từ thư viện ``river`` với **tham số mặc định** (đặt trước, không chỉnh). Khi một bộ phát hiện báo động, mô hình được huấn
# luyện lại trên mọi nhãn đang có và bộ phát hiện được khởi tạo lại. Mốc của CBPE là trung bình F1 ước lượng của 3 step đầu sau mỗi lần huấn luyện lại.
#
# **Vì sao có biến thể "dồn 5" (phân tích sau, post-hoc):** lần chạy kiểm tra cho thấy bộ phát hiện báo động đúng step 43 nhưng **một** lần huấn luyện lại
# lúc đó gần như vô ích: mô hình mới vẫn chưa có nhãn nào của kiểu gian lận mới, nhãn đó chỉ đến dần ở các step sau. Biến thể này kiểm tra giả thuyết
# "sau khi phát hiện drift, phải cập nhật liên tục một thời gian". Nó được thêm sau khi xem kết quả, nên cần xác nhận trên dữ liệu khác.
#
# **Thước đo:** PR-AUC, F1 (ngưỡng 0,5) theo giai đoạn, **số lần huấn luyện lại**, và **độ trễ phản ứng**: số step từ 43 tới lần huấn luyện lại đầu tiên.
# Dev (20–34) không có cú drift đột ngột, nên không dùng để chọn chính sách; mọi chính sách được báo cáo trên cùng một bảng.
#
# **Tham khảo:** khảo sát của Gama và cộng sự (2014, *ACM Computing Surveys*) về concept drift; nhiều nghiên cứu thực nghiệm cho thấy huấn luyện lại
# định kỳ thường khó bị đánh bại khi drift đột ngột và nhãn đến đều đặn.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, time, warnings
from river import drift
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); N = len(y)
TECH = U.load_recipes(OUT)['XGB']['technique']
S9 = json.loads((OUT / 'step9_summary.json').read_text()); s9 = pickle.load(open(OUT / 'step9_cache.pkl', 'rb'))
SEEDS = range(min(len(U.seeds(5)), S9['n_seeds']))
START, DELAY, DRIFT_STEP = 15, 1, 43
PERIODS = {'Dev (20–34)': (20, 34), 'Test (35–49)': (35, 49), 'Test đầu (35–42)': (35, 42), 'Test cuối (43–49)': (43, 49)}
STEP_IDX = {t: np.where(U.tabular_mask(nodes, (t, t)))[0] for t in range(1, 50)}
BURST, BURST_SUFFIX = 5, ' + dồn 5'
POLICIES = ['Mỗi step', 'Định kỳ 3', 'Định kỳ 5', 'ADWIN', 'Page-Hinkley', 'CBPE',
            'ADWIN' + BURST_SUFFIX, 'Page-Hinkley' + BURST_SUFFIX, 'CBPE' + BURST_SUFFIX, 'Không huấn luyện lại']

# %%
def train(t, seed):
    """Huấn luyện trên mọi nhãn tới step t − DELAY; trả về hàm chấm điểm (tiền xử lý fit lại như bước 9)."""
    last = t - DELAY
    rows = np.where(U.tabular_mask(nodes, (1, last)))[0]
    pp = U.Preprocessor(groups).fit(X[U.steps_mask(nodes, (1, last))])
    m = U.fit_model('XGB', TECH, pp.transform(X.iloc[rows]).to_numpy(), y[rows], seed)
    return lambda idx: m.predict_proba(pp.transform(X.iloc[idx]).to_numpy())[:, 1]

DETECTORS = {'ADWIN': drift.ADWIN, 'Page-Hinkley': lambda: drift.PageHinkley(mode='up')}

def run_policy(policy, seed):
    base, burst_mode = policy.replace(BURST_SUFFIX, ''), policy.endswith(BURST_SUFFIX)
    scores, retrain_steps = np.full(N, np.nan), []
    det = DETECTORS[base]() if base in DETECTORS else None
    model, est_hist, burst_left = None, [], 0
    for t in range(START, 50):
        h = t - DELAY                                               # step vừa có nhãn
        need = model is None or base == 'Mỗi step' or \
            (base.startswith('Định kỳ') and (t - START) % int(base.split()[-1]) == 0)
        if burst_left > 0:                                          # đang trong đợt cập nhật dồn sau báo động
            need = True; burst_left -= 1
        if det is not None and model is not None and h >= START:
            ih = STEP_IDX[h]; p = np.clip(scores[ih], 1e-6, 1 - 1e-6)
            stream = ((p >= 0.5) != y[ih]).astype(float) if base == 'ADWIN' else -(y[ih] * np.log(p) + (1 - y[ih]) * np.log(1 - p))
            fired = False
            for v in stream:
                det.update(float(v)); fired = fired or det.drift_detected
            if fired:
                need = True; det = DETECTORS[base]()
                if burst_mode: burst_left = BURST
        if need:
            model = train(t, seed); retrain_steps.append(t); est_hist = []
        s = model(STEP_IDX[t])
        if base == 'CBPE':
            est = U.expected_metrics(s, 0.5)['f1']
            ref = np.nanmean(est_hist) if len(est_hist) >= 3 else None
            if ref is not None and est < ref - 0.2:                 # báo động: huấn luyện lại với nhãn tới t − 1 rồi chấm lại step t
                model = train(t, seed); retrain_steps.append(t); est_hist = []
                s = model(STEP_IDX[t]); est = U.expected_metrics(s, 0.5)['f1']
                if burst_mode: burst_left = BURST
            if len(est_hist) < 3: est_hist.append(est)
        scores[STEP_IDX[t]] = s
    return scores, retrain_steps

CACHE = OUT / 'step18_cache.pkl'
DEPS = U.DATA_DEPS + [OUT / 'step6_recipe.json', OUT / 'step9_cache.pkl']
store = U.cache_load(CACHE, __file__, DEPS, default=dict)
t0 = time.time()
for policy in POLICIES:
    for seed in SEEDS:
        key = (policy, seed)
        if key in store: continue
        if policy == 'Mỗi step':                                   # trùng bước 9: dùng lại dự đoán đã lưu
            store[key] = (s9[('XGB', 'Mở rộng', seed, 1)], list(range(START, 50)))
        else:
            store[key] = run_policy(policy, seed)
        U.cache_save(CACHE, store, __file__, DEPS)
    print(f'{policy}: xong ({time.time() - t0:.0f}s) · huấn luyện lại ở step {store[(policy, 0)][1]}', flush=True)

# %% [markdown]
# ## 18.1 Kết quả

# %%
def period(scores, a, b):
    idx = np.concatenate([STEP_IDX[t] for t in range(a, b + 1)])
    return U.evaluate(y[idx], scores[idx], 0.5)

rows = []
for (policy, seed), (sc, rs) in store.items():
    first_after = [t for t in rs if t >= DRIFT_STEP]
    r = {'Chính sách': policy, 'seed': seed, 'Số lần huấn luyện lại (15–49)': len(rs),
         'Số lần trong test (35–49)': sum(35 <= t <= 49 for t in rs),
         'Độ trễ phản ứng (step)': (first_after[0] - DRIFT_STEP) if first_after else np.nan}
    for per, (a, b) in PERIODS.items():
        m = period(sc, a, b); r[f'PR-AUC {per}'] = m['pr_auc']; r[f'F1 {per}'] = m['f1']
    rows.append(r)
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step18_results.csv', index=False)
cols = ['Số lần huấn luyện lại (15–49)', 'Số lần trong test (35–49)', 'Độ trễ phản ứng (step)', 'PR-AUC Dev (20–34)',
        'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)', 'F1 Test (35–49)', 'F1 Test cuối (43–49)']
TAB = RES.groupby('Chính sách', sort=False)[cols].mean().loc[POLICIES]
display(TAB.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
COL = {'Mỗi step': '#2a78d6', 'Định kỳ 3': '#6250d6', 'Định kỳ 5': '#9b8fe8', 'ADWIN': '#eb6834', 'Page-Hinkley': '#d6336c',
       'CBPE': '#1baf7a', 'Không huấn luyện lại': '#c3c2b7'}
col = lambda p: COL[p.replace(BURST_SUFFIX, '')]
steps = range(20, 50)
for i, p in enumerate(POLICIES):
    vals = [np.mean([U.evaluate(y[STEP_IDX[t]], store[(p, s)][0][STEP_IDX[t]])['pr_auc'] for s in SEEDS]) for t in steps]
    ax[0].plot(list(steps), vals, marker='o', ms=2.5, lw=1.8 if p == 'Mỗi step' else 1.2, ls='--' if p.endswith(BURST_SUFFIX) else '-',
               color=col(p), label=p)
    rs = [t for t in store[(p, 0)][1] if t >= 20]
    ax[0].scatter(rs, [-0.06 - 0.025 * i] * len(rs), marker='|', s=40, color=col(p))
ax[0].axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0); ax[0].set_ylim(-0.32, 1.05); ax[0].grid(alpha=0.25)
ax[0].set_xlabel('Time step (vạch dưới trục: các lần huấn luyện lại của seed 0, mỗi hàng một chính sách)'); ax[0].set_ylabel('PR-AUC theo step')
ax[0].set_title('PR-AUC theo step của từng chính sách (nét đứt = "+ dồn 5")', loc='left')
ax[0].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.16), ncol=4)
for p in POLICIES:
    xy = (TAB.loc[p, 'Số lần huấn luyện lại (15–49)'], TAB.loc[p, 'PR-AUC Test cuối (43–49)'])
    ax[1].scatter(*xy, s=70, color=col(p), marker='D' if p.endswith(BURST_SUFFIX) else 'o', zorder=3)
    right = xy[0] >= 25                                             # nhãn ở mép phải: viết sang trái để không tràn / đè nhau
    ax[1].annotate(p, xy, fontsize=8, xytext=(-6, -12 if p == 'Mỗi step' else 4) if right else (5, 3), textcoords='offset points',
                   ha='right' if right else 'left')
ax[1].set_xlabel('Số lần huấn luyện lại (step 15–49)'); ax[1].set_ylabel('PR-AUC sau drift (43–49)')
ax[1].set_title('Chi phí ↔ hiệu năng sau drift', loc='left'); ax[1].grid(alpha=0.25)
plt.tight_layout(); plt.savefig(OUT / 'fig30_retrain_triggers.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step18_summary_table.csv')
(OUT / 'step18_summary.json').write_text(json.dumps({
    'policies': {p: {c: (None if pd.isna(TAB.loc[p, c]) else round(float(TAB.loc[p, c]), 4)) for c in cols} for p in POLICIES},
    'retrain_steps_seed0': {p: [int(t) for t in store[(p, 0)][1]] for p in POLICIES}}, ensure_ascii=False, indent=1))
print('Đã lưu step18_results.csv, step18_summary_table.csv, step18_summary.json, fig30')

# %% [markdown]
# ### Đọc kết quả 18 (lần chạy đầy đủ, 5 seed)
# | Chính sách | Số lần huấn luyện lại | Độ trễ phản ứng | PR-AUC dev | PR-AUC sau drift |
# |---|---|---|---|---|
# | Mỗi step | 35 | 0 | 0,98 | **0,71** |
# | Định kỳ 3 | 12 | 2 | 0,98 | 0,51 |
# | Định kỳ 5 | 7 | 2 | 0,95 | 0,32 |
# | ADWIN | 6 | 5,8 | 0,95 | 0,42 |
# | Page-Hinkley | 8 | 0 | 0,97 | 0,55 |
# | CBPE | 2,8 | 0 | 0,78 | 0,43 |
# | ADWIN + dồn 5 | 19,2 | (0)* | 0,98 | 0,55 |
# | Page-Hinkley + dồn 5 | 24,4 | 0 | 0,98 | **0,71** |
# | CBPE + dồn 5 | 9,4 | 0,2 | 0,78 | 0,63 |
# | Không huấn luyện lại | 1 | – | 0,78 | 0,03 |
#
# \* Trùng hợp: đợt dồn bắt đầu từ lần báo động ở step 35 hoặc 38 tình cờ kéo dài tới đúng step 43, không phải phản ứng với drift.
#
# **1. Huấn luyện lại mỗi step vẫn tốt nhất; mọi cách tiết kiệm đều trả giá sau drift.** Định kỳ 3 (một phần ba số lần) mất 0,20 PR-AUC sau drift
# (0,71 → 0,51), định kỳ 5 còn 0,32. Khớp với nhận xét trong tài liệu: khi drift đột ngột và nhãn đến đều, huấn luyện lại thường xuyên khó bị đánh bại.
# Trên Elliptic++, mỗi lần huấn luyện lại XGB chỉ mất vài giây, nên **mỗi step là lựa chọn mặc định hợp lý**; các chính sách tiết kiệm chỉ đáng cân nhắc
# khi chi phí kiểm định và triển khai lại lớn.
#
# **2. Chọn tín hiệu quan trọng hơn chọn thuật toán phát hiện.** Page-Hinkley trên **log-loss** báo động đúng step 43 ở cả 5 seed. ADWIN trên **lỗi 0/1**
# chỉ báo ở step 48–49 (trễ 5–6 step). Lý do: ở step 43–47 illicit chỉ chiếm khoảng 0,3–2,6% giao dịch, nên bỏ sót gần hết chúng chỉ làm tỉ lệ lỗi 0/1
# nhích lên chút ít; log-loss thì phạt rất nặng các ca "tự tin mà sai" (bước 14: margin trung bình của illicit sau drift là −6,4).
#
# **3. Một lần huấn luyện lại lúc phát hiện là không đủ.** Page-Hinkley báo đúng lúc nhưng chỉ đạt 0,55, vì mô hình huấn luyện lại ở step 43 chưa có nhãn
# nào của kiểu gian lận mới; nhãn đó đến dần ở các step sau. Thêm đợt "dồn 5" sau báo động thì Page-Hinkley đạt đúng 0,71 như huấn luyện mỗi step, với
# ít hơn khoảng 30% số lần (24,4 so với 35), phần tiết kiệm chủ yếu nằm ở giai đoạn ổn định. *(Biến thể "dồn 5" là phân tích sau, xem phần thiết kế.)*
#
# **4. CBPE (không cần nhãn) bắt drift đột ngột ngay lập tức nhưng bỏ qua thay đổi từ từ.** Nó chỉ huấn luyện lại 2,8 lần; mô hình huấn luyện ở step 15 được
# dùng tới step 33, 36 hoặc tận step 43 tùy seed, nên PR-AUC dev chỉ 0,78 và trước drift 0,90 (so với 0,94). CBPE + dồn 5 hiệu quả nhất về chi phí sau drift (9,4 lần, PR-AUC 0,63,
# hơn định kỳ 3 với 12 lần), nhưng phải trả giá ở giai đoạn ổn định.
#
# **Gợi ý (chưa chạy):** kết hợp huấn luyện lại định kỳ để theo kịp thay đổi từ từ, với một đợt cập nhật dồn khi bộ phát hiện dựa trên log-loss hoặc CBPE báo
# động để phản ứng với drift đột ngột.
