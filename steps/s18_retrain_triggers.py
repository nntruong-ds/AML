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
# | **Định kỳ k + … dồn 5** (kết hợp) | Huấn luyện định kỳ mỗi k step, **và** dồn 5 step khi bộ phát hiện báo động | Như trên |
# | **Không huấn luyện lại** | Chỉ một lần ở step 15 (dữ liệu 1–14) | – |
#
# ADWIN và Page-Hinkley lấy từ thư viện ``river`` với **tham số mặc định** (đặt trước, không chỉnh). Khi một bộ phát hiện báo động, mô hình được huấn
# luyện lại trên mọi nhãn đang có và bộ phát hiện được khởi tạo lại. Mốc của CBPE là trung bình F1 ước lượng của 3 step đầu sau lần huấn luyện đầu tiên
# hoặc sau lần huấn luyện **do báo động** gần nhất; các lần huấn luyện định kỳ hay trong đợt dồn không đặt lại mốc.
#
# **Vì sao có biến thể "dồn 5" và "kết hợp" (phân tích sau, post-hoc):** lần chạy kiểm tra cho thấy bộ phát hiện báo động đúng step 43 nhưng **một** lần huấn
# luyện lại lúc đó gần như vô ích: mô hình mới vẫn chưa có nhãn nào của kiểu gian lận mới, nhãn đó chỉ đến dần ở các step sau. "Dồn 5" kiểm tra giả thuyết
# "sau khi phát hiện drift, phải cập nhật liên tục một thời gian". Lần chạy đầy đủ đầu tiên lại cho thấy CBPE bỏ qua thay đổi từ từ ở dev, nên các chính
# sách "kết hợp" thêm huấn luyện định kỳ (bắt thay đổi từ từ) bên cạnh đợt dồn khi báo động (bắt drift đột ngột). Cả hai nhóm được thêm sau khi xem kết
# quả, nên cần xác nhận trên dữ liệu khác.
#
# **Thước đo:** PR-AUC, F1 (ngưỡng 0,5) theo giai đoạn, **số lần huấn luyện lại**, và **độ trễ phản ứng**: số step từ 43 tới lần huấn luyện lại đầu tiên.
# Dev (20–34) không có cú drift đột ngột, nên không dùng để chọn chính sách; mọi chính sách được báo cáo trên cùng một bảng.
#
# **Tham khảo:** khảo sát của Gama và cộng sự (2014, *ACM Computing Surveys*) về concept drift; nhiều nghiên cứu thực nghiệm cho thấy huấn luyện lại
# định kỳ thường khó bị đánh bại khi drift đột ngột và nhãn đến đều đặn.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.text as mtext, json, pickle, time, warnings
from matplotlib.transforms import Bbox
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
BURST = 5
POLICY_CFG = {                                                     # every: chu kỳ huấn luyện lại; det: bộ phát hiện; burst: số step dồn sau báo động
    'Mỗi step': {'every': 1}, 'Định kỳ 3': {'every': 3}, 'Định kỳ 5': {'every': 5},
    'ADWIN': {'det': 'ADWIN'}, 'Page-Hinkley': {'det': 'Page-Hinkley'}, 'CBPE': {'det': 'CBPE'},
    'ADWIN + dồn 5': {'det': 'ADWIN', 'burst': BURST}, 'Page-Hinkley + dồn 5': {'det': 'Page-Hinkley', 'burst': BURST},
    'CBPE + dồn 5': {'det': 'CBPE', 'burst': BURST},
    'Định kỳ 5 + Page-Hinkley dồn 5': {'every': 5, 'det': 'Page-Hinkley', 'burst': BURST},
    'Định kỳ 5 + CBPE dồn 5': {'every': 5, 'det': 'CBPE', 'burst': BURST},
    'Định kỳ 3 + CBPE dồn 5': {'every': 3, 'det': 'CBPE', 'burst': BURST},
    'Không huấn luyện lại': {}}
POLICIES = list(POLICY_CFG)
KIND = {p: 'kết hợp' if 'every' in c and 'det' in c else 'dồn' if 'burst' in c else 'đơn' for p, c in POLICY_CFG.items()}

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
    cfg = POLICY_CFG[policy]; every, dname, burst = cfg.get('every'), cfg.get('det'), cfg.get('burst', 0)
    scores, retrain_steps = np.full(N, np.nan), []
    det = DETECTORS[dname]() if dname in DETECTORS else None
    model, est_hist, burst_left = None, [], 0
    for t in range(START, 50):
        h = t - DELAY                                               # step vừa có nhãn
        first = model is None
        need = first or (every is not None and (t - START) % every == 0)
        if burst_left > 0:                                          # đang trong đợt cập nhật dồn sau báo động
            need = True; burst_left -= 1
        if det is not None and not first and h >= START:
            ih = STEP_IDX[h]; p = np.clip(scores[ih], 1e-6, 1 - 1e-6)
            stream = ((p >= 0.5) != y[ih]).astype(float) if dname == 'ADWIN' else -(y[ih] * np.log(p) + (1 - y[ih]) * np.log(1 - p))
            fired = False
            for v in stream:
                det.update(float(v)); fired = fired or det.drift_detected
            if fired:
                need = True; det = DETECTORS[dname](); burst_left = burst
        if need:
            model = train(t, seed); retrain_steps.append(t)
            if first: est_hist = []
        s = model(STEP_IDX[t])
        if dname == 'CBPE':
            # Mốc = TB F1 ước lượng của 3 step đầu sau lần huấn luyện đầu tiên hoặc lần huấn luyện do báo động gần nhất.
            # Huấn luyện định kỳ hay trong đợt dồn không đặt lại mốc (nếu không, chu kỳ 3 sẽ không bao giờ đủ 3 step để có mốc).
            est = U.expected_metrics(s, 0.5)['f1']
            ref = np.nanmean(est_hist) if len(est_hist) >= 3 else None
            if ref is not None and est < ref - 0.2:                 # báo động: huấn luyện lại với nhãn tới t − 1 rồi chấm lại step t
                if not need:                                        # step này đã huấn luyện lại (định kỳ / dồn) thì mô hình đã mới nhất
                    model = train(t, seed); retrain_steps.append(t)
                    s = model(STEP_IDX[t]); est = U.expected_metrics(s, 0.5)['f1']
                est_hist = []; burst_left = burst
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
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={'width_ratios': [1.5, 1]})
COL = {'Mỗi step': '#2a78d6', 'Định kỳ 3': '#6250d6', 'Định kỳ 5': '#9b8fe8', 'ADWIN': '#eb6834', 'Page-Hinkley': '#d6336c',
       'CBPE': '#1baf7a', 'ADWIN + dồn 5': '#eb6834', 'Page-Hinkley + dồn 5': '#d6336c', 'CBPE + dồn 5': '#1baf7a',
       'Định kỳ 5 + Page-Hinkley dồn 5': '#8f1d4a', 'Định kỳ 5 + CBPE dồn 5': '#0b7a55', 'Định kỳ 3 + CBPE dồn 5': '#5c940d',
       'Không huấn luyện lại': '#c3c2b7'}
LS = {'đơn': '-', 'dồn': '--', 'kết hợp': '-.'}
MK = {'đơn': 'o', 'dồn': 'D', 'kết hợp': 's'}
steps = range(20, 50)
for i, p in enumerate(POLICIES):
    vals = [np.mean([U.evaluate(y[STEP_IDX[t]], store[(p, s)][0][STEP_IDX[t]])['pr_auc'] for s in SEEDS]) for t in steps]
    ax[0].plot(list(steps), vals, marker='o', ms=2.5, lw=1.8 if p == 'Mỗi step' else 1.2, ls=LS[KIND[p]], color=COL[p], label=p)
    rs = [t for t in store[(p, 0)][1] if t >= 20]
    ax[0].scatter(rs, [-0.06 - 0.025 * i] * len(rs), marker='|', s=36, color=COL[p])
ax[0].axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.25, lw=0); ax[0].set_ylim(-0.06 - 0.025 * len(POLICIES), 1.05); ax[0].grid(alpha=0.25)
ax[0].set_xlabel('Time step (vạch dưới trục: các lần huấn luyện lại của seed 0, mỗi hàng một chính sách)'); ax[0].set_ylabel('PR-AUC theo step')
ax[0].set_title('PR-AUC theo step (nét đứt = "+ dồn 5", gạch chấm = kết hợp)', loc='left')
ax[0].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.15), ncol=3)
PTS = {p: (TAB.loc[p, 'Số lần huấn luyện lại (15–49)'], TAB.loc[p, 'PR-AUC Test cuối (43–49)']) for p in POLICIES}
for p, xy in PTS.items():
    ax[1].scatter(*xy, s=60, color=COL[p], marker=MK[KIND[p]], zorder=3)
ax[1].set_xlim(-1, 38); ax[1].set_ylim(-0.02, max(v[1] for v in PTS.values()) + 0.1)
ax[1].set_xlabel('Số lần huấn luyện lại (step 15–49)'); ax[1].set_ylabel('PR-AUC sau drift (43–49)')
ax[1].set_title('Chi phí ↔ hiệu năng sau drift', loc='left'); ax[1].grid(alpha=0.25)
plt.tight_layout()
fig.canvas.draw(); rend = fig.canvas.get_renderer(); abox = ax[1].get_window_extent(rend)
placed = [Bbox.from_extents(*(ax[1].transData.transform(xy) - 6), *(ax[1].transData.transform(xy) + 6)) for xy in PTS.values()]   # tránh đè lên điểm
area = lambda a, b: max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
OFFSETS = [(7, 4), (7, -12), (-7, 4), (-7, -12)] + [(dx, dy) for dy in (18, -26, 32, -40, 46, -54) for dx in (10, -10, 34, -34)]
for p, xy in sorted(PTS.items(), key=lambda kv: -kv[1][1]):        # đặt lần lượt từ trên xuống; mỗi nhãn chọn vị trí ít đè nhất
    best = None
    for dx, dy in OFFSETS:
        txt = ax[1].annotate(p, xy, xytext=(dx, dy), textcoords='offset points', ha='left' if dx > 0 else 'right', fontsize=7.5,
                             color='#3a3936', arrowprops=dict(arrowstyle='-', color=COL[p], lw=0.7, shrinkA=0, shrinkB=4))
        txt.update_positions(rend); bb = mtext.Text.get_window_extent(txt, rend)   # chỉ hộp chữ, không tính đường dẫn
        inside = abox.x0 <= bb.x0 and bb.x1 <= abox.x1 and abox.y0 <= bb.y0 and bb.y1 <= abox.y1
        score = (0 if inside else 1e12) + sum(area(bb, o) for o in placed)
        if best is None or score < best[0]:
            if best is not None: best[1].remove()
            best = (score, txt, bb)
        else:
            txt.remove()
        if score == 0: break
    placed.append(best[2])
plt.savefig(OUT / 'fig30_retrain_triggers.png', bbox_inches='tight'); plt.close('all')

TAB.to_csv(OUT / 'step18_summary_table.csv')
(OUT / 'step18_summary.json').write_text(json.dumps({
    'policies': {p: {c: (None if pd.isna(TAB.loc[p, c]) else round(float(TAB.loc[p, c]), 4)) for c in cols} for p in POLICIES},
    'retrain_steps_seed0': {p: [int(t) for t in store[(p, 0)][1]] for p in POLICIES}}, ensure_ascii=False, indent=1))
print('Đã lưu step18_results.csv, step18_summary_table.csv, step18_summary.json, fig30')

# %% [markdown]
# ### Đọc kết quả 18 (lần chạy đầy đủ, 5 seed)
# | Chính sách | Số lần huấn luyện lại | Độ trễ phản ứng | PR-AUC dev | PR-AUC trước drift | PR-AUC sau drift |
# |---|---|---|---|---|---|
# | Mỗi step | 35 | 0 | 0,98 | 0,94 | **0,71** |
# | Định kỳ 3 | 12 | 2 | 0,98 | 0,94 | 0,51 |
# | Định kỳ 5 | 7 | 2 | 0,95 | 0,93 | 0,32 |
# | ADWIN | 6 | 5,8 | 0,95 | 0,93 | 0,42 |
# | Page-Hinkley | 8 | 0 | 0,97 | 0,93 | 0,55 |
# | CBPE | 2,8 | 0 | 0,78 | 0,90 | 0,43 |
# | ADWIN + dồn 5 | 19,2 | (0)* | 0,98 | 0,94 | 0,55 |
# | Page-Hinkley + dồn 5 | 24,4 | 0 | 0,98 | 0,94 | **0,71** |
# | CBPE + dồn 5 | 9,6 | 0 | 0,78 | 0,90 | 0,63 |
# | Định kỳ 5 + Page-Hinkley dồn 5 | 24 | 0 | 0,98 | 0,94 | **0,71** |
# | Định kỳ 5 + CBPE dồn 5 | 12,2 | 0 | 0,95 | 0,93 | 0,63 |
# | **Định kỳ 3 + CBPE dồn 5** | **16,2** | 0 | **0,98** | **0,94** | **0,63** |
# | Không huấn luyện lại | 1 | – | 0,78 | 0,88 | 0,03 |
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
# ít hơn khoảng 30% số lần (24,4 so với 35), phần tiết kiệm chủ yếu nằm ở giai đoạn ổn định.
#
# **4. CBPE (không cần nhãn) đứng một mình bắt drift đột ngột ngay lập tức nhưng bỏ qua thay đổi từ từ.** Nó chỉ huấn luyện lại 2,8 lần; mô hình huấn luyện
# ở step 15 được dùng tới step 33, 36 hoặc tận step 43 tùy seed, nên PR-AUC dev chỉ 0,78 và trước drift 0,90 (so với 0,94). CBPE + dồn 5 đạt 0,63 sau drift
# với 9,6 lần, nhưng vẫn trả giá ở giai đoạn ổn định.
#
# **5. Kết hợp định kỳ với CBPE dồn 5 giữ được cả hai giai đoạn.** "Định kỳ 3 + CBPE dồn 5" dùng 16,2 lần huấn luyện (46% của mỗi step):
# - ở giai đoạn ổn định **ngang mỗi step** (PR-AUC dev 0,98, trước drift 0,94), vì huấn luyện định kỳ giữ mô hình đủ mới;
# - sau drift đạt **0,63**, hơn định kỳ 3 thêm 0,13 chỉ với khoảng 4 lần huấn luyện nữa, bằng 89% của mỗi step (0,71) với chưa tới một nửa số lần;
# - CBPE **không báo nhầm lần nào** trước step 43 (mô hình được làm mới đều nên F1 ước lượng không tụt) và **báo đúng step 43 ở cả 5 seed**, mà không cần nhãn.
#
# "Định kỳ 5 + CBPE dồn 5" (12,2 lần, ngang định kỳ 3) cũng đạt 0,63 sau drift, nhưng đổi lại PR-AUC dev chỉ 0,95. "Định kỳ 5 + Page-Hinkley dồn 5" bằng mỗi
# step ở mọi giai đoạn (0,98; 0,94; 0,71) với 24 lần (ít hơn 31%), nhưng Page-Hinkley báo động nhiều lần ở dev nên phần tiết kiệm có hạn.
#
# **Khuyến nghị:** mặc định huấn luyện lại mỗi step. Nếu chi phí mỗi lần huấn luyện lại đáng kể, "Định kỳ 3 + CBPE dồn 5" là điểm cân bằng tốt nhất trong các
# chính sách đã thử: phát hiện drift không cần nhãn, không báo nhầm, giữ hiệu năng lúc ổn định và lấy lại phần lớn hiệu năng sau drift. Lưu ý: các biến thể
# "dồn 5" và "kết hợp" được thêm sau khi xem kết quả, và Elliptic++ chỉ có một cú drift đột ngột, nên cần kiểm chứng trên dữ liệu khác.
