# -*- coding: utf-8 -*-
"""Bước 12 — Hiệu chỉnh label shift bằng EM và giám sát hiệu năng không cần nhãn

Bước bổ sung, hiện thực hai hướng ở Chương 5 của báo cáo. Chạy từ bất kỳ đâu:
``python steps/s12_label_shift_monitoring.py`` (cần đã chạy bước 6). Đầu ra ghi vào ``outputs/``.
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
# # Bước 12 — Hiệu chỉnh label shift bằng EM và giám sát hiệu năng không cần nhãn
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ (mô hình dạng bảng)
#
# Bước 1 và 5 cho thấy test có hai loại thay đổi chồng lên nhau: **label shift** (tỉ lệ illicit giảm từ khoảng 11% ở train xuống
# 2,6% ở test cuối) và **concept drift** (từ step 43, illicit trông giống licit). Bước 6 và 9 cho thấy ngưỡng chọn trên dev bị lệch, và
# ngưỡng cuộn thất bại vì hai loại thay đổi kéo ngưỡng theo hai chiều ngược nhau. Bước này thử hai ý tưởng từ tài liệu, đều **không cần nhãn
# của step đang dự đoán**:
#
# 1. **Ước lượng tỉ lệ illicit của từng step bằng EM** (Saerens, Latinne & Decaestecker 2002) rồi chỉnh xác suất theo công thức Bayes.
#    Alexandari, Kundaje & Shrikumar (ICML 2020, kho `kundajelab/labelshiftexperiments`) cho thấy EM kèm hiệu chỉnh xác suất kiểu
#    "bias-corrected calibration" khó bị vượt qua. Với hai lớp, cách hiệu chỉnh đó chính là Platt scaling trên logit của điểm số.
# 2. **Ước lượng hiệu năng khi chưa có nhãn** theo ý tưởng CBPE (Confidence-Based Performance Estimation) của thư viện NannyML: nếu xác suất
#    đúng, kỳ vọng số TP, FP, FN tính được trực tiếp từ xác suất. Câu hỏi: cách này có báo động được cú drift ở step 43 không?
#
# **Giả định quan trọng:** cả hai cách chỉ đúng dưới label shift thuần, tức P(đặc trưng | nhãn) không đổi. Bước 5 đã cho thấy giả định
# này **bị vi phạm** từ step 43, nên mục tiêu ở đây là đo xem vi phạm đó làm hai cách hỏng tới mức nào, không phải chứng minh chúng hiệu quả.
#
# **Quy tắc chọn đặt trước (như bước 6):** chỉ dùng EM cho công thức nếu F1 leave-one-fold-out trên dev tăng ≥ 0,005 so với chỉ hiệu chỉnh.
# Biến thể "prior thật" dùng nhãn của chính step đó, chỉ là mức trần tham chiếu, không bao giờ được chọn.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, pickle, warnings
warnings.filterwarnings('ignore')
pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy()
FOLDS = list(SPL['folds'])
SPLITS = {**{k: (v['train'], v['val']) for k, v in SPL['folds'].items()}, 'final': (SPL['final']['train'], SPL['final']['test'])}
IDX = {sp: np.where(U.tabular_mask(nodes, te))[0] for sp, (tr, te) in SPLITS.items()}
SEEDS = U.seeds(5); MIN_GAIN = 0.005
PERIODS = {'Toàn bộ (35–49)': (35, 49), 'Trước drift (35–42)': (35, 42), 'Sau drift (43–49)': (43, 49)}

c6, IDX6 = pickle.load(open(OUT / 'step6_cache.pkl', 'rb'))
assert all((IDX[sp] == IDX6[sp]).all() for sp in SPLITS)
REC = U.load_recipes(OUT)
MODELS = ['XGB', 'RF']
print('Công thức từ bước 6:', {m: (REC[m]['technique'], REC[m]['threshold_method']) for m in MODELS})

def score(m, sp, seed):
    return U.recipe_scores(m, sp, seed, REC, c6, None)

# %% [markdown]
# ## 12.1 Quy trình
# Với mỗi mô hình (công thức bước 6) và mỗi seed:
#
# 1. **Hiệu chỉnh** trên val của các fold dùng để học: Platt scaling q = sigmoid(a·logit(s) + b). Với XGB + SMOTE bước này bắt buộc, vì SMOTE
#    huấn luyện ở tỉ lệ 1:1 nên điểm số thô không phải xác suất. Tỉ lệ nguồn π_s = trung bình q trên chính các tập val đó.
# 2. Ngưỡng **chọn trên xác suất đã hiệu chỉnh** (F1 cao nhất trên các tập val đó).
# 3. Với từng step t của tập đích, chạy **EM trên xác suất của riêng step t** để ước lượng π_t, rồi chỉnh xác suất từ π_s sang π_t.
#    Chỉ dùng đặc trưng (qua điểm số) của step t, đúng như khi vận hành: cả step đến cùng lúc, chưa có nhãn.
#
# So sánh 4 cách ra quyết định ở **cùng ngưỡng** bước 2 (trừ dòng đầu giữ ngưỡng của bước 6):
#
# | Cách | Dùng nhãn của step t? |
# |---|---|
# | Công thức bước 6 (điểm thô, ngưỡng bước 6) | Không |
# | Hiệu chỉnh Platt | Không |
# | Hiệu chỉnh + EM | Không |
# | Hiệu chỉnh + prior thật (tham chiếu) | **Có**, chỉ để biết mức trần |
#
# Trên dev dùng leave-one-fold-out: hiệu chỉnh trên val của 2 fold, áp lên fold còn lại. Trên test: hiệu chỉnh trên val của cả 3 fold rồi áp lên
# dự đoán của mô hình huấn luyện 1–34. Mô hình trên test khác các mô hình fold nên hiệu chỉnh chỉ gần đúng; đây là một giới hạn.

# %%
V = ['Công thức bước 6', 'Hiệu chỉnh Platt', 'Hiệu chỉnh + EM', 'Hiệu chỉnh + prior thật (tham chiếu)']

def adapt(m, seed, calib_folds, target):
    ys = [y[IDX[f]] for f in calib_folds]; ss = [score(m, f, seed) for f in calib_folds]
    cal = U.platt_fit(np.concatenate(ys), np.concatenate(ss))
    qd = cal(np.concatenate(ss)); pi_s = float(qd.mean())
    thr_q = U.f1_opt_threshold(np.concatenate(ys), qd)
    thr_raw = U.choose_threshold(REC[m]['threshold_method'], ys, ss)
    idx = IDX[target]; s = score(m, target, seed); q = cal(s); yt, stt = y[idx], st[idx]
    post_em, post_or, rows = np.empty_like(q), np.empty_like(q), []
    for t in np.unique(stt):
        k = stt == t
        pi_em, post_em[k] = U.em_prior(q[k], pi_s)
        post_or[k] = U.adjust_prior(q[k], pi_s, yt[k].mean())
        rows.append({'step': int(t), 'n': int(k.sum()), 'illicit': int(yt[k].sum()), 'pi_true': yt[k].mean(),
                     'pi_cc': (q[k] >= thr_q).mean(), 'pi_pcc': q[k].mean(), 'pi_em': pi_em})
    probs = {V[1]: q, V[2]: post_em, V[3]: post_or}
    preds = {V[0]: s >= thr_raw, **{v: p >= thr_q for v, p in probs.items()}}
    return pd.DataFrame(rows), preds, probs, thr_q, pi_s

RUNS = {}
for m in MODELS:
    for seed in SEEDS:
        for hold in FOLDS:
            RUNS[(m, seed, hold)] = adapt(m, seed, [f for f in FOLDS if f != hold], hold)
        RUNS[(m, seed, 'final')] = adapt(m, seed, FOLDS, 'final')
print('Ngưỡng trên xác suất đã hiệu chỉnh (TB seed):', {m: round(np.mean([RUNS[(m, s, 'final')][3] for s in SEEDS]), 3) for m in MODELS},
      '| π nguồn:', {m: round(np.mean([RUNS[(m, s, 'final')][4] for s in SEEDS]), 3) for m in MODELS})

# %% [markdown]
# ## 12.2 EM ước lượng tỉ lệ illicit tốt tới đâu?
# Ba cách ước lượng π_t không dùng nhãn: **CC** (đếm tỉ lệ bị cảnh báo), **PCC** (trung bình xác suất đã hiệu chỉnh) và **EM**.
# Sai số tính bằng sai số tuyệt đối trung bình (MAE, điểm phần trăm) qua các step.

# %%
prior = pd.concat([RUNS[k][0].assign(model=k[0], seed=k[1], split=k[2]) for k in RUNS], ignore_index=True)
prior['giai đoạn'] = np.select([prior.split != 'final', prior.step <= 42], ['Dev (20–34, LOFO)', 'Trước drift (35–42)'], 'Sau drift (43–49)')
for c in ['cc', 'pcc', 'em']:
    prior[f'err_{c}'] = (prior[f'pi_{c}'] - prior.pi_true).abs() * 100
prior_tab = prior.groupby(['model', 'giai đoạn'], sort=False).agg(**{
    '% illicit thật (TB step)': ('pi_true', lambda s: 100 * s.mean()), 'EM ước lượng': ('pi_em', lambda s: 100 * s.mean()),
    'MAE CC': ('err_cc', 'mean'), 'MAE PCC': ('err_pcc', 'mean'), 'MAE EM': ('err_em', 'mean')})
display(prior_tab.round(2))
prior.to_csv(OUT / 'step12_prior_by_step.csv', index=False)

# %%
P = prior[prior.model == 'XGB'].groupby('step')[['pi_true', 'pi_em', 'pi_pcc']].mean() * 100
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(P.index, P.pi_true, color='#eb6834', alpha=0.35, width=0.75, label='% illicit thật')
ax.plot(P.index, P.pi_em, color='#6250d6', lw=2.2, marker='o', ms=4, label='EM (không dùng nhãn)')
ax.plot(P.index, P.pi_pcc, color='#2a78d6', lw=1.4, ls='--', marker='s', ms=3, label='PCC (trung bình xác suất)')
ax.axvspan(34.5, 49.5, color='#f0efec', lw=0, zorder=0); ax.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.3, lw=0, zorder=0)
ax.text(27, ax.get_ylim()[1] * 0.95, 'dev (LOFO)', ha='center', fontsize=9, color='#52514e')
ax.text(46, ax.get_ylim()[1] * 0.95, 'test cuối', ha='center', fontsize=9, color='#52514e')
ax.set_xlabel('Time step'); ax.set_ylabel('% illicit'); ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False, loc='upper left')
ax.set_title('XGB: tỉ lệ illicit thật và ước lượng không cần nhãn theo step', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig22_label_shift_prior.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Cách đọc:** trên dev và trước drift, nếu EM bám sát cột cam thì giả định label shift gần đúng. Sau step 42, illicit mới trông giống licit nên
# mô hình cho chúng xác suất thấp, và EM **đánh giá thấp** tỉ lệ illicit. Mọi thứ dựa trên π̂, kể cả ngưỡng và hiệu năng ước lượng, bị kéo theo.
#
# Ở lần chạy kiểm tra (chế độ nhanh, 1 seed), với XGB: trước drift EM tốt nhất (MAE khoảng 1,1 điểm %, bám được cả step 36 chỉ có 2% illicit);
# trên dev EM lại kém CC (khoảng 4,0 so với 1,5 điểm %); sau drift **EM hội tụ về 0** ở cả 7 step, trong khi tỉ lệ thật là 0,3–11,8%
# (step 49: 11,8%). EM khuếch đại sai lệch: khi gần như mọi giao dịch có q nhỏ, mỗi vòng lặp lại hạ π̂ thêm. Với RF, hiệu chỉnh Platt
# trên điểm số thô của rừng cây kém hơn, nên EM sai lệch cả trên dev.

# %% [markdown]
# ## 12.3 Chỉnh xác suất theo π̂ có cải thiện quyết định không?

# %%
MET = ['precision', 'recall', 'f1', 'mcc']
def pooled(m, seed, sp, v, a=None, b=None):
    idx = IDX[sp]; k = np.ones(len(idx), bool) if a is None else (st[idx] >= a) & (st[idx] <= b)
    return U.evaluate(y[idx][k], RUNS[(m, seed, sp)][1][v][k].astype(float), 0.5)

rows = []
for m in MODELS:
    for seed in SEEDS:
        for v in V:
            dev = {c: np.mean([pooled(m, seed, f, v)[c] for f in FOLDS]) for c in MET}
            rows.append({'model': m, 'seed': seed, 'Cách': v, 'giai đoạn': 'Dev (LOFO, TB 3 fold)', **dev})
            for per, (a, b) in PERIODS.items():
                rows.append({'model': m, 'seed': seed, 'Cách': v, 'giai đoạn': per, **{c: pooled(m, seed, 'final', v, a, b)[c] for c in MET}})
RES = pd.DataFrame(rows); RES.to_csv(OUT / 'step12_results.csv', index=False)
tab = RES.groupby(['model', 'Cách', 'giai đoạn'], sort=False)[['precision', 'recall', 'f1']].mean().unstack('giai đoạn')
order = ['Dev (LOFO, TB 3 fold)'] + list(PERIODS)
tab = tab.reorder_levels([1, 0], axis=1)[[(p, c) for p in order for c in ['precision', 'recall', 'f1']]]
display(tab.round(3))

ADOPT = {}
for m in MODELS:
    d = RES[(RES.model == m) & (RES['giai đoạn'] == 'Dev (LOFO, TB 3 fold)')].groupby('Cách').f1.mean()
    ADOPT[m] = bool(d[V[2]] - d[V[1]] >= MIN_GAIN)
    print(f"{m}: F1 dev — Platt {d[V[1]]:.4f} · EM {d[V[2]]:.4f} (Δ {d[V[2]] - d[V[1]]:+.4f}) · prior thật {d[V[3]]:.4f} → dùng EM? {ADOPT[m]}")

# %% [markdown]
# **Cách đọc:** khoảng cách giữa "Hiệu chỉnh Platt" và "prior thật" là phần lợi **tối đa** mà việc biết đúng tỉ lệ illicit có thể mang lại;
# EM nằm ở đâu trong khoảng đó cho biết nó lấy lại được bao nhiêu. Chỉnh prior không đổi thứ tự điểm số trong một step, nên PR-AUC theo step
# không đổi; nó chỉ dời ngưỡng hiệu dụng, giúp precision ở các step ít gian lận. Nếu ở giai đoạn sau drift ngay cả "prior thật" cũng không cứu
# được F1, thì lỗi nằm ở concept drift (thứ hạng sai), không phải ở ngưỡng — khớp với kết luận của bước 9: chỉ cập nhật mô hình bằng nhãn mới
# mới có tác dụng.
#
# Ở lần chạy kiểm tra (chế độ nhanh): trên dev, EM làm F1 của XGB **giảm** khoảng 0,019 (RF giảm mạnh hơn), nên theo quy tắc đặt trước EM
# **không được chọn**. Trên test, EM lại tăng F1 toàn bộ của XGB từ khoảng 0,817 lên 0,827 nhờ precision trước drift (0,964 → 0,983). Chọn EM
# vì con số này là nhìn đáp án; báo cáo nên ghi đây là kết quả trái chiều giữa dev và test. Sau drift, mọi cách (kể cả "prior thật") đều có
# F1 dưới 0,04: chỉnh ngưỡng không cứu được thứ hạng đã sai.

# %% [markdown]
# ## 12.4 Giám sát hiệu năng không cần nhãn (kiểu CBPE)
# Thiết lập chuẩn của CBPE: xác suất hiệu chỉnh trên dữ liệu tham chiếu (val của 3 fold), giám sát quy tắc "Hiệu chỉnh Platt" ở ngưỡng đang dùng.
# Không dùng xác suất đã chỉnh theo EM: mục 12.2 cho thấy sau drift π̂ của EM rơi về gần 0, nên quy tắc theo EM gần như không cảnh báo gì và
# cả F1 thật lẫn F1 ước lượng đều bằng 0 một cách tầm thường. Ước lượng: TP ≈ tổng q của các dòng bị cảnh báo, FP ≈ tổng (1 − q) của chúng,
# FN ≈ tổng q của các dòng còn lại. Một hệ thống giám sát hữu ích phải cho **F1 ước lượng giảm khi F1 thật giảm**.

# %%
RELIABLE = [t for t in range(20, 50) if y[U.tabular_mask(nodes, (t, t))].sum() >= 10]
MON_V = V[1]   # giám sát quy tắc chỉ hiệu chỉnh: quy tắc theo EM không được chọn ở 12.3 và gần như không cảnh báo gì sau drift
rows = []
for m in MODELS:
    for seed in SEEDS:
        for sp in FOLDS + ['final']:
            prior_df, preds, probs, thr_q, _ = RUNS[(m, seed, sp)]
            idx = IDX[sp]
            for t in np.unique(st[idx]):
                k = st[idx] == t
                est = U.expected_metrics(probs[MON_V][k], thr_q)
                real = U.evaluate(y[idx][k], preds[MON_V][k].astype(float), 0.5)
                rows.append({'model': m, 'seed': seed, 'step': int(t), 'F1 ước lượng': est['f1'], 'F1 thật': real['f1'],
                             'Precision ước lượng': est['precision'], 'Precision thật': real['precision']})
MON = pd.DataFrame(rows)
MON['giai đoạn'] = np.select([MON.step <= 34, MON.step <= 42], ['Dev (20–34)', 'Trước drift (35–42)'], 'Sau drift (43–49)')
MON.to_csv(OUT / 'step12_monitoring_by_step.csv', index=False)
mon = MON[MON.step.isin(RELIABLE)].groupby(['model', 'giai đoạn'], sort=False)[['F1 ước lượng', 'F1 thật']].mean()
mon['Chênh (ước lượng − thật)'] = mon['F1 ước lượng'] - mon['F1 thật']
display(mon.round(3))

# Quy tắc báo động đơn giản: F1 ước lượng của step thấp hơn mức trung bình trên dev quá 0,2
ALARM = {}
for m in MODELS:
    g = MON[(MON.model == m) & MON.step.isin(RELIABLE)].groupby('step')[['F1 ước lượng', 'F1 thật']].mean()
    base_est, base_real = g.loc[g.index <= 34, 'F1 ước lượng'].mean(), g.loc[g.index <= 34, 'F1 thật'].mean()
    late = g[g.index >= 43]
    ALARM[m] = {'step sau drift (đủ tin cậy)': [int(t) for t in late.index],
                'F1 thật giảm > 0,2 so với dev': [int(t) for t in late.index[late['F1 thật'] < base_real - 0.2]],
                'CBPE báo động (F1 ước lượng giảm > 0,2)': [int(t) for t in late.index[late['F1 ước lượng'] < base_est - 0.2]],
                'tương quan ước lượng–thật (mọi step đủ tin cậy)': round(float(g['F1 ước lượng'].corr(g['F1 thật'])), 3)}
display(pd.DataFrame(ALARM).T)

# %%
fig, axes = plt.subplots(len(MODELS), 1, figsize=(11, 3.2 * len(MODELS)), sharex=True)
for ax, m in zip(np.atleast_1d(axes), MODELS):
    g = MON[MON.model == m].groupby('step')[['F1 ước lượng', 'F1 thật']].mean()
    ax.plot(g.index, g['F1 thật'], color='#eb6834', lw=2.2, marker='o', ms=4, label='F1 thật (cần nhãn)')
    ax.plot(g.index, g['F1 ước lượng'], color='#2a78d6', lw=2, ls='--', marker='s', ms=3.5, label='F1 ước lượng không cần nhãn (CBPE)')
    ax.axvspan(34.5, 49.5, color='#f0efec', lw=0, zorder=0); ax.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.3, lw=0, zorder=0)
    for t in g.index:
        if t not in RELIABLE: ax.text(t, -0.02, '*', ha='center', va='top', fontsize=9, color='#52514e')
    ax.set_ylim(-0.08, 1.05); ax.set_ylabel('F1'); ax.grid(alpha=0.25)
    ax.set_title(f'{m} ({REC[m]["technique"]}): F1 thật và F1 ước lượng theo step · * = step dưới 10 GD illicit', loc='left')
np.atleast_1d(axes)[0].legend(frameon=False, loc='lower left', fontsize=9)
np.atleast_1d(axes)[-1].set_xlabel('Time step')
plt.tight_layout(); plt.savefig(OUT / 'fig23_cbpe_monitoring.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Cách đọc:** trước drift, hai đường càng sát nhau thì xác suất càng được hiệu chỉnh tốt và CBPE dùng được.
#
# Giả thuyết ban đầu là CBPE sẽ im lặng sau drift, vì mô hình "tự tin sai". Lần chạy kiểm tra (chế độ nhanh, 1 seed) **bác bỏ một phần giả thuyết
# đó**: F1 ước lượng của XGB cũng sụp (khoảng 0,12 so với F1 thật khoảng 0,03) và quy tắc báo động bắt được cả 5 step đủ tin cậy sau drift.
# Nhưng lý do báo động là **mô hình gần như ngừng cảnh báo** (rất ít giao dịch có q cao, nên recall ước lượng thấp), chứ CBPE không nhìn thấy
# các ca gian lận bị bỏ sót:
#
# - precision ước lượng vẫn khoảng 0,64–0,76 trong khi precision thật khoảng 0–0,25;
# - tỉ lệ illicit ước lượng (PCC 2–4%, EM 0%) thấp hơn hẳn thực tế ở step 48–49 (7,6% và 11,8%).
#
# Tức là tín hiệu không cần nhãn **không phân biệt được** "gian lận ít đi" (label shift, mô hình vẫn tốt) với "mô hình bỏ sót gian lận kiểu mới"
# (concept drift). Nó có thể dùng làm chuông báo sớm để ưu tiên gán nhãn, nhưng chẩn đoán vẫn cần nhãn, đúng như khuyến nghị "giám sát hiệu năng
# bằng nhãn" của báo cáo. Giám sát phân phối đặc trưng ở bước 5 thì hoàn toàn không báo động.

# %% [markdown]
# ## 12.5 Lưu kết quả

# %%
summary = {'recipes': {m: REC[m] for m in MODELS}, 'adopt_em_by_dev_rule': ADOPT, 'alarm': ALARM,
           'calibrated_threshold_mean': {m: float(np.mean([RUNS[(m, s, 'final')][3] for s in SEEDS])) for m in MODELS},
           'source_prior_mean': {m: float(np.mean([RUNS[(m, s, 'final')][4] for s in SEEDS])) for m in MODELS},
           'prior_mae_pp': {f'{m} · {p}': {c: round(float(prior_tab.loc[(m, p), c]), 3) for c in ['MAE CC', 'MAE PCC', 'MAE EM']}
                            for m, p in prior_tab.index}}
(OUT / 'step12_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print('Đã lưu step12_prior_by_step.csv, step12_results.csv, step12_monitoring_by_step.csv, step12_summary.json, fig22, fig23')

# %% [markdown]
# ## Tổng kết bước 12
#
# | Câu hỏi | Cách trả lời | Kết quả lần chạy kiểm tra (chế độ nhanh, cần xác nhận bằng chế độ đầy đủ) |
# |---|---|---|
# | Ước lượng được tỉ lệ illicit của step mới mà không cần nhãn? | EM trên xác suất đã hiệu chỉnh, so với CC và PCC (12.2, hình 22) | Có trước drift; sau drift EM sụp về 0 |
# | Chỉnh xác suất theo tỉ lệ ước lượng có tăng F1? | So với chỉ hiệu chỉnh và với mức trần "prior thật"; quy tắc đặt trước trên dev (12.3) | Không được chọn (dev giảm); test trước drift tăng nhẹ |
# | Giám sát hiệu năng không cần nhãn có phát hiện drift? | CBPE trên xác suất đã hiệu chỉnh, so với F1 thật theo step (12.4, hình 23) | Có báo động, nhưng không phân biệt được với label shift |
#
# Tài liệu: Saerens, Latinne & Decaestecker (2002), *Adjusting the outputs of a classifier to new a priori probabilities*, Neural Computation;
# Alexandari, Kundaje & Shrikumar (2020), *Maximum likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation*, ICML;
# Lipton, Wang & Smola (2018), *Detecting and correcting for label shift with black box predictors*, ICML; NannyML, thuật toán CBPE.
