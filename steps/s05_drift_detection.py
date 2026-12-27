# -*- coding: utf-8 -*-
"""Bước 5 — Phát hiện drift

Chuyển từ notebook gốc của dự án. Chạy từ bất kỳ đâu: ``python steps/s05_drift_detection.py``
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
# # Bước 5 — Phát hiện drift
# **Dự án:** Phát hiện gian lận Bitcoin trên Elliptic++ kết hợp mô hình đồ thị (ADGNN)
#
# Bước 4 cho thấy RF hoạt động tốt ở step 35–42 (F1 khoảng 0,91) nhưng **sụp đổ ở step 43–49** (F1 khoảng 0,03). Bước này tìm nguyên nhân bằng cách tách ba loại drift:
#
# | Loại drift | Câu hỏi | Cần nhãn? | Cách đo |
# |---|---|---|---|
# | **Covariate drift** | Phân phối feature P(x) có đổi không? | Không | PSI, domain classifier |
# | **Label shift** | Tỉ lệ gian lận P(y) có đổi không? | Có | Tỉ lệ illicit theo step |
# | **Concept drift** | Quan hệ feature → nhãn P(y\|x) có đổi không? | Có | So sánh illicit cũ và mới; láng giềng gần nhất |
#
# **Lưu ý về rò rỉ:**
#
# - Phần **không cần nhãn** dùng feature của test. Điều này hợp lệ: hệ thống thực tế luôn thấy feature của giao dịch mới trước khi biết nhãn, nên đây là việc giám sát bình thường.
# - Phần **có nhãn** dùng nhãn của test **chỉ để phân tích, giải thích kết quả**. Không quyết định mô hình nào ở giao thức tĩnh được dựa trên phần này. Bước 7 (chọn đặc trưng bền vững) sẽ tính lại độ ổn định **chỉ trên train/val**.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
pd.set_option('display.width', 200)
OUT = U.OUT; OUT.mkdir(parents=True, exist_ok=True)
COL = {'licit': '#2a78d6', 'illicit': '#eb6834', 'unknown': '#c3c2b7', 'late': '#6250d6'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

nodes, X, edges, step_ptr, groups = U.load_processed()
SPL = U.load_splits(); y = nodes.y.to_numpy(); st = nodes.step.to_numpy(); tab = nodes.in_tabular.to_numpy()
pp = U.Preprocessor(groups).fit(X[st <= 34])           # tham số như giao thức tĩnh (train 1–34)
Z = pp.transform(X).drop(columns='aug_missing')
TR, EARLY, LATE = tab & (st <= 34), tab & (st >= 35) & (st <= 42), tab & (st >= 43)
rng = np.random.default_rng(0)
print(Z.shape)

# %% [markdown]
# ## 5.1 Phát hiện phụ: một số feature đóng vai trò "đồng hồ"
# Trước khi đo drift, cần kiểm tra xem có feature nào **gần như chỉ phản ánh thời gian** không. Nếu có, chúng sẽ làm mọi phép đo drift bão hoà, và có thể khiến mô hình học "giờ nào thì gian lận" thay vì "giao dịch nào gian lận".
#
# Cách đo: **eta²**, tỉ lệ phương sai của feature được giải thích bởi time step. eta² gần 1 nghĩa là chỉ cần biết step là đoán được giá trị feature.

# %%
step_mean = Z.assign(step=st).groupby('step').transform('mean')
eta2 = (1 - (Z - step_mean[Z.columns]).var() / Z.var()).sort_values(ascending=False)
TIME_PROXY = list(eta2[eta2 > 0.5].index)
print(f'Feature có eta² > 0.5 (gần như là "đồng hồ"): {len(TIME_PROXY)}')
display(eta2.head(10).round(3).to_frame('eta² (phần phương sai do step)'))

rf_imp = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0).fit(Z.values[TR], y[TR])
imp = pd.Series(rf_imp.feature_importances_, index=Z.columns).sort_values(ascending=False)
rank = imp.rank(ascending=False).astype(int)
print('Thứ hạng importance trong RF của các feature "đồng hồ":', {c: int(rank[c]) for c in TIME_PROXY}, f'/ {len(imp)}')

# %% [markdown]
# **Đọc kết quả:**
#
# - Có **6 feature aggregate có eta² > 0,5**. Riêng Aggregate 7, 8, 10 có eta² khoảng 0,97–0,99: gần như mang thông tin "đây là step nào". Chúng giống một biến thời gian trá hình, dù ta đã bỏ `Time step` ở bước 0.
# - **RF hầu như không dựa vào chúng** (thứ hạng importance thấp). Vì vậy đây không phải nguyên nhân khiến RF sụp ở cuối kỳ.
# - Đề xuất cho **bước 7**: thử bỏ 6 feature này và xem kết quả trên val có thay đổi không. Về nguyên tắc, mô hình không nên dựa vào biến thời gian khi dự đoán tương lai.
# - Ở các phép đo drift bên dưới, **loại 6 feature này ra**. Nếu giữ lại, domain classifier phân biệt mọi step với AUC = 1,0, nên phép đo không còn ý nghĩa.

# %% [markdown]
# ## 5.2 Covariate drift: phân phối feature có thay đổi bất thường ở step 43–49 không?
# Với mỗi step t từ 10 đến 49, so sánh step t với **toàn bộ các step trước nó**:
#
# - **Domain classifier**: huấn luyện RF phân biệt "giao dịch của step t" với "giao dịch quá khứ". AUC = 0,5 nghĩa là không phân biệt được (không drift); AUC càng gần 1 thì drift càng mạnh. Dùng mọi nút, kể cả unknown, vì phép đo này không cần nhãn.
# - **PSI trung vị** qua các feature (PSI < 0,1: ổn định; 0,1–0,25: thay đổi vừa; > 0,25: thay đổi lớn).
#
# Câu hỏi then chốt: **drift ở step 43–49 có lớn bất thường so với các step khác không?**

# %%
COLS = [c for c in Z.columns if c not in TIME_PROXY]; V = Z[COLS].to_numpy()

def psi(ref, cur, bins=10):
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(q) < 3: return 0.0
    q[0], q[-1] = -np.inf, np.inf
    a = np.clip(np.histogram(ref, q)[0] / len(ref), 1e-4, None); b = np.clip(np.histogram(cur, q)[0] / len(cur), 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())

rows = []
for s in range(10, 50):
    ri = rng.choice(np.where(st < s)[0], 3000, replace=False); ci = rng.choice(np.where(st == s)[0], min(3000, (st == s).sum()), replace=False)
    Xd = np.vstack([V[ri], V[ci]]); yd = np.r_[np.zeros(len(ri)), np.ones(len(ci))]
    auc = cross_val_score(RandomForestClassifier(n_estimators=50, min_samples_leaf=20, n_jobs=-1, random_state=0), Xd, yd, cv=3, scoring='roc_auc').mean()
    ref = V[rng.choice(np.where(st < s)[0], min(20000, (st < s).sum()), replace=False)]; cur = V[st == s]
    rows.append({'step': s, 'domain_auc': auc, 'psi_median': np.median([psi(ref[:, j], cur[:, j]) for j in range(V.shape[1])])})
cov = pd.DataFrame(rows).set_index('step')
cov['giai đoạn'] = pd.cut(cov.index, [0, 34, 42, 49], labels=['train/val (10–34)', 'test đầu (35–42)', 'test cuối (43–49)'])
display(cov.groupby('giai đoạn', observed=True)[['domain_auc', 'psi_median']].agg(['mean', 'max']).round(3))

# %%
pred = pd.read_parquet(OUT / 'preds_rf_baseline.parquet')
f1_step = pred.groupby('step').apply(lambda d: U.evaluate(d.y, d.rf_score_mean)['f1'])

fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for a in ax: a.axvspan(42.5, 49.5, color='#c3c2b7', alpha=0.3, lw=0); a.grid(alpha=0.25)
ax[0].plot(cov.index, cov.domain_auc, color='#2a78d6', lw=2, marker='o', ms=4); ax[0].set_ylim(0.8, 1.0)
ax[0].set_title('Domain classifier AUC: step t so với mọi step trước (cao = phân phối feature đổi nhiều)', loc='left')
ax[1].plot(cov.index, cov.psi_median, color='#1baf7a', lw=2, marker='s', ms=4)
ax[1].set_title('PSI trung vị qua các feature', loc='left')
ax[2].plot(f1_step.index, f1_step.values, color=COL['illicit'], lw=2, marker='o', ms=4); ax[2].set_ylim(-0.03, 1.03)
ax[2].set_title('F1 của RF baseline theo step (từ bước 4)', loc='left'); ax[2].set_xlabel('Time step')
ax[0].text(46, 0.985, 'test cuối', ha='center', fontsize=9, color='#52514e')
plt.tight_layout(); plt.savefig(OUT / 'fig7_covariate_drift.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Đọc kết quả:**
#
# - **Phân phối feature thay đổi ở mọi step**: domain classifier AUC luôn ở mức khoảng 0,9–0,99 (trung bình 0,93 ở giai đoạn train/val). Mỗi step gần như là một "thế giới" riêng. Đây là đặc trưng của dữ liệu Elliptic, nơi mỗi step là một lát cắt khoảng 2 tuần.
# - **Nhưng step 43–49 không drift mạnh hơn các step khác.** Ở test cuối, AUC trung bình khoảng 0,95 và PSI trung vị khoảng 0,045, đều **thấp hơn test đầu** (0,97 và 0,053). Vậy mà ở test đầu RF vẫn hoạt động rất tốt. PSI ở test cuối thậm chí thấp hơn mức trung bình của giai đoạn train.
# - **Kết luận:** covariate drift **không giải thích được** sự sụp đổ của RF ở cuối kỳ. Hệ quả thực tế là chỉ giám sát phân phối feature (không cần nhãn) **sẽ không cảnh báo được** sự cố này. Nguyên nhân phải nằm ở nhãn: label shift hoặc concept drift.

# %% [markdown]
# ## 5.3 Label shift

# %%
lab = pd.DataFrame({'step': st[tab], 'y': y[tab]})
period = pd.cut(lab.step, [0, 34, 42, 49], labels=['train (1–34)', 'test đầu (35–42)', 'test cuối (43–49)'])
ls = lab.groupby(period, observed=True).y.agg(illicit='sum', total='count'); ls['% illicit'] = (100 * ls.illicit / ls.total).round(1)
display(ls)

# %% [markdown]
# **Đọc kết quả:** tỉ lệ illicit giảm từ khoảng 11,7% (train) còn khoảng 2,6% (test cuối), tức giảm khoảng 4,5 lần.
#
# Label shift đơn thuần **chỉ làm giảm precision**: cùng một mô hình, nhưng có ít ca dương thật hơn nên tỉ lệ báo động giả cao hơn. Nó **không làm recall về gần 0**. Nếu giao dịch illicit cuối kỳ vẫn giống illicit trong train, RF vẫn sẽ bắt được chúng dù chúng ít đi. Recall khoảng 0,02 ở test cuối cho thấy còn một nguyên nhân khác.

# %% [markdown]
# ## 5.4 Concept drift: giao dịch illicit cuối kỳ có còn giống illicit trong train không?
# Ba phép kiểm tra bổ trợ nhau.
#
# ### a) Láng giềng gần nhất
# Với mỗi giao dịch ở test, tìm **10 giao dịch có nhãn giống nó nhất trong train** (theo khoảng cách feature), rồi đếm bao nhiêu trong số đó là illicit. Nếu illicit cuối kỳ vẫn là "kiểu gian lận cũ", láng giềng của chúng phải chủ yếu là illicit.

# %%
knn = NearestNeighbors(n_neighbors=10).fit(V[TR]); y_tr = y[TR]
groups_knn = {'Illicit test đầu (35–42)': EARLY & (y == 1), 'Illicit test cuối (43–49)': LATE & (y == 1),
              'Licit test đầu (35–42)': EARLY & (y == 0), 'Licit test cuối (43–49)': LATE & (y == 0)}
frac = {k: y_tr[knn.kneighbors(V[m], return_distance=False)].mean(axis=1) for k, m in groups_knn.items()}
knn_tab = pd.DataFrame({k: {'số GD': len(v), '% láng giềng là illicit (trung bình)': round(100 * v.mean(), 1),
                            '% GD có đa số láng giềng illicit': round(100 * (v > 0.5).mean(), 1)} for k, v in frac.items()}).T
display(knn_tab)

# %% [markdown]
# **Đọc kết quả, đây là bằng chứng then chốt:**
#
# - **Illicit ở test đầu**: khoảng 76% láng giềng trong train là illicit. Chúng giống các vụ gian lận đã biết, nên RF bắt tốt.
# - **Illicit ở test cuối: chỉ khoảng 9% láng giềng là illicit**, gần bằng mức của giao dịch licit (khoảng 6%). Chỉ khoảng 4% có đa số láng giềng là illicit.
# - Nói cách khác, **xét theo feature, gian lận cuối kỳ trông y hệt giao dịch hợp pháp trong quá khứ**. Đây chính là **concept drift**: cùng một vùng feature, trước đây là licit, nay lại có nhãn illicit.

# %% [markdown]
# ### b) Kiểm định thống kê trên các feature quan trọng nhất
# Với 20 feature RF dựa vào nhiều nhất, dùng **kiểm định Kolmogorov–Smirnov (KS)** so sánh phân phối:
#
# - illicit trong train và illicit ở test cuối;
# - licit trong train và licit ở test cuối.
#
# Hiệu chỉnh Bonferroni cho 40 phép kiểm định, ngưỡng ý nghĩa 0,01. Thống kê KS từ 0 đến 1, càng lớn thì hai phân phối càng khác nhau.
#
# (Bước 1 mới chỉ "nhìn thấy" xu hướng trên 5 feature, chưa kiểm định. Đây là phần xác nhận bằng thống kê.)

# %%
top = list(imp.drop(TIME_PROXY, errors='ignore').index[:20]); n_tests = 2 * len(top)
ks_rows = []
for c in top:
    a = ks_2samp(Z.loc[TR & (y == 1), c], Z.loc[LATE & (y == 1), c]); b = ks_2samp(Z.loc[TR & (y == 0), c], Z.loc[LATE & (y == 0), c])
    ks_rows.append({'feature': c, 'importance RF': imp[c], 'KS illicit (train↔cuối)': a.statistic, 'có ý nghĩa (illicit)': a.pvalue * n_tests < 0.01,
                    'KS licit (train↔cuối)': b.statistic, 'có ý nghĩa (licit)': b.pvalue * n_tests < 0.01})
ks = pd.DataFrame(ks_rows).set_index('feature')
print(f"KS trung vị — illicit: {ks['KS illicit (train↔cuối)'].median():.2f} | licit: {ks['KS licit (train↔cuối)'].median():.2f}")
print(f"Số feature có KS illicit > KS licit: {(ks['KS illicit (train↔cuối)'] > ks['KS licit (train↔cuối)']).sum()} / {len(ks)}")
display(ks.round(3).head(12))

# %%
k12 = ks.head(12)
fig, ax = plt.subplots(figsize=(11, 4))
xx = np.arange(len(k12)); w = 0.38
ax.bar(xx - w / 2, k12['KS illicit (train↔cuối)'], w, color=COL['illicit'], label='Illicit: train ↔ test cuối')
ax.bar(xx + w / 2, k12['KS licit (train↔cuối)'], w, color=COL['licit'], label='Licit: train ↔ test cuối')
ax.set_xticks(xx); ax.set_xticklabels([c.replace('Local_feature_', 'L').replace('Aggregate_feature_', 'A') for c in k12.index], rotation=0)
ax.set_ylabel('Thống kê KS (0 = giống, 1 = khác hẳn)'); ax.set_ylim(0, 1); ax.grid(axis='y', alpha=0.25)
ax.legend(frameon=False, loc='upper right'); ax.set_title('Mức thay đổi phân phối của 12 feature quan trọng nhất (theo RF), xếp theo importance', loc='left')
plt.tight_layout(); plt.savefig(OUT / 'fig8_concept_drift_ks.png', bbox_inches='tight'); plt.close('all')

# %% [markdown]
# **Đọc kết quả:**
#
# - Trên các feature RF dựa vào nhiều nhất, **phân phối của lớp illicit thay đổi rất mạnh** (KS trung vị khoảng 0,6–0,7). Phân phối của lớp licit chỉ thay đổi nhẹ (KS khoảng 0,1–0,2).
# - 19/20 feature quan trọng có KS illicit lớn hơn KS licit, và mọi thay đổi ở lớp illicit đều có ý nghĩa thống kê sau hiệu chỉnh. Lớp licit cũng "có ý nghĩa" vì mẫu rất lớn (hàng chục nghìn giao dịch), nhưng mức thay đổi nhỏ hơn khoảng 4 lần.
# - Vậy drift ở cuối kỳ **tập trung vào chính lớp gian lận, và đánh trúng những feature mà mô hình dựa vào nhiều nhất**. Đây là kịch bản tệ nhất cho một mô hình học có giám sát.

# %% [markdown]
# ### c) RF "nhìn" illicit cuối kỳ thế nào?
# Dùng điểm dự đoán của RF baseline (bước 4) cho các giao dịch illicit.

# %%
pi = pred[pred.y == 1].assign(period=lambda d: np.where(d.step <= 42, 'test đầu (35–42)', 'test cuối (43–49)'))
print(pi.groupby('period').rf_score_mean.describe()[['count', 'mean', '25%', '50%', '75%']].round(3))
print('\nLicit (tham chiếu):'); print(pred[pred.y == 0].rf_score_mean.describe()[['mean', '50%']].round(3).to_string())

# %% [markdown]
# **Đọc kết quả:** RF chấm điểm illicit cuối kỳ rất thấp (trung vị khoảng 0,06), **gần mức của giao dịch licit** (trung bình khoảng 0,06). Illicit ở test đầu có trung vị khoảng 0,95. Đây không phải trường hợp "hơi thấp hơn ngưỡng 0,5" mà chỉ cần hạ ngưỡng là bắt được: muốn bắt chúng phải hạ ngưỡng xuống khoảng 0,05, khi đó hàng nghìn giao dịch licit cũng bị gắn cờ. Mô hình **thực sự tin** chúng là hợp pháp.
#
# Vì vậy **chỉnh ngưỡng hay đổi trọng số lớp (bước 6) sẽ không cứu được test cuối**. Hai kỹ thuật đó chỉ dịch chuyển ranh giới quyết định, trong khi ở đây gian lận đã nằm hẳn trong vùng licit.

# %% [markdown]
# ## Tổng kết bước 5
#
# | Loại drift | Có xảy ra ở step 43–49? | Có giải thích sự sụp đổ của RF? |
# |---|---|---|
# | Covariate drift (P(x)) | Có, nhưng **ở mọi step đều vậy**, không mạnh hơn bình thường | **Không** |
# | Label shift (P(y)) | Có: tỉ lệ illicit giảm khoảng 4,5 lần | Một phần: kéo precision xuống, không làm recall về 0 |
# | **Concept drift (P(y\|x))** | **Có, rất mạnh và tập trung vào lớp illicit** | **Có, đây là nguyên nhân chính** |
#
# **Phát hiện phụ:** 6 feature aggregate gần như là biến thời gian trá hình (eta² > 0,5). RF ít dùng chúng, nhưng nên thử bỏ ở bước 7.
#
# **Hệ quả cho các bước tiếp theo:**
#
# 1. **Bước 6 (trọng số lớp, ngưỡng):** sẽ cải thiện được test đầu và độ cân bằng precision/recall, nhưng **không thể kỳ vọng cứu test cuối**. Cần nói rõ điều này để không đánh giá sai bước 6.
# 2. **Bước 7 (đặc trưng bền vững):** chọn feature ổn định **trên train/val**; thử bỏ 6 feature "đồng hồ".
# 3. **Bước 8 (mô hình đồ thị, ADGNN):** câu hỏi cần trả lời là cấu trúc đồ thị có cung cấp tín hiệu mà feature riêng lẻ đã mất không (ví dụ giao dịch illicit mới vẫn nối với hàng xóm đáng ngờ). Nếu không, mọi mô hình học từ quá khứ đều sẽ thất bại ở test cuối.
# 4. **Bước 9 (giao thức online):** vì đây là concept drift, cách khắc phục khả thi nhất là **cập nhật mô hình bằng nhãn mới** ngay khi có (retrain theo cửa sổ trượt).
# 5. **Bước 11 (ca HARD):** phần lớn ca HARD cuối kỳ thuộc nhóm "kiểu gian lận mới" trong bảng chẩn đoán đã lập trước đó.
# 6. **Ghi chú cho báo cáo:** giám sát phân phối feature (không cần nhãn) không phát hiện được sự cố này. Cần giám sát hiệu năng bằng nhãn, dù nhãn đến chậm.
