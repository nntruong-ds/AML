"""Thư viện dùng chung cho dự án phát hiện gian lận Bitcoin trên Elliptic++ (phần mô hình dạng bảng).

Các bước 2–11 gọi lại các hàm ở đây thay vì viết lại:

- Nạp dữ liệu đã xử lý ở bước 0: ``load_processed()``, ``load_splits()``.
- Chọn dòng theo time step: ``steps_mask()``, ``tabular_mask()``.
- Tiền xử lý chỉ học từ train (bước 3): ``Preprocessor``.
- Đánh giá: ``evaluate()``, ``evaluate_by_step()``.
- Chọn ngưỡng: ``f1_opt_threshold()``, ``precision_target_threshold()``.
- Xử lý lệch nhãn (bước 6): ``resample()``, ``focal_objective()``.
- Tạo và huấn luyện mô hình theo công thức đã chọn: ``make_model()``, ``fit_predict()``, ``choose_threshold()``.
- Label shift và giám sát không cần nhãn (bước 12): ``platt_fit()``, ``em_prior()``, ``adjust_prior()``, ``expected_metrics()``.

Chế độ chạy nhanh: đặt biến môi trường ``ELLIPTIC_QUICK=1`` thì ``seeds(n)`` chỉ trả về 1 seed, và mọi đầu ra
(cache, hình, bảng) ghi vào ``outputs/quick/`` thay vì ``outputs/``, để hai chế độ không bao giờ dùng lẫn cache.
Chế độ này chỉ để kiểm tra code chạy thông suốt; số liệu báo cáo dùng chế độ đầy đủ.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score

DATA = Path('data')
PROC = DATA / 'processed'

SATOSHI = 1e8                                                   # 1 BTC = 10^8 satoshi
BTC_PREFIXES = ('total_BTC', 'fees', 'in_BTC', 'out_BTC')       # 12 cột augmented có đơn vị BTC
THR_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)              # lưới ngưỡng 0,01 … 0,99
QUICK = os.environ.get('ELLIPTIC_QUICK', '0') == '1'
OUT = Path('outputs') / 'quick' if QUICK else Path('outputs')  # thư mục đầu ra, tách riêng cho chế độ nhanh
DATA_DEPS = [PROC / 'nodes.parquet', PROC / 'X.parquet', PROC / 'splits.json', PROC / 'feature_groups.json']


_FP_MEMO = {}


def _fingerprint(script, deps=()):
    """Mã băm của mọi thứ quyết định nội dung cache: mã nguồn bước đang chạy + elliptic_utils.py, các tệp đầu vào
    (công thức JSON, hoặc dấu vân tay của cache bước trước), phiên bản thư viện và chế độ chạy.

    Tính một lần cho mỗi lần chạy (lúc nạp cache) rồi giữ nguyên: nếu sửa mã trong lúc bước đang chạy, cache vẫn được
    gắn dấu vân tay của đúng phiên bản mã đã tạo ra nó, và lần chạy sau sẽ tính lại.
    """
    key = (str(Path(script).resolve()), tuple(str(d) for d in deps))
    if key not in _FP_MEMO:
        _FP_MEMO[key] = _compute_fingerprint(script, deps)
    return _FP_MEMO[key]


def _compute_fingerprint(script, deps):
    import hashlib
    import importlib.metadata as md
    h = hashlib.sha256()
    for p in [Path(__file__), Path(script)]:
        # bỏ dòng trống và dòng chỉ có bình luận (ô markdown, "Đọc kết quả"): sửa diễn giải không làm huấn luyện lại
        code = [ln.rstrip() for ln in Path(p).read_text(encoding='utf-8').splitlines() if ln.strip() and not ln.lstrip().startswith('#')]
        h.update('\n'.join(code).encode())
    for d in deps:
        d = Path(d)
        fp = d.with_name(d.name + '.fp')
        h.update(d.name.encode())
        h.update(fp.read_bytes() if fp.exists() else d.read_bytes() if d.exists() else b'missing')
    for lib in ('numpy', 'pandas', 'scikit-learn', 'xgboost', 'imbalanced-learn'):
        try:
            h.update(f'{lib}={md.version(lib)}'.encode())
        except md.PackageNotFoundError:
            pass
    h.update(f'quick={QUICK}'.encode())
    return h.hexdigest()


def cache_load(path, script, deps=(), default=None):
    """Nạp cache pickle chỉ khi dấu vân tay (tệp ``<path>.fp``) còn khớp với mã và đầu vào hiện tại.

    Sửa mã của bước, sửa elliptic_utils.py, đổi công thức ở bước trước hay nâng phiên bản thư viện đều làm cache
    bị bỏ qua và tính lại, nên không bao giờ dùng nhầm kết quả cũ. Tệp pickle giữ nguyên định dạng cũ, các bước
    sau vẫn đọc trực tiếp được.
    """
    path = Path(path)
    fp = path.with_name(path.name + '.fp')
    current = _fingerprint(script, deps)                 # luôn tính ngay lúc nạp để chốt phiên bản mã của lần chạy này
    if path.exists() and fp.exists() and fp.read_text().strip() == current:
        import pickle
        with open(path, 'rb') as fh:
            return pickle.load(fh)
    if path.exists():
        print(f'[cache] {path.name}: mã hoặc đầu vào đã đổi → tính lại')
    return default() if callable(default) else default


def cache_save(path, obj, script, deps=()):
    """Ghi cache và dấu vân tay đi kèm (ghi tệp tạm rồi đổi tên, để lần chạy bị ngắt không để lại cache hỏng)."""
    import pickle
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)
    path.with_name(path.name + '.fp').write_text(_fingerprint(script, deps))


def seeds(n):
    """Danh sách seed: n seed ở chế độ đầy đủ, 1 seed ở chế độ nhanh."""
    return range(1 if QUICK else n)


def show(obj, rows=60):
    """In bảng/kết quả ra màn hình (thay cho display() của Jupyter khi chạy dạng script)."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context('display.max_rows', rows, 'display.width', 230, 'display.max_columns', 40):
            print(obj)
    elif obj is not None:
        print(obj)


# ----------------------------------------------------------------------------------------------
# Nạp dữ liệu (tạo ở bước 0 + 2)
# ----------------------------------------------------------------------------------------------
def load_processed(proc=PROC):
    """Trả về (nodes, X, edges, step_ptr, groups).

    nodes: bảng 203.769 nút sắp theo step (node_idx, txId, step, y, aug_missing, in_tabular)
    X: 182 đặc trưng (93 local + 72 aggregate + 17 augmented), không có Time step
    edges: mảng 2 × 234.355 cạnh có hướng theo node_idx
    step_ptr: vị trí bắt đầu/kết thúc của từng step
    groups: tên cột của từng nhóm đặc trưng
    """
    nodes = pd.read_parquet(proc / 'nodes.parquet')
    X = pd.read_parquet(proc / 'X.parquet')
    edges = np.load(proc / 'edges.npy')
    step_ptr = np.load(proc / 'step_ptr.npy')
    groups = json.loads((proc / 'feature_groups.json').read_text())
    return nodes, X, edges, step_ptr, groups


def load_splits(proc=PROC):
    """Định nghĩa các cách chia (main, folds, final, test_periods, online) lưu ở bước 2."""
    return json.loads((proc / 'splits.json').read_text())


def steps_mask(nodes, rng):
    """Mặt nạ các nút có step nằm trong [a, b] (mọi nút, kể cả unknown)."""
    a, b = rng
    return nodes.step.between(a, b).to_numpy()


def tabular_mask(nodes, rng):
    """Mặt nạ góc nhìn bảng: step trong [a, b], có nhãn và đủ đặc trưng."""
    return steps_mask(nodes, rng) & nodes.in_tabular.to_numpy()


# ----------------------------------------------------------------------------------------------
# Tiền xử lý (bước 3)
# ----------------------------------------------------------------------------------------------
class Preprocessor:
    """Bước 3: tiền xử lý, chỉ học tham số từ dữ liệu train.

    - 165 đặc trưng gốc (local, aggregate): giữ nguyên (Elliptic đã chuẩn hoá sẵn).
    - 17 đặc trưng augmented:
        1) điền giá trị thiếu bằng median của train
        2) cột đơn vị BTC đổi sang satoshi (x 1e8), rồi log1p cho mọi cột augmented
        3) MinMax theo min/max của train (không cắt: giá trị ngoài [0, 1] ở test vẫn giữ)
    - Thêm cột 0/1 ``aug_missing``.
    """

    def __init__(self, groups, use_log=True, clip=False):
        self.orig = groups['local'] + groups['aggregate']
        self.aug = groups['augmented']
        self.btc = [c for c in self.aug if c.startswith(BTC_PREFIXES)]
        self.use_log, self.clip = use_log, clip

    def _log(self, A):
        A = A.copy()
        if self.use_log:
            A[self.btc] = A[self.btc] * SATOSHI
            A = np.log1p(A)
        return A

    def fit(self, X_train):
        A = X_train[self.aug]
        self.median_ = A.median()
        L = self._log(A.fillna(self.median_))
        self.min_, self.max_ = L.min(), L.max()
        self.range_ = (self.max_ - self.min_).replace(0, 1.0)
        return self

    def transform(self, X):
        A = self._log(X[self.aug].fillna(self.median_))
        A = (A - self.min_) / self.range_
        if self.clip:
            A = A.clip(0, 1)
        out = pd.concat([X[self.orig], A], axis=1)
        out['aug_missing'] = X[self.aug].isna().any(axis=1).astype('float32')
        return out.astype('float32')

    def fit_transform(self, X_train):
        return self.fit(X_train).transform(X_train)

    def params(self):
        return pd.DataFrame({'median_train': self.median_, 'min_after_log': self.min_, 'max_after_log': self.max_})


# ----------------------------------------------------------------------------------------------
# Đánh giá
# ----------------------------------------------------------------------------------------------
def evaluate(y_true, score, thr=0.5):
    """Các chỉ số cho lớp illicit (lớp dương = 1) ở ngưỡng ``thr``.

    pr_auc là average precision, tính trên điểm số (không phụ thuộc ngưỡng).
    micro_f1 (bằng accuracy) chỉ để đối chiếu với bài báo; không dùng để chọn mô hình.
    """
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score >= thr).astype(int)
    has_pos = y_true.sum() > 0
    return {
        'n': int(len(y_true)),
        'illicit': int(y_true.sum()),
        'precision': precision_score(y_true, pred, zero_division=0),
        'recall': recall_score(y_true, pred, zero_division=0),
        'f1': f1_score(y_true, pred, zero_division=0),
        'pr_auc': average_precision_score(y_true, score) if has_pos else np.nan,
        'mcc': matthews_corrcoef(y_true, pred) if len(np.unique(pred)) > 1 or len(np.unique(y_true)) > 1 else 0.0,
        'micro_f1': f1_score(y_true, pred, average='micro'),
    }


def evaluate_by_step(steps, y_true, score, thr=0.5):
    """``evaluate`` cho từng time step; trả về DataFrame có index là step."""
    steps = np.asarray(steps)
    rows = {int(t): evaluate(np.asarray(y_true)[steps == t], np.asarray(score)[steps == t], thr) for t in np.unique(steps)}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------------------------
# Chọn ngưỡng
# ----------------------------------------------------------------------------------------------
def _grid_counts(y_true, score, grid):
    """TP, FP, FN tại mọi ngưỡng của lưới cùng lúc (thay cho vòng lặp gọi sklearn ở từng ngưỡng)."""
    y_true = np.asarray(y_true).astype(int) == 1
    score = np.asarray(score, dtype=float)
    pred = score[None, :] >= np.asarray(grid)[:, None]               # (số ngưỡng, số mẫu)
    tp = (pred & y_true).sum(axis=1)
    fp = pred.sum(axis=1) - tp
    fn = y_true.sum() - tp
    return tp, fp, fn


def f1_opt_threshold(y_true, score, grid=THR_GRID):
    """Ngưỡng trên lưới cho F1 lớp illicit cao nhất."""
    tp, fp, fn = _grid_counts(y_true, score, grid)
    den = 2 * tp + fp + fn
    f1s = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)       # zero_division = 0 như sklearn
    return float(grid[int(np.argmax(f1s))])


def precision_target_threshold(y_true, score, target=0.95, grid=THR_GRID):
    """Ngưỡng thấp nhất (bắt được nhiều nhất) mà precision vẫn ≥ ``target``.

    Nếu không ngưỡng nào đạt mục tiêu, trả về ngưỡng cho precision cao nhất.
    """
    tp, fp, _ = _grid_counts(y_true, score, grid)
    npred = tp + fp
    precs = np.where(npred > 0, tp / np.maximum(npred, 1), np.nan)   # không dự đoán dương nào → NaN
    ok = np.where(precs >= target)[0]
    if len(ok):
        return float(grid[ok[0]])
    return float(grid[int(np.nanargmax(precs))]) if np.isfinite(precs).any() else 0.5


# ----------------------------------------------------------------------------------------------
# Xử lý lệch nhãn (bước 6)
# ----------------------------------------------------------------------------------------------
def resample(X, y, technique, seed=0, sample_weight=None):
    """Lấy mẫu lại tập train về tỉ lệ 1:1. Chỉ gọi trên train, không bao giờ trên val/test.

    technique: 'under' (bỏ bớt licit), 'over' (nhân bản illicit), 'smote' (nội suy illicit mới).
    Nếu có ``sample_weight`` thì trả thêm trọng số cho dữ liệu mới: mẫu gốc giữ trọng số của nó; mẫu SMOTE
    nhận trọng số của mẫu illicit gốc gần nhất (mẫu SMOTE nằm trên đoạn nối hai illicit gần nhau).
    """
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    X, y = np.asarray(X), np.asarray(y).astype(int)
    sampler = {'under': RandomUnderSampler, 'over': RandomOverSampler, 'smote': SMOTE}[technique](random_state=seed)
    Xr, yr = sampler.fit_resample(X, y)
    if sample_weight is None:
        return Xr, yr
    w = np.asarray(sample_weight, dtype=float)
    if technique != 'smote':
        return Xr, yr, w[sampler.sample_indices_]
    from sklearn.neighbors import NearestNeighbors
    pos = np.where(y == 1)[0]
    _, nn = NearestNeighbors(n_neighbors=1).fit(X[pos]).kneighbors(Xr[len(y):])   # SMOTE nối mẫu mới sau mẫu gốc
    return Xr, yr, np.concatenate([w, w[pos[nn[:, 0]]]])


def focal_objective(gamma=2.0, alpha=0.5):
    """Hàm mục tiêu focal loss cho XGBClassifier (truyền vào tham số ``objective``).

    Loss: −α(1−p)^γ·log p với y = 1 và −(1−α)p^γ·log(1−p) với y = 0, nhân thêm 2 để khi γ = 0, α = 0,5
    gradient trùng logloss thông thường. Hessian tính bằng sai phân trung tâm của gradient.

    XGBoost truyền margin ở dạng float32; phải đổi sang float64 trước khi lấy sai phân, nếu không sai số làm tròn
    (khoảng 1e-7 / 2e-4) làm hessian lệch tới 0,1% và kết quả trôi dần qua các cây.
    """
    def grad_fn(y, z):
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        q = 1.0 - p
        g1 = alpha * q ** gamma * (gamma * p * np.log(p) - q)          # dL/dz khi y = 1
        g0 = (1 - alpha) * p ** gamma * (p - gamma * q * np.log(q))    # dL/dz khi y = 0
        return 2.0 * np.where(y == 1, g1, g0)

    def objective(y_true, margin, sample_weight=None):
        y_true = np.asarray(y_true)
        margin = np.asarray(margin, dtype=np.float64)
        h = 1e-4
        g = grad_fn(y_true, margin)
        hess = np.maximum((grad_fn(y_true, margin + h) - grad_fn(y_true, margin - h)) / (2 * h), 1e-6)
        if sample_weight is not None:
            g, hess = g * sample_weight, hess * sample_weight
        return g, hess

    return objective


# ----------------------------------------------------------------------------------------------
# Mô hình theo công thức đã chọn (dùng chung cho bước 6–11)
# ----------------------------------------------------------------------------------------------
def make_model(model, tech='none', seed=0, pos_ratio=1.0):
    """Tạo mô hình với cấu hình mặc định như bài báo.

    model: 'LR', 'RF', 'XGB', 'MLP'. tech: 'none', 'weight', 'under', 'over', 'smote' hoặc 'focal_<γ>_<α>'
    (chỉ XGB). Các kỹ thuật lấy mẫu lại không đổi mô hình; chúng được áp lên dữ liệu trong ``fit_predict``.
    pos_ratio: licit / illicit của tập train, dùng khi tech = 'weight' cho XGB.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier
    weight = tech == 'weight'
    if model == 'LR':
        return LogisticRegression(max_iter=1000, class_weight='balanced' if weight else None)
    if model == 'MLP':
        return MLPClassifier(solver='adam', learning_rate_init=0.001, max_iter=200, random_state=seed)
    if model == 'RF':
        return RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1,
                                      class_weight='balanced_subsample' if weight else None)
    if model == 'XGB':
        kw = dict(random_state=seed, n_jobs=-1, verbosity=0)
        if weight:
            kw['scale_pos_weight'] = pos_ratio
        if tech.startswith('focal'):
            _, g, a = tech.split('_')
            kw['objective'] = focal_objective(float(g), float(a))
        return XGBClassifier(**kw)
    raise ValueError(f'Mô hình không hỗ trợ: {model}')


def fit_model(model, tech, Xtr, ytr, seed=0, sample_weight=None, params=None):
    """Huấn luyện theo công thức (mô hình + kỹ thuật xử lý lệch nhãn) và trả về mô hình đã fit.

    sample_weight: trọng số từng mẫu (ví dụ decay theo thời gian ở bước 9), được chuẩn hóa về trung bình 1 để
    tổng trọng số, và do đó ý nghĩa của các tham số như ``min_child_weight``, không đổi. Chỉ RF và XGB.
    params: siêu tham số ghi đè cấu hình mặc định (bước 15).
    """
    ytr = np.asarray(ytr).astype(int)
    pos_ratio = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if tech in ('under', 'over', 'smote'):
        if w is None:
            Xtr, ytr = resample(Xtr, ytr, tech, seed)
        else:
            Xtr, ytr, w = resample(Xtr, ytr, tech, seed, w)
    clf = make_model(model, tech, seed, pos_ratio)
    if params:
        clf.set_params(**params)
    if w is None:
        return clf.fit(Xtr, ytr)
    if model not in ('RF', 'XGB'):
        raise ValueError(f'sample_weight chỉ hỗ trợ RF và XGB, không hỗ trợ {model}')
    return clf.fit(Xtr, ytr, sample_weight=w / w.mean())


def fit_predict(model, tech, Xtr, ytr, Xte, seed=0, sample_weight=None, params=None):
    """Huấn luyện theo công thức rồi trả về xác suất illicit trên ``Xte``."""
    return fit_model(model, tech, Xtr, ytr, seed, sample_weight, params).predict_proba(Xte)[:, 1]


THR_METHODS = ['0,5', 'F1 từng fold', 'F1 gộp', 'Precision ≥ 95%']


def choose_threshold(method, ys, ss):
    """Chọn ngưỡng từ danh sách nhãn ``ys`` và điểm ``ss`` của nhiều tập val (một phần tử cho mỗi fold)."""
    if method == '0,5':
        return 0.5
    if method == 'F1 từng fold':
        return float(np.mean([f1_opt_threshold(a, b) for a, b in zip(ys, ss)]))
    if method == 'F1 gộp':
        return f1_opt_threshold(np.concatenate(ys), np.concatenate(ss))
    if method == 'Precision ≥ 95%':
        return precision_target_threshold(np.concatenate(ys), np.concatenate(ss), 0.95)
    raise ValueError(f'Cách chọn ngưỡng không hỗ trợ: {method}')


def load_recipes(out=None):
    """Công thức đã chọn ở bước 6 (RF, XGB) và bước 8 (LR, MLP): {mô hình: {'technique', 'threshold_method'}}."""
    out = OUT if out is None else Path(out)
    rec = {m: {'technique': r['technique'], 'threshold_method': r['threshold_method']}
           for m, r in json.loads((out / 'step6_recipe.json').read_text()).items()}
    s8 = out / 'step8_summary.json'
    if s8.exists():
        for m, r in json.loads(s8.read_text())['recipes'].items():
            if m in ('LR', 'MLP'):
                rec[m] = {'technique': r['technique'], 'threshold_method': r['threshold_method']}
    return rec


def recipe_scores(model, sp, seed, rec, c6, s8):
    """Xác suất đã lưu của mô hình ``model`` theo công thức ``rec`` trên tập ``sp`` (val của fold hoặc 'final').

    RF và XGB lấy từ cache bước 6 (``c6``), LR và MLP lấy từ cache bước 8 (``s8``).
    """
    tech = rec[model]['technique']
    return c6[(sp, model, tech, seed)] if model in ('RF', 'XGB') else s8[('screen', sp, model, tech, seed)]


def recipe_threshold(model, seed, rec, c6, s8, y, idx, folds):
    """Ngưỡng theo cách chọn ngưỡng của công thức, tính lại trên val của các fold (giống bước 6 và 8)."""
    return choose_threshold(rec[model]['threshold_method'], [y[idx[f]] for f in folds],
                            [recipe_scores(model, f, seed, rec, c6, s8) for f in folds])


# ----------------------------------------------------------------------------------------------
# Label shift và giám sát không cần nhãn (bước 12)
# ----------------------------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt_fit(y_true, score):
    """Hiệu chỉnh xác suất kiểu Platt trên logit của điểm số: q = sigmoid(a·logit(s) + b).

    Với bài toán hai lớp, đây chính là "bias-corrected temperature scaling" mà Alexandari và cộng sự (2020)
    khuyên dùng trước khi ước lượng label shift bằng EM. Trả về hàm biến điểm số thành xác suất đã hiệu chỉnh.
    """
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(score)[:, None], np.asarray(y_true).astype(int))
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return lambda s: 1.0 / (1.0 + np.exp(-(a * _logit(s) + b)))


def adjust_prior(q, pi_src, pi_tgt):
    """Đổi xác suất hậu nghiệm từ tỉ lệ illicit ``pi_src`` sang ``pi_tgt`` (công thức Bayes, Saerens 2002)."""
    q = np.asarray(q, dtype=float)
    w1 = q * pi_tgt / pi_src
    w0 = (1 - q) * (1 - pi_tgt) / (1 - pi_src)
    return w1 / np.maximum(w1 + w0, 1e-300)


def em_prior(q, pi_src, max_iter=200, tol=1e-7):
    """Ước lượng tỉ lệ illicit của một tập chưa có nhãn bằng EM (Saerens, Latinne & Decaestecker 2002).

    q: xác suất đã hiệu chỉnh trên tập nguồn (tỉ lệ ``pi_src``). Không dùng nhãn của tập đích.
    Trả về (tỉ lệ ước lượng, xác suất hậu nghiệm đã chỉnh theo tỉ lệ đó).
    """
    pi = float(pi_src)
    for _ in range(max_iter):
        post = adjust_prior(q, pi_src, pi)
        new = float(post.mean())
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return pi, adjust_prior(q, pi_src, pi)


def expected_metrics(q, thr):
    """Ước lượng precision / recall / F1 tại ngưỡng ``thr`` mà không cần nhãn (ý tưởng CBPE của NannyML).

    Nếu q là xác suất đúng (đã hiệu chỉnh) thì kỳ vọng TP = tổng q ở các dòng được cảnh báo, FP = tổng (1 − q)
    ở các dòng đó, FN = tổng q ở các dòng không cảnh báo. Ước lượng chỉ đúng khi quan hệ đặc trưng → nhãn không đổi.
    """
    q = np.asarray(q, dtype=float)
    sel = q >= thr
    tp, fp, fn = q[sel].sum(), (1 - q[sel]).sum(), q[~sel].sum()
    return {'precision': tp / (tp + fp) if sel.any() else np.nan,
            'recall': tp / (tp + fn) if tp + fn > 0 else np.nan,
            'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else np.nan}
