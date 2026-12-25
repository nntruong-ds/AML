"""Kiểm tra các hàm dùng chung trong elliptic_utils.py trên dữ liệu giả lập (không cần tải Elliptic++).

Chạy: ``python -m pytest tests``
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import elliptic_utils as U  # noqa: E402


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(int)
    s = np.clip(0.35 * y + rng.normal(0.3, 0.2, len(y)), 0, 1)
    return y, s


# ---------------------------------------------------------------------------------------------- ngưỡng
def test_f1_threshold_matches_sklearn_loop(scored):
    y, s = scored
    ref = U.THR_GRID[int(np.argmax([f1_score(y, s >= t, zero_division=0) for t in U.THR_GRID]))]
    assert U.f1_opt_threshold(y, s) == pytest.approx(ref)


def test_precision_threshold_matches_sklearn_loop(scored):
    y, s = scored
    for target in (0.5, 0.8, 0.95, 1.01):
        precs = np.array([precision_score(y, s >= t, zero_division=0) if (s >= t).any() else np.nan for t in U.THR_GRID])
        ok = np.where(precs >= target)[0]
        ref = U.THR_GRID[ok[0]] if len(ok) else U.THR_GRID[int(np.nanargmax(precs))]
        assert U.precision_target_threshold(y, s, target) == pytest.approx(ref)


def test_choose_threshold_methods(scored):
    y, s = scored
    ys, ss = [y[:2000], y[2000:]], [s[:2000], s[2000:]]
    assert U.choose_threshold('0,5', ys, ss) == 0.5
    assert U.choose_threshold('F1 gộp', ys, ss) == U.f1_opt_threshold(y, s)
    assert U.choose_threshold('F1 từng fold', ys, ss) == pytest.approx(np.mean([U.f1_opt_threshold(a, b) for a, b in zip(ys, ss)]))
    with pytest.raises(ValueError):
        U.choose_threshold('không có', ys, ss)


# ---------------------------------------------------------------------------------------------- tiền xử lý
def _toy_frame():
    groups = {'local': ['Local_feature_1'], 'aggregate': ['Aggregate_feature_1'], 'augmented': ['fees', 'size']}
    X = pd.DataFrame({'Local_feature_1': [0.1, -0.2, 0.3, 0.0], 'Aggregate_feature_1': [1.0, 2.0, 3.0, 4.0],
                      'fees': [1e-4, 2e-4, np.nan, 1.0], 'size': [200.0, 400.0, np.nan, 10_000.0]})
    return groups, X


def test_preprocessor_learns_only_from_train():
    groups, X = _toy_frame()
    pp = U.Preprocessor(groups).fit(X.iloc[:2])
    assert pp.median_['fees'] == pytest.approx(1.5e-4)                    # median của train, không phải toàn bộ
    Z = pp.transform(X)
    assert Z.loc[:1, ['fees', 'size']].min().min() == pytest.approx(0.0)
    assert Z.loc[:1, ['fees', 'size']].max().max() == pytest.approx(1.0)
    assert Z.loc[3, 'size'] > 1                                           # không cắt: giá trị ngoài [0, 1] ở test được giữ
    assert Z['aug_missing'].tolist() == [0, 0, 1, 0]
    assert (Z[['Local_feature_1', 'Aggregate_feature_1']].to_numpy() == X[['Local_feature_1', 'Aggregate_feature_1']].to_numpy().astype('float32')).all()


# ---------------------------------------------------------------------------------------------- focal loss
def test_focal_gamma0_equals_logloss_gradient():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.3).astype(float)
    z = rng.normal(0, 2, 500).astype(np.float32)                         # XGBoost truyền margin dạng float32
    g, h = U.focal_objective(gamma=0.0, alpha=0.5)(y, z)
    p = 1 / (1 + np.exp(-z.astype(np.float64)))
    assert np.allclose(g, p - y, atol=1e-9)
    assert np.allclose(h, np.maximum(p * (1 - p), 1e-6), atol=1e-7)     # trước khi sửa float32: sai số khoảng 1e-4


def test_focal_downweights_easy_examples():
    y = np.array([1.0, 1.0]); z = np.array([4.0, -4.0])                 # ca dễ (đã đúng) và ca khó
    g0, _ = U.focal_objective(gamma=0.0)(y, z)
    g2, _ = U.focal_objective(gamma=2.0)(y, z)
    assert abs(g2[0] / g0[0]) < abs(g2[1] / g0[1])


# ---------------------------------------------------------------------------------------------- mô hình
@pytest.mark.parametrize('model,tech', [('LR', 'weight'), ('RF', 'none'), ('RF', 'weight'), ('XGB', 'smote'),
                                        ('XGB', 'weight'), ('XGB', 'focal_2_0.25'), ('MLP', 'under')])
def test_fit_predict_returns_probabilities(model, tech):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 4)); y = (X[:, 0] + rng.normal(0, 0.5, 400) > 1.2).astype(int)
    p = U.fit_predict(model, tech, X[:300], y[:300], X[300:], seed=0)
    assert p.shape == (100,) and np.all((p >= 0) & (p <= 1))
    assert np.corrcoef(p, X[300:, 0])[0, 1] > 0.3


def test_make_model_uses_recipe():
    m = U.make_model('XGB', 'weight', pos_ratio=8.0)
    assert m.get_params()['scale_pos_weight'] == 8.0
    assert callable(U.make_model('XGB', 'focal_2_0.5').get_params()['objective'])
    assert U.make_model('RF', 'weight').get_params()['class_weight'] == 'balanced_subsample'


def _toy(n=400, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); y = (X[:, 0] + rng.normal(0, 0.5, n) > 1.2).astype(int)
    return X, y


def test_resample_carries_weights():
    X, y = _toy()
    w = np.arange(len(y), dtype=float) + 1
    Xr, yr, wr = U.resample(X, y, 'smote', 0, w)
    assert len(wr) == len(yr) and np.array_equal(wr[:len(y)], w) and np.array_equal(Xr[:len(y)], X)   # mẫu gốc giữ nguyên
    assert set(wr[len(y):]) <= set(w[y == 1])                                                         # mẫu SMOTE lấy trọng số illicit
    Xu, yu, wu = U.resample(X, y, 'under', 0, w)
    assert np.allclose(wu, [w[np.where((X == r).all(1))[0][0]] for r in Xu])


@pytest.mark.parametrize('model,tech', [('XGB', 'smote'), ('XGB', 'focal_2_0.25'), ('RF', 'none')])
def test_uniform_weights_change_nothing(model, tech):
    X, y = _toy()
    p0 = U.fit_predict(model, tech, X[:300], y[:300], X[300:], seed=0)
    p1 = U.fit_predict(model, tech, X[:300], y[:300], X[300:], seed=0, sample_weight=np.full(300, 3.0))
    assert np.allclose(p0, p1, atol=1e-6)


def test_decay_weights_favour_recent_rows():
    # Hai giai đoạn có quan hệ X–y ngược nhau; trọng số decay nghiêng mô hình về giai đoạn gần đây
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1200, 3)); age = np.repeat([1, 0], 600)
    y = np.where(age == 1, X[:, 0] > 0.8, X[:, 0] < -0.8).astype(int)
    T = np.array([[-2.0, 0, 0], [2.0, 0, 0]])                 # chỉ illicit ở giai đoạn mới / chỉ ở giai đoạn cũ
    p0 = U.fit_predict('XGB', 'none', X, y, T, seed=0)
    pw = U.fit_predict('XGB', 'none', X, y, T, seed=0, sample_weight=0.05 ** age)
    assert pw[0] > p0[0] + 0.2 and pw[1] < p0[1] - 0.2


def test_params_override_defaults():
    X, y = _toy()
    m = U.fit_model('XGB', 'smote', X, y, 0, params={'n_estimators': 7, 'max_depth': 2})
    assert m.get_params()['n_estimators'] == 7 and m.get_booster().num_boosted_rounds() == 7


# ---------------------------------------------------------------------------------------------- label shift
def _calibrated_sample(pi, n, rng):
    # Hai lớp có phân phối điểm cố định (label shift thuần); xác suất đúng ở tỉ lệ nguồn 0,2
    y = (rng.random(n) < pi).astype(int)
    x = rng.normal(np.where(y == 1, 1.5, 0.0), 1.0)
    lr1 = np.exp(1.5 * x - 1.125)                                       # tỉ số mật độ N(1,5; 1) / N(0; 1)
    q = 0.2 * lr1 / (0.2 * lr1 + 0.8)
    return y, q


def test_adjust_prior_identity_and_direction():
    q = np.array([0.1, 0.5, 0.9])
    assert np.allclose(U.adjust_prior(q, 0.2, 0.2), q)
    assert (U.adjust_prior(q, 0.2, 0.05) < q).all()


@pytest.mark.parametrize('pi_tgt', [0.02, 0.1, 0.35])
def test_em_recovers_prior_under_pure_label_shift(pi_tgt):
    y, q = _calibrated_sample(pi_tgt, 20_000, np.random.default_rng(3))
    pi_hat, post = U.em_prior(q, 0.2)
    assert pi_hat == pytest.approx(y.mean(), abs=0.015)
    assert post.mean() == pytest.approx(pi_hat, abs=1e-5)


def test_platt_fit_calibrates_scores():
    rng = np.random.default_rng(4)
    y, q = _calibrated_sample(0.2, 20_000, rng)
    s = q ** 0.3                                                         # điểm số méo nhưng đơn điệu
    qc = U.platt_fit(y, s)(s)
    assert abs(qc.mean() - y.mean()) < 0.01
    assert abs(s.mean() - y.mean()) > 0.2


def test_expected_metrics_unbiased_when_calibrated():
    y, q = _calibrated_sample(0.2, 50_000, np.random.default_rng(5))
    est = U.expected_metrics(q, 0.5)
    real = U.evaluate(y, q, 0.5)
    for k in ('precision', 'recall', 'f1'):
        assert est[k] == pytest.approx(real[k], abs=0.02)


# ---------------------------------------------------------------------------------------------- cache
def test_cache_invalidates_when_inputs_change(tmp_path):
    script = tmp_path / 'step.py'; script.write_text('print(1)')
    dep = tmp_path / 'recipe.json'; dep.write_text('{"XGB": "smote"}')
    path = tmp_path / 'c.pkl'
    assert U.cache_load(path, script, [dep], default=dict) == {}
    U.cache_save(path, {'a': 1}, script, [dep])
    assert U.cache_load(path, script, [dep], default=dict) == {'a': 1}
    dep.write_text('{"XGB": "focal_2_0.5"}')                            # công thức bước trước đổi
    U._FP_MEMO.clear()                                                   # = một lần chạy mới
    assert U.cache_load(path, script, [dep], default=dict) == {}
    U.cache_save(path, {'a': 2}, script, [dep])
    script.write_text('print(2)')                                       # mã của bước đổi
    U._FP_MEMO.clear()
    assert U.cache_load(path, script, [dep], default=dict) == {}


def test_cache_follows_upstream_cache_fingerprint(tmp_path):
    script = tmp_path / 'step.py'; script.write_text('x')
    up = tmp_path / 'step6_cache.pkl'
    U.cache_save(up, [1], script)
    path = tmp_path / 'step8_cache.pkl'
    U.cache_save(path, 'ok', script, [up])
    assert U.cache_load(path, script, [up]) == 'ok'
    (tmp_path / 'step6_cache.pkl.fp').write_text('khác')               # cache bước 6 được tính lại
    U._FP_MEMO.clear()
    assert U.cache_load(path, script, [up]) is None


def test_fingerprint_frozen_within_a_run(tmp_path):
    script = tmp_path / 'step.py'; script.write_text('v1')
    path = tmp_path / 'c.pkl'
    U._FP_MEMO.clear()
    U.cache_load(path, script, default=dict)
    script.write_text('v2')                                             # sửa mã khi bước đang chạy
    U.cache_save(path, 'tính bằng v1', script)
    U._FP_MEMO.clear()                                                  # lần chạy sau thấy mã v2 → không dùng kết quả của v1
    assert U.cache_load(path, script) is None


def test_comment_edits_keep_cache(tmp_path):
    script = tmp_path / 'step.py'; script.write_text('x = 1\n# %% [markdown]\n# Đọc kết quả: ...\n')
    path = tmp_path / 'c.pkl'
    U._FP_MEMO.clear(); U.cache_load(path, script); U.cache_save(path, 'ok', script)
    script.write_text('x = 1\n\n# %% [markdown]\n# Đọc kết quả: đã viết lại toàn bộ diễn giải\n')
    U._FP_MEMO.clear()
    assert U.cache_load(path, script) == 'ok'                           # chỉ sửa bình luận → giữ cache
    script.write_text('x = 2\n')
    U._FP_MEMO.clear()
    assert U.cache_load(path, script) is None                           # sửa mã → tính lại
