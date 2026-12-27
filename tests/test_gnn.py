"""Kiểm tra gnn_utils.py trên đồ thị giả lập: chuẩn hoá ma trận, không rò rỉ giữa các step, bất biến hoán vị, xáo trộn cạnh
giữ bậc, và GNN học được nhãn phụ thuộc hàng xóm.

Chạy: ``python -m pytest tests``
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gnn_utils as G  # noqa: E402

MODELS = ['MLP', 'GCN', 'SAGE', 'GPR', 'APPNP']


def _random_graph(n=60, e=150, seed=0, steps=2):
    """Đồ thị có hướng gồm ``steps`` khối rời nhau (giống các step của Elliptic++)."""
    rng = np.random.default_rng(seed)
    step = np.repeat(np.arange(steps), n // steps)
    src, dst = [], []
    for t in range(steps):
        nodes = np.where(step == t)[0]
        s, d = rng.choice(nodes, e // steps), rng.choice(nodes, e // steps)
        keep = s != d
        src.append(s[keep]); dst.append(d[keep])
    return np.vstack([np.concatenate(src), np.concatenate(dst)]), step


def test_propagation_matrices():
    edges, _ = _random_graph()
    g = G.Graph(np.arange(60), edges, 60)
    S = g.sp('sym').toarray()
    assert np.allclose(S, S.T)
    d = ((g.undirected().toarray() + np.eye(60)) > 0).sum(1)
    assert np.allclose(S @ np.sqrt(d), np.sqrt(d), atol=1e-5)            # D^1/2·1 là vector riêng ứng với trị riêng 1
    for kind, deg in [('in', np.bincount(edges[1], minlength=60)), ('out', np.bincount(edges[0], minlength=60))]:
        rows = g.sp(kind).toarray().sum(1)
        assert np.allclose(rows[deg > 0], 1) and np.allclose(rows[deg == 0], 0)
    M = g.sp('mean').toarray()
    assert np.allclose(np.diag(M), 0)


@pytest.mark.parametrize('name', MODELS)
def test_disconnected_steps_do_not_leak(name):
    # Đổi đặc trưng của step 1 không được làm đổi dự đoán của step 0; chạy riêng step 0 phải cho đúng kết quả như chạy cả đồ thị
    edges, step = _random_graph()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    g = G.Graph(np.arange(60), edges, 60)
    m = G.make_model(name, 5, seed=0)
    p_full = G.predict(m, torch.tensor(X), g)
    X2 = X.copy(); X2[step == 1] = rng.normal(size=((step == 1).sum(), 5))
    assert np.allclose(G.predict(m, torch.tensor(X2), g)[step == 0], p_full[step == 0], atol=1e-6)
    idx0 = np.where(step == 0)[0]
    p_sub = G.predict(m, torch.tensor(X[idx0]), G.Graph(idx0, edges, 60))
    assert np.allclose(p_sub, p_full[idx0], atol=1e-6)


@pytest.mark.parametrize('name', MODELS)
def test_permutation_equivariance(name):
    edges, _ = _random_graph()
    X = np.random.default_rng(2).normal(size=(60, 5)).astype(np.float32)
    perm = np.random.default_rng(3).permutation(60)
    m = G.make_model(name, 5, seed=0)
    p = G.predict(m, torch.tensor(X), G.Graph(np.arange(60), edges, 60))
    inv = np.argsort(perm)                                               # nút cũ i có chỉ số mới inv[i]
    p_perm = G.predict(m, torch.tensor(X[perm]), G.Graph(np.arange(60), inv[edges], 60))
    assert np.allclose(p_perm, p[perm], atol=1e-5)


def test_shuffle_edges_keeps_degrees_and_steps():
    edges, step = _random_graph(n=200, e=800, steps=4)
    sh = G.shuffle_edges(edges, step, seed=0)
    assert np.array_equal(np.bincount(sh[0], minlength=200), np.bincount(edges[0], minlength=200))
    assert np.array_equal(np.bincount(sh[1], minlength=200), np.bincount(edges[1], minlength=200))
    assert np.array_equal(step[sh[0]], step[sh[1]])                     # không tạo cạnh giữa hai step
    assert not np.array_equal(sh, edges)


def test_gnn_learns_neighbour_dependent_label():
    # Nhãn = 1 nếu trung bình đặc trưng của hàng xóm > 0; đặc trưng của chính nút không mang thông tin
    rng = np.random.default_rng(0)
    n = 800
    src = rng.integers(0, n, 4 * n); dst = rng.integers(0, n, 4 * n)
    keep = src != dst
    edges = np.vstack([src[keep], dst[keep]])
    g = G.Graph(np.arange(n), edges, n)
    f = rng.normal(size=n)
    y = ((g.sp('mean') @ f) > 0).astype(int)
    X = torch.tensor(np.c_[f, rng.normal(size=(n, 3))], dtype=torch.float32)
    tr, te = np.arange(0, 600), np.arange(600, n)
    ap = {}
    for name in ['MLP', 'SAGE', 'GCN']:
        m, _, _ = G.fit(G.make_model(name, 4, seed=0), X, g, tr, y[tr], epochs=150, seed=0)
        from sklearn.metrics import average_precision_score
        ap[name] = average_precision_score(y[te], G.predict(m, X, g)[te])
    assert ap['SAGE'] > ap['MLP'] + 0.2 and ap['GCN'] > ap['MLP'] + 0.1


def test_gpr_gamma_fixed_or_learned():
    edges, _ = _random_graph()
    g = G.Graph(np.arange(60), edges, 60)
    X = torch.randn(60, 5); y = (np.arange(60) % 2)
    for name, learn in [('APPNP', False), ('GPR', True)]:
        m = G.make_model(name, 5, seed=0)
        g0 = m.gamma.detach().clone()
        G.fit(m, X, g, np.arange(60), y, epochs=20, seed=0)
        assert torch.allclose(m.gamma.detach(), g0) != learn


def test_diffusion_energy_and_adaptation():
    edges, _ = _random_graph()
    g = G.Graph(np.arange(60), edges, 60)
    s = np.random.default_rng(0).random(60)
    assert np.allclose(G.diffuse_scores(s, g, 0.0), s)
    has = np.asarray(g.sp('mean').sum(1)).ravel() > 0
    assert np.allclose(G.diffuse_scores(s, g, 1.0)[has], (g.sp('mean') @ s)[has])
    deg = np.asarray(g.undirected().sum(1)).ravel()
    assert G.dirichlet_energy(np.sqrt(1 + deg), g) == pytest.approx(0.0, abs=1e-12)   # vector nằm trong hạch của năng lượng chuẩn hoá theo bậc
    assert G.dirichlet_energy(s, g) > 0
    m = G.make_model('GPR', 5, seed=0)
    g0 = m.gamma.detach().clone()
    m2 = G.adapt_gamma(m, torch.randn(60, 5), g, steps=5, lr=0.05)
    assert torch.allclose(m.gamma.detach(), g0) and not torch.allclose(m2.gamma.detach(), g0)


def test_clipper_uses_train_quantiles_only():
    rng = np.random.default_rng(0)
    tr = rng.normal(size=(1000, 3)); tr[0, 0] = 500.0                    # một giá trị ngoại lai
    te = np.array([[1000.0, -1000.0, 0.5]])
    c = G.Clipper(q=0.01).fit(tr)
    out = c.transform(te)
    assert out[0, 0] == pytest.approx(np.quantile(tr[:, 0], 0.99)) and out[0, 1] == pytest.approx(np.quantile(tr[:, 1], 0.01))
    assert out[0, 2] == pytest.approx(0.5) and c.transform(tr)[:, 0].max() < 500
