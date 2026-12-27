# -*- coding: utf-8 -*-
"""GNN dùng chung cho bước 19–23: đồ thị, mô hình, huấn luyện (PyTorch bản CPU).

Tự viết bằng ma trận thưa thay vì dùng PyTorch Geometric: mỗi lớp chỉ vài dòng, dễ kiểm thử và không thêm phụ thuộc
biên dịch. Đồ thị Elliptic++ không có cạnh nối hai step khác nhau, nên chạy mô hình trên đồ thị con của một khoảng step
cho đúng kết quả như chạy trên toàn đồ thị (kiểm tra trong tests/test_gnn.py và ở bước 20).

Không dùng BatchNorm: chuẩn hoá theo lô trên toàn đồ thị sẽ trộn thống kê của nút test vào lúc huấn luyện (một nguồn rò rỉ
đã gặp trong các bài công bố về Elliptic). Tệp này nằm ngoài elliptic_utils.py để sửa nó không làm mất cache của bước 1–18;
các bước GNN đưa tệp này vào danh sách phụ thuộc của cache.
"""
import copy
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

warnings.filterwarnings('ignore', message='Sparse CSR tensor support is in beta state')
torch.sparse.check_sparse_tensor_invariants.disable()      # chỉ số CSR tự dựng từ scipy, đã hợp lệ


# ----------------------------------------------------------------------------------------------
# Đồ thị
# ----------------------------------------------------------------------------------------------
def _row_normalize(A):
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
    return sp.diags(inv.astype(np.float32)) @ A


def _to_torch(M):
    M = sp.csr_matrix(M, dtype=np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                   torch.from_numpy(M.data), size=M.shape)


class Graph:
    """Đồ thị con trên ``idx`` (chỉ số nút gốc); chỉ giữ cạnh có cả hai đầu thuộc ``idx``. Nút được đánh lại 0..n−1 theo
    thứ tự của ``idx``.

    Các ma trận lan truyền (tính một lần, lưu lại):
    - 'sym':  D^−1/2 (A + Aᵀ + I) D^−1/2, vô hướng, có vòng lặp (GCN, GPR-GNN): bộ lọc thông thấp.
    - 'mean': trung bình hàng xóm vô hướng, không vòng lặp (XGB-Graph, DAPS).
    - 'in':   hàng v = trung bình các u có cạnh u → v;  'out': hàng v = trung bình các w có cạnh v → w (GraphSAGE có hướng).
    Nút không có hàng xóm theo loại đó có hàng toàn 0.
    """

    def __init__(self, idx, edges, n_total):
        self.idx = np.asarray(idx)
        self.n = len(self.idx)
        pos = np.full(n_total, -1, dtype=np.int64)
        pos[self.idx] = np.arange(self.n)
        s, d = pos[edges[0]], pos[edges[1]]
        keep = (s >= 0) & (d >= 0)
        self.src, self.dst = s[keep], d[keep]
        self._sp, self._t = {}, {}

    def sp(self, kind):
        if kind not in self._sp:
            n, one = self.n, np.ones(len(self.src), dtype=np.float32)
            A = sp.coo_matrix((one, (self.src, self.dst)), shape=(n, n))
            if kind == 'sym':
                A = ((A + A.T + sp.eye(n, dtype=np.float32)) > 0).astype(np.float32)
                dinv = (1.0 / np.sqrt(np.asarray(A.sum(1)).ravel())).astype(np.float32)
                M = sp.diags(dinv) @ A @ sp.diags(dinv)
            elif kind == 'mean':
                A = ((A + A.T) > 0).astype(np.float32)
                A.setdiag(0); A.eliminate_zeros()
                M = _row_normalize(A)
            elif kind in ('in', 'out'):
                r, c = (self.dst, self.src) if kind == 'in' else (self.src, self.dst)
                M = _row_normalize((sp.coo_matrix((one, (r, c)), shape=(n, n)).tocsr() > 0).astype(np.float32))
            else:
                raise ValueError(f'Loại ma trận không hỗ trợ: {kind}')
            self._sp[kind] = sp.csr_matrix(M, dtype=np.float32)
        return self._sp[kind]

    def mat(self, kind):
        """Ma trận lan truyền dạng tensor thưa CSR của PyTorch."""
        if kind not in self._t:
            self._t[kind] = _to_torch(self.sp(kind))
        return self._t[kind]

    def undirected(self):
        """Ma trận kề vô hướng nhị phân, không vòng lặp."""
        return (self.sp('mean') > 0).astype(np.float32)


def shuffle_edges(edges, step, seed=0):
    """Xáo trộn cạnh giữ nguyên bậc vào và bậc ra của mọi nút, trong từng step (mô hình cấu hình): hoán vị đầu đích của các
    cạnh cùng step. Bậc giữ nguyên nhưng 'ai nối với ai' bị phá, nên đây là đối chứng cho thông tin cấu trúc thật."""
    rng = np.random.default_rng(seed)
    src, dst = edges
    out, s = dst.copy(), step[src]
    for t in np.unique(s):
        m = np.where(s == t)[0]
        out[m] = dst[rng.permutation(m)]
    return np.vstack([src, out])


class Clipper:
    """Cắt đuôi đặc trưng cho mạng nơ-ron: giới hạn mỗi cột trong [phân vị q; 1 − q] học từ train (mặc định 0,1% và 99,9%).

    Nhiều đặc trưng local/aggregate của Elliptic có giá trị tới vài trăm độ lệch chuẩn (phân vị 99,9% chỉ khoảng 4–6). Cây quyết định chỉ dùng
    thứ tự giá trị nên không bị ảnh hưởng; mạng nơ-ron thì có, nhất là khi cộng dồn qua hàng xóm. Áp dụng như nhau cho MLP và mọi GNN.
    """

    def __init__(self, q=0.001):
        self.q = q

    def fit(self, Z):
        self.lo_, self.hi_ = np.quantile(Z, self.q, axis=0), np.quantile(Z, 1 - self.q, axis=0)
        return self

    def transform(self, Z):
        return np.clip(Z, self.lo_, self.hi_).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Mô hình: 2 lớp ẩn 64 chiều + đầu ra tuyến tính (cùng khung cho mọi mô hình để so sánh công bằng)
# ----------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Đối chứng: cùng kích thước với các GNN nhưng không dùng đồ thị."""

    def __init__(self, d, h=64, p=0.5, layers=2):
        super().__init__()
        self.p = p
        self.lins = nn.ModuleList([nn.Linear(d, h)] + [nn.Linear(h, h) for _ in range(layers - 1)])
        self.head = nn.Linear(h, 1)

    def embed(self, x, g):
        for lin in self.lins:
            x = F.dropout(F.relu(lin(x)), self.p, self.training)
        return x

    def forward(self, x, g):
        return self.head(self.embed(x, g)).squeeze(-1)


class GCN(MLP):
    """Kipf & Welling (2017): H' = ReLU(Â·H·W) với Â chuẩn hoá đối xứng có vòng lặp. Mỗi lớp trộn nút với hàng xóm (thông thấp)."""

    def embed(self, x, g):
        A = g.mat('sym')
        for lin in self.lins:
            x = F.dropout(F.relu(torch.sparse.mm(A, lin(x))), self.p, self.training)
        return x


class SAGE(MLP):
    """GraphSAGE có hướng (Hamilton et al. 2017): trọng số riêng cho chính nút, trung bình hàng xóm vào và trung bình hàng xóm ra.
    Tách 'bản thân' khỏi 'hàng xóm' để hàng xóm khác lớp không kéo biểu diễn của nút đi (thiết kế cho đồ thị dị loại, Zhu et al. 2020)."""

    def __init__(self, d, h=64, p=0.5, layers=2):
        super().__init__(d, h, p, layers)
        dims = [d] + [h] * layers
        self.lins = nn.ModuleList([nn.Linear(3 * a, b) for a, b in zip(dims[:-1], dims[1:])])

    def embed(self, x, g):
        Ai, Ao = g.mat('in'), g.mat('out')
        for lin in self.lins:
            x = F.dropout(F.relu(lin(torch.cat([x, torch.sparse.mm(Ai, x), torch.sparse.mm(Ao, x)], 1))), self.p, self.training)
        return x


class GPR(nn.Module):
    """GPR-GNN (Chien et al. 2021): Z = Σ_k γ_k·Â^k·MLP(X), lan truyền logit của MLP qua K bước.

    γ khởi tạo theo PageRank cá nhân hoá (α = 0,1).
    - learn=True: γ học được và có thể âm, nên học được cả bộ lọc thông cao (cùng ý với AGDN: trọng số theo bước nhảy).
    - learn=False: γ cố định = khuếch tán PageRank (APPNP, Klicpera et al. 2019), bộ lọc thông thấp cùng họ với GRAND/ADGNN.
    """

    def __init__(self, d, h=64, p=0.5, K=10, alpha=0.1, learn=True):
        super().__init__()
        self.p, self.K = p, K
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, 1)
        g = alpha * (1 - alpha) ** np.arange(K + 1)
        g[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(g, dtype=torch.float32), requires_grad=learn)

    def base(self, x):
        return self.l2(F.dropout(F.relu(self.l1(x)), self.p, self.training)).squeeze(-1)

    def propagate(self, z, g):
        A, hk, out = g.mat('sym'), z, self.gamma[0] * z
        for k in range(1, self.K + 1):
            hk = torch.sparse.mm(A, hk.unsqueeze(1)).squeeze(1)
            out = out + self.gamma[k] * hk
        return out

    def forward(self, x, g):
        return self.propagate(self.base(x), g)


def make_model(name, d, seed, **kw):
    """Tạo mô hình với khởi tạo theo ``seed``. name: 'MLP', 'GCN', 'SAGE', 'GPR' (γ học được), 'APPNP' (γ cố định)."""
    torch.manual_seed(seed)
    if name == 'APPNP':
        return GPR(d, learn=False, **kw)
    return {'MLP': MLP, 'GCN': GCN, 'SAGE': SAGE, 'GPR': GPR}[name](d, **kw)


# ----------------------------------------------------------------------------------------------
# Huấn luyện và dự đoán
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, x, g):
    """Xác suất illicit cho mọi nút của ``g`` (chế độ eval: tắt dropout)."""
    model.eval()
    return torch.sigmoid(model(x, g)).numpy()


@torch.no_grad()
def logits(model, x, g):
    model.eval()
    return model(x, g).numpy()


def fit(model, x, g, idx, y, val=None, epochs=300, patience=30, lr=0.01, wd=5e-4, seed=0):
    """Huấn luyện full-batch, BCE có trọng số lớp (licit / illicit của train; SMOTE không áp dụng được cho đồ thị).

    idx: vị trí (trong ``g``) của các nút có nhãn dùng để tính mất mát; y: nhãn 0/1 tương ứng.
    val = (x_val, g_val, idx_val, y_val): dừng sớm theo PR-AUC val (kiên nhẫn ``patience`` vòng), khôi phục trọng số tốt nhất.
    Không có val thì chạy đúng ``epochs`` vòng (lần huấn luyện cuối, số vòng chọn trên các fold dev).
    Trả về (mô hình, số vòng tốt nhất, lịch sử PR-AUC val).
    """
    torch.manual_seed(seed)
    idx_t, y_t = torch.as_tensor(np.asarray(idx)), torch.as_tensor(np.asarray(y), dtype=torch.float32)
    pw = torch.tensor(float((np.asarray(y) == 0).sum()) / max(float(np.asarray(y).sum()), 1.0))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    best, best_ep, best_state, hist = -np.inf, epochs, None, []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x, g)[idx_t], y_t, pos_weight=pw)
        loss.backward()
        opt.step()
        if val is not None:
            ap = average_precision_score(val[3], predict(model, val[0], val[1])[val[2]])
            hist.append(ap)
            if ap > best:
                best, best_ep, best_state = ap, ep, copy.deepcopy(model.state_dict())
            elif ep - best_ep >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (best_ep if val is not None else epochs), hist


# ----------------------------------------------------------------------------------------------
# Phân tích và mở rộng
# ----------------------------------------------------------------------------------------------
def neighbor_means(x, g, hops=2):
    """[TB hàng xóm 1 bước, TB 2 bước] của ma trận đặc trưng x (kiểu GADBench: x‖Ax‖A²x với A = TB hàng xóm vô hướng)."""
    M, h, out = g.sp('mean'), np.asarray(x, dtype=np.float32), []
    for _ in range(hops):
        h = M @ h
        out.append(h)
    return np.hstack(out)


def dirichlet_energy(h, g):
    """Năng lượng Dirichlet chuẩn hoá theo bậc (Rusch et al. 2023), chia cho ||h||² để không phụ thuộc thang đo.
    Nhỏ nghĩa là các nút kề nhau có biểu diễn gần như nhau, tức đã bị làm mượt (oversmoothing)."""
    h = np.asarray(h, dtype=np.float64).reshape(g.n, -1)
    A = g.undirected()
    ht = h / np.sqrt(1.0 + np.asarray(A.sum(1)).ravel())[:, None]
    i, j = sp.triu(A, k=1).nonzero()
    return float(((ht[i] - ht[j]) ** 2).sum() / max((h ** 2).sum(), 1e-12))


def diffuse_scores(s, g, lam):
    """DAPS (Zargarbashi et al., ICML 2023): ŝ = (1 − λ)·s + λ·TB(s của hàng xóm). Nút không có hàng xóm giữ nguyên s.
    Dựa trên giả định đồng loại: hàng xóm có điểm giống nhau."""
    s = np.asarray(s, dtype=np.float64)
    M = g.sp('mean')
    has = np.asarray(M.sum(1)).ravel() > 0
    return np.where(has, (1 - lam) * s + lam * (M @ s), s)


def pic_loss(z, thr_logit=0.0):
    """Mất mát phân cụm theo dự đoán (PIC) kiểu Matcha (Bao et al., ICLR 2025): phương sai trong cụm / phương sai tổng, với
    cụm là lớp dự đoán (logit > ngưỡng). Không cần nhãn."""
    c = z.detach() > thr_logit
    total = ((z - z.mean()) ** 2).sum().clamp_min(1e-12)
    within = sum(((z[m] - z[m].mean()) ** 2).sum() for m in (c, ~c) if int(m.sum()) > 1)
    return within / total


def adapt_gamma(model, x, g, steps=20, lr=0.01, thr_logit=0.0):
    """Thích nghi lúc dự đoán kiểu Matcha cho GPR (bản rút gọn): chỉ cập nhật γ (trọng số bước nhảy) trên đồ thị của step mới
    bằng mất mát PIC, phần MLP giữ nguyên. Trả về bản sao đã thích nghi; mô hình gốc không đổi."""
    m = copy.deepcopy(model)
    m.eval()
    m.gamma.requires_grad_(True)
    with torch.no_grad():
        z0 = m.base(x)
    opt = torch.optim.Adam([m.gamma], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = pic_loss(m.propagate(z0, g), thr_logit)
        loss.backward()
        opt.step()
    return m
