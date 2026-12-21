"""K-means++ tự cài đặt bằng NumPy (phân cụm, Chương 6 bài giảng)."""
import numpy as np


def kmeans(X: np.ndarray, k: int, seed: int = 0, max_iter: int = 50, tol: float = 1e-4, n_init: int = 3):
    """X: (N, D) float. Trả về (labels (N,), centers (k, D)) của lần chạy có inertia nhỏ nhất."""
    X = X.astype(np.float32)
    best = None
    rng = np.random.default_rng(seed)
    for _ in range(n_init):
        centers = _init_pp(X, k, rng)
        for _ in range(max_iter):
            d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = d.argmin(axis=1)
            new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                            for j in range(k)], dtype=np.float32)
            shift = np.abs(new - centers).max()
            centers = new
            if shift < tol:
                break
        inertia = d[np.arange(len(X)), labels].sum()
        if best is None or inertia < best[0]:
            best = (inertia, labels, centers)
    return best[1], best[2]


def _init_pp(X, k, rng):
    """Khởi tạo K-means++: tâm sau chọn với xác suất tỉ lệ bình phương khoảng cách tới tâm gần nhất."""
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(axis=2), axis=1)
        p = d / d.sum() if d.sum() > 0 else np.full(len(X), 1 / len(X))
        centers.append(X[rng.choice(len(X), p=p)])
    return np.array(centers, dtype=np.float32)
