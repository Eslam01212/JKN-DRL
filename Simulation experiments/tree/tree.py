import pickle
import numpy as np
from sklearn.tree import DecisionTreeRegressor

POOL_H, POOL_W = 8, 10


def _batch(x):
    x = np.asarray(x, dtype=np.float32)
    return x[None] if x.ndim in (1, 3) else x


def pool_depth(depth, ph=POOL_H, pw=POOL_W):
    d = _batch(depth)                       # (B,1,H,W)
    B, C, H, W = d.shape
    h, w = (H // ph) * ph, (W // pw) * pw
    d = d[:, :, :h, :w]
    d = d.reshape(B, C, ph, h // ph, pw, w // pw).mean(axis=(3, 5))
    return d.reshape(B, -1).astype(np.float32)


def obs_to_x(depth, lidar, prop):
    d = pool_depth(depth)
    l = _batch(lidar).reshape(d.shape[0], -1).astype(np.float32)
    p = _batch(prop).reshape(d.shape[0], -1).astype(np.float32)
    return np.concatenate([d, l, p], axis=1).astype(np.float32)


class TreePolicy:
    def __init__(self, max_depth=12, min_samples_leaf=20, seed=42):
        self.model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=seed,
        )

    def fit(self, X, A):
        self.model.fit(X, A)
        return self

    def predict(self, obs):
        x = obs_to_x(obs["depth"], obs["lidar"], obs["prop"])
        a = self.model.predict(x).astype(np.float32)
        a = np.clip(a, -1.0, 1.0)
        return a[0] if a.shape[0] == 1 else a

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
