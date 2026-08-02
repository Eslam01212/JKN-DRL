#!/usr/bin/env python3
import os, glob, random
import numpy as np
from tree import TreePolicy, obs_to_x

DATA = "./_sup_action"
OUT = "./msviper_tree.pkl"
SEED = 42
MAX_DEPTH = 12
MIN_LEAF = 20


def chunks():
    files = sorted(glob.glob(f"{DATA}/d_*.npy"))
    if not files:
        raise FileNotFoundError(f"No dataset chunks found in {DATA}")
    return [os.path.basename(f)[2:7] for f in files]


def main():
    random.seed(SEED); np.random.seed(SEED)
    ids = chunks()
    random.shuffle(ids)

    Xs, As = [], []
    for k, cid in enumerate(ids, 1):
        d = np.load(f"{DATA}/d_{cid}.npy", mmap_mode="r")
        l = np.load(f"{DATA}/l_{cid}.npy", mmap_mode="r")
        p = np.load(f"{DATA}/p_{cid}.npy", mmap_mode="r")
        a = np.load(f"{DATA}/a_{cid}.npy", mmap_mode="r")

        Xs.append(obs_to_x(d, l, p))
        As.append(np.asarray(a, dtype=np.float32))
        print(f"[load {k:03d}/{len(ids):03d}] chunk={cid}")

    X = np.concatenate(Xs, axis=0)
    A = np.concatenate(As, axis=0)
    print("[train]", X.shape, "->", A.shape)

    tree = TreePolicy(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF, seed=SEED)
    tree.fit(X, A)

    pred = tree.model.predict(X[:min(5000, len(X))])
    mse = float(np.mean((pred - A[:len(pred)]) ** 2))
    print(f"[train mse sample] {mse:.6f}")

    tree.save(OUT)
    print("[saved]", OUT)


if __name__ == "__main__":
    main()
