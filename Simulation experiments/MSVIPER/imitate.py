#!/usr/bin/env python3
import os, glob, random, argparse
from pathlib import Path
import numpy as np
from tree import TreePolicy, obs_to_x

MAX_DEPTH = 12
MIN_LEAF = 20


def chunks(data):
    files = sorted(glob.glob(f"{data}/d_*.npy"))
    if not files:
        raise FileNotFoundError(f"No dataset chunks found in {data}")
    return [os.path.basename(f)[2:7] for f in files]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed
    root = Path(__file__).resolve().parent
    data = root / "_sup_action" / f"seed_{seed}"
    out = root / "models" / f"seed_{seed}" / "msviper_tree.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed)
    ids = chunks(data)
    random.shuffle(ids)

    Xs, As = [], []
    for k, cid in enumerate(ids, 1):
        d = np.load(f"{data}/d_{cid}.npy", mmap_mode="r")
        l = np.load(f"{data}/l_{cid}.npy", mmap_mode="r")
        p = np.load(f"{data}/p_{cid}.npy", mmap_mode="r")
        a = np.load(f"{data}/a_{cid}.npy", mmap_mode="r")

        Xs.append(obs_to_x(d, l, p))
        As.append(np.asarray(a, dtype=np.float32))
        print(f"[load {k:03d}/{len(ids):03d}] chunk={cid}")

    X = np.concatenate(Xs, axis=0)
    A = np.concatenate(As, axis=0)
    print("[train]", X.shape, "->", A.shape)

    tree = TreePolicy(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF, seed=seed)
    tree.fit(X, A)

    pred = tree.model.predict(X[:min(5000, len(X))])
    mse = float(np.mean((pred - A[:len(pred)]) ** 2))
    print(f"[train mse sample] {mse:.6f}")

    tree.save(out)
    print("[saved]", out)


if __name__ == "__main__":
    main()
