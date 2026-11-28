#!/usr/bin/env python3
"""Evaluate six optimal Procrustes completions on paired union-kNN latents."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PAIRS = (("donor1", "151507", "151508"),
         ("donor2", "151669", "151670"))
SEEDS = (42, 123, 456)
LAYERS = tuple(f"Layer_{i}" for i in range(1, 7)) + ("WM",)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def whiten(h: np.ndarray) -> np.ndarray:
    centered = h - h.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / (len(h) - 1)
    u, s, _ = np.linalg.svd(covariance, full_matrices=False)
    return centered @ u @ np.diag(1.0 / np.sqrt(s + 1e-8)) @ u.T


def lt_dynamic(source, target, labels_s, labels_t):
    source = source / (np.linalg.norm(source, axis=1, keepdims=True) + 1e-12)
    target = target / (np.linalg.norm(target, axis=1, keepdims=True) + 1e-12)
    ys = np.asarray(labels_s, dtype=str)
    yt = np.asarray(labels_t, dtype=str)
    predictions = ys[(target @ source.T).argmax(axis=1)]
    common = np.intersect1d(np.unique(yt), np.unique(predictions))
    mask = np.isin(yt, common) & np.isin(predictions, common)
    return {"LT": float(np.mean(yt[mask] == predictions[mask])) if mask.any() else 0.0,
            "n_scored": int(mask.sum())}


def completion_rotations(cs, ct, seed, rotation_index):
    u, singular, vt = np.linalg.svd(cs.T @ ct, full_matrices=True)
    rank = int(np.sum(singular > 1e-6 * singular[0])) if singular[0] > 0 else 0
    u0, v0t = u[:, rank:], vt[rank:, :]
    base = u[:, :rank] @ vt[:rank, :]
    svd = u @ vt
    a, _, bt = np.linalg.svd(v0t @ u0, full_matrices=False)
    minimum_change = base + u0 @ (bt.T @ a.T) @ v0t
    variants = {"numerical_SVD": svd, "minimum_change": minimum_change}
    for null_index in range(4):
        rng = np.random.default_rng(seed * 100000 + rotation_index * 10 + null_index)
        q, _ = np.linalg.qr(rng.normal(size=(len(u0.T), len(u0.T))))
        variants[f"null_rotation_{null_index + 1}"] = base + u0 @ q @ v0t
    objective = np.linalg.norm(cs @ svd - ct, ord="fro")
    for name, rotation in variants.items():
        if np.linalg.norm(rotation.T @ rotation - np.eye(len(rotation)), ord="fro") > 1e-9:
            raise AssertionError(f"Not orthogonal: {name}")
        if abs(np.linalg.norm(cs @ rotation - ct, ord="fro") - objective) > 1e-8:
            raise AssertionError(f"Not an optimal completion: {name}")
    return rank, variants


def one_npz(path: Path) -> list[dict]:
    # Read only the hash-verified, study-generated NPZ files.
    with np.load(path, allow_pickle=True) as npz:
        hs, ht = npz["H_s"], npz["H_t"]
        auto_s = np.asarray(npz["auto_s"], dtype=str)
        auto_t = np.asarray(npz["auto_t"], dtype=str)
        labels_s = np.asarray(npz["labels_s"], dtype=str)
        labels_t = np.asarray(npz["labels_t"], dtype=str)
        seed = int(npz["seed"])
        pair = str(npz["pair"])
        donor = str(npz["donor"])
    if hs.shape[1] != ht.shape[1] or hs.shape[1] != 32:
        raise ValueError(f"Unexpected latent dimensions: {path}")
    groups = [g for g in LAYERS if g in set(auto_s) & set(auto_t)]
    rng = np.random.RandomState(seed * 1000)
    records = []
    for i in range(10):
        q, _ = np.linalg.qr(rng.randn(hs.shape[1], hs.shape[1]))
        source = whiten(hs @ q)
        target = whiten(ht)
        cs = np.array([source[auto_s == g].mean(axis=0) for g in groups])
        ct = np.array([target[auto_t == g].mean(axis=0) for g in groups])
        rank, rotations = completion_rotations(cs, ct, seed, i)
        for name, rotation in rotations.items():
            outcome = lt_dynamic(source @ rotation, target, labels_s, labels_t)
            records.append({"donor": donor, "pair": pair, "seed": seed,
                            "rotation": i, "completion": name, "rank": rank,
                            **outcome})
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path,
                    help="Stage-D SHA256SUMS.txt; verify the NPZ before allowing pickle")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    manifest = {}
    for line in args.manifest.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        manifest[relative.removeprefix("./")] = digest
    rows, hashes = [], {}
    for donor, sid, tid in PAIRS:
        for seed in SEEDS:
            p = args.latent_dir / f"{donor}_{sid}_to_{tid}_seed{seed}.npz"
            relative = f"s1b_latent/latent/{p.name}"
            expected = manifest.get(relative)
            if expected is None or sha256(p) != expected:
                raise ValueError(f"NPZ missing or SHA mismatch: {relative}")
            hashes[p.name] = expected
            rows.extend(one_npz(p))
    result = {"graph_rule": "symmetrized_union_knn",
              "protocol": "paired full ZCA, seven ordered spatial groups, target-to-source dynamic-mask anatomical LT",
              "pair_seed_records": len(PAIRS) * len(SEEDS),
              "rotations_per_pair_seed": 10,
              "null_rotations": "four seeded QR completions in the 32-rank residual subspace",
              "input_sha256": hashes, "records": rows, "summary": []}
    for donor, sid, tid in PAIRS:
        pair = f"{sid}->{tid}"
        subset = [r for r in rows if r["pair"] == pair]
        means = {name: float(np.mean([r["LT"] for r in subset if r["completion"] == name]))
                 for name in ("numerical_SVD", "minimum_change",
                              "null_rotation_1", "null_rotation_2",
                              "null_rotation_3", "null_rotation_4")}
        result["summary"].append({"pair": pair, "n_seeds": len(SEEDS),
                                  "rank_distribution": sorted(set(r["rank"] for r in subset)),
                                  "mean_LT": means,
                                  "six_completion_range": [min(means.values()), max(means.values())]})
    if len(rows) != 2 * 3 * 10 * 6:
        raise AssertionError("Missing completion records")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
