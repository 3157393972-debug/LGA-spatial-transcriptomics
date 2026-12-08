"""Alignment arms, perturbation, frozen masks and LT evaluation."""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression

_RAW_TO_SHORT = {
    "Layer_1": "L1", "Layer_2": "L2", "Layer_3": "L3", "Layer_4": "L4",
    "Layer_5": "L5", "Layer_6": "L6", "WM": "WM",
}
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize


def center(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    return H - H.mean(axis=0, keepdims=True)


def zca_whiten(H: np.ndarray, eps: float) -> np.ndarray:
    Hc = center(H)
    cov = Hc.T @ Hc / max(1, Hc.shape[0] - 1)
    U, S, _ = np.linalg.svd(cov, full_matrices=False)
    return Hc @ U @ np.diag(1.0 / np.sqrt(S + eps)) @ U.T


def align_procrustes(Hs: np.ndarray, Ht: np.ndarray, gs: np.ndarray, gt: np.ndarray,
                     zca: bool, cfg: dict) -> dict:
    eps = float(cfg["alignment"]["zca_epsilon"])
    if zca:
        S, T = zca_whiten(Hs, eps), zca_whiten(Ht, eps)
    else:
        S, T = center(Hs), center(Ht)
    common = sorted(set(np.asarray(gs).tolist()) & set(np.asarray(gt).tolist()))
    if len(common) < 2:
        raise ValueError("insufficient common groups")
    Cs = np.asarray([S[gs == g].mean(axis=0) for g in common])
    Ct = np.asarray([T[gt == g].mean(axis=0) for g in common])
    full = bool(cfg["alignment"]["svd_full_matrices"])
    U, sing, Vt = np.linalg.svd(Cs.T @ Ct, full_matrices=full)
    rot = U @ Vt
    return {
        "H_s_aligned": S @ rot,
        "H_t_aligned": T,
        "zca": bool(zca),
        "common_groups": len(common),
        "rank": int(np.sum(sing > 1e-6 * sing[0])) if sing[0] > 0 else 0,
    }


def frozen_common_mask(y_s: np.ndarray, y_t: np.ndarray) -> dict:
    """Target spots whose TRUE label occurs in both source and target."""
    ys = np.asarray(y_s, dtype=str)
    yt = np.asarray(y_t, dtype=str)
    common = sorted(set(ys) & set(yt))
    idx = np.flatnonzero(np.isin(yt, common))
    return {
        "indices": idx,
        "classes": common,
        "sha256": hashlib.sha256(np.ascontiguousarray(idx.astype(np.int64)).tobytes()).hexdigest(),
    }


def transfer_predictions(Hs: np.ndarray, Ht: np.ndarray, y_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    S = normalize(np.asarray(Hs, dtype=np.float64), axis=1)
    T = normalize(np.asarray(Ht, dtype=np.float64), axis=1)
    pred_idx = (T @ S.T).argmax(axis=1)
    return np.asarray(y_s, dtype=str)[pred_idx], pred_idx


def lt_accuracy(Hs: np.ndarray, Ht: np.ndarray, y_s: np.ndarray, y_t: np.ndarray,
                mask_mode: str, frozen: dict | None = None) -> dict:
    pred, pred_idx = transfer_predictions(Hs, Ht, y_s)
    yt = np.asarray(y_t, dtype=str)
    if mask_mode == "frozen_common_class":
        if frozen is None:
            raise ValueError("frozen mask required")
        mask = np.zeros(len(yt), dtype=bool)
        mask[frozen["indices"]] = True
        rule = "frozen_common_class"
    elif mask_mode == "prediction_dependent":
        common = np.intersect1d(np.unique(yt), np.unique(pred))
        mask = np.isin(yt, common) & np.isin(pred, common)
        rule = "prediction_dependent"
    else:
        raise ValueError(mask_mode)
    return {
        "LT": float((pred[mask] == yt[mask]).mean()) if mask.any() else None,
        "n_evaluable": int(mask.sum()),
        "mask_sha256": hashlib.sha256(np.ascontiguousarray(np.flatnonzero(mask).astype(np.int64)).tobytes()).hexdigest(),
        "rule": rule,
        "pred": pred,
        "pred_idx": pred_idx,
    }


def balanced_accuracy(pred: np.ndarray, y_true: np.ndarray, labels) -> float | None:
    """Unweighted mean recall over the annotated target classes present."""
    return balanced_accuracy_report(pred, y_true, labels)["BA"]


def short_labels(y) -> np.ndarray:
    return np.asarray([_RAW_TO_SHORT.get(str(v), str(v)) for v in y], dtype=str)


def all_annotated_mask(y_t, labels, cfg: dict) -> dict:
    """All annotated target spots whose mapped label is in the declared BA set."""
    import collections

    yt = short_labels(y_t)
    declared = [str(v) for v in labels]
    mask = np.isin(yt, declared)
    idx = np.flatnonzero(mask)
    counts = collections.Counter(yt[mask].tolist())
    return {
        "indices": idx,
        "classes": declared,
        "present_classes": sorted(counts),
        "missing_classes": sorted(set(declared) - set(counts)),
        "class_counts": {c: int(counts.get(c, 0)) for c in declared},
        "unmapped_labels": sorted({str(v) for v in np.asarray(y_t)
                                   if str(v) not in _RAW_TO_SHORT and str(v) not in declared}),
        "n_target_spots": int(len(yt)),
        "n_evaluable": int(len(idx)),
        "sha256": hashlib.sha256(np.ascontiguousarray(idx.astype(np.int64)).tobytes()).hexdigest(),
        "definition": cfg["evaluation"]["all_annotated_mask_definition"],
        "ba_class_set": declared,
        "ba_missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
    }


def balanced_accuracy_report(pred, y_true, labels) -> dict:
    """Independent-by-construction BA: skip absent classes, never fake a zero recall."""
    pred = short_labels(pred)
    yt = short_labels(y_true)
    declared = [str(v) for v in labels]
    recalls, present, missing = {}, [], []
    for lab in declared:
        m = yt == lab
        if m.any():
            recalls[lab] = float((pred[m] == lab).mean())
            present.append(lab)
        else:
            missing.append(lab)
    return {
        "BA": float(np.mean(list(recalls.values()))) if recalls else None,
        "per_class_recall": recalls,
        "present_classes": present,
        "missing_classes": missing,
        "n_classes_scored": len(present),
        "ba_class_set": declared,
        "ba_missing_class_policy": "skip_absent_classes_and_record_absent_classes",
    }


def conditional_trigger(Hs: np.ndarray, Ht: np.ndarray | None, tau: float, rule: str) -> dict:
    """Two documented conditional-ZCA rules; no silent substitution."""
    def cov(H):
        Z = np.asarray(H, dtype=np.float64)
        Z = Z - Z.mean(axis=0, keepdims=True)
        return Z.T @ Z / max(1, Z.shape[0] - 1)

    Cs, Ct = cov(Hs), cov(Ht) if Ht is not None else None
    if rule == "single_slice_vs_identity":
        d = Cs.shape[0]
        ds = float(np.linalg.norm(Cs - np.eye(d), "fro") /
                   max(float(np.linalg.norm(Cs, "fro")), float(np.sqrt(d))))
        if Ct is None:
            dt = ds
        else:
            dt = float(np.linalg.norm(Ct - np.eye(d), "fro") /
                       max(float(np.linalg.norm(Ct, "fro")), float(np.sqrt(d))))
        return {"rule": rule, "distance": max(ds, dt), "active": bool(max(ds, dt) > float(tau)),
                "distance_source": ds, "distance_target": dt, "per_slice": True}
    if rule == "inter_slice":
        if Ct is None:
            raise ValueError("inter_slice rule needs both slices")
        d = float(np.linalg.norm(Cs - Ct, "fro") /
                  max(float(np.linalg.norm(Cs, "fro")), float(np.linalg.norm(Ct, "fro")), 1e-12))
        return {"rule": rule, "distance": d, "active": bool(d > float(tau)), "per_slice": False,
                "distance_source": None, "distance_target": None}
    raise ValueError(rule)


def orthogonal_rotations(d: int, cfg: dict) -> np.ndarray:
    p = cfg["perturbation"]
    seed = int(p["rotation_seed"]) * int(p["rotation_seed_multiplier"])
    rng = np.random.RandomState(seed)
    n = int(p["n_rotations"])
    out = np.empty((n, d, d), dtype=np.float64)
    for i in range(n):
        A = rng.randn(d, d)
        Q, _ = np.linalg.qr(A)
        out[i] = Q
    return out


def orthogonality_error(Q: np.ndarray) -> float:
    return float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[0]))))


def probe_accuracy(H: np.ndarray, y: np.ndarray, seed: int) -> float:
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, random_state=int(seed), stratify=np.asarray(y))
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=int(seed))
    clf.fit(H[tr], np.asarray(y)[tr])
    return float(clf.score(H[te], np.asarray(y)[te]))
