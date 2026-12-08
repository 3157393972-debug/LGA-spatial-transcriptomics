"""Shared fixed common-class target scorer (main-experiment protocol).

Mask: target spots whose anatomical class is present in BOTH sections,
fixed before alignment. The SAME target mask is used for Baseline,
Oracle, Auto and ablation arms.

Direction: target spot -> nearest source spot (Source -> Target transfer).
"""
import numpy as np
from sklearn.preprocessing import normalize


def fixed_common_mask(labels_s, labels_t):
    """Return (mask_t, common_classes). mask_t: boolean over target spots."""
    common = np.intersect1d(np.unique(labels_s), np.unique(labels_t))
    mask_t = np.isin(labels_t, common)
    return mask_t, common


def lt_target_fixed(H_s, H_t, labels_s, labels_t, mask_t):
    """LT over the fixed target mask. Returns (lt, n_mask)."""
    H_s_n = normalize(H_s, norm="l2", axis=1)
    H_t_n = normalize(H_t, norm="l2", axis=1)
    nn = (H_t_n @ H_s_n.T).argmax(axis=1)
    pred = labels_s[nn]
    n = int(mask_t.sum())
    if n == 0:
        return 0.0, n
    return float(np.mean(labels_t[mask_t] == pred[mask_t])), n
