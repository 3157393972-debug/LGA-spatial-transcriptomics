#!/usr/bin/env python3
"""Trace Figure 6 means and sample SD to the selected archived pair summaries.

The similarly named GCN entries in cross_method_lga_results.json were produced
by an earlier script and are deliberately excluded. Only the v2 GCN-AE JSON is
used for the published GCN-AE bar.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "figure6"
PAIRS = ("151673->151674", "151674->151675", "151675->151676")
EXPECTED = {
    "PCA": ((0.168, 0.022), (0.236, 0.148)),
    "Random projection": ((0.168, 0.005), (0.191, 0.064)),
    "GCN-AE v2": ((0.166, 0.016), (0.279, 0.223)),
    "VAE": ((0.153, 0.014), (0.211, 0.194)),
}


def run():
    joint = json.loads((ROOT / "cross_method_lga_results.json").read_text())
    gcn = json.loads((ROOT / "cross_method_gcn_results.json").read_text())
    vae = json.loads((ROOT / "vae_lga_results.json").read_text())
    sources = {
        "PCA": [joint[f"pca_{p}"] for p in PAIRS],
        "Random projection": [joint[f"rp_{p}"] for p in PAIRS],
        "GCN-AE v2": [gcn[p] for p in PAIRS],
        "VAE": [vae[p] for p in PAIRS],
    }
    for method, rows in sources.items():
        assert len(rows) == 3
        stages = []
        for field in ("lt_post_rotation", "lt_lga_auto"):
            values = np.array([float(row[field]) for row in rows])
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            stages.append((mean, sd))
        for calculated, published in zip(stages, EXPECTED[method]):
            assert tuple(round(x, 3) for x in calculated) == published, (
                method, calculated, published)
        print(method, "before", *(f"{x:.6f}" for x in stages[0]),
              "after", *(f"{x:.6f}" for x in stages[1]))


if __name__ == "__main__":
    run()
