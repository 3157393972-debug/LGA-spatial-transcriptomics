#!/usr/bin/env python3
"""Verify the CURRENT Figure 6 (centered Procrustes + union-kNN GCN-AE).

PCA / random projection / VAE come from the center batch (graph-free);
GCN-AE comes from the union-kNN refit batch. The two batches are NOT
interchangeable: mixing them with the historical i<j batch changes the numbers.

Exit code 0 only if all four before/after means round to the values printed
in the manuscript (tolerance 5e-4).
"""
import csv, hashlib, json, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = ("151673->151674", "151674->151675", "151675->151676")
EXPECTED = {
    "PCA": (0.161, 0.235),
    "Random projection": (0.165, 0.190),
    "GCN-AE": (0.172, 0.284),
    "VAE": (0.156, 0.247),
}
ENTRY_SHA = {
    "data.py": "afd0e78933f4015489679497d11eb5bed1caec850070f4f531d096ed8ee63d0c",
    "union_graph.py": "b59ebbdc5ba8d0af368792d42a75876250bb60c4c1eff19241828f3df17edef8",
}


def main() -> int:
    center = json.loads((HERE / "records_src/figure6_center_records.json").read_text())
    gcn = json.loads((HERE / "records_src/figure6_union_gcn_records.json").read_text())
    src = {
        "PCA": [center[f"pca_{p}"] for p in PAIRS],
        "Random projection": [center[f"rp_{p}"] for p in PAIRS],
        "GCN-AE": [gcn[f"gcn_ae_{p}"] for p in PAIRS],
        "VAE": [center[f"vae_{p}"] for p in PAIRS],
    }
    ok = True
    for name, rows in src.items():
        assert len(rows) == 3, name
        before = [float(r["lt_post_rotation"]) for r in rows]
        after = [float(r["lt_lga_auto"]) for r in rows]
        mb, ma = st.mean(before), st.mean(after)
        eb, ea = EXPECTED[name]
        hit = abs(mb - eb) <= 5e-4 and abs(ma - ea) <= 5e-4
        ok &= hit
        print(f"{name:<18} before {mb:.6f} (paper {eb})  after {ma:.6f} (paper {ea})  {'OK' if hit else 'MISMATCH'}")

    ent = json.loads((HERE / "entry/ENTRY_SHA256.json").read_text())
    for n, want in ENTRY_SHA.items():
        got = ent.get(n)
        hit = got == want
        ok &= hit
        print(f"entry {n:<16} {'OK' if hit else 'MISMATCH'}  {got}")

    with open(HERE / "figure6_current_paired_records.csv", encoding="utf-8") as f:
        n = sum(1 for _ in csv.DictReader(f))
    print(f"paired records: {n}")
    ok &= n == 12
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
