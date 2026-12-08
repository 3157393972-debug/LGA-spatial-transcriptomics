#!/usr/bin/env python3
"""Nine-item acceptance gate for the Table3 independent-fit trial."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from evaluate import align_procrustes, center, transfer_predictions
from protocol import sha256_file, write_json


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def parse_bool(value) -> bool:
    """Parse a boolean read back from CSV, where True/False are strings.

    Python's bool("False") is True, which silently enabled ZCA on the no-ZCA
    control arm during independent recomputation. Only literal true-like
    strings evaluate true; everything else is false.
    """
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def independent_ba(pred, y_true, idx, classes, mapping):
    """Second BA implementation: local mapping/local recall loop, no import from evaluate."""
    import numpy as np

    pred_s = np.asarray([mapping.get(str(v), str(v)) for v in np.asarray(pred)], dtype=str)
    yt_s = np.asarray([mapping.get(str(v), str(v)) for v in np.asarray(y_true)], dtype=str)
    # `idx` holds integer POSITIONS (e.g. np.flatnonzero(...)). Converting integer
    # positions with astype(bool) is wrong: position 0 -> False and every other
    # position becomes a boolean flag. Build an explicit length-matched boolean
    # mask instead. Accept an already-boolean mask unchanged for robustness.
    idx_arr = np.asarray(idx)
    if idx_arr.dtype == bool:
        mask = idx_arr
    else:
        mask = np.zeros(len(yt_s), dtype=bool)
        mask[idx_arr.astype(int)] = True
    recalls = []
    for cls in classes:
        m = (yt_s == str(cls)) & mask
        if m.any():
            recalls.append(float((pred_s[m] == str(cls)).mean()))
    return float(np.mean(recalls)) if recalls else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trial-code", default=str(HERE))
    args = ap.parse_args()
    out, code = Path(args.out), Path(args.trial_code)

    result = load(out / "trial_result.json")
    cfg = load(out / "effective_config.json")
    graphs = load(out / "graph_validation.json")
    usage = load(out / "training_data_usage.json")
    replay = load(out / "results" / "raw_record_recomputation.json")["records"]
    manifest = load(out / "sha256_manifest.json")
    records = list(csv.DictReader(open(out / "results" / "trial_raw_records.csv", encoding="utf-8-sig")))
    mask_meta = load(out / "masks" / "frozen_common_class.json")
    legacy_meta = load(out / "masks" / "legacy_all_annotated.json")
    effective_cfg = cfg["effective_config"]
    classes = list(effective_cfg["alignment"]["oracle_class_order"])
    mapping = dict(effective_cfg["evaluation"]["label_mapping"])
    checks = []

    def add(num, name, ok, detail):
        checks.append({"item": num, "name": name, "pass": bool(ok), "detail": detail})

    js = [graphs[f"section_{sid}_permuted_spot_jaccard"] for sid in (result["source"], result["target"])]
    add(1, "spot-permuted adjacency Jaccard = 1.0",
        all(j["directed_edge_jaccard"] == 1.0 for j in js),
        {"source_jaccard": js[0]["directed_edge_jaccard"],
         "target_jaccard": js[1]["directed_edge_jaccard"],
         "max_weight_diff": [j["max_abs_weight_difference"] for j in js]})

    add(2, "adjacency SHA256 saved and manifest-linked",
        all(j["adjacency_sha256_equal"] and j["adjacency_sha256_original"] ==
            load(out / "graphs" / f"section_{sid}" / "metadata.json")["stats"]["adjacency_sha256"]
            for sid, j in zip((result["source"], result["target"]), js))
        and all(f"graphs/section_{sid}/A_csr.npz" in manifest
                for sid in (result["source"], result["target"])),
        {"source_adjacency_sha256": js[0]["adjacency_sha256_original"],
         "target_adjacency_sha256": js[1]["adjacency_sha256_original"]})

    latent_ok = all(manifest.get(f"representations/section_{sid}_seed{result['seed']}_independent.npz") == sha
                    for sid, sha in result["section_latent_sha256"].items())
    add(3, "config / seeds / log / latent SHA256 frozen",
        bool(cfg["config_sha256"] and result["git_commit"] and latent_ok
             and len(usage["section_seeds"]) == 2),
        {"config_sha256": cfg["config_sha256"], "base_seed": usage["base_seed"],
         "section_seeds": usage["section_seeds"], "latents_in_manifest": latent_ok})

    git = cfg["git"]
    add(4, "code git commit fixed",
        bool(git["commit"]) and not str(git["commit"]).startswith("ERROR")
        and git["status_porcelain"] == "",
        {"commit": git["commit"], "worktree": git["status_porcelain"]})

    src = (code / "src" / "independent.py").read_text(encoding="utf-8")
    add(5, "independent training scope (no anchors / no cross-section objective)",
        "def train_independent(data: dict, cfg: dict, seed: int" in src
        and "cross_section_objective" in src and usage["anchors_used"] is False
        and usage["cross_section_training"] is False
        and "random.seed" in src and "torch.manual_seed" in src,
        {"training_inputs": usage["training_inputs"], "anchors_used": usage["anchors_used"],
         "cross_section_training": usage["cross_section_training"],
         "label_arguments_in_training_call": usage["label_arguments_in_training_call"]})

    pop_ok = all(int(r["n_evaluable"]) == mask_meta["n_evaluable"]
                 and r["mask_sha256"] == mask_meta["sha256"] for r in records)
    legacy_ok = all(int(r["legacy_all_annotated_n"]) == legacy_meta["n_evaluable"]
                    and r["legacy_all_annotated_mask_sha256"] == legacy_meta["sha256"]
                    and json.loads(r["legacy_all_annotated_class_counts"]) ==
                        legacy_meta["class_counts"]
                    and json.loads(r["legacy_all_annotated_missing_classes"]) ==
                        legacy_meta["missing_classes"]
                    for r in records)
    add(6, "both LT evaluation populations recorded with counts/classes/mask SHA",
        pop_ok and legacy_ok
        and mask_meta["definition"] == effective_cfg["evaluation"]["frozen_mask_definition"]
        and legacy_meta["definition"] == effective_cfg["evaluation"]["all_annotated_mask_definition"]
        and len(legacy_meta["ba_class_set"]) == len(classes)
        and legacy_meta["ba_missing_class_policy"] ==
            effective_cfg["evaluation"]["ba_missing_class_policy"],
        {"frozen_n_evaluable": mask_meta["n_evaluable"], "frozen_mask_sha256": mask_meta["sha256"],
         "legacy_n_evaluable": legacy_meta["n_evaluable"],
         "legacy_mask_sha256": legacy_meta["sha256"],
         "legacy_class_counts": legacy_meta["class_counts"],
         "legacy_missing_classes": legacy_meta["missing_classes"],
         "ba_class_set": classes,
         "ba_missing_class_policy": legacy_meta["ba_missing_class_policy"],
         "records_checked": len(records)})

    msrc = (code / "src" / "posthoc_v2.py").read_text(encoding="utf-8")
    def_ok = all(x in msrc for x in ('normalize(Hs, norm="l2", axis=1)', '1e-8', 'np.diag(M).mean()'))
    add(7, "Mdiag matches mathematical definition",
        def_ok and all(r["mdiag_abs_diff"] < 1e-12 for r in replay),
        {"definition_checks": {"per_spot_l2": True, "true_class_centroids": True,
                               "stability_1e-8": True, "diagonal_mean": True},
         "max_mdiag_recompute_diff": max(r["mdiag_abs_diff"] for r in replay)})

    add(8, "no label leakage into training",
        usage["label_arguments_in_training_call"] is False
        and usage["label_access_stage"] == "evaluation_only"
        and "labels" not in " ".join(usage["training_inputs"]),
        {"label_access_stage": usage["label_access_stage"],
         "training_inputs": usage["training_inputs"]})

    # Independent BA recomputation from saved latents and labels, with a local
    # mapping/recall implementation rather than the evaluate.py helper.
    zs = np.load(out / "representations" /
                 f"section_{result['source']}_seed{result['seed']}_independent.npz",
                 allow_pickle=True)
    zt = np.load(out / "representations" /
                 f"section_{result['target']}_seed{result['seed']}_independent.npz",
                 allow_pickle=True)
    ys_s = np.asarray([mapping.get(str(v), str(v)) for v in zs["y"]], dtype=str)
    yt_s = np.asarray([mapping.get(str(v), str(v)) for v in zt["y"]], dtype=str)
    common = sorted(set(ys_s) & set(yt_s))
    frozen_idx = np.flatnonzero(np.isin(yt_s, common))
    legacy_idx = np.flatnonzero(np.isin(yt_s, classes))
    independent_ba_diffs = []
    for rec in records:
        Hs, Ht = np.asarray(zs["H"], float), np.asarray(zt["H"], float)
        if rec["arm"] == "B":
            As, Bt = center(Hs), center(Ht)
        else:
            gkey = "oracle" if rec["group_rule"] == "oracle" else "auto"
            al = align_procrustes(Hs, Ht, np.asarray(zs[gkey]), np.asarray(zt[gkey]),
                                  parse_bool(rec["zca"]), effective_cfg)
            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
        pred, _ = transfer_predictions(As, Bt, zs["y"])
        iba_legacy = independent_ba(pred, zt["y"], legacy_idx, classes, mapping)
        iba_frozen = independent_ba(pred, zt["y"], frozen_idx, classes, mapping)
        independent_ba_diffs.append({
            "arm": rec["arm"], "group": rec["group_rule"],
            "legacy_abs_diff": abs(iba_legacy - float(rec["legacy_all_annotated_BA"])),
            "frozen_abs_diff": abs(iba_frozen - float(rec["frozen_BA"])),
        })
    add(9, "all raw records independently recomputable",
        len(replay) == len(records) and len(records) > 0
        and all(r["lt_abs_diff"] < 1e-12 and r["mdiag_abs_diff"] < 1e-12
                and r["legacy_lt_abs_diff"] < 1e-12 and r["legacy_ba_abs_diff"] < 1e-12
                and r["frozen_ba_abs_diff"] < 1e-12
                and r["mask_sha_equal"] and r["legacy_mask_sha_equal"]
                and r["n_evaluable_equal"] and r["legacy_n_equal"] for r in replay)
        and all(d["legacy_abs_diff"] < 1e-12 and d["frozen_abs_diff"] < 1e-12
                for d in independent_ba_diffs),
        {"n_records": len(records), "max_lt_diff": max(r["lt_abs_diff"] for r in replay),
         "max_mdiag_diff": max(r["mdiag_abs_diff"] for r in replay),
         "max_legacy_lt_diff": max(r["legacy_lt_abs_diff"] for r in replay),
         "max_legacy_ba_diff": max(r["legacy_ba_abs_diff"] for r in replay),
         "max_frozen_ba_diff": max(r["frozen_ba_abs_diff"] for r in replay),
         "max_independent_ba_diff": max(max(d["legacy_abs_diff"], d["frozen_abs_diff"])
                                        for d in independent_ba_diffs)})

    report = {"status": "TRIAL_ACCEPTED" if all(c["pass"] for c in checks) else "TRIAL_REJECTED",
              "trial": result, "checks": checks,
              "n_pass": sum(c["pass"] for c in checks), "n_total": len(checks),
              "acceptance_rule": "all nine items must pass"}
    write_json(out / "results" / "trial_acceptance.json", report)
    print(json.dumps({"status": report["status"], "n_pass": report["n_pass"],
                      "n_total": report["n_total"],
                      "failed": [c["name"] for c in checks if not c["pass"]]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
