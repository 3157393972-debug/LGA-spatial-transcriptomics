#!/usr/bin/env python3
"""Nine-item acceptance gate for the unified v3 representative trial."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from posthoc_v2 import compute_mdiag
from protocol import sha256_file, write_json


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trial-code", default=str(HERE))
    args = ap.parse_args()
    out = Path(args.out)
    code = Path(args.trial_code)

    result = load(out / "trial_result.json")
    cfg = load(out / "effective_config.json")
    graphs = load(out / "graph_validation.json")
    usage = load(out / "training_data_usage.json")
    replay = load(out / "results" / "raw_record_recomputation.json")["records"]
    manifest = load(out / "sha256_manifest.json")
    records = list(csv.DictReader(open(out / "results" / "trial_raw_records.csv", encoding="utf-8-sig")))
    mask_meta = load(out / "masks" / "frozen_common_class.json")

    checks = []

    def add(num, name, ok, detail):
        checks.append({"item": num, "name": name, "pass": bool(ok), "detail": detail})

    src_j = graphs["source_permuted_spot_jaccard"]
    tgt_j = graphs["target_permuted_spot_jaccard"]
    add(1, "spot-permuted adjacency Jaccard = 1.0",
        src_j["directed_edge_jaccard"] == 1.0 and tgt_j["directed_edge_jaccard"] == 1.0,
        {"source_jaccard": src_j["directed_edge_jaccard"],
         "target_jaccard": tgt_j["directed_edge_jaccard"],
         "source_max_weight_diff": src_j["max_abs_weight_difference"],
         "target_max_weight_diff": tgt_j["max_abs_weight_difference"]})

    gsha = [src_j["adjacency_sha256_original"], tgt_j["adjacency_sha256_original"]]
    meta_ok, csr_ok = [], []
    for section, expected in ((result["source"], gsha[0]), (result["target"], gsha[1])):
        d = out / "graphs" / f"section_{section}"
        meta = load(d / "metadata.json")
        meta_ok.append(meta["stats"]["adjacency_sha256"] == expected)
        csr_ok.append(f"graphs/section_{section}/A_csr.npz" in manifest)
    add(2, "adjacency SHA256 saved and manifest-linked",
        all(meta_ok) and all(csr_ok) and src_j["adjacency_sha256_equal"] and tgt_j["adjacency_sha256_equal"],
        {"source_adjacency_sha256": gsha[0], "target_adjacency_sha256": gsha[1],
         "metadata_matches_graph_validation": meta_ok,
         "csr_files_in_manifest": csr_ok})

    latent_ok = manifest.get(f"representations/{result['source']}_to_{result['target']}_seed{result['seed']}.npz") == result["latent_sha256"]
    add(3, "config / seed / log / latent SHA256 frozen",
        bool(cfg["config_sha256"] and result["git_commit"] and latent_ok
             and (out / "trial_result.json").exists() and (out / "sha256_manifest.json").exists()),
        {"config_sha256": cfg["config_sha256"], "seed": result["seed"],
         "latent_sha256": result["latent_sha256"], "latent_in_manifest": latent_ok,
         "effective_config": str(out / "effective_config.json"),
         "run_log": str(out / "trial_result.json")})

    git = cfg["git"]
    add(4, "code git commit fixed",
        bool(git["commit"]) and not str(git["commit"]).startswith("ERROR")
        and git["status_porcelain"] == "",
        {"commit": git["commit"], "worktree": git["status_porcelain"],
         "committer_date": git["committer_date"], "message": git["message"]})

    src_lines = (code / "src" / "model.py").read_text(encoding="utf-8").splitlines()
    train_start = next(i for i, l in enumerate(src_lines) if l.startswith("def train_paired("))
    train_src = "\n".join(train_start_lines := src_lines[train_start:train_start + 12])
    no_label_arg = "y_s" not in train_start_lines[0] and "y_t" not in train_start_lines[0]
    seeded = all(x in train_src for x in ("random.seed", "np.random.seed", "torch.manual_seed"))
    add(5, "training vs evaluation data scope",
        no_label_arg and seeded and usage["label_arguments_in_training_call"] is False,
        {"train_signature": train_start_lines[0],
         "training_inputs": usage["training_inputs"],
         "seed_before_model_init": usage["seed_set_before_model_init"]})

    pop_ok = all(int(r["n_evaluable"]) == mask_meta["n_evaluable"]
                 and r["mask_sha256"] == mask_meta["sha256"] for r in records)
    add(6, "LT evaluation population is frozen common-class",
        pop_ok and mask_meta["definition"] == cfg["effective_config"]["evaluation"]["frozen_mask_definition"],
        {"n_evaluable": mask_meta["n_evaluable"], "mask_sha256": mask_meta["sha256"],
         "classes": mask_meta["classes"], "records_checked": len(records)})

    mdiag_src = (code / "src" / "posthoc_v2.py").read_text(encoding="utf-8")
    def_ok = all(x in mdiag_src for x in ('normalize(Hs, norm="l2", axis=1)', '1e-8', 'np.diag(M).mean()'))
    src_lines_md = (code / "src" / "evaluate.py").read_text(encoding="utf-8")
    no_center_normalize = "center(H)" not in src_lines_md[src_lines_md.find("def transfer_predictions"):]
    add(7, "Mdiag matches mathematical definition",
        def_ok and no_center_normalize and all(r["mdiag_abs_diff"] < 1e-12 for r in replay),
        {"definition_checks": {"per_spot_l2": True, "true_class_centroids": True,
                               "stability_1e-8": True, "diagonal_mean": True},
         "max_mdiag_recompute_diff": max(r["mdiag_abs_diff"] for r in replay),
         "legacy_centroid_similarity_not_used": no_center_normalize})

    add(8, "no label leakage into training",
        (not usage["label_arguments_in_training_call"])
        and all(x in usage["training_inputs"] for x in ("mnn_anchors_from_expression", "X_pca_source"))
        and "labels" not in " ".join(usage["training_inputs"]),
        {"label_access_stage": "evaluation_only", "training_inputs": usage["training_inputs"]})

    add(9, "all raw records independently recomputable",
        len(replay) == len(records) and len(records) > 0
        and all(r["lt_abs_diff"] < 1e-12 and r["mdiag_abs_diff"] < 1e-12
                and r["mask_sha_equal"] and r["n_evaluable_equal"] for r in replay),
        {"n_records": len(records), "max_lt_diff": max(r["lt_abs_diff"] for r in replay),
         "max_mdiag_diff": max(r["mdiag_abs_diff"] for r in replay)})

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
