#!/usr/bin/env python3
"""Prepare an isolated union-kNN rerun from byte-checked archived sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

SOURCE_PATHS = (
    "src/archive_original/run_rotation.py",
    "src/archive_original/unified_experiment.py",
    "src/archive_original/unified_experiment_d1_latent.py",
    "src/historical/run_rotation_historical.py",
    "src/historical/natural_mismatch_historical.py",
    "src/historical/encoder_sharing_historical.py",
    "src/historical/figure6/data.py",
    "src/historical/figure6/cross_method_gcn_v2.py",
    "src/current/paper1_independent_jsonfixed.py",
    "src/current/summarize_independent.py",
    "src/current/recompute_canonical.py",
    "src/current/verify_canonical_math.py",
    "src/current/mouse_full_target_recheck.py",
    "analysis/table1/table1_graphsage_replay.py",
    "scripts/run_figure6.py",
    "scripts/recompute_s1b_numeric.py",
    "scripts/run_full_9pairs_3seeds.sh",
    "data/paper1_input_manifest.json",
    "results/paired_graph_control/archived/code_versions.json",
)
DENSE_PATHS = (
    "src/archive_original/run_rotation.py",
    "src/historical/run_rotation_historical.py",
    "src/historical/figure6/data.py",
)
OLD_LOOP = "    rows, cols = np.nonzero(spatial_weight)\n"
NEW_LOOP = (
    "    # Evaluate each unordered union-kNN pair once; retain either direction.\n"
    "    rows, cols = np.nonzero(np.triu((dist_matrix > 0) | "
    "(dist_matrix.T > 0), k=1))\n"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_exact(s: str, old: str, new: str, path: str) -> str:
    if s.count(old) != 1:
        raise ValueError(f"{path}: expected one occurrence, found {s.count(old)}: {old!r}")
    return s.replace(old, new)


def patch_dense(s: str, path: str) -> str:
    s = replace_exact(s, OLD_LOOP, NEW_LOOP, path)
    # The existing i<j guard now receives only the upper-triangular union.
    if s.count("        if i < j:") != 1:
        raise ValueError(f"{path}: upper-triangular guard changed")
    return s


def patch_independent(s: str, path: str) -> str:
    s = replace_exact(
        s, '    """Replicates historical graph edge rule without forming dense NxN matrices.\n\n'
        '    A is the symmetric matrix 0.5*(directed_weighted + transpose), where\n'
        '    expression cosine is *Spearman* for directed edges with row<col only.\n'
        '    This unusual triangular rule is inherited for a controlled comparison.\n'
        '    """',
        '    """Construct an undirected union-kNN graph without a dense NxN matrix.\n\n'
        '    Either directed spatial neighbor relation admits the unordered pair;\n'
        '    expression similarity is computed once per pair, then weighted and\n'
        '    symmetrized using the original spatial kernel.\n'
        '    """', path)
    s = replace_exact(
        s, "    upper=sp.triu(D,k=1).tocoo()\n",
        "    upper=sp.triu((D>0).astype(np.int8)+(D.T>0).astype(np.int8),k=1).tocoo()\n",
        path)
    s = replace_exact(
        s, "    r=upper.row.astype(int);c=upper.col.astype(int);dist=upper.data\n",
        "    r=upper.row.astype(int);c=upper.col.astype(int)\n"
        "    dist=np.asarray(D[r,c]).ravel()\n", path)
    s = replace_exact(
        s, "    a=.5*sim*(np.exp(-dist**2/(2*sigma**2)) + np.where(reverse>0,np.exp(-reverse**2/(2*sigma**2)),0.0))\n",
        "    a=.5*sim*(np.where(dist>0,np.exp(-dist**2/(2*sigma**2)),0.0)"
        " + np.where(reverse>0,np.exp(-reverse**2/(2*sigma**2)),0.0))\n", path)
    s = replace_exact(
        s, "            result={'protocol':'strictly_independent_no_MNN_no_cross_slice_objective_v1',",
        "            result={'protocol':'strictly_independent_no_MNN_no_cross_slice_objective_v1',\n"
        "                'graph_rule':'symmetrized_union_knn',", path)
    return s


def prepare(sources: Path, output: Path) -> dict:
    source_hashes = json.loads((sources / "SOURCE_SHA256.json").read_text())
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    record = {"graph_rule": "symmetrized_union_knn", "k": 10, "files": {}}
    for rel in SOURCE_PATHS:
        src = sources / rel
        data = src.read_bytes()
        if sha(data) != source_hashes[rel]:
            raise ValueError(f"Source hash mismatch: {rel}")
        text = data.decode()
        if rel in DENSE_PATHS:
            text = patch_dense(text, rel)
        elif rel == "src/current/paper1_independent_jsonfixed.py":
            text = patch_independent(text, rel)
        dest = output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        record["files"][rel] = {"source_sha256": sha(data),
                                "staged_sha256": sha(dest.read_bytes())}
    paired = output / "src/archive_original"
    # Original paired script used a fixed server path; stage it in isolation.
    for name in ("unified_experiment.py", "unified_experiment_d1_latent.py"):
        p = paired / name
        s = p.read_text()
        s = replace_exact(s, "sys.path.insert(0, '/root/autodl-tmp')",
                          f"sys.path.insert(0, {str(paired)!r})", name)
        old_out = "'/root/autodl-tmp/lga_unified_latent_d1'" if "latent" in name else "'/root/autodl-tmp/lga_unified'"
        env_out = "LGA_UNION_LATENT_OUT" if "latent" in name else "LGA_UNION_PAIRED_OUT"
        s = replace_exact(s, "DATA_DIR = '/root/autodl-tmp/j'",
                          "DATA_DIR = os.environ['LGA_UNION_DATA_DIR']", name)
        s = replace_exact(s, f"OUT_DIR = {old_out}",
                          f"OUT_DIR = os.environ['{env_out}']", name)
        if "latent" in name:
            for base in ("unified_experiment_d1_latent.py",
                         "unified_experiment.py", "run_rotation.py"):
                s = replace_exact(s, f'open("/root/autodl-tmp/{base}","rb")',
                                  f'open({str(paired / base)!r},"rb")', name)
        p.write_text(s)
        record["files"][f"src/archive_original/{name}"]["staged_sha256"] = sha(p.read_bytes())
    # Export D2 embeddings for the two-pair orthogonal-completion analysis.
    # Reuse exactly the same fitted-pair function as the D1 latent exporter.
    source_d1 = (paired / "unified_experiment_d1_latent.py").read_text()
    marker = "if __name__ == '__main__':"
    if source_d1.count(marker) != 1:
        raise ValueError("Unexpected latent exporter main block")
    source_d2 = source_d1.split(marker, 1)[0] + (
        marker + "\n"
        "    run_donor('donor2',\n"
        "        ['151669', '151670', '151671', '151672'],\n"
        "        [('151669', '151670'), ('151670', '151671'),\n"
        "         ('151671', '151672')])\n")
    d2_path = paired / "unified_experiment_d2_latent.py"
    d2_path.write_text(source_d2)
    record["files"]["src/archive_original/unified_experiment_d2_latent.py"] = {
        "derived_from": "src/archive_original/unified_experiment_d1_latent.py",
        "staged_sha256": sha(d2_path.read_bytes())}
    # Table 1's hash guard must refer to the modified graph module and paired script.
    source_ver = output / "results/paired_graph_control/archived/code_versions.json"
    archive_dir = output / "archive_union"
    archive_dir.mkdir()
    for name in ("run_rotation.py", "unified_experiment.py"):
        shutil.copyfile(paired / name, archive_dir / name)
    versions = json.loads(source_ver.read_text())
    versions["run_rotation_sha256"] = sha((archive_dir / "run_rotation.py").read_bytes())
    versions["base_unified_sha256"] = sha((archive_dir / "unified_experiment.py").read_bytes())
    (archive_dir / "code_versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    # Figure 6 launcher validates the graph module by hash before any run.
    launcher = output / "scripts/run_figure6.py"
    s = launcher.read_text()
    prefix = "DATA_SHA256 = '"
    if s.count(prefix) != 1:
        raise ValueError("Unexpected Figure 6 hash guard")
    old_hash = s.split(prefix, 1)[1].split("'", 1)[0]
    s = replace_exact(s, prefix + old_hash + "'",
                      prefix + sha((output / "src/historical/figure6/data.py").read_bytes()) + "'",
                      "scripts/run_figure6.py")
    launcher.write_text(s)
    record["files"]["scripts/run_figure6.py"]["staged_sha256"] = sha(launcher.read_bytes())
    for rel in ("natural_mismatch_historical.py", "encoder_sharing_historical.py"):
        p = output / "src/historical" / rel
        s = p.read_text()
        s = replace_exact(s, 'DATA_DIR = "/root/autodl-tmp/j"',
                          "DATA_DIR = os.environ['LGA_UNION_DATA_DIR']", rel)
        s = replace_exact(s, 'OUT_DIR = "/root/autodl-tmp/diag_results"',
                          "OUT_DIR = os.environ['LGA_UNION_DIAG_OUT']", rel)
        p.write_text(s)
        record["files"][f"src/historical/{rel}"]["staged_sha256"] = sha(p.read_bytes())
    (output / "STAGED_MANIFEST.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=Path(__file__).resolve().parent / "sources")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = prepare(args.sources.resolve(), args.output.resolve())
    print("Prepared union-kNN sources:", len(report["files"]))
