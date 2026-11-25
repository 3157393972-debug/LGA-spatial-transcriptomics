#!/usr/bin/env python3
"""Run the hash-checked Donor 1 latent exporter with configurable local paths.

Only absolute paths are changed in temporary copies. This is a new run and its
NPZ byte hashes are not asserted to equal the archived training outputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/historical/paired_entry"
EXPECTED = json.loads((ROOT / "results/s1b/code_versions.json").read_text())
FILES = {
    "unified_experiment_d1_latent.py": "script_sha256",
    "unified_experiment.py": "base_unified_sha256",
    "run_rotation.py": "run_rotation_sha256",
}


def substitute_once(contents, old, new):
    count = contents.count(old)
    if count != 1:
        raise ValueError(f"Expected one occurrence of {old!r}; found {count}")
    return contents.replace(old, new)


def prepare(data_dir, output_dir, temporary_dir):
    original_hashes = {}
    for filename, field in FILES.items():
        raw = (SOURCE / filename).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED[field]:
            raise ValueError(f"Archived source hash mismatch: {filename}")
        original_hashes[filename] = digest

    work = Path(temporary_dir)
    for filename in FILES:
        src = (SOURCE / filename).read_text()
        if filename == "unified_experiment_d1_latent.py":
            src = substitute_once(src, "sys.path.insert(0, '/root/autodl-tmp')",
                                  f"sys.path.insert(0, {str(work)!r})")
            src = substitute_once(src, "DATA_DIR = '/root/autodl-tmp/j'",
                                  f"DATA_DIR = {str(data_dir)!r}")
            src = substitute_once(src, "OUT_DIR = '/root/autodl-tmp/lga_unified_latent_d1'",
                                  f"OUT_DIR = {str(output_dir)!r}")
            for name in FILES:
                old = f'open("/root/autodl-tmp/{name}","rb")'
                src = substitute_once(src, old, f'open({str(work / name)!r},"rb")')
        elif filename == "run_rotation.py":
            src = substitute_once(src, "DATA_DIR = '/root/autodl-tmp/j'",
                                  f"DATA_DIR = {str(data_dir)!r}")
            src = substitute_once(src, "OUT_DIR = '/root/autodl-tmp/lga_rotation_results'",
                                  f"OUT_DIR = {str(output_dir / 'rotation')!r}")
        else:
            # This reference is only hashed by the Donor 1 exporter.
            pass
        (work / filename).write_text(src)
    return original_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing dlpfc_151507.h5ad through dlpfc_151510.h5ad")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    for sid in ("151507", "151508", "151509", "151510"):
        if not (data_dir / f"dlpfc_{sid}.h5ad").is_file():
            parser.error(f"Missing input: {data_dir / f'dlpfc_{sid}.h5ad'}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="s1b_export_") as tmp:
        original_hashes = prepare(data_dir, output_dir, tmp)
        (output_dir / "export_source_provenance.json").write_text(json.dumps({
            "archived_source_sha256": original_hashes,
            "input_dir": str(data_dir),
            "note": "New training run using path-configured temporary copies; NPZ hashes may differ from archive",
        }, indent=2) + "\n")
        if args.prepare_only:
            print("Prepared hash-checked temporary training entry; no training was run")
            return
        subprocess.run([sys.executable, str(Path(tmp) / "unified_experiment_d1_latent.py")],
                       cwd=tmp, check=True)
    print(f"Donor 1 latent files: {output_dir / 'latent'}")


if __name__ == "__main__":
    main()
