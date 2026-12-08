#!/usr/bin/env python3
"""Regression tests for the 2026-12-06 real-data acceptance hotfixes."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

import numpy as np  # noqa: E402

from evaluate import all_annotated_mask  # noqa: E402
from protocol import write_json  # noqa: E402


class HotfixTests(unittest.TestCase):
    def test_write_json_serializes_ndarray(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "meta.json"
            write_json(p, {"indices": np.array([1, 3, 7]), "flag": np.bool_(True),
                           "score": np.float64(0.5)})
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["indices"], [1, 3, 7])
            self.assertIs(data["flag"], True)
            self.assertEqual(data["score"], 0.5)

    def test_all_annotated_mask_metadata_is_json_serializable(self):
        cfg = {"evaluation": {
            "all_annotated_mask_definition": "all_non_nan_annotated_target_spots",
            "ba_missing_class_policy": "skip_absent_classes_and_record_absent_classes"}}
        y = np.array(["Layer_1", "Layer_3", "WM", "unknown"])
        meta = all_annotated_mask(y, cfg["alignment"]["oracle_class_order"]
                                  if "alignment" in cfg else ["L1", "L2", "L3", "WM"], cfg)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy_all_annotated.json"
            write_json(p, meta)
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["indices"], meta["indices"].tolist())
            self.assertEqual(loaded["n_evaluable"], 3)

    def test_build_all_tables_accepts_arm_field(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = td / "paired.csv"
            fields = ["cond", "arm", "code", "LT", "Mdiag", "pair_id"]
            rows = []
            for cond in ("indep_hvg", "indep_enc"):
                for arm in ("G0", "G8", "G7"):
                    rows.append({"cond": cond, "arm": arm, "code": "",
                                 "LT": 0.5, "Mdiag": 0.8, "pair_id": "p1"})
            with raw.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            out = td / "gen"
            proc = subprocess.run(
                [sys.executable, str(HERE / "scripts" / "build_all_tables.py"),
                 "--t2-raw", str(raw), "--out", str(out)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with (out / "table2_generated.csv").open(encoding="utf-8-sig") as f:
                gen = list(csv.DictReader(f))
            self.assertEqual(len(gen), 12)
            self.assertTrue(all(int(r["n"]) == 1 and r["mean"] in {"0.500000", "0.800000"}
                                for r in gen))
            report = json.loads((out / "completeness_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "INCOMPLETE")  # no Table3 supplied

    def test_strict_mode_fails_fast_on_incomplete_tables(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = td / "paired.csv"
            fields = ["cond", "arm", "LT", "Mdiag", "pair_id"]
            rows = [{"cond": "indep_hvg", "arm": "G0", "LT": 0.5,
                     "Mdiag": 0.8, "pair_id": "p1"}]
            with raw.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            out = td / "gen"
            proc = subprocess.run(
                [sys.executable, str(HERE / "scripts" / "build_all_tables.py"),
                 "--t2-raw", str(raw), "--strict", "--out", str(out)],
                capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("FAIL_FAST", proc.stderr)
            report = json.loads((out / "completeness_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "INCOMPLETE")

    def test_label_mapping_print_argument_position(self):
        src = (HERE / "scripts" / "validate_label_mapping.py").read_text(encoding="utf-8")
        self.assertIn("indent=2), flush=True", src)
        self.assertNotIn("indent=2, flush=True", src)

    def test_independent_ba_integer_positions_equal_boolean_mask(self):
        # Regression for the 4th defect: integer position arrays were cast with
        # astype(bool), so position 0 became False and nonzero positions became
        # boolean flags. This test fixes the correct index->mask semantics.
        from verify_independent import independent_ba
        y = np.array(["L1", "L1", "L2", "L2", "WM"])
        pred = np.array(["L1", "L2", "L2", "L2", "WM"])
        classes = ["L1", "L2", "WM"]
        mapping = {}
        positions = np.array([0, 1, 2])  # includes index 0, the failing case
        bool_mask = np.zeros(len(y), dtype=bool)
        bool_mask[positions] = True
        by_pos = independent_ba(pred, y, positions, classes, mapping)
        by_mask = independent_ba(pred, y, bool_mask, classes, mapping)
        # Manual: L1 recall on spots 0,1 -> pred [L1,L2] => 0.5
        #         L2 recall on spot 2 -> pred [L2] => 1.0; WM absent -> skipped
        expected = (0.5 + 1.0) / 2
        self.assertAlmostEqual(by_pos, expected, places=12)
        self.assertAlmostEqual(by_mask, expected, places=12)
        self.assertAlmostEqual(by_pos, by_mask, places=12)

    def test_parse_bool_reads_csv_booleans_correctly(self):
        # Regression for the true root cause of the 8/9 gate: bool("False")
        # is True in Python, which silently enabled ZCA on the no-ZCA arm.
        from verify_independent import parse_bool
        self.assertIs(parse_bool("False"), False)
        self.assertIs(parse_bool("false"), False)
        self.assertIs(parse_bool("True"), True)
        self.assertIs(parse_bool("true"), True)
        self.assertIs(parse_bool("0"), False)
        self.assertIs(parse_bool("1"), True)
        self.assertIs(parse_bool(True), True)
        self.assertIs(parse_bool(False), False)
        self.assertIs(bool("False"), True)  # documents the Python pitfall

    def test_independent_ba_reproduces_legacy_defect_is_fixed(self):
        # The old implementation produced a materially wrong BA when idx[0]==0.
        # Confirm the fixed implementation is NOT equal to the buggy astype(bool)
        # computation on an index set containing 0, proving the defect is closed.
        from verify_independent import independent_ba
        y = np.array(["L1", "L2", "L2", "WM", "L1"])
        pred = np.array(["L1", "L1", "L2", "WM", "L2"])
        classes = ["L1", "L2", "WM"]
        mapping = {}
        positions = np.array([0, 1, 2, 3, 4])
        fixed = independent_ba(pred, y, positions, classes, mapping)
        buggy_mask = positions.astype(bool)  # [False, True, True, True, True]
        recalls = []
        for cls in classes:
            m = (y == cls) & buggy_mask
            if m.any():
                recalls.append(float((pred[m] == cls).mean()))
        buggy = float(np.mean(recalls)) if recalls else None
        self.assertNotAlmostEqual(fixed, buggy, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
