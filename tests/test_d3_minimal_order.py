"""Check that distributed D3 order manifests contain only the necessary key."""

import csv
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "data" / "ordered_barcodes"
EXPECTED = {"151673": 3611, "151674": 3635, "151675": 3566, "151676": 3431}


class D3OrderManifestTest(unittest.TestCase):
    def test_barcode_only_and_unique(self):
        for sample, n_spots in EXPECTED.items():
            with self.subTest(sample=sample):
                with (ROOT / f"d3_ordered_barcodes_{sample}.csv").open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, ["barcode"])
                    barcodes = [row["barcode"] for row in reader]
                self.assertEqual(len(barcodes), n_spots)
                self.assertEqual(len(set(barcodes)), n_spots)
                self.assertTrue(all(barcode.endswith("-1") for barcode in barcodes))


if __name__ == "__main__":
    unittest.main()
