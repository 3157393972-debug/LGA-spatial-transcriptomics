"""Check the S1B documented export step without running model training."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s1b_export", ROOT / "scripts/export_s1b_latents.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class S1BExportTest(unittest.TestCase):
    def test_hash_checked_path_transform(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            data = work / "data"
            output = work / "output"
            original_hashes = export.prepare(data, output, work)
            self.assertEqual(len(original_hashes), 3)
            script = (work / "unified_experiment_d1_latent.py").read_text()
            rotation = (work / "run_rotation.py").read_text()
            self.assertIn(f"DATA_DIR = {str(data)!r}", script)
            self.assertIn(f"OUT_DIR = {str(output)!r}", script)
            self.assertIn(f"DATA_DIR = {str(data)!r}", rotation)
            self.assertNotIn("/root/autodl-tmp", script)
            self.assertNotIn("/root/autodl-tmp", rotation)


if __name__ == "__main__":
    unittest.main()
