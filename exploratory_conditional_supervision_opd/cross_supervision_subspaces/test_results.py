"""Cross-check the archived geometry and interventions without checkpoints."""
import gzip
import json
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class ResultsTest(unittest.TestCase):
    def test_geometry_and_selection(self):
        with gzip.open(HERE / "matrix_results.jsonl.gz", "rt") as source:
            records = [json.loads(line) for line in source]
        self.assertEqual(len({row["name"] for row in records}), 198)
        bands = np.arange(16, 64).reshape(16, 3)
        for row in records:
            name = row["name"]
            group = (f"layer_{int(name.split('.')[2]):02d}" if ".layers." in name
                     else "vocabulary")
            with np.load(HERE / "spectra" / (group + ".npz")) as archive:
                values = archive[name + "/A"].astype(float)
            self.assertTrue((np.diff(values) <= 0).all())
            self.assertAlmostEqual(np.dot(values, values) / row["spectra"]["A"]["energy"], 1., delta=1.01e-4)
            for k in (4, 16, 32):
                transfer = row["transfer"][f"A_{k}"]
                self.assertAlmostEqual(transfer["oracle"] / np.dot(values[:k], values[:k]), 1., places=5)
                self.assertLessEqual(max(transfer.values()), transfer["oracle"] * 1.001)
            scores = np.min([row["modes"][source] for source in "CGFR"], axis=0)
            for label, choose in (("stable", np.argmax), ("unstable", np.argmin)):
                expected = bands[np.arange(16), choose(scores[bands], axis=1)] + 1
                np.testing.assert_array_equal(expected, row[label + "_tail"])

    def test_panel_budget_and_pairs(self):
        panel = json.loads((HERE / "panel.json").read_text())
        for keys in (("plain", "high", "low"), ("stable", "unstable"), ("matched", "oracle")):
            norms = [panel[key]["norm"] for key in keys]
            np.testing.assert_allclose(norms, norms[0], rtol=2e-5)
        for row in panel.values():
            self.assertEqual(np.asarray(row["metrics"]).shape, (48, 3))
            self.assertTrue(np.isfinite(row["metrics"]).all())

    def test_task_pairing(self):
        task = json.loads((HERE / "task.json").read_text())
        expected = np.sort(np.random.default_rng(20261211).choice(500, 32, replace=False))
        self.assertEqual(set(task), set("base matrixA oracle common matched stable unstable plain high low".split()))
        for arm in task.values():
            np.testing.assert_array_equal([row["id"] for row in arm["rows"]], expected)
            for row in arm["rows"]:
                self.assertTrue(0 < row["length"] <= 1024)
                if not row["answer"]:
                    self.assertFalse(row["correct"])


if __name__ == "__main__":
    unittest.main()
