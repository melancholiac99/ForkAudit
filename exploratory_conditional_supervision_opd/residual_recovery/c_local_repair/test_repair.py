import unittest
import numpy as np
from summarize import analyze
from run import COLUMNS

class RepairChecks(unittest.TestCase):
    def test_difference_signs_and_additivity(self):
        # Teacher-preferred odds increase. Zero and negative margins are legitimate.
        rows = np.tile([0,2,9,11,.1,-.01,2.,0.,-.1,.7,-.4,.1,.9,.4],(64,1))
        rows[:,0] = np.arange(64)
        self.assertEqual(rows.shape[1],len(COLUMNS))
        d = analyze(rows)["differences"]
        mean = lambda key: d[key]["mean"]
        self.assertGreater(mean("benefit_other_positions"),0)
        self.assertGreater(mean("cost_corrupted_vs_missing"),0)
        self.assertGreater(mean("benefit_repaired_vs_missing"),0)
        self.assertAlmostEqual(mean("benefit_repaired_vs_corrupted"),
             mean("cost_corrupted_vs_missing")+mean("benefit_repaired_vs_missing"))
        self.assertGreater(mean("interaction_isolated_minus_context"),0)

    def test_overshoot_is_penalized(self):
        rows = np.tile([0,2,9,11,.1,-.01,.3,.29,.29,.29,.29,.29,.29,2.],(64,1))
        rows[:,0] = np.arange(64)
        r = analyze(rows)
        self.assertGreater(r["arms"]["repaired"]["teacher_margin_change"]["mean"],0)
        self.assertLess(r["differences"]["benefit_repaired_vs_missing"]["mean"],0)

if __name__=="__main__":
    unittest.main()
