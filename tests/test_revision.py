import unittest
from cellaudit.revision import classify, decomposition, norman, replacement, study


class Revision(unittest.TestCase):
    def test_unified_score_command(self):
        import contextlib
        import io
        import json
        from celldfr.cli import main

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["scores"]), 0)
        self.assertEqual(json.loads(output.getvalue()), json.loads(json.dumps(study(), allow_nan=False)))

    def test_counts(self):
        x = study()
        self.assertEqual([r["counts"][2] for r in x["chemical"]],
                         [35,50,10,50,0,50,0,50])
        self.assertEqual(x["chemical"][6]["counts"], [50,0,0,0,0])
        self.assertEqual(x["chemical"][7]["counts"][-1],41)

    def test_starting_model(self):
        x = study()["norman_reported"]
        r = next(r for r in x if r["model"]=="CellScientist" and r["fold"]=="5")
        self.assertEqual(r["difference_from_h0_rounded"], .0045)

    def test_boundaries(self):
        self.assertEqual(classify(.1,.2,.1),"inconclusive")
        self.assertEqual(classify(0,.1,.1),"behaviorally_unsupported")
        self.assertEqual(replacement([.1]*32,[.4]*32)["status"],"claim_supported")

    def test_signed_mse(self):
        self.assertTrue(norman(1,[1.1]*32)["passes"])
        self.assertFalse(norman(1,[.8]*5+[1.2]*27)["passes"])
        self.assertFalse(norman(1,[1]*32)["passes"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            replacement([1]*31,[1]*32)
        with self.assertRaises(ValueError):
            norman(1,[float("nan")]*32)

    def test_interaction_counted_once(self):
        x = decomposition(1,0,0,0,.3)
        self.assertEqual(x["interaction"],1)
        self.assertAlmostEqual(x["structure"]+x["dose"]+x["residual"],x["full"])
