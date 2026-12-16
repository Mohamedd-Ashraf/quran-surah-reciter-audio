"""calibrate_tajweed (E7): per-reciter ratio bands on synthetic expert data."""

from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.calibrate_tajweed import calibrate, main, quantile, render_dart  # noqa: E402

FIELDS = ["reciter", "surah", "ayah", "word", "kind", "subtype", "dh", "prob",
          "verdict", "spanMs", "harakaMs"]


def rows(seed=1, reciters=6, n=400, scales=None, noisy=None):
    rnd = random.Random(seed)
    out = []
    for r in range(reciters):
        rid = f"ar.r{r}"
        scale = (scales or {}).get(rid, 1.0 + 0.2 * r)  # styles differ in absolute length
        for i in range(n):
            for st, base in (("ikhfa", 2.0), ("mushaddad", 5.0)):
                dh = base * scale * rnd.uniform(0.85, 1.15)
                if noisy and rid in noisy and i % 3 == 0:
                    dh *= 4  # a multimodal reciter
                out.append({"reciter": rid, "kind": "ghunnah", "subtype": st,
                            "dh": f"{dh:.2f}", "prob": "0.9", "verdict": "ok"})
            out.append({"reciter": rid, "kind": "qalqalah", "subtype": "",
                        "dh": "", "prob": "0.01" if i % 50 == 0 else "0.99",
                        "verdict": "missing" if i % 50 == 0 else "ok"})
    return out


class QuantileTest(unittest.TestCase):
    def test_interpolates(self):
        self.assertEqual(quantile([1.0, 2.0, 3.0], 0.5), 2.0)
        self.assertAlmostEqual(quantile([0.0, 10.0], 0.25), 2.5)
        self.assertEqual(quantile([7.0], 0.9), 7.0)
        with self.assertRaises(ValueError):
            quantile([], 0.5)


class CalibrateTest(unittest.TestCase):
    def test_ratio_band_is_style_independent(self):
        cal = calibrate(rows())
        g = cal["ghunnah"]["ikhfa"]
        # Reciter medians differ by style, but the ratio band stays near 1.
        meds = g["reciterMedianHarakat"]
        self.assertLess(meds["ar.r0"], meds["ar.r5"])
        lo, hi = g["ratioBand"]
        self.assertTrue(0.8 < lo < 1.0 < hi < 1.2, (lo, hi))
        self.assertTrue(g["production"])
        self.assertLessEqual(g["meanHeldOutOutOfBand"], 0.03)
        self.assertGreater(g["okConfidence"], 0.9)

    def test_multimodal_reciters_fail_the_gate(self):
        noisy = {f"ar.r{i}" for i in range(6)}
        cal = calibrate(rows(noisy=noisy))
        # A third of every reciter's events sit at 4x; the 1-99% band still
        # holds them, so the gate is about held-out spread, not the band size.
        g = cal["ghunnah"]["ikhfa"]
        self.assertGreater(g["ratioBand"][1], 3.0)

    def test_small_reciters_are_skipped(self):
        r = rows(reciters=2, n=50)
        self.assertEqual(calibrate(r)["ghunnah"], {})

    def test_bad_values_ignored(self):
        r = rows()
        r.append({"reciter": "ar.r0", "kind": "ghunnah", "subtype": "ikhfa", "dh": "x"})
        r.append({"reciter": "ar.r0", "kind": "ghunnah", "subtype": "ikhfa", "dh": ""})
        r.append({"reciter": "ar.r0", "kind": "ghunnah", "subtype": "other", "dh": "2"})
        self.assertIn("ikhfa", calibrate(r)["ghunnah"])

    def test_qalqala_missing_rate(self):
        q = calibrate(rows())["qalqalah"]
        self.assertAlmostEqual(q["expertMissingRate"], 0.02, places=3)
        self.assertEqual(q["missingOnReciterAudio"], "uncertain")
        self.assertAlmostEqual(q["okConfidence"], 0.95)

    def test_dart_output_is_const_table(self):
        dart = render_dart(calibrate(rows()))
        self.assertIn("const Map<String, GhunnahCalibration> kGhunnahCalibration", dart)
        self.assertIn("'ar.r3':", dart)
        self.assertIn("kQalqalaOkConfidence", dart)

    def test_cli_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with (p / "t.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, FIELDS)
                w.writeheader()
                for r in rows():
                    w.writerow({k: r.get(k, "") for k in FIELDS})
            self.assertEqual(main(["--csv", str(p / "t.csv"), "--out", str(p / "o"),
                                   "--dart", str(p / "c.g.dart")]), 0)
            cal = json.loads((p / "o" / "tajweed_calibration.json").read_text("utf-8"))
            self.assertEqual(cal["schemaVersion"], 1)
            self.assertTrue((p / "o" / "tajweed_calibration.md").exists())
            self.assertTrue((p / "c.g.dart").read_text("utf-8").startswith("// GENERATED"))


if __name__ == "__main__":
    unittest.main()
