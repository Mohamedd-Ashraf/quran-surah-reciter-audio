"""reciter_profile (E6): medians per madd type and inconsistency flags."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runner.reciter_profile import build_profile, iter_ayahs, main  # noqa: E402


def madd(t, c, verdict="ok", conf=0.85):
    return {"type": t, "measuredHarakat": c, "verdict": verdict, "confidence": conf,
            "allowedHarakat": [2, 4, 5], "clusterIndex": 1, "startMs": 0, "endMs": 1}


def ayah(s, a, madds, haraka=120.0):
    return {"schemaVersion": 2, "surah": s, "ayah": a, "meta": {"harakaMs": haraka},
            "words": [{"index": i + 1, "madd": [m]} for i, m in enumerate(madds)]}


class ReciterProfileTest(unittest.TestCase):
    def test_median_and_flags(self):
        ayahs = [
            ayah(1, 1, [madd("munfasil", 4), madd("muttasil", 4)]),
            ayah(1, 2, [madd("munfasil", 4), madd("muttasil", 5)]),
            ayah(1, 3, [madd("munfasil", 2), madd("muttasil", 4)]),  # 2 = flagged
            ayah(1, 4, [madd("munfasil", 9, verdict="uncertain", conf=0.2)]),  # ignored
        ]
        p = build_profile("ar.x", ayahs)
        mf = p["maddTypes"]["munfasil"]
        self.assertEqual(mf["medianHarakat"], 4)
        self.assertEqual(mf["trusted"], 3)
        self.assertEqual(mf["total"], 4)
        self.assertAlmostEqual(mf["consistency"], 2 / 3, places=3)
        self.assertEqual(p["maddTypes"]["muttasil"]["medianHarakat"], 4)
        self.assertEqual(p["inconsistentCount"], 1)
        self.assertEqual(p["inconsistent"][0]["ayah"], 3)
        self.assertEqual(p["harakaMs"], 120.0)

    def test_type_with_no_trusted_measurement_has_no_median(self):
        p = build_profile("ar.x", [ayah(1, 1, [madd("lazim", 0, verdict="uncertain")])])
        self.assertNotIn("medianHarakat", p["maddTypes"]["lazim"])
        self.assertEqual(p["inconsistent"], [])

    def test_cli_writes_profile_and_skips_underscore_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "ar.x" / "1"
            root.mkdir(parents=True)
            (root / "1.json").write_text(json.dumps(ayah(1, 1, [madd("arid", 4)])))
            (Path(d) / "ar.x" / "_profile.json").write_text("{}")
            self.assertEqual(main(["--tree", d, "--reciter-id", "ar.x"]), 0)
            prof = json.loads((Path(d) / "ar.x" / "_profile.json").read_text())
            self.assertEqual(prof["ayahs"], 1)
            self.assertEqual(prof["maddTypes"]["arid"]["medianHarakat"], 4)
            self.assertEqual(len(list(iter_ayahs(Path(d) / "ar.x"))), 1)


if __name__ == "__main__":
    unittest.main()
