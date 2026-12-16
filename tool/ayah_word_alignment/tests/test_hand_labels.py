"""E3 hand labels: drafting, Audacity round-trip, scoring, release gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from hand_labels import (  # noqa: E402
    draft_label, from_audacity, load_labels, score_hand, select_for_coverage,
    to_audacity,
)
from release_gate import decide  # noqa: E402


def pred(s=2, a=14, timeline=None, pauses=None, madd_h=4, shift=0):
    d = {
        "schemaVersion": 2, "reciterId": "ar.x", "surah": s, "ayah": a, "durationMs": 4000,
        "words": [
            {"index": 1, "text": "a", "startMs": 0 + shift, "endMs": 900 + shift,
             "madd": [{"clusterIndex": 2, "type": "munfasil", "measuredHarakat": madd_h,
                       "startMs": 300, "endMs": 800, "verdict": "ok", "confidence": 0.85,
                       "allowedHarakat": [2, 4, 5]}]},
            {"index": 2, "text": "b", "startMs": 900 + shift, "endMs": 2000 + shift},
        ],
        "pauses": pauses or [],
    }
    if timeline:
        d["timeline"] = timeline
    return d


class HandLabelTest(unittest.TestCase):
    def test_draft_uses_gold_words_and_v2_madd(self):
        lab = draft_label(pred(), [[1, 10, 880], [2, 920, 1990]])
        self.assertEqual(lab["status"], "draft")
        self.assertEqual(lab["words"][0], {"index": 1, "startMs": 10, "endMs": 880})
        self.assertEqual(lab["madd"][0]["type"], "munfasil")
        self.assertIn("munfasil", lab["tags"])

    def test_coverage_prefers_repeats_and_stops(self):
        preds = [pred(a=i) for i in range(1, 6)]
        preds[3] = pred(a=4, timeline=[[1, 0, 900], [1, 1000, 1500], [2, 1600, 2000]])
        preds[4] = pred(a=5, pauses=[{"afterWord": 1, "startMs": 900, "endMs": 1300}])
        chosen = select_for_coverage(preds, 3)
        self.assertEqual([p["ayah"] for p in chosen][:2], [4, 5])
        self.assertEqual(len(chosen), 3)

    def test_audacity_round_trip_with_repeat_verifies(self):
        lab = draft_label(pred(), None)
        words, madd = to_audacity(lab)
        self.assertIn("w1", words)
        # Labeller marks a repeat of word 1 and corrects the madd to 5.
        words = "0.000\t0.900\tw1\n1.000\t1.500\tw1\n1.600\t2.000\tw2\n"
        madd = "0.300\t0.850\t1.2:munfasil:5\n"
        out = from_audacity(lab, words, madd, labeller="t")
        self.assertEqual(out["status"], "verified")
        self.assertEqual(out["timeline"], [[1, 0, 900], [1, 1000, 1500], [2, 1600, 2000]])
        self.assertEqual(out["words"][0], {"index": 1, "startMs": 0, "endMs": 1500})
        self.assertEqual(out["madd"][0]["harakat"], 5)

    def test_audacity_rejects_missing_word(self):
        lab = draft_label(pred(), None)
        with self.assertRaises(ValueError):
            from_audacity(lab, "0\t1\tw1\n", "", labeller="t")

    def test_score_and_draft_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hand = root / "hand" / "ar.x"
            hand.mkdir(parents=True)
            lab = from_audacity(draft_label(pred(), None),
                                "0\t0.9\tw1\n0.9\t2.0\tw2\n", "0.3\t0.8\t1.2:munfasil:4\n",
                                labeller="t")
            (hand / "2_14.json").write_text(json.dumps(lab))
            (hand / "2_15.json").write_text(json.dumps(draft_label(pred(a=15), None)))
            self.assertEqual(len(load_labels(root / "hand")), 1)
            self.assertEqual(len(load_labels(root / "hand", include_drafts=True)), 2)

            tree = root / "pred" / "ar.x" / "2"
            tree.mkdir(parents=True)
            (tree / "14.json").write_text(json.dumps(pred(shift=150, madd_h=6)))
            r = score_hand(load_labels(root / "hand"), root / "pred")
            self.assertEqual(r["words"], 2)
            self.assertEqual(r["startWithin100"], 0.0)
            self.assertEqual(r["startWithin200"], 100.0)
            self.assertEqual(r["maddTypeAccuracy"], 100.0)
            self.assertEqual(r["maddHarakatWithin1"], 0.0)  # 6 vs 4

    def test_gate_decision(self):
        base = {"startWithin100": 70.0, "startMeanMs": 150}
        good = {"startWithin100": 80.0, "startMeanMs": 100, "maddTypeAccuracy": 95.0,
                "maddHarakatWithin1": 85.0, "missingPred": 0}
        self.assertEqual(decide(good, base, hand=True), [])
        bad = {**good, "startWithin100": 60.0, "maddHarakatWithin1": 50.0}
        self.assertEqual(len(decide(bad, base, hand=True)), 2)


if __name__ == "__main__":
    unittest.main()


# ── in-app checker export (import-app) ─────────────────────────────────────
from hand_labels import (  # noqa: E402
    APP_EXPORT_SCHEMA, import_app, label_path, main as hl_main, validate_label,
)


def app_label(status="verified", labeller="Tester", s=1, a=1, **kw):
    lab = {
        "reciterId": "ar.husary", "surah": s, "ayah": a, "status": status,
        "labeller": labeller, "audioUrl": "", "tags": ["tabii"],
        "words": [{"index": 1, "startMs": 0, "endMs": 500},
                  {"index": 2, "startMs": 510, "endMs": 1200}],
        "madd": [{"word": 2, "clusterIndex": 1, "type": "tabii", "harakat": 2,
                  "startMs": 700, "endMs": 900}],
        "notes": "",
    }
    lab.update(kw)
    return lab


class ImportAppTest(unittest.TestCase):
    def test_valid_label(self):
        self.assertEqual(validate_label(app_label()), [])

    def test_schema_errors(self):
        self.assertTrue(validate_label({"surah": 1}))
        self.assertIn("verified label needs a labeller",
                      validate_label(app_label(labeller=" ")))
        bad = app_label(words=[{"index": 1, "startMs": 0, "endMs": 500},
                               {"index": 2, "startMs": 400, "endMs": 900}])
        self.assertTrue(any("starts before" in e for e in validate_label(bad)))
        bad = app_label(words=[{"index": 2, "startMs": 0, "endMs": 5}])
        self.assertTrue(validate_label(bad))
        bad = app_label(madd=[{"word": 9, "type": "tabii", "harakat": 2,
                               "startMs": 1, "endMs": 2}])
        self.assertTrue(any("madd word" in e for e in validate_label(bad)))
        bad = app_label(madd=[{"word": 1, "type": "nope", "harakat": 8,
                               "startMs": 1, "endMs": 2}])
        errs = validate_label(bad)
        self.assertTrue(any("madd type" in e for e in errs))
        self.assertTrue(any("harakat" in e for e in errs))
        self.assertTrue(validate_label(app_label(timeline=[[5, 0, 10]])))
        self.assertTrue(validate_label(app_label(status="maybe")))

    def test_import_writes_and_protects_verified(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            res = import_app({"schema": APP_EXPORT_SCHEMA,
                              "labels": [app_label(), app_label(a=2, status="draft",
                                                                labeller="")]}, root)
            self.assertEqual(sorted(res["written"]), ["ar.husary/1_1", "ar.husary/1_2"])
            f = label_path(root, "ar.husary", 1, 1)
            self.assertEqual(json.loads(f.read_text("utf-8"))["status"], "verified")
            # A later draft never overwrites the verified file.
            res = import_app({"schema": APP_EXPORT_SCHEMA,
                              "labels": [app_label(status="draft", labeller="")]}, root)
            self.assertEqual(res["written"], [])
            self.assertEqual(len(res["skipped"]), 1)
            # Invalid ones are reported, valid ones still written.
            res = import_app({"schema": APP_EXPORT_SCHEMA,
                              "labels": [app_label(a=3, labeller=""), app_label(a=4)]}, root)
            self.assertEqual(res["written"], ["ar.husary/1_4"])
            self.assertEqual(res["invalid"][0][0], "ar.husary/1_3")
            # The written file loads as verified.
            self.assertEqual(len(load_labels(root)), 2)

    def test_wrong_schema_rejected(self):
        with self.assertRaises(ValueError):
            import_app({"schema": "other", "labels": []}, Path("."))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exp = root / "export.json"
            exp.write_text(json.dumps({"schema": APP_EXPORT_SCHEMA,
                                       "labels": [app_label()]}), encoding="utf-8")
            self.assertEqual(hl_main(["import-app", str(exp), "--root", str(root / "h")]), 0)
            exp.write_text(json.dumps({"schema": APP_EXPORT_SCHEMA,
                                       "labels": [app_label(labeller="")]}), encoding="utf-8")
            self.assertEqual(hl_main(["import-app", str(exp), "--root", str(root / "h")]), 1)


class IndexTest(unittest.TestCase):
    def test_index_lists_labels_only(self):
        from hand_labels import write_index
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            import_app({"schema": APP_EXPORT_SCHEMA, "labels": [app_label(), app_label(a=7)]},
                       root)
            idx = json.loads((root / "_index.json").read_text("utf-8"))
            self.assertEqual([x["key"] for x in idx["labels"]],
                             ["ar.husary/1_1", "ar.husary/1_7"])
            self.assertEqual(write_index(root)["labels"][0]["status"], "verified")
            # The index itself is never loaded as a label.
            self.assertEqual(len(load_labels(root, include_drafts=True)), 2)
