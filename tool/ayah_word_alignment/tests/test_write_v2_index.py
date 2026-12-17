"""Per-reciter data revisions in word-alignment-v2/_index.json."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner.write_v2_index import BOOTSTRAP_REVISION, main  # noqa: E402


def _tree(tmp: Path) -> Path:
    tree = tmp / "word-alignment-v2"
    for rid in ("ar.a", "ar.b"):
        d = tree / rid / "1"
        d.mkdir(parents=True)
        (d / "1.json").write_text(json.dumps({"schemaVersion": 2, "words": []}) + "\n")
        (tree / rid / "_profile.json").write_text("{}")
    return tree


class WriteIndexTest(unittest.TestCase):
    def test_bootstrap_bump_and_keep(self):
        with tempfile.TemporaryDirectory() as t:
            tree = _tree(Path(t))
            main(["--tree", str(tree)])
            idx = json.loads((tree / "_index.json").read_text())
            self.assertEqual({e["revision"] for e in idx["reciters"]}, {BOOTSTRAP_REVISION})
            self.assertEqual(idx["reciters"][0]["ayahJsonCount"], 1)
            main(["--tree", str(tree), "--reciter-id", "ar.a", "--revision", "77", "--stamp"])
            idx = {e["reciterId"]: e for e in json.loads((tree / "_index.json").read_text())["reciters"]}
            self.assertEqual(idx["ar.a"]["revision"], "77")
            self.assertEqual(idx["ar.b"]["revision"], BOOTSTRAP_REVISION)
            ayah = json.loads((tree / "ar.a" / "1" / "1.json").read_text())
            self.assertEqual(ayah["dataRevision"], "77")
            self.assertNotIn("dataRevision", json.loads((tree / "ar.b" / "1" / "1.json").read_text()))
            # A later rebuild of ar.b keeps ar.a's bump.
            main(["--tree", str(tree), "--reciter-id", "ar.b", "--revision", "78"])
            idx = {e["reciterId"]: e for e in json.loads((tree / "_index.json").read_text())["reciters"]}
            self.assertEqual((idx["ar.a"]["revision"], idx["ar.b"]["revision"]), ("77", "78"))


if __name__ == "__main__":
    unittest.main()
