"""Write ``word-alignment-v2/_index.json`` with a data revision per reciter.

The app keeps downloaded ayah files on disk. When a reciter's ``revision`` in
the index differs from the one a cached file was stored with, the app fetches
that ayah again, so rebuilt data reaches users without an app update.

* ``--reciter-id`` / ``--revision``: the reciter just rebuilt and its new
  revision (the Actions run id).
* Every other reciter keeps the revision from ``--upstream-ref`` (the index on
  the remote branch, so parallel rebuilds never drop each other's bumps),
  falling back to the local file, then to ``BOOTSTRAP_REVISION``.
* ``--stamp``: also write ``dataRevision`` into each of that reciter's ayah
  files (the app stamps its cache with the file's own revision, so a stale
  CDN copy is never mistaken for the new data).

    python runner/write_v2_index.py --tree word-alignment-v2 \\
        --reciter-id ar.husary --revision 50034154239 --upstream-ref origin/main
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

# Revision for reciters whose data predates revisions (2026-12-17).
BOOTSTRAP_REVISION = "r20261217"


def _revisions_from(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    out = {}
    for e in data.get("reciters", []):
        if isinstance(e, dict) and e.get("reciterId") and e.get("revision"):
            out[str(e["reciterId"])] = str(e["revision"])
    return out


def _git_show(ref: str, path: Path) -> str | None:
    try:
        r = subprocess.run(["git", "show", f"{ref}:{path.as_posix()}"],
                           capture_output=True, check=False)
    except OSError:
        return None
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def stamp_files(tree: Path, reciter_id: str, revision: str) -> int:
    n = 0
    for f in (tree / reciter_id).rglob("*.json"):
        if f.name.startswith("_"):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("dataRevision") == revision:
            continue
        data["dataRevision"] = revision
        f.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                     encoding="utf-8")
        n += 1
    return n


def build_index(tree: Path, previous: dict[str, str], reciter_id: str | None = None,
                revision: str | None = None) -> dict:
    reciters = []
    for d in sorted(p for p in tree.iterdir() if p.is_dir()):
        rev = revision if (reciter_id and d.name == reciter_id and revision) else \
            previous.get(d.name, BOOTSTRAP_REVISION)
        reciters.append({
            "reciterId": d.name,
            "ayahJsonCount": sum(1 for f in d.rglob("*.json") if not f.name.startswith("_")),
            "revision": rev,
        })
    return {"schemaVersion": 2, "reciters": reciters}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", default="word-alignment-v2")
    ap.add_argument("--reciter-id")
    ap.add_argument("--revision")
    ap.add_argument("--upstream-ref", help="git ref whose _index.json holds the latest revisions")
    ap.add_argument("--stamp", action="store_true", help="write dataRevision into the reciter's files")
    args = ap.parse_args(argv)
    tree = Path(args.tree)
    index_path = tree / "_index.json"
    previous = _revisions_from(index_path.read_text(encoding="utf-8")
                               if index_path.is_file() else None)
    if args.upstream_ref:
        previous.update(_revisions_from(_git_show(args.upstream_ref, index_path)))
    if args.stamp and args.reciter_id and args.revision:
        print(f"stamped {stamp_files(tree, args.reciter_id, args.revision)} files")
    index = build_index(tree, previous, args.reciter_id, args.revision)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"index: {len(index['reciters'])} reciters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
