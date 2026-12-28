#!/usr/bin/env python3
"""Record the identity of a catalog build so it can be reproduced or refuted.

A catalog is a function of three things: the product dump, the category taxonomy
snapshot, and the extractor commit. None of them is self-describing once the
NDJSON is indexed, so a mismatch between what is in a cluster and what this
repository would build today is only discoverable by hand. This script writes a
manifest that pins all three by checksum, alongside the counts each locale run
produced, so drift is a diff rather than an archaeology exercise.

It collates; it does not re-derive. The identity of the inputs comes from the
``inputs`` block of each locale's extractor report, which was recorded by the run
that read them, so the manifest cannot name a dump that merely sits at the same
path today. Reports that disagree about an input, or that do not identify one
(a report older than the block, or a dump read from a pipe), stop it. The only
files it hashes are the finished catalogs. It never contacts a cluster.

Usage:
    python scripts/build_manifest.py \\
        --locale en:report_en.json:verify_en.json:off_en.ndjson \\
        --locale fr:report_fr.json:verify_fr.json:off_fr.ndjson \\
        --out builds/2026-08-03/build_manifest.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from off_demo_extract.identity import file_identity  # noqa: E402

# The inputs a build is pinned by, and whether every run reads one. A run with
# --no-taxonomy reads neither taxonomy, and one with no countries taxonomy beside
# its categories one still builds a catalog; their reports say so with a null.
INPUTS = {"dump": True, "taxonomy": False, "pricing_config": True, "countries_taxonomy": False}


def git_identity(repo: Path) -> Dict[str, Any]:
    def run(*args: str) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    # Untracked files are excluded on purpose: the manifest is itself written to
    # an untracked path, so counting them would make "clean" unreachable. What
    # matters for reproducibility is whether the *tracked* source that ran
    # differs from the commit being recorded.
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": run("rev-parse", "HEAD"),
        "described": run("describe", "--always"),
        "tracked_files_clean": status == "" if status is not None else None,
    }


def _load(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def shared_inputs(specs: List[str]) -> Dict[str, Any]:
    """The one set of inputs every locale's report names, or a refusal.

    Compared by sha256 alone: a copy of the same file under another name or
    mtime is the same input. An input that was read but has no digest is refused;
    one the run did not read is null, and stays null in the manifest.
    """
    reports = [(parts[0], _load(Path(parts[1])) or {}) for parts in map(_split_spec, specs)]
    shared: Dict[str, Any] = {}
    for name, required in INPUTS.items():
        found = [(lang, (report.get("inputs") or {}).get(name)) for lang, report in reports]
        digests = [(lang, (identity or {}).get("sha256")) for lang, identity in found]
        for lang, identity in found:
            if (required or identity) and not (identity or {}).get("sha256"):
                raise SystemExit(
                    f"the {lang} report records no sha256 for {name}, so this build cannot be "
                    "pinned; re-run the extractor on a regular file to get a report that does"
                )
        if len({digest for _, digest in digests}) > 1:
            named = ", ".join(f"{lang}={digest or 'not read'}" for lang, digest in digests)
            raise SystemExit(f"the locale reports disagree about {name}: {named}")
        shared[name] = found[0][1]
    return shared


def _split_spec(spec: str) -> List[str]:
    parts = spec.split(":")
    if len(parts) < 2:
        raise SystemExit(f"--locale needs at least lang:report, got {spec!r}")
    return parts


def catalog_identity(lang: str, catalog: Path) -> Dict[str, Any]:
    """The finished catalog's identity; the null one is for a piped dump only."""
    identity = file_identity(catalog)
    if identity["sha256"] is None:
        raise SystemExit(
            f"the {lang} catalog is not a regular file, so it cannot be pinned: {catalog}"
        )
    return identity


def locale_entry(spec: str) -> Dict[str, Any]:
    parts = _split_spec(spec)
    lang = parts[0]
    report = _load(Path(parts[1])) or {}
    verify = _load(Path(parts[2])) if len(parts) > 2 and parts[2] else None
    catalog = Path(parts[3]) if len(parts) > 3 and parts[3] else None

    counters = report.get("counters", {})
    curation = report.get("category_tag_curation", {})
    entry: Dict[str, Any] = {
        "lang": lang,
        "catalog": catalog_identity(lang, catalog) if catalog else None,
        "elapsed_seconds": report.get("elapsed_seconds"),
        "counters": counters,
        # The three properties the rebuild exists to establish, kept at the top
        # level of the entry so a reader does not have to know which nested block
        # each one lives in.
        "category_path_anchoring": report.get("category_path_anchoring"),
        "category_path_addresses": report.get("category_path_addresses"),
        "refusals": {
            key: curation.get(key)
            for key in (
                "tag_instances",
                "accepted_instances",
                "aliased_instances",
                "rejected_instances",
                "rejected_rate",
                "rejected_by_reason",
                "unknown_tag_instances",
                "unknown_tag_rate",
                "distinct_unknown_tags",
                "products_with_rejected_tags",
                "products_with_no_accepted_tag",
                "top_unknown_tags",
            )
        },
        "artifact_verification": verify,
    }
    return entry


def main(argv: Optional[List[str]] = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dump-source",
        default="https://static.openfoodfacts.org/data/openfoodfacts-products.jsonl.gz",
        help="where the dump came from, recorded verbatim",
    )
    parser.add_argument(
        "--locale",
        action="append",
        required=True,
        metavar="LANG:REPORT[:VERIFY[:CATALOG]]",
        help="repeatable; one per locale built in this run",
    )
    parser.add_argument("--note", default=None, help="free-text note recorded with the build")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    inputs = shared_inputs(args.locale)
    manifest = {
        "schema": "off-catalog-build-manifest/1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extractor": git_identity(repo),
        **inputs,
        "dump": {**inputs["dump"], "source": args.dump_source},
        "locales": [locale_entry(spec) for spec in args.locale],
    }
    if args.note:
        manifest["note"] = args.note

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
