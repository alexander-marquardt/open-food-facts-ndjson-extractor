"""The run report says what the run read, by checksum (#31).

A path does not identify a file: the dump and the taxonomy are both refreshed in
place upstream, under the same name. The report is the artifact a completed run
always leaves, so the identity is recorded there, and
``scripts/build_manifest.py`` collates it instead of hashing whatever sits at a
path when somebody remembers to run it.

Digests are computed here with ``hashlib`` directly: a test that hashed through
the package's own helper would agree with a broken one.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from off_demo_extract.extract import main

REPO_ROOT = Path(__file__).resolve().parent.parent
PRICING_CONFIG = REPO_ROOT / "config" / "pricing_buckets.json"
BUILD_MANIFEST = REPO_ROOT / "scripts" / "build_manifest.py"

# Three nodes under one root, plus a second root nothing here is filed under, so
# the node count, the root count and the products' own chain all differ.
TAXONOMY = {
    "en:beverages": {"name": {"en": "Beverages"}, "parents": []},
    "en:hot-beverages": {"name": {"en": "Hot beverages"}, "parents": ["en:beverages"]},
    "en:teas": {"name": {"en": "Teas"}, "parents": ["en:hot-beverages"]},
    "en:snacks": {"name": {"en": "Snacks"}, "parents": []},
}
COUNTRIES = {"en:france": {"name": {"en": "France"}}}
PRODUCT = {
    "code": "3017620422003",
    "lang": "en",
    "product_name_en": "Earl Grey Tea Bags",
    "generic_name_en": "Black tea with bergamot, 20 bags",
    "categories_tags": ["en:beverages", "en:hot-beverages", "en:teas"],
    "images": {"front_en": {"rev": "7", "sizes": {"400": {"w": 400, "h": 400}}}},
}
DUMP_BYTES = gzip.compress((json.dumps(PRODUCT) + "\n").encode("utf-8"), mtime=0)
MTIME = 1767991563
MTIME_UTC = "2026-01-09T20:46:03Z"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj).encode("utf-8")


def _extract(
    directory: Path,
    *flags: str,
    dump: bytes = DUMP_BYTES,
    taxonomy: bytes = _json_bytes(TAXONOMY),
    countries: bytes = b"",
) -> Path:
    """Run the real CLI over files written into ``directory``; return the report."""
    directory.mkdir()
    dump_path = directory / "products.jsonl.gz"
    dump_path.write_bytes(dump)
    os.utime(dump_path, (MTIME, MTIME))
    (directory / "categories.json").write_bytes(taxonomy)
    if countries:
        (directory / "countries.json").write_bytes(countries)
    report = directory / "report.json"
    rc = main(
        [
            "--input", str(dump_path),
            "--output", str(directory / "out.ndjson"),
            "--report", str(report),
            "--taxonomy", str(directory / "categories.json"),
            "--pricing-config", str(PRICING_CONFIG),
            "--allow-unpinned-taxonomy",
            "--allow-unpinned-countries-taxonomy",
            "--yes",
            *flags,
        ]
    )
    assert rc == 0, f"the extractor exited {rc}"
    return report


def _inputs(report: Path) -> Dict[str, Any]:
    return json.loads(report.read_text(encoding="utf-8")).get("inputs", {})


def _build_manifest(out: Path, *specs: str) -> Tuple[int, str]:
    args = [arg for spec in specs for arg in ("--locale", spec)]
    done = subprocess.run(
        [sys.executable, str(BUILD_MANIFEST), *args, "--out", str(out)],
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stderr


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def test_the_report_records_the_dump_by_checksum(tmp_path: Path) -> None:
    """The bytes on disk, compressed: that is the file an operator can re-hash."""
    assert _inputs(_extract(tmp_path / "run")).get("dump") == {
        "name": "products.jsonl.gz",
        "bytes": len(DUMP_BYTES),
        "modified_utc": MTIME_UTC,
        "sha256": _sha(DUMP_BYTES),
    }


def test_the_report_names_the_taxonomy_with_its_node_and_root_counts(tmp_path: Path) -> None:
    entry = _inputs(_extract(tmp_path / "run")).get("taxonomy") or {}
    assert entry.get("name") == "categories.json"
    assert entry.get("sha256") == _sha(_json_bytes(TAXONOMY))
    assert (entry.get("nodes"), entry.get("global_roots")) == (4, 2)


def test_the_report_records_the_pricing_config_by_checksum(tmp_path: Path) -> None:
    entry = _inputs(_extract(tmp_path / "run")).get("pricing_config") or {}
    assert entry.get("name") == "pricing_buckets.json"
    assert entry.get("sha256") == _sha(PRICING_CONFIG.read_bytes())


def test_the_report_records_the_countries_taxonomy_when_one_is_read(tmp_path: Path) -> None:
    countries = _json_bytes(COUNTRIES)
    entry = _inputs(_extract(tmp_path / "run", countries=countries)).get("countries_taxonomy")
    assert (entry or {}).get("sha256") == _sha(countries)


def test_an_input_the_run_did_not_read_is_recorded_as_null(tmp_path: Path) -> None:
    """The files are on disk here; ``--no-taxonomy`` is what keeps them unread."""
    report = _extract(
        tmp_path / "run", "--no-taxonomy", "--no-require-category-path",
        countries=_json_bytes(COUNTRIES),
    )
    inputs = _inputs(report)
    assert set(inputs) == {"dump", "taxonomy", "pricing_config", "countries_taxonomy"}
    assert inputs["taxonomy"] is None
    assert inputs["countries_taxonomy"] is None


def test_a_taxonomy_that_does_not_parse_is_named_without_counts(tmp_path: Path) -> None:
    """The run degrades to empty paths; its report still says which file did it."""
    broken = b"{not json"
    entry = _inputs(_extract(tmp_path / "run", taxonomy=broken)).get("taxonomy") or {}
    assert entry.get("sha256") == _sha(broken)
    assert (entry.get("nodes", 0), entry.get("global_roots", 0)) == (None, None)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_piped_input_is_extracted_and_recorded_without_a_digest(tmp_path: Path) -> None:
    """Hashing a pipe would consume it and leave the extraction nothing to read."""
    fifo = tmp_path / "products.jsonl"
    os.mkfifo(fifo)
    writer = threading.Thread(
        target=lambda: fifo.write_text(json.dumps(PRODUCT) + "\n", encoding="utf-8"),
        daemon=True,
    )
    writer.start()
    report = _extract(tmp_path / "run", "--input", str(fifo))
    writer.join(timeout=10)
    assert json.loads(report.read_text(encoding="utf-8"))["counters"]["written"] == 1
    assert _inputs(report).get("dump") == {
        "name": "products.jsonl", "bytes": None, "modified_utc": None, "sha256": None,
    }


# --------------------------------------------------------------------------
# The manifest
# --------------------------------------------------------------------------


def test_the_manifest_takes_input_identity_from_the_reports(tmp_path: Path) -> None:
    """The input files are gone by then, so there is nothing left to re-derive from."""
    first, second = _extract(tmp_path / "a"), _extract(tmp_path / "b")
    for run in ("a", "b"):
        (tmp_path / run / "products.jsonl.gz").unlink()
        (tmp_path / run / "categories.json").unlink()
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{first}", f"fr:{second}")
    assert rc == 0, stderr
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["dump"].pop("source").startswith("https://static.openfoodfacts.org/")
    for name, identity in _inputs(first).items():
        assert manifest[name] == identity, name
    assert [entry["lang"] for entry in manifest["locales"]] == ["en", "fr"]


OTHER_DUMP = gzip.compress((json.dumps(PRODUCT) + "\n\n").encode("utf-8"), mtime=0)
OTHER_TAXONOMY = _json_bytes({**TAXONOMY, "en:meals": {"name": {"en": "Meals"}, "parents": []}})


@pytest.mark.parametrize(
    ("name", "changed", "digests"),
    [
        ("dump", {"dump": OTHER_DUMP}, (_sha(DUMP_BYTES), _sha(OTHER_DUMP))),
        (
            "taxonomy",
            {"taxonomy": OTHER_TAXONOMY},
            (_sha(_json_bytes(TAXONOMY)), _sha(OTHER_TAXONOMY)),
        ),
        (
            "countries_taxonomy",
            {"countries": _json_bytes(COUNTRIES)},
            ("not read", _sha(_json_bytes(COUNTRIES))),
        ),
    ],
)
def test_the_manifest_refuses_reports_that_disagree_about_an_input(
    tmp_path: Path, name: str, changed: Dict[str, bytes], digests: Tuple[str, str]
) -> None:
    first, second = _extract(tmp_path / "a"), _extract(tmp_path / "b", **changed)
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{first}", f"fr:{second}")
    assert rc != 0
    assert f"disagree about {name}:" in stderr, stderr
    assert f"en={digests[0]}" in stderr and f"fr={digests[1]}" in stderr, stderr
    assert not out.exists(), "a refused manifest was written anyway"


def test_the_manifest_refuses_a_report_that_identifies_no_inputs(tmp_path: Path) -> None:
    """A report written before #31 cannot be pinned, and must not look pinned."""
    report = _extract(tmp_path / "a")
    old = json.loads(report.read_text(encoding="utf-8"))
    old.pop("inputs", None)
    report.write_text(json.dumps(old), encoding="utf-8")
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{report}")
    assert rc != 0
    assert "en report records no sha256 for dump" in stderr, stderr
    assert not out.exists()


def test_the_manifest_refuses_a_catalog_it_cannot_hash(tmp_path: Path) -> None:
    """A mistyped catalog path must not become an entry with a null digest."""
    report = _extract(tmp_path / "a")
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{report}::{tmp_path / 'no_such_catalog.ndjson'}")
    assert rc != 0
    assert "the en catalog is not a regular file" in stderr, stderr
    assert "no_such_catalog.ndjson" in stderr, stderr
    assert not out.exists()


def test_the_manifest_pins_a_build_that_read_no_taxonomy(tmp_path: Path) -> None:
    """``--no-taxonomy`` is a fact about the build, so it is recorded as null."""
    report = _extract(tmp_path / "a", "--no-taxonomy")
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{report}")
    assert rc == 0, stderr
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["taxonomy"] is None
    assert manifest["dump"]["sha256"] == _sha(DUMP_BYTES)


def test_the_manifest_refuses_a_taxonomy_read_without_a_digest(tmp_path: Path) -> None:
    """Null means not read; an entry with no digest was read and is unidentified."""
    report = _extract(tmp_path / "a")
    data = json.loads(report.read_text(encoding="utf-8"))
    data["inputs"]["taxonomy"]["sha256"] = None
    report.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{report}")
    assert rc != 0
    assert "en report records no sha256 for taxonomy" in stderr, stderr
    assert not out.exists()


def test_the_manifest_refuses_a_locale_built_without_the_taxonomy(tmp_path: Path) -> None:
    first, second = _extract(tmp_path / "a"), _extract(tmp_path / "b", "--no-taxonomy")
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out, f"en:{first}", f"fr:{second}")
    assert rc != 0
    assert "disagree about taxonomy:" in stderr and "fr=not read" in stderr, stderr
    assert not out.exists()


def test_the_manifest_refuses_to_pin_nothing(tmp_path: Path) -> None:
    out = tmp_path / "manifest.json"
    rc, stderr = _build_manifest(out)
    assert rc != 0
    assert "arguments are required: --locale" in stderr, stderr
    assert not out.exists()
