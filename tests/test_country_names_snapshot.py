"""The countries taxonomy behind ``attrs["Country names"]`` is a pinned snapshot (#50).

``Country names`` is read from the Open Food Facts countries taxonomy
(``countries.json``), and that file is resolved the way the categories one is:
the bytes must match ``PINNED_COUNTRIES_TAXONOMY_SHA256``, and nothing is
downloaded unless ``--fetch-countries-taxonomy`` says so. Its default location
is beside the categories snapshot, and a run with no file there still builds,
without ``Country names``, and says so: the field is added beside the others,
so a build that has not fetched the file yet keeps working as it did.

The tests drive the real ``extract.main()`` CLI with the download stubbed out.
"""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_demo_extract import extract as extract_module  # noqa: E402
from off_demo_extract.extract import main  # noqa: E402
from off_demo_extract.taxonomy import taxonomy_sha256  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PRICING_CONFIG = REPO_ROOT / "config" / "pricing_buckets.json"

_PRODUCTS = json.loads((FIXTURES / "off_real_multivalue_attrs.json").read_text(encoding="utf-8"))
_COUNTRIES = json.loads((FIXTURES / "off_real_countries.json").read_text(encoding="utf-8"))
# ``"France,États-Unis,en:france"`` in prose, ``["en:france", "en:united-states"]`` as tags.
PRODUCT: Dict[str, Any] = next(p for p in _PRODUCTS["products"] if p["code"] == "0011152145969")


def _run(tmp: Path, *flags: str, countries: bool, monkeypatch, capsys) -> Tuple[int, str, List[str], dict]:
    """Run the CLI over one product; return (exit code, stderr, downloads, attrs)."""
    (tmp / "categories.json").write_text(json.dumps(_PRODUCTS["taxonomy"]), encoding="utf-8")
    if countries:
        (tmp / "countries.json").write_text(json.dumps(_COUNTRIES["taxonomy"]), encoding="utf-8")
    (tmp / "products.jsonl").write_text(json.dumps(PRODUCT, ensure_ascii=False) + "\n", encoding="utf-8")

    downloads: List[str] = []

    def _record(url: str, *args: Any, **kwargs: Any) -> Any:
        downloads.append(url)
        raise OSError("the test suite never downloads")

    monkeypatch.setattr(urllib.request, "urlopen", _record)
    output = tmp / "out.ndjson"
    rc = main(
        [
            "--input", str(tmp / "products.jsonl"),
            "--output", str(output),
            "--report", str(tmp / "report.json"),
            "--taxonomy", str(tmp / "categories.json"),
            "--allow-unpinned-taxonomy",
            "--pricing-config", str(PRICING_CONFIG),
            "--progress-every", "0",
            "--progress-seconds", "0",
            "--yes",
            *flags,
        ]
    )
    err = capsys.readouterr().err
    attrs: dict = {}
    if rc == 0:
        lines = [l for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 1, lines
        attrs = json.loads(lines[0])["attrs"]
    return rc, err, downloads, attrs


def test_a_snapshot_that_is_not_the_pinned_one_stops_the_run(monkeypatch, capsys) -> None:
    """The recorded four-node fixture is not the pinned 268-node file, so a pinned run refuses it."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, err, downloads, _ = _run(Path(tmp), countries=True, monkeypatch=monkeypatch, capsys=capsys)
    assert rc == 2, err
    assert "PINNED_COUNTRIES_TAXONOMY_SHA256" in err, err
    assert "--allow-unpinned-countries-taxonomy" in err, err
    assert downloads == [], downloads


def test_a_matching_snapshot_writes_country_names(monkeypatch, capsys) -> None:
    """With the pin moved to the fixture's digest, the run completes and names the countries."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "countries.json"
        path.write_text(json.dumps(_COUNTRIES["taxonomy"]), encoding="utf-8")
        monkeypatch.setattr(extract_module, "PINNED_COUNTRIES_TAXONOMY_SHA256", taxonomy_sha256(path))
        rc, err, _, attrs = _run(Path(tmp), countries=True, monkeypatch=monkeypatch, capsys=capsys)
    assert rc == 0, err
    assert attrs["Country names"] == ["France", "United States"], attrs
    assert attrs["Country tags"] == ["france", "united-states"], attrs


def test_no_countries_file_beside_the_categories_one_builds_without_country_names(monkeypatch, capsys) -> None:
    """The default location is empty: the run completes, downloads nothing, and says what it left out."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, err, downloads, attrs = _run(Path(tmp), countries=False, monkeypatch=monkeypatch, capsys=capsys)
    assert rc == 0, err
    assert "Country names" not in attrs, attrs
    assert attrs["Country tags"] == ["france", "united-states"], attrs
    assert "--fetch-countries-taxonomy" in err, err
    assert downloads == [], downloads


def test_a_named_countries_file_that_is_missing_stops_the_run(monkeypatch, capsys) -> None:
    """``--countries-taxonomy <path>`` asks for that file; its absence is an error, not a download."""
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "elsewhere" / "countries.json"
        rc, err, downloads, _ = _run(
            Path(tmp), "--countries-taxonomy", str(missing),
            countries=False, monkeypatch=monkeypatch, capsys=capsys,
        )
    assert rc == 2, err
    assert str(missing) in err, err
    assert downloads == [], downloads


def test_the_fetch_flag_downloads_the_countries_taxonomy(monkeypatch, capsys) -> None:
    """``--fetch-countries-taxonomy`` is the one way the file is downloaded; a failed fetch exits 2."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, err, downloads, _ = _run(
            Path(tmp), "--fetch-countries-taxonomy",
            countries=False, monkeypatch=monkeypatch, capsys=capsys,
        )
    assert downloads == ["https://static.openfoodfacts.org/data/taxonomies/countries.json"], downloads
    assert rc == 2, err


def test_no_taxonomy_turns_off_both_snapshots(monkeypatch, capsys) -> None:
    """``--no-taxonomy`` reads neither file, so there are no names to write."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, err, downloads, attrs = _run(
            Path(tmp), "--no-taxonomy", countries=True, monkeypatch=monkeypatch, capsys=capsys,
        )
    assert rc == 0, err
    assert "Country names" not in attrs, attrs
    assert downloads == [], downloads


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
