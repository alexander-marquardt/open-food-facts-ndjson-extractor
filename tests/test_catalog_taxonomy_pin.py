"""``scripts/verify_catalog.py`` refuses a taxonomy its catalog was not built from (#65).

The catalog here is clean against the taxonomy it is handed, so every gate
passes and only the digest can stop the run. That is the quiet case: a drifted
snapshot that still explains the catalog used to exit 0.

Each refusal has a positive control beside it, because a guard that always
refuses passes every refusal test.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verify_catalog  # noqa: E402

from off_demo_extract.taxonomy import PINNED_TAXONOMY_SHA256  # noqa: E402

TAXONOMY_BYTES = json.dumps(
    {
        "en:foods": {"name": {"en": "Foods"}},
        "en:snacks": {"name": {"en": "Snacks"}, "parents": ["en:foods"]},
    }
).encode("utf-8")
# Hashed here rather than with the repository's helper, so a broken helper
# cannot agree with itself.
TAXONOMY_SHA256 = hashlib.sha256(TAXONOMY_BYTES).hexdigest()
OTHER_SHA256 = "0" * 64

PATH = ["Foods", "Foods/Snacks"]
RECORD = {
    "id": "1",
    "taxonomy_tags": ["Foods", "Snacks"],
    "category_path": PATH,
    "category_path_primary": PATH,
}


@pytest.fixture
def inputs(tmp_path: Path) -> List[str]:
    taxonomy = tmp_path / "categories.json"
    taxonomy.write_bytes(TAXONOMY_BYTES)
    catalog = tmp_path / "cat.ndjson"
    catalog.write_text(json.dumps(RECORD) + "\n", encoding="utf-8")
    return ["--ndjson", str(catalog), "--taxonomy", str(taxonomy)]


def write_manifest(tmp_path: Path, content: Any) -> str:
    path = tmp_path / "build_manifest.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def run(capsys, args: List[str]) -> Tuple[int, Optional[dict], str]:
    status = verify_catalog.main(args)
    out, err = capsys.readouterr()
    return status, json.loads(out) if out else None, err


def test_a_taxonomy_that_is_not_the_pinned_one_is_refused_naming_both_digests(inputs, capsys):
    status, result, err = run(capsys, inputs)

    assert status == 2
    assert result is None, "a refused run must not print a verdict"
    assert PINNED_TAXONOMY_SHA256 in err
    assert TAXONOMY_SHA256 in err


def test_the_pinned_taxonomy_proceeds_to_a_verdict(inputs, capsys, monkeypatch):
    """Positive control for the refusal above: same inputs, matching pin."""
    monkeypatch.setattr(verify_catalog, "PINNED_TAXONOMY_SHA256", TAXONOMY_SHA256)

    status, result, _ = run(capsys, inputs)

    assert status == 0
    assert result["records"] == 1
    assert result["taxonomy_sha256"] == TAXONOMY_SHA256
    assert result["taxonomy_pin"] == "PINNED_TAXONOMY_SHA256"


def test_a_taxonomy_that_disagrees_with_the_manifest_is_refused_naming_both_digests(
    inputs, tmp_path, capsys, monkeypatch
):
    """The manifest wins over the constant, which here matches the file."""
    monkeypatch.setattr(verify_catalog, "PINNED_TAXONOMY_SHA256", TAXONOMY_SHA256)
    manifest = write_manifest(tmp_path, {"taxonomy": {"sha256": OTHER_SHA256}})

    status, result, err = run(capsys, [*inputs, "--manifest", manifest])

    assert status == 2
    assert result is None
    assert OTHER_SHA256 in err
    assert TAXONOMY_SHA256 in err
    assert "--fetch-taxonomy" not in err, "this script has no such flag to suggest"


def test_a_taxonomy_that_matches_the_manifest_proceeds_to_a_verdict(inputs, tmp_path, capsys):
    """Positive control: the file is not the constant's, and the manifest vouches for it."""
    manifest = write_manifest(tmp_path, {"taxonomy": {"sha256": TAXONOMY_SHA256}})

    status, result, _ = run(capsys, [*inputs, "--manifest", manifest])

    assert status == 0
    assert result["records"] == 1
    assert manifest in result["taxonomy_pin"]


@pytest.mark.parametrize(
    "content",
    [{}, {"taxonomy": None}, {"taxonomy": {"sha256": None}}, {"taxonomy": {"sha256": ""}}, []],
)
def test_a_manifest_that_pins_no_taxonomy_is_refused(inputs, tmp_path, capsys, content):
    """An empty digest means "unpinned" to resolve_taxonomy, so it must not get there."""
    status, result, err = run(
        capsys, [*inputs, "--manifest", write_manifest(tmp_path, content)]
    )

    assert status == 2
    assert result is None
    assert "records no taxonomy.sha256" in err


def test_an_unreadable_manifest_is_refused(inputs, tmp_path, capsys):
    status, result, err = run(capsys, [*inputs, "--manifest", str(tmp_path / "absent.json")])

    assert status == 2
    assert result is None
    assert "cannot read the manifest" in err


def test_allow_unpinned_taxonomy_accepts_any_file_and_records_it(inputs, capsys):
    status, result, _ = run(capsys, [*inputs, "--allow-unpinned-taxonomy"])

    assert status == 0
    assert result["taxonomy_sha256"] == TAXONOMY_SHA256
    assert "--allow-unpinned-taxonomy" in result["taxonomy_pin"]


def test_a_missing_taxonomy_does_not_suggest_a_flag_this_script_lacks(tmp_path, inputs, capsys):
    absent = tmp_path / "absent.json"

    status, result, err = run(capsys, [*inputs[:2], "--taxonomy", str(absent)])

    assert status == 2
    assert result is None
    assert str(absent) in err
    assert "--fetch-taxonomy" not in err
