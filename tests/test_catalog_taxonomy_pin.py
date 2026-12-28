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
