"""Open Food Facts ``brands`` is stored as one ``brand`` value per brand (#71).

Open Food Facts documents ``brands`` as a "comma separated list of brands". The
extractor used to copy the whole string into ``brand`` as one value. A catalogue
built that way had ``Alesto, Lidl`` as a single facet value, next to ``Lidl``
and ``Freshona, Lidl``. The maintainer ruled that this is a parsing error in the
extractor, not messy data (2026-12-14, elastic/prism-grocery#370). The rule:

* split on commas, trim each piece, drop empty pieces, keep the order (the first
  brand is the product's main brand);
* a piece that is only a company legal form (``Inc.``, ``LLC``, ``Ltd`` ...)
  joins back onto the piece before it, so ``Cento Fine Foods, Inc.`` stays whole;
* case and spelling stay as written: ``Lidl`` and ``lidl`` are two values (PRISM
  handles casing);
* nothing is split except on a comma: ``Belbake ( Lidl )`` stays one value.

``estimate_price`` keeps receiving the raw ``brands`` string, so no price moves.

The tests run the real ``extract.main()`` CLI over one real fixture product,
copied once per ``brands`` row with only ``code`` and ``brands`` changed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_demo_extract.extract import main  # noqa: E402
from off_demo_extract.pricing import estimate_price, load_pricing_config  # noqa: E402

PRICING_CONFIG = REPO_ROOT / "config" / "pricing_buckets.json"

_FIXTURE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "off_real_multivalue_attrs.json").read_text(
        encoding="utf-8"
    )
)
_BASE: dict = _FIXTURE["products"][0]
TAXONOMY: Dict[str, dict] = _FIXTURE["taxonomy"]

# ``brands`` as written in the source -> the ``brand`` list the extractor emits.
ROWS: List[tuple] = [
    ("Alesto, Lidl", ["Alesto", "Lidl"]),
    ("Cento, Cento Fine Foods, Inc.", ["Cento", "Cento Fine Foods, Inc."]),
    ("Divine Flavor, LLC", ["Divine Flavor, LLC"]),
    ("Lidl", ["Lidl"]),
    ("lidl", ["lidl"]),
    ("Belbake ( Lidl )", ["Belbake ( Lidl )"]),
    ("Deluxe Lidl", ["Deluxe Lidl"]),
    # The joined suffix keeps its source text, separator included.
    ("Divine Flavor,LLC", ["Divine Flavor,LLC"]),
    # Two legal forms in a row both join back.
    ("Lucky Shing Co., Ltd., Golden", ["Lucky Shing Co., Ltd.", "Golden"]),
    # Real tracked-sample rows.
    ("meiji, Meiji Seika (S) Pte. Ltd.", ["meiji", "Meiji Seika (S) Pte. Ltd."]),
    ("Simply,  Simply Natural Foods  Llc.", ["Simply", "Simply Natural Foods  Llc."]),
    ("Taiwan Sunlife Corp., Foreway", ["Taiwan Sunlife Corp.", "Foreway"]),
    # Empty pieces are dropped; four brands are all kept, in order.
    (" Alesto,, Lidl , ", ["Alesto", "Lidl"]),
    ("Sainsbury's,by sainsbury's,Taste the Difference,SO organic",
     ["Sainsbury's", "by sainsbury's", "Taste the Difference", "SO organic"]),
    # A legal form with nothing before it is a brand of its own.
    ("Inc., Acme", ["Inc.", "Acme"]),
    ("", []),
    (" , ", []),
]


def _code(i: int) -> str:
    return f"00225060099{i:02d}"


def _run(products: List[dict]) -> Dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="off-brand-split-test-") as d:
        tmp = Path(d)
        taxonomy_path = tmp / "categories.json"
        taxonomy_path.write_text(json.dumps(TAXONOMY), encoding="utf-8")
        input_path = tmp / "products.jsonl"
        input_path.write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in products) + "\n",
            encoding="utf-8",
        )
        output_path = tmp / "out.ndjson"
        rc = main(
            [
                "--input", str(input_path),
                "--output", str(output_path),
                "--report", str(tmp / "report.json"),
                "--taxonomy", str(taxonomy_path),
                "--allow-unpinned-taxonomy",
                "--pricing-config", str(PRICING_CONFIG),
                "--progress-every", "0",
                "--progress-seconds", "0",
                "--yes",
            ]
        )
        assert rc == 0, f"extractor exited {rc}"
        records = [
            json.loads(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return {r["id"]: r for r in records}


def _product(i: int, brands: Any) -> dict:
    p = dict(_BASE)
    p["code"] = _code(i)
    p["brands"] = brands
    return p


_RECORDS: Dict[str, dict] = {}


def _records() -> Dict[str, dict]:
    if not _RECORDS:
        products = [_product(i, b) for i, (b, _) in enumerate(ROWS)]
        products.append(_product(len(ROWS), None))
        _RECORDS.update(_run(products))
        assert len(_RECORDS) == len(products)
    return _RECORDS


def test_each_brand_of_a_comma_separated_brands_string_is_its_own_value() -> None:
    records = _records()
    wrong = {
        source: (records[_code(i)]["brand"], want)
        for i, (source, want) in enumerate(ROWS)
        if records[_code(i)]["brand"] != want
    }
    assert not wrong, f"brands -> (emitted, expected): {wrong}"


def test_a_legal_form_stays_part_of_the_brand_before_it() -> None:
    records = _records()
    assert records[_code(1)]["brand"] == ["Cento", "Cento Fine Foods, Inc."]
    assert records[_code(2)]["brand"] == ["Divine Flavor, LLC"]


def test_casing_is_kept_as_written() -> None:
    records = _records()
    assert records[_code(3)]["brand"] == ["Lidl"]
    assert records[_code(4)]["brand"] == ["lidl"]


def test_a_missing_brands_field_gives_an_empty_list() -> None:
    assert _records()[_code(len(ROWS))]["brand"] == []


def test_the_price_still_reads_the_raw_brands_string() -> None:
    """Each emitted price is the one ``estimate_price`` gives for the raw string."""
    records = _records()
    config = load_pricing_config(PRICING_CONFIG)
    sources = [b for b, _ in ROWS] + [None]
    wrong = {}
    for i, source in enumerate(sources):
        record = records[_code(i)]
        price, _, _ = estimate_price(
            gtin=record["id"],
            primary_category=record["attrs"].get("Category") or "",
            categories=record["taxonomy_tags"],
            quantity=_BASE["quantity"],
            serving_size=_BASE["serving_size"],
            labels_tags=_BASE["labels_tags"],
            brand=source if isinstance(source, str) else "",
            config=config,
            title=record["title"],
        )
        if record["price"] != price:
            wrong[source] = (record["price"], price)
    assert not wrong, f"brands -> (emitted price, raw-string price): {wrong}"


if __name__ == "__main__":  # pragma: no cover
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
