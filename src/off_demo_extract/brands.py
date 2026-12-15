"""Split Open Food Facts ``brands`` into one brand value per brand (#71).

Open Food Facts documents ``brands`` as a "comma separated list of brands (not
taxonomized)". Storing the whole string as one value made ``Alesto, Lidl`` its
own brand next to ``Lidl``. The maintainer ruled on 2026-12-14
(elastic/prism-grocery#370) that this is a parsing error, fixed here:

* split on commas, trim each piece, drop empty pieces, keep the order (the first
  brand is the product's main brand);
* a piece that is only a company legal form (``LEGAL_FORMS``) joins back onto
  the piece before it, with its source text and separator kept, so
  ``Cento Fine Foods, Inc.`` stays one brand;
* case and spelling stay as written: ``Lidl`` and ``lidl`` are two values,
  because PRISM already handles casing;
* nothing splits except a comma: ``Belbake ( Lidl )`` and ``Deluxe Lidl`` stay
  whole.
"""

from __future__ import annotations

import re
from typing import Any, List

# Company legal forms, compared after lowercasing and removing dots and
# whitespace, so ``Inc.``, ``inc`` and ``INC.`` all match ``inc``. A form that
# could plausibly be a brand on its own is left out.
LEGAL_FORMS = frozenset(
    {
        "inc", "incorporated", "llc", "llp", "lp", "ltd", "limited", "plc",
        "co", "company", "corp", "corporation", "coltd", "pteltd", "ptyltd",
        "gmbh", "gmbh&cokg", "ag", "kg", "sa", "sl", "sas", "sarl", "sàrl",
        "spa", "srl", "bv", "nv", "oy", "sadecv",
    }
)

_DOTS_AND_SPACE = re.compile(r"[.\s]+")


def _is_legal_form(piece: str) -> bool:
    return _DOTS_AND_SPACE.sub("", piece).lower() in LEGAL_FORMS


def split_brands(raw: Any) -> List[str]:
    """Return the brands of an Open Food Facts ``brands`` value, in order.

    A value that is not a string gives an empty list.
    """
    if not isinstance(raw, str):
        return []
    brands: List[str] = []
    for piece in raw.split(","):
        if not piece.strip():
            continue
        if brands and _is_legal_form(piece):
            # Keep the source text: "Divine Flavor,LLC" stays as written.
            brands[-1] = f"{brands[-1]},{piece.rstrip()}"
        else:
            brands.append(piece.strip())
    return brands
