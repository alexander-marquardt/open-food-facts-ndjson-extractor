"""What a file *is*, as opposed to where it was: name, size, mtime and sha256.

The extractor records this for the files it reads and ``scripts/build_manifest.py``
records it for the catalogs a build produced, in one shape, so the manifest can
copy an entry out of a report unchanged.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
from typing import Any, Dict

_CHUNK = 1 << 22


def file_sha256(path: Path) -> str:
    """The sha256 of ``path``, read in chunks: the dump is over 10 GB."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> Dict[str, Any]:
    """Name, size, mtime and sha256 of ``path``.

    A pipe can be read once, and hashing it would leave the run nothing to
    extract, so anything that is not a regular file is named with the rest null.
    """
    if not path.is_file():
        return {"name": path.name, "bytes": None, "modified_utc": None, "sha256": None}
    stat = path.stat()
    modified = dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc)
    return {
        "name": path.name,
        "bytes": stat.st_size,
        "modified_utc": modified.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": file_sha256(path),
    }
