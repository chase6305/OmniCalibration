"""Strict, atomic JSON artifacts and environment metadata."""

import hashlib
import importlib.metadata
import json
import platform
import tempfile
from pathlib import Path

import numpy as np


def stream_sha256(stream):
    """Hash a binary input incrementally, including members of large archives."""
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    """Avoid a second in-memory copy of the entire mesh or observation file."""
    with Path(path).open("rb") as stream:
        return stream_sha256(stream)


def source_fingerprint(directory):
    """Hash all numerical sources, preserving digests of Python-only snapshots."""
    digest = hashlib.sha256()
    for path in sorted([*directory.glob("*.py"), *directory.glob("*.cpp")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    # Serialize first: invalid values cannot destroy an existing checkpoint.
    content = json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def environment_versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "trimesh", "rtree", "embreex"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions
