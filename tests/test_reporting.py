import hashlib
import io
import json

import numpy as np
import pytest

from omnicalib.reporting import file_sha256, source_fingerprint, stream_sha256, write_json


def test_inputs_are_hashed_in_bounded_chunks_including_an_empty_or_short_final_read(tmp_path):
    class SizedReads(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1024**2
            return super().read(size)

    path = tmp_path / "observations.npz"
    for data in (b"", b"abc" * 771237):
        path.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        assert file_sha256(path) == stream_sha256(SizedReads(data)) == expected


def test_numerical_source_includes_native_code_and_preserves_older_hashes(tmp_path):
    (tmp_path / "a.py").write_bytes(b"old")
    legacy = hashlib.sha256(b"a.pyold").hexdigest()
    assert source_fingerprint(tmp_path) == legacy
    (tmp_path / "b.cpp").write_bytes(b"native")
    expected = hashlib.sha256(b"a.pyoldb.cppnative").hexdigest()
    assert source_fingerprint(tmp_path) == expected
    # Binaries are tracked separately by the execution environment.
    (tmp_path / "b.so").write_bytes(b"compiled")
    assert source_fingerprint(tmp_path) == expected
    (tmp_path / "b.cpp").write_bytes(b"updated")
    assert source_fingerprint(tmp_path) != expected


def test_json_reports_are_strict_and_numpy_compatible(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"array": np.array([1.0, np.inf]), "accepted": np.bool_(True)})
    assert json.loads(path.read_text()) == {"array": [1.0, None], "accepted": True}


def test_serialization_failure_preserves_previous_checkpoint(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"completed": 3})
    with pytest.raises(TypeError):
        write_json(path, {"invalid": object()})
    assert json.loads(path.read_text()) == {"completed": 3}
    assert list(tmp_path.iterdir()) == [path]
