import hashlib
import json
import sys
import zipfile

from scripts import package_reproduction


def test_bundle_supports_a_clean_native_build_and_excludes_local_binaries(monkeypatch, tmp_path):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "omnicalib").mkdir()
    files = {"setup.py": b"setup", "omnicalib/_bvh.cpp": b"source", "pyproject.toml": b"project"}
    for name, contents in files.items():
        (root / name).write_bytes(contents)
    for suffix in ("so", "pyd"):
        (root / f"omnicalib/_bvh.local.{suffix}").write_bytes(b"build for another machine")

    output = tmp_path / "reproduction.zip"
    monkeypatch.setattr(package_reproduction, "__file__", str(root / "scripts/package.py"))
    monkeypatch.setattr(sys, "argv", ["package", "--output", str(output)])
    package_reproduction.main()
    with zipfile.ZipFile(output) as bundle:
        manifest = json.loads(bundle.read("OmniCalibration/BUNDLE_MANIFEST.json"))
        assert manifest["sha256"] == {
            name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()
        }
        assert not any(name.endswith((".so", ".pyd")) for name in bundle.namelist())
    expected = hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.with_suffix(".zip.sha256").read_text() == f"{expected}  {output.name}\n"
