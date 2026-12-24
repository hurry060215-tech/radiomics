"""PEP 517 metadata must not depend on ignored, generated crate assets."""

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_members_have_readme_and_license_without_generated_assets():
    root = Path(__file__).resolve().parents[1]
    members = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))["workspace"][
        "members"
    ]
    assert "crates/radiomics-core" in members and "crates/radiomics-python" in members
    for member in members:
        crate = root / member
        assert (crate / "LICENSE").read_text(encoding="utf8") == (root / "LICENSE").read_text(
            encoding="utf8"
        )
        check_crate(crate)


def check_crate(crate):
    with (crate / "Cargo.toml").open("rb") as handle:
        package = tomllib.load(handle)["package"]
    relative = Path(package["readme"])
    assert not relative.is_absolute()
    assert ".." not in relative.parts
    assert "package-assets" not in relative.parts
    assert (crate / relative).is_file()
    assert "/" + relative.as_posix() in package["include"]
    assert "/LICENSE" in package["include"]
    assert not (crate / relative).is_symlink()
    if package["name"] == "ov-radiomics-core":
        assert "/lock_identity.rs" in package["include"]
