"""Public evidence checks decode JSON, including compressed historical receipts."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evidence_redactor", ROOT / "tools/redact_public_evidence.py"
)
redactor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(redactor)


@pytest.mark.parametrize(
    "path",
    [
        "Q:" + "/build/env/python.exe",
        "Q:" + r"\build\env\python.exe",
        "Q:" + r"\Users\researcher\data.json",
        "/" + "home/researcher/build/log.json",
        "/" + "Users/researcher/data.json",
        "/" + "root/build/data.json",
        "/" + "mnt/work/data.json",
        "/" + "opt/build/data.json",
        "\\" * 2 + r"server\share\build\data.json",
    ],
)
def test_absolute_paths_are_redacted_in_keys_and_values(path):
    text = json.dumps({path: [path, 1.23456789, 3, None, True]})
    output = redactor.redact_text(text)
    assert path not in output and "researcher" not in output
    assert "$WORKDIR" in output
    assert redactor.redact_text(output) == output
    assert redactor.observations(text) == redactor.observations(output)
    assert list(json.loads(output).values())[0][1:] == [1.23456789, 3, None, True]


def test_urls_relative_paths_and_numeric_spellings_stay_identical():
    text = '{"url":"https://example.org/path/data", "relative":"docs/data.json", "x":1.2300e-04}'
    assert redactor.redact_text(text) == text


def test_check_reports_a_residual_without_writing(tmp_path):
    (tmp_path / "docs").mkdir()
    path = tmp_path / "docs/report-redacted.json"
    path.write_text(
        json.dumps({"path": "Q:" + "/" + "private/data.json", "count": 12}), encoding="utf-8"
    )
    raw = path.read_bytes()
    record = dict(
        public_path="docs/report-redacted.json",
        public_sha256=hashlib.sha256(raw).hexdigest(),
        public_bytes=len(raw),
    )
    (tmp_path / "docs/public-evidence-manifest.json").write_text(json.dumps({"files": [record]}))
    assert not redactor.process(tmp_path, check=True)
    assert path.read_bytes() == raw
    assert redactor.process(tmp_path)
    assert redactor.process(tmp_path, check=True)


def test_unlisted_text_plain_jsonl_and_compressed_records_are_checked(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/public-evidence-manifest.json").write_text('{"files":[]}')
    secret = "J:" + r"\user\reports\case.json"
    escaped = json.dumps({secret: 1}).replace("J:", "J\\u003a")
    for path, data in (
        ("fixture.jsonl.gz", gzip.compress(escaped.encode(), mtime=0)),
        ("fixture.jsonl", escaped.encode()),
        ("log.txt", ("Processing " + secret).encode()),
        ("report.ipynb", json.dumps({"cells": [{"source": ["/" + "Users/name/report"]}]}).encode()),
        ("guide.md", ("See " + "/" + "home/reader/log").encode()),
        ("new.py", ("folder = " + repr(secret)).encode()),
    ):
        output = tmp_path / path
        output.write_bytes(data)
        assert not redactor.process(tmp_path, check=True)
        assert output.read_bytes() == data
        output.unlink()
    assert redactor.process(tmp_path, check=True)


def test_manifest_can_never_bless_an_edited_observation(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    report = docs / "report.json"
    report.write_bytes(b'{"measurement": 101}')
    record = dict(
        public_path="docs/report.json",
        public_sha256=hashlib.sha256(b'{"measurement": 102}').hexdigest(),
        public_bytes=report.stat().st_size,
    )
    manifest = docs / "public-evidence-manifest.json"
    manifest.write_text(json.dumps({"files": [record]}))
    before = manifest.read_bytes()
    assert not redactor.process(tmp_path)
    assert manifest.read_bytes() == before


def test_public_path_aliases_keep_distinct_original_and_published_identities():
    records = json.loads((ROOT / "docs/public-evidence-manifest.json").read_bytes())["files"]
    by_name = {record["public_path"]: record for record in records}
    assert len(by_name) == len(records)
    names = [
        "benchmarks/v2/deployment-plan.json",
        "benchmarks/v2/radiomics-dimension-binding.json",
        "benchmarks/results/learning-pathology-native-48ecb310/raw-observations.jsonl.gz",
        "benchmarks/results/deployment-native-45140bff/payload-install.stdout.txt",
        "golden/public_ct_v1/README.md",
    ]
    for name in names:
        row = by_name[name]
        assert row["public_sha256"] != row["original_sha256"]
        assert row["source_revision"].startswith("3676780")
    assert by_name[names[2]]["original_uncompressed_sha256"].startswith("54a9892e")


def test_public_evidence_derivatives_have_no_absolute_paths():
    assert redactor.process(ROOT, check=True)
