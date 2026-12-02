"""Exercise pairing, spreadsheet roles and the GUI's reproducible CLI chain."""

import csv
import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples/wizard"))
    return importlib.import_module("cohort_io")


def test_pairing_displays_unmatched_and_never_silently_drops_or_guesses(helper, tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for f in (
        images / "001.nii",
        images / "002.nii.gz",
        masks / "001_roi.nii.gz",
        masks / "003_roi.nii",
    ):
        f.touch()
    pairs = helper.scan_pairs(images, masks, "_roi")
    assert [(p.key, bool(p.image), bool(p.mask)) for p in pairs] == [
        ("001", True, True),
        ("002", True, False),
        ("003", False, True),
    ]
    (images / "001.nii.gz").touch()
    with pytest.raises(ValueError, match="重复"):
        helper.scan_pairs(images, masks, "_roi")


def test_xlsx_role_table_preserves_text_and_displayed_zero_padded_keys(helper, tmp_path):
    excel = pytest.importorskip("openpyxl")
    book = excel.Workbook()
    book.active.title = "说明"
    sheet = book.create_sheet("病例")
    sheet.append(["影像", "患者", "标签"])
    sheet.append([1, "00023", 0])
    sheet["A2"].number_format = "000"
    path = tmp_path / "cohort.xlsx"
    book.save(path)
    assert helper.sheet_names(path) == ["说明", "病例"]
    cols, rows = helper.read_table(path, "病例")
    assert cols == ["影像", "患者", "标签"] and rows == [
        {"影像": "001", "患者": "00023", "标签": "0"}
    ]


def test_cross_patient_group_or_outcome_is_rejected_before_extraction(helper):
    pairs = [helper.Pair(k, None, None) for k in ("001", "002")]
    roles = dict(
        sample="scan",
        patient="patient",
        outcome="y",
        group="set",
        train="A",
        test="B",
        positive="1",
        numeric=["age"],
        categorical=[],
        task="binary",
    )
    rows = [
        dict(scan="001", patient="PX", y="0", set="A", age="35"),
        dict(scan="002", patient="PX", y="0", set="B", age="35"),
    ]
    with pytest.raises(ValueError, match="同一患者"):
        helper.map_table(pairs, list(rows[0]), rows, roles)
    roles["numeric"] = ["y"]
    with pytest.raises(ValueError, match="不能重叠"):
        helper.map_table(pairs, list(rows[0]), rows, roles)


def test_wizard_nifti_to_joint_model_uses_all_107_features_and_real_roles(
    helper, tmp_path, native_backend
):
    images, masks = tmp_path / "我的影像", tmp_path / "勾画"
    images.mkdir()
    masks.mkdir()
    source = ROOT / "golden/ibsi_digital_v1"
    table = tmp_path / "病例.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["病例", "患者", "诊断", "队列", "年龄", "性别"])
        for i in range(20):
            key = f"{i + 1:03}"
            p = i // 2
            shutil.copyfile(source / "image.nii.gz", images / (key + ".nii.gz"))
            shutil.copyfile(source / "mask.nii.gz", masks / (key + "_roi.nii.gz"))
            writer.writerow(
                [
                    key + ".nii.gz",
                    f"P{p:03}",
                    ["阴性", "阳性"][p % 2],
                    "开发" if p < 8 else "留出",
                    38 + p % 7,
                    ["M", "F"][p % 2],
                ]
            )
    pairs = helper.scan_pairs(images, masks, "_roi")
    png, caption = helper.roi_preview(pairs[0], 1)
    assert png.startswith(b"\x89PNG") and "74 个体素" in caption
    cols, rows = helper.read_table(table)
    roles = dict(
        sample="病例",
        patient="患者",
        outcome="诊断",
        group="队列",
        train="开发",
        test="留出",
        task="binary",
        positive="阳性",
        numeric=["年龄"],
        categorical=["性别"],
    )
    _, classes = helper.map_table(pairs, cols, rows, roles)
    out = tmp_path / "new output"
    commands = helper.workflow_commands(
        images,
        masks,
        out,
        mask_suffix="_roi",
        label=1,
        bins=16,
        table=table,
        roles=roles,
        classes=classes,
        cv=2,
        inner_cv=2,
    )
    assert not out.exists() and len(commands) == 4
    out.mkdir()
    for cmd in commands:
        result = subprocess.run(cmd, capture_output=True)
        assert result.returncode == 0, result.stderr.decode("utf8", errors="replace")[-2500:]
    config = json.loads((out / "inputs/study.json").read_bytes())
    assert len([name for name in config["numeric_features"] if name.startswith("original_")]) == 107
    assert "clinical::年龄" in config["numeric_features"] and config["categorical_features"] == [
        "clinical::性别"
    ]
    plan = json.loads((out / "model/training/split_plan.json").read_bytes())
    assert len(plan["cohorts"]["train"]) == 8 and len(plan["cohorts"]["test"]) == 2
    assert (out / "model/best-model.rad").is_file()
