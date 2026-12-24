"""Regression cases shared by physical inputs, training roles and clinical displays."""

import sys

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import _sequence_qc
from ov_radiomics._native_common import model_target, request
from ov_radiomics.filters import _sha256


def test_pr_area_is_the_annotated_ap_for_descending_recall(native_backend):
    from matplotlib import pyplot as plt

    y = np.array([1, 0, 1, 0, 1])
    p = np.array([0.9, 0.4, 0.8, 0.2, 0.3])
    ax = rad.pl.pr((y, pd.DataFrame({"model": p})))
    line = ax.lines[0]
    assert line.get_drawstyle() == "steps-post"
    x, y_path = line.get_path().vertices.T
    assert np.all(np.diff(x) <= 0)
    ap = -np.dot(np.diff(x), y_path[:-1])
    assert ap == pytest.approx((1 + 1 + 3 / 4) / 3)
    assert f"{ap:.3f}" in line.get_label()
    plt.close(ax.figure)


def test_hl_gaps_reference_compact_rows(native_backend):
    y = [0, 1, 0, 1, 0]
    p = [0.1, 0.25, 0.5, 0.7, 0.9]
    result = request("hosmer_lemeshow", y=y, scores=p, n_bins=12)
    assert result["bin_membership"] == list(range(5))
    table = rad.hosmer_lemeshow(y, p, n_bins=12)["table"]
    assert len(table) == 5
    assert all(x in b for x, b in zip(p, table.index))


def test_boolean_targets_have_the_same_identity():
    a = model_target([False, True, False], "binary", positive_label=True)
    b = model_target(np.asarray([False, True, False]), "binary", positive_label=np.bool_(True))
    assert a == b


@pytest.mark.parametrize(
    "fmt,key",
    [
        (".mha", "ElementDataFile = "),
        (".mhd", "ElementDataFile = "),
        (".nrrd", "data file: "),
        (".nrrd", "datafile: "),
    ],
)
@pytest.mark.parametrize(
    "name",
    [
        "../other.raw",
        r"..\other.raw",
        "/outside.raw",
        "C:" + "/other.raw",
        "\\" * 2 + r"server\share\file",
        "LIST",
        "img%03d.raw",
    ],
)
def test_sidecar_readers_confine_header_references(tmp_path, fmt, key, name):
    header = tmp_path / ("raw" + fmt)
    header.write_text(
        "\n".join(
            ["ObjectType = Image" if fmt.startswith(".m") else "NRRD0005", key + name, "", ""]
        ),
        encoding="utf8",
    )
    for reader in (_sha256, rad.io.read_image, rad.io.read_mask):
        with pytest.raises(ValueError, match="Detached"):
            reader(header)


def test_valid_subdirectory_payload_and_link_escape(tmp_path):
    outer = tmp_path / "outer.raw"
    outer.write_bytes(b"other")
    header = tmp_path / "study" / "header.mhd"
    payload = header.parent / "data" / "sample.raw"
    payload.parent.mkdir(parents=True)
    header.write_text("ElementDataFile = data/sample.raw\n", encoding="utf8")
    payload.write_bytes(b"A")
    before = _sha256(header)
    payload.write_bytes(b"B")
    assert _sha256(header) != before
    try:
        (header.parent / "alias.raw").symlink_to(outer)
    except OSError:
        return
    header.write_text("ElementDataFile = alias.raw\n", encoding="utf8")
    with pytest.raises(ValueError, match="inside"):
        _sha256(header)


def test_digest_matches_equivalent_intensities_and_respects_roi_domain():
    x = np.arange(12, dtype=">i2").reshape(3, 4)
    f = x.astype("<f8")
    f[0, 0] = -0.0
    assert _sequence_qc._digest(x) == _sequence_qc._digest(f)
    assert _sequence_qc._digest(f) != _sequence_qc._digest(f.astype(bool))
    assert _sequence_qc._digest(f) != _sequence_qc._digest(f.T)


def test_missing_umap_explains_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="embedding"):
        rad.pl.embedding(np.eye(4), method="umap")


def test_memory_extract_forwards_rounding_limit(native_backend, monkeypatch):
    from ov_radiomics import filters

    real = filters.align_mask
    called = []

    def observe(image, mask, max_header_drift_mm=0.0):
        called.append(max_header_drift_mm)
        return real(image, mask, max_header_drift_mm)

    monkeypatch.setattr(filters, "align_mask", observe)
    filters.extract(
        rad.datasets.phantom(), profile="original", bin_count=16, max_header_drift_mm=0.01
    )
    assert called == [0.01]
