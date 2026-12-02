"""The wizard recipe must carry actual image features through to an offline report."""

import csv
import json
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        if tag in {"img", "a"}:
            self.targets.append(dict(attrs)["src" if tag == "img" else "href"])


def test_synthetic_wizard_uses_all_107_columns_and_three_matched_holdout_views(
    tmp_path, native_backend
):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "local demo"
    subprocess.run(
        [sys.executable, str(root / "examples/wizard/app.py"), "--demo-output", str(output)],
        check=True,
    )
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "success" and len(receipt["steps"]) == 4
    with (output / "extraction/extraction/features.csv").open(encoding="utf-8") as handle:
        features = csv.DictReader(handle)
        assert len([n for n in features.fieldnames if n.startswith("original_")]) == 107
        assert len({row["ID"] for row in features}) == 64
    with (output / "models/holdout-predictions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["group"] for row in rows} == {"val"}
    heldout = {row["ID"] for row in rows}
    assert len(heldout) == 16 and len(rows) == 3 * len(heldout)
    assert all(
        {row["ID"] for row in rows if row["view"] == v} == heldout
        for v in ("image", "clinical", "fusion")
    )
    report = output / "report/index.html"
    parser = ReportLinks()
    parser.feed(report.read_text(encoding="utf-8"))
    assert len(parser.targets) > 5
    assert all((report.parent / unquote(link)).is_file() for link in parser.targets)
