"""Test actual package objects against a separate checkout of OmicVerse.

The caller supplies a pinned, trusted source tree. The script never installs,
downloads, or patches dependencies.
"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check(source: Path, *, full: bool = False) -> None:
    if not (source / "omicverse/radiomics/__init__.py").is_file():
        raise FileNotFoundError("Choose an OmicVerse checkout containing radiomics.")
    sys.path.insert(0, str(source.resolve()))
    import omicverse as ov

    assert "ov_radiomics" not in sys.modules
    adapter = ov.radiomics
    assert Path(adapter.__file__).resolve().is_relative_to(source.resolve())
    assert "ov_radiomics" not in sys.modules
    from pandas.testing import assert_frame_equal

    import ov_radiomics as rad

    assert rad.doctor()["omicverse"]["ok"]
    for name in adapter.__all__:
        assert getattr(rad, name) is getattr(adapter, name), name
    assert_frame_equal(adapter.recipes.catalog(), rad.recipes.catalog(), check_exact=True)
    count = 0
    for number in range(1, 17) if full else (1,):
        with TemporaryDirectory() as tmp:
            runs = []
            for i, api in enumerate((rad, adapter)):
                dest = Path(tmp) / str(i)
                result = api.recipes.run(number, dest)
                replay = api.recipes.predict(dest, dest / "unlabeled.csv")
                runs.append((result.metrics, replay))
            for direct, via_ov in zip(*runs):
                assert_frame_equal(direct, via_ov, check_exact=True)
            count += len(runs[0][1])
    print(f"Identical exports: {len(adapter.__all__)}. Matched prediction rows: {count}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    check(args.source, full=args.full)
