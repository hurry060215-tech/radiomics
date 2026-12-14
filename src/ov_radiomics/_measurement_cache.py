"""Content-addressed local measurement records. Never load pickled code."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ._backend import resolve_backend
from ._native_common import encode_json


def _digest(value):
    return hashlib.sha256(encode_json(value).encode("utf8")).hexdigest()


class MeasurementCache:
    def __init__(self, folder, workflow):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        sources = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "filters.py",
                "_preparation.py",
                "_filter_images.py",
                "io.py",
                "_measurement_cache.py",
            )
        }
        self.signature = _digest(
            dict(
                schema=1,
                workflow=workflow,
                code=sources,
                native=resolve_backend("rust").IMPLEMENTATION_SHA256,
            )
        )

    def key(self, metadata, label, files):
        return _digest(dict(signature=self.signature, metadata=metadata, label=label, files=files))

    def load(self, key):
        path = self.folder / (key + ".json")
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            row = data["record"]
            if data["hash"] != _digest([key, row]):
                return None
            row["features"] = {k: np.nan if v is None else v for k, v in row["features"].items()}
            return row
        except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError):
            return None

    def store(self, key, record):
        values = {k: float(v) if np.isfinite(v) else None for k, v in record["features"].items()}
        row = dict(record, features=values)
        content = encode_json(dict(hash=_digest([key, row]), record=row))
        with NamedTemporaryFile(dir=self.folder, delete=False, suffix=".partial") as tmp:
            temp = Path(tmp.name)
            tmp.write(content.encode("utf8"))
        try:
            os.replace(temp, self.folder / (key + ".json"))
        finally:
            temp.unlink(missing_ok=True)
