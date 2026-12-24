"""Load a portable external model and predict without training identities or fit operations."""

import json
from copy import deepcopy
from pathlib import Path

from ._native_common import request, study
from ._types import PredictionTable


class InferenceBundle:
    """Native inference-only package for logistic pipelines and named probability fusion."""

    def __init__(self, payload):
        self._payload = request("validate_inference", package=payload)

    def to_dict(self):
        return deepcopy(self._payload)

    @property
    def manifest(self):
        return {k: deepcopy(v) for k, v in self._payload.items() if k != "model"}

    @property
    def is_fusion(self):
        return self._payload["model"]["kind"] == "fusion"

    @property
    def required_features(self):
        """Raw numeric and categorical columns to supply, grouped by component for fusion."""

        def columns(pipeline):
            return [row["name"] for key in ("numeric", "categorical") for row in pipeline[key]]

        model = self._payload["model"]
        if self.is_fusion:
            return {c["name"]: columns(c["pipeline"]) for c in model["components"]}
        return columns(model["pipeline"])

    def check_input_protocol(self, protocol=None):
        protocols = (protocol or {}) if self.is_fusion else {"pipeline": protocol}
        out = request("inference_protocol", package=self._payload, protocols=protocols)
        return out if self.is_fusion else out["pipeline"]

    def predict_study(self, data):
        """Accept canonical unlabeled StudyData, or a named component-to-study map."""
        tables = data if self.is_fusion else {"pipeline": data}
        table = PredictionTable._from_native(
            request("predict_inference", package=self._payload, studies=tables)
        )
        protocols = {n: s.get("input_protocol") for n, s in tables.items()}
        table.input_protocol_report = self.check_input_protocol(
            protocols if self.is_fusion else protocols["pipeline"]
        )
        return table

    def predict(
        self,
        data,
        *,
        id_col="ID",
        patient_id=None,
        split="group",
        cohort="external",
        input_protocol=None,
    ):
        if self.is_fusion:
            raise ValueError("Use named component inputs with predict_study for fusion inference.")
        pipe = self._payload["model"]["pipeline"]
        nums = [x["name"] for x in pipe["numeric"]]
        cats = [x["name"] for x in pipe["categorical"]]
        if patient_id is None and "patient_id" not in data:
            raise ValueError("Declare the patient identity column for external inference.")
        converted, _ = study(
            data,
            None,
            nums + cats,
            task=self._payload["task"],
            classes=self._payload["classes"],
            categorical=cats,
            id_col=id_col,
            patient_id=patient_id,
            split=split,
            default_cohort=cohort,
            typed=True,
            input_protocol=input_protocol,
        )
        return self.predict_study(converted)


def load_inference(path):
    """Load a versioned external package with native schema and state validation."""
    return InferenceBundle(json.loads(Path(path).read_text(encoding="utf-8")))
