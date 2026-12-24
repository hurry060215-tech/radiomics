"""Explicit, immutable study options. Importing this module changes no global state."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Settings:
    """Reusable parameters for image measurement and patient-fold comparisons."""

    seed: int = 42
    cv: int = 3
    bin_count: int = 16

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if type(value) is not int or value < (0 if key == "seed" else 2):
                raise ValueError(f"Invalid integer for {key}.")
        if self.seed >= 2**32:
            raise ValueError("Use a uint32 seed.")

    def from_images(self, samples: Any, **options: Any) -> Any:
        """Extract using this discretization, without changing other analyses."""
        from .cohort import Radiomics

        if "bin_width" not in options:
            options.setdefault("bin_count", self.bin_count)
        return Radiomics.from_images(samples, **options)

    def compare(self, cohort: Any, **options: Any) -> Any:
        """Apply this seed and fold count, with explicit per-call overrides."""
        if "folds" not in options:
            options.setdefault("cv", self.cv)
        options.setdefault("seed", self.seed)
        return cohort.compare(**options)
