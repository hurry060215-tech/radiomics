"""Apply the shared native preparation operations to an in-memory filtered sample."""

from . import image, mask
from ._types import ImageSample


def prepare_sample(sample, roi_label, preparation):
    """Keep original label values while estimating ROI statistics on the selected label."""
    volume, labels = sample.image, sample.mask
    for step in preparation:
        if not isinstance(step, dict):
            raise ValueError("Each preparation step must be a mapping.")
        args = dict(step)
        operation = args.pop("operation", None)
        if operation == "resample_spacing":
            volume = image.resample_spacing(volume, **args)
            labels = mask.resample_like(labels, volume)
        elif operation == "clip_range":
            volume = image.clip_range(volume, **args)
        elif operation in {"normalize", "clip_percentile"}:
            selected = (
                mask.select_labels(labels, [roi_label]) if args.get("statistics") == "roi" else None
            )
            function = image.normalize if operation == "normalize" else image.clip_percentile
            volume = function(volume, mask=selected, **args)
        else:
            raise ValueError(f"Unsupported filtered-image preparation operation: {operation}")
    return ImageSample(sample.metadata, volume, labels)
