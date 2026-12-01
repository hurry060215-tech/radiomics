import numpy as np

import ov_radiomics as rad

image = rad.image.from_array(
    np.array([[1.0, 1.0, 2.0], [2.0, 3.0, 3.0]]),
    affine=[[2, 0, 0, 10], [0, 3, 0, -20], [0, 0, 4, 30], [0, 0, 0, 1]],
    spatial_unit="mm",
)
mask = rad.mask.from_array(np.ones((2, 3)), geometry=image.geometry)
sample = rad.ImageSample({"sample_id": "sample-1", "patient_id": "patient-1"}, image, mask)
config = {
    "profile": "python_golden_v1",
    "discretization": {"method": "fixed_width", "width": 1},
    "aggregation": "direction_mean",
    "gldm_alpha": 0,
    "voxel_array_shift": 0,
}
features = sample.extract(config, families=["firstorder"]).features
mean = features["original_firstorder_Mean"].item()
print(mean)
assert mean == 2.0
