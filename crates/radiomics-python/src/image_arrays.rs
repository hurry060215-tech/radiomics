//! Small operation headers and owned NumPy buffers for volume preparation.
//! No Python-owned memory is read after detaching from the interpreter.

use crate::native_error;
use numpy::{ndarray::Array3, Element, IntoPyArray, PyReadonlyArray3, PyUntypedArrayMethods};
use ov_radiomics_core::{
    contracts::{Geometry, ImageVolume, MaskVolume},
    errors::{ErrorCode, RadResult, RadiomicsError},
    imaging::{self, Connectivity, IntensityTransform, Interpolation, Normalization},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    ImageResampleSpacing {
        image: Geometry,
        spacing_mm: [f64; 3],
        interpolation: Interpolation,
        outside: f64,
    },
    ImageResampleLike {
        image: Geometry,
        reference: Geometry,
        interpolation: Interpolation,
        outside: f64,
    },
    ImageClipRange {
        image: Geometry,
        lower: f64,
        upper: f64,
    },
    ImageClipPercentile {
        image: Geometry,
        lower: f64,
        upper: f64,
        statistical_mask: Option<Geometry>,
    },
    ImageNormalize {
        image: Geometry,
        method: Normalization,
        statistical_mask: Option<Geometry>,
    },
    MaskResampleLike {
        mask: Geometry,
        reference: Geometry,
        outside: u32,
    },
    MaskPeritumoralRing {
        mask: Geometry,
        inner_mm: f64,
        outer_mm: f64,
        organ_mask: Option<Geometry>,
    },
    MaskSelectLabels {
        mask: Geometry,
        labels: Vec<u32>,
    },
    MaskLargestComponent {
        mask: Geometry,
        connectivity: Connectivity,
    },
    MaskDilateVoxels {
        mask: Geometry,
        iterations: usize,
        connectivity: Connectivity,
    },
    MaskResegment {
        image: Geometry,
        mask: Geometry,
        lower: f64,
        upper: f64,
    },
}

fn invalid(reason: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, reason)
}

/// Contiguous typed buffers are detached once while the GIL is held.
/// Store the actual axes as well as the length to detect transposed shapes.
pub(crate) struct Snapshot<T> {
    shape: [usize; 3],
    values: Vec<T>,
}
impl<T: Element + Copy> Snapshot<T> {
    pub(crate) fn capture(array: PyReadonlyArray3<'_, T>) -> PyResult<Self> {
        if !array.is_c_contiguous() || !array.is_aligned() {
            return Err(PyValueError::new_err(
                "Typed volumes require aligned C-contiguous arrays.",
            ));
        }
        let shape = array.shape();
        Ok(Self {
            shape: [shape[2], shape[1], shape[0]],
            values: array
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .to_vec(),
        })
    }
    fn checked(self, geometry: &Geometry) -> RadResult<Vec<T>> {
        geometry.validate()?;
        if geometry.shape != self.shape {
            return Err(invalid(
                "Typed array shape differs from the declared geometry.",
            ));
        }
        Ok(self.values)
    }
}
impl Snapshot<f64> {
    pub(crate) fn image(self, geometry: Geometry) -> RadResult<ImageVolume> {
        Ok(ImageVolume {
            values: self.checked(&geometry)?,
            geometry,
        })
    }
}
impl Snapshot<u32> {
    pub(crate) fn mask(self, geometry: Geometry) -> RadResult<MaskVolume> {
        Ok(MaskVolume {
            labels: self.checked(&geometry)?,
            geometry,
        })
    }
}
pub(crate) fn optional_mask(
    values: Option<Snapshot<u32>>,
    geometry: Option<Geometry>,
) -> RadResult<Option<MaskVolume>> {
    match (values, geometry) {
        (Some(data), Some(geometry)) => data.mask(geometry).map(Some),
        (None, None) => Ok(None),
        _ => Err(invalid(
            "A typed mask must include both a buffer and geometry.",
        )),
    }
}

enum Output {
    Image(ImageVolume, Option<IntensityTransform>),
    Mask(MaskVolume),
}
type ArrayOutput<'py> = (String, Bound<'py, PyAny>, Option<String>);
fn numpy_array<'py, T: Element>(
    py: Python<'py>,
    geometry: Geometry,
    data: Vec<T>,
    fitted: Option<IntensityTransform>,
) -> PyResult<ArrayOutput<'py>> {
    let [nx, ny, nz] = geometry.shape;
    let array = Array3::from_shape_vec((nz, ny, nx), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let header = serde_json::to_string(&geometry).map_err(|e| native_error(e.into()))?;
    let fit = fitted
        .map(|x| serde_json::to_string(&x))
        .transpose()
        .map_err(|e| native_error(e.into()))?;
    Ok((header, array.into_pyarray(py).into_any(), fit))
}
impl Output {
    fn into_python<'py>(self, py: Python<'py>) -> PyResult<ArrayOutput<'py>> {
        match self {
            Output::Image(image, fitted) => numpy_array(py, image.geometry, image.values, fitted),
            Output::Mask(mask) => numpy_array(py, mask.geometry, mask.labels, None),
        }
    }
}

fn run(
    payload: &str,
    image: Option<Snapshot<f64>>,
    mask: Option<Snapshot<u32>>,
    organ: Option<Snapshot<u32>>,
) -> RadResult<Output> {
    use Operation::*;
    let operation: Operation = serde_json::from_str(payload)?;
    Ok(match (operation, image, mask, organ) {
        (
            ImageResampleSpacing {
                image,
                spacing_mm,
                interpolation,
                outside,
            },
            Some(input),
            None,
            None,
        ) => Output::Image(
            imaging::resample_spacing(&input.image(image)?, spacing_mm, interpolation, outside)?,
            None,
        ),
        (
            ImageResampleLike {
                image,
                reference,
                interpolation,
                outside,
            },
            Some(input),
            None,
            None,
        ) => Output::Image(
            imaging::resample_like(&input.image(image)?, &reference, interpolation, outside)?,
            None,
        ),
        (
            ImageClipRange {
                image,
                lower,
                upper,
            },
            Some(input),
            None,
            None,
        ) => Output::Image(
            imaging::clip_range(&input.image(image)?, lower, upper)?,
            None,
        ),
        (
            ImageClipPercentile {
                image,
                lower,
                upper,
                statistical_mask,
            },
            Some(input),
            roi,
            None,
        ) => Output::Image(
            imaging::clip_percentile(
                &input.image(image)?,
                lower,
                upper,
                optional_mask(roi, statistical_mask)?.as_ref(),
            )?,
            None,
        ),
        (
            ImageNormalize {
                image,
                method,
                statistical_mask,
            },
            Some(input),
            roi,
            None,
        ) => {
            let image = input.image(image)?;
            let selected = optional_mask(roi, statistical_mask)?;
            let fitted = imaging::fit_intensity_transform(&image, method, selected.as_ref())?;
            Output::Image(fitted.apply(&image)?, Some(fitted))
        }
        (
            MaskResampleLike {
                mask,
                reference,
                outside,
            },
            None,
            Some(input),
            None,
        ) => Output::Mask(imaging::resample_mask_like(
            &input.mask(mask)?,
            &reference,
            outside,
        )?),
        (
            MaskPeritumoralRing {
                mask,
                inner_mm,
                outer_mm,
                organ_mask,
            },
            None,
            Some(input),
            limit,
        ) => Output::Mask(imaging::peritumoral_ring(
            &input.mask(mask)?,
            inner_mm,
            outer_mm,
            optional_mask(limit, organ_mask)?.as_ref(),
        )?),
        (MaskSelectLabels { mask, labels }, None, Some(input), None) => {
            Output::Mask(imaging::select_labels(&input.mask(mask)?, &labels)?)
        }
        (MaskLargestComponent { mask, connectivity }, None, Some(input), None) => Output::Mask(
            imaging::largest_component(&input.mask(mask)?, connectivity)?,
        ),
        (
            MaskDilateVoxels {
                mask,
                iterations,
                connectivity,
            },
            None,
            Some(input),
            None,
        ) => Output::Mask(imaging::dilate_voxels(
            &input.mask(mask)?,
            iterations,
            connectivity,
        )?),
        (
            MaskResegment {
                image,
                mask,
                lower,
                upper,
            },
            Some(input),
            Some(roi),
            None,
        ) => Output::Mask(imaging::resegment(
            &input.image(image)?,
            &roi.mask(mask)?,
            lower,
            upper,
        )?),
        _ => {
            return Err(invalid(
                "Missing or unexpected buffers for this volume operation.",
            ))
        }
    })
}

#[pyfunction]
#[pyo3(signature=(config_json,image=None,mask=None,organ_mask=None))]
pub fn image_operation_typed<'py>(
    py: Python<'py>,
    config_json: String,
    image: Option<PyReadonlyArray3<'_, f64>>,
    mask: Option<PyReadonlyArray3<'_, u32>>,
    organ_mask: Option<PyReadonlyArray3<'_, u32>>,
) -> PyResult<ArrayOutput<'py>> {
    let image = image.map(Snapshot::capture).transpose()?;
    let mask = mask.map(Snapshot::capture).transpose()?;
    let organ_mask = organ_mask.map(Snapshot::capture).transpose()?;
    py.detach(move || run(&config_json, image, mask, organ_mask))
        .map_err(native_error)?
        .into_python(py)
}

#[pyfunction]
pub fn read_nifti_typed(py: Python<'_>, path: String, labels: bool) -> PyResult<ArrayOutput<'_>> {
    py.detach(move || {
        if labels {
            imaging::read_mask(path).map(Output::Mask)
        } else {
            imaging::read_nifti(path).map(|im| Output::Image(im, None))
        }
    })
    .map_err(native_error)?
    .into_python(py)
}
