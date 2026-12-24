//! Typed decoded raster, patch and mask routes for the common pixel engine.
use super::{array2, invalid, native_error, snapshot};
use crate::pathology::encode_texture;
use numpy::{
    ndarray::Array3, IntoPyArray, PyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use ov_radiomics_core::{
    contracts::{ExtractionConfig, RasterImage, RasterPixels, TileRecord},
    errors::RadResult,
    imaging::{self, Connectivity},
    pathology_pixels::{
        self as pixels, ColorConfig, MaskKind, QcConfig, SlideMetadata, TileIterator, TileSpec,
    },
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::Deserialize;

#[pyclass(frozen, module = "ov_radiomics._native")]
pub struct NativeRaster(RasterImage);
#[pymethods]
impl NativeRaster {
    fn array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let image = py.detach(|| self.0.clone());
        let shape = (image.height, image.width);
        Ok(match image.pixels {
            RasterPixels::Gray8(data) => array2(py, shape, data)?.into_any(),
            RasterPixels::Gray16(data) => array2(py, shape, data)?.into_any(),
            RasterPixels::Rgb8(data) => Array3::from_shape_vec((shape.0, shape.1, 3), data)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py)
                .into_any(),
        })
    }
}

// An already owned Rust image may be borrowed while attached and cloned off
// the GIL. Raw arrays and file paths go straight into the owned tile iterator.
enum Source<'a> {
    Owned(RasterImage),
    Existing(&'a NativeRaster),
    Path(String),
}
impl<'a> Source<'a> {
    fn capture(
        raster: Option<&'a NativeRaster>,
        image: Option<PyReadonlyArrayDyn<'_, u8>>,
        gray16: Option<PyReadonlyArray2<'_, u16>>,
        path: Option<String>,
    ) -> PyResult<Self> {
        Ok(match (raster, image, gray16, path) {
            (Some(raster), None, None, None) => Self::Existing(raster),
            (None, None, None, Some(path)) => Self::Path(path),
            (None, Some(a), None, None) => {
                let (height, width, color) = match a.shape() {
                    [h, w] => (*h, *w, false),
                    [h, w, 3] => (*h, *w, true),
                    _ => return Err(PyValueError::new_err("Expected Gray8 or RGB8 pixels.")),
                };
                let data = snapshot(a)?;
                let pixels = if color {
                    RasterPixels::Rgb8(data)
                } else {
                    RasterPixels::Gray8(data)
                };
                Self::Owned(RasterImage {
                    width,
                    height,
                    pixels,
                })
            }
            (None, None, Some(a), None) => Self::Owned(RasterImage {
                width: a.shape()[1],
                height: a.shape()[0],
                pixels: RasterPixels::Gray16(snapshot(a)?),
            }),
            _ => return Err(PyValueError::new_err("Provide exactly one raster input.")),
        })
    }

    fn decode(self) -> RadResult<RasterImage> {
        let image = match self {
            Self::Path(path) => imaging::read_raster(path)?,
            Self::Owned(image) => image,
            Self::Existing(raster) => raster.0.clone(),
        };
        image.validate()?;
        Ok(image)
    }
}

#[pyfunction]
#[pyo3(signature=(image=None, gray16=None, path=None))]
pub fn pathology_raster_typed(
    py: Python<'_>,
    image: Option<PyReadonlyArrayDyn<'_, u8>>,
    gray16: Option<PyReadonlyArray2<'_, u16>>,
    path: Option<String>,
) -> PyResult<NativeRaster> {
    let source = Source::capture(None, image, gray16, path)?;
    py.detach(move || source.decode())
        .map(NativeRaster)
        .map_err(native_error)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tiling {
    spec: TileSpec,
    metadata: SlideMetadata,
}
#[pyclass(module = "ov_radiomics._native")]
pub struct Patches(TileIterator<'static>);
#[pymethods]
impl Patches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(String, NativeRaster)>> {
        py.detach(|| {
            let Some(patch) = self.0.next().transpose()? else {
                return Ok(None);
            };
            Ok(Some((
                serde_json::to_string(&patch.record)?,
                NativeRaster(patch.image),
            )))
        })
        .map_err(native_error)
    }
}

#[pyfunction]
#[pyo3(signature=(config, raster=None, image=None, gray16=None, path=None))]
pub fn pathology_tiles_typed(
    py: Python<'_>,
    config: String,
    raster: Option<&NativeRaster>,
    image: Option<PyReadonlyArrayDyn<'_, u8>>,
    gray16: Option<PyReadonlyArray2<'_, u16>>,
    path: Option<String>,
) -> PyResult<Patches> {
    let source = Source::capture(raster, image, gray16, path)?;
    py.detach(move || {
        let tiling: Tiling = serde_json::from_str(&config)?;
        pixels::tile_image_owned(source.decode()?, &tiling.spec, &tiling.metadata).map(Patches)
    })
    .map_err(native_error)
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Measurement {
    Qc {
        record: TileRecord,
        config: QcConfig,
    },
    Color {
        record: TileRecord,
        config: ColorConfig,
    },
    Texture {
        record: TileRecord,
        config: ExtractionConfig,
    },
}
fn measure(
    image: &RasterImage,
    payload: &str,
    mask: Option<Vec<bool>>,
) -> RadResult<(String, Option<Vec<bool>>)> {
    let request: Measurement = serde_json::from_str(payload)?;
    let record = match &request {
        Measurement::Qc { record, .. }
        | Measurement::Color { record, .. }
        | Measurement::Texture { record, .. } => record,
    };
    // The raster is immutable and already validated. Check the independent
    // record too, including its width/height instead of only its pixel count.
    record.validate()?;
    if image.width != record.patch_width || image.height != record.patch_height {
        return Err(invalid(
            "Decoded patch shape differs from its TileRecord pixel dimensions.",
        ));
    }
    match request {
        Measurement::Qc { mut record, config } => {
            if mask.is_some() {
                return Err(invalid("QC derives its own tissue mask."));
            }
            let mut qc = pixels::qc_patch(image, record.valid_pixels, &config)?;
            qc.apply_to_record(&mut record)?;
            let tissue = std::mem::take(&mut qc.tissue_mask);
            Ok((serde_json::to_string(&(record, qc))?, Some(tissue)))
        }
        Measurement::Color { record, config } => {
            let result =
                pixels::color_features(image, record.valid_pixels, &config, mask.as_deref())?;
            Ok((serde_json::to_string(&result)?, None))
        }
        Measurement::Texture { record, config } => {
            let result =
                pixels::texture_features_for_tile(image, &record, mask.as_deref(), &config)?;
            Ok((encode_texture(result)?, None))
        }
    }
}

type PatchOutput<'py> = (String, Option<Bound<'py, PyArray1<bool>>>);
#[pyfunction]
#[pyo3(signature=(raster, payload, tissue_mask=None))]
pub fn pathology_patch_typed<'py>(
    py: Python<'py>,
    raster: &NativeRaster,
    payload: String,
    tissue_mask: Option<PyReadonlyArray2<'_, bool>>,
) -> PyResult<PatchOutput<'py>> {
    if tissue_mask
        .as_ref()
        .is_some_and(|a| a.shape() != [raster.0.height, raster.0.width])
    {
        return Err(PyValueError::new_err(
            "Tissue mask shape differs from the patch.",
        ));
    }
    let mask = tissue_mask.map(snapshot).transpose()?;
    let (metadata, tissue) = py
        .detach(move || measure(&raster.0, &payload, mask))
        .map_err(native_error)?;
    Ok((metadata, tissue.map(|data| data.into_pyarray(py))))
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum MaskRequest {
    Annotation {
        rect: [usize; 4],
        classes: Vec<u32>,
    },
    Objects {
        rect: [usize; 4],
        kind: MaskKind,
        connectivity: Connectivity,
        patch_mpp_um: Option<[f64; 2]>,
        overlapping_tiles: bool,
    },
    ObjectsForTile {
        record: TileRecord,
        kind: MaskKind,
        connectivity: Connectivity,
        overlapping_tiles: bool,
    },
}

#[pyfunction]
pub fn pathology_masks_typed(
    py: Python<'_>,
    payload: String,
    labels: PyReadonlyArray2<'_, u32>,
) -> PyResult<String> {
    let (h, w) = (labels.shape()[0], labels.shape()[1]);
    let labels = snapshot(labels)?;
    py.detach(move || {
        let request: MaskRequest = serde_json::from_str(&payload)?;
        Ok(match request {
            MaskRequest::Annotation { rect, classes } => {
                serde_json::to_string(&pixels::annotation_coverage(w, h, &labels, rect, &classes)?)?
            }
            MaskRequest::Objects {
                rect,
                kind,
                connectivity,
                patch_mpp_um,
                overlapping_tiles,
            } => serde_json::to_string(&pixels::object_features(
                w,
                h,
                &labels,
                rect,
                kind,
                connectivity,
                patch_mpp_um,
                overlapping_tiles,
            )?)?,
            MaskRequest::ObjectsForTile {
                record,
                kind,
                connectivity,
                overlapping_tiles,
            } => {
                if (w, h) != (record.patch_width, record.patch_height) {
                    return Err(invalid("Mask dimensions differ from TileRecord."));
                }
                serde_json::to_string(&pixels::object_features_for_tile(
                    &labels,
                    &record,
                    kind,
                    connectivity,
                    overlapping_tiles,
                )?)?
            }
        })
    })
    .map_err(native_error)
}
