//! Keep canvas blocks and score matrices typed. Metadata and row identities
//! still go through the same serde contracts as the JSON compatibility route.
use super::{array2, invalid, native_error, Matrix, NativeTiles};
use numpy::{PyArray2, PyReadonlyArray2};
use ov_radiomics_core::{
    contracts::{PredictionTable, Task},
    errors::RadResult,
    overlay::{self, Canvas, OverlayBlocks, OverlayConfig},
};
use pyo3::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Source {
    Scores {
        ids: Vec<String>,
        canvas: Canvas,
        block_size: [usize; 2],
        config: OverlayConfig,
    },
    Features {
        slide_id: String,
        feature: String,
        canvas: Canvas,
        block_size: [usize; 2],
        clip: bool,
    },
    Predictions {
        predictions: PredictionTable,
        slide_id: String,
        class: Option<String>,
        canvas: Canvas,
        block_size: [usize; 2],
        clip: bool,
    },
}

fn hash_matrix(hash: &mut Sha256, rows: usize, cols: usize, data: &[f64]) {
    hash.update((rows as u64).to_le_bytes());
    hash.update((cols as u64).to_le_bytes());
    let mut bytes = [0u8; 8192];
    for chunk in data.chunks(bytes.len() / 8) {
        for (slot, x) in bytes.chunks_exact_mut(8).zip(chunk) {
            slot.copy_from_slice(&x.to_le_bytes());
        }
        hash.update(&bytes[..chunk.len() * 8]);
    }
}

// Provenance includes the complete hierarchy, exact embedding, missing mask,
// all original score columns and the requested canvas. Never stringify numbers.
fn configuration_digest(
    tiles: &NativeTiles,
    metadata: &str,
    scores: Option<&Matrix>,
) -> RadResult<String> {
    let mut hash = Sha256::new();
    hash.update(b"radiomics.overlay.typed.v1\0");
    serde_json::to_writer(&mut hash, &tiles.header())?;
    hash.update([0, u8::from(tiles.0.features.is_some())]);
    if let Some(data) = &tiles.0.features {
        hash_matrix(&mut hash, data.rows, data.cols, &data.values);
        let mut flags = [0u8; 8192];
        for chunk in data.missing.chunks(flags.len()) {
            for (slot, flag) in flags.iter_mut().zip(chunk) {
                *slot = u8::from(*flag);
            }
            hash.update(&flags[..chunk.len()]);
        }
    }
    hash.update((metadata.len() as u64).to_le_bytes());
    hash.update(metadata.as_bytes());
    hash.update([u8::from(scores.is_some())]);
    if let Some(scores) = scores {
        hash_matrix(&mut hash, scores.rows, scores.cols, &scores.values);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn combine(predictions: &mut PredictionTable, scores: Matrix) -> RadResult<()> {
    let regression = predictions.task == Task::Regression;
    let cols = if regression {
        1
    } else {
        predictions.classes.len()
    };
    if scores.rows != predictions.rows.len() || scores.cols != cols || cols == 0 {
        return Err(invalid(
            "Overlay scores must match the prediction rows and declared classes.",
        ));
    }
    for (row, values) in predictions
        .rows
        .iter_mut()
        .zip(scores.values.chunks_exact(cols))
    {
        if !row.probabilities.is_empty() || row.value.is_some() {
            return Err(invalid(
                "Duplicate prediction values in the overlay metadata.",
            ));
        }
        if regression {
            row.value = Some(values[0]);
        } else {
            row.probabilities.extend_from_slice(values);
        }
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(tiles, metadata, scores=None))]
pub fn pathology_overlay_typed(
    py: Python<'_>,
    tiles: &NativeTiles,
    metadata: String,
    scores: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<(BlockIterator, String)> {
    let matrix = scores.map(Matrix::capture).transpose()?;
    py.detach(move || {
        let input = serde_json::from_str::<Source>(&metadata)?;
        let digest = configuration_digest(tiles, &metadata, matrix.as_ref())?;
        let table = &tiles.0;
        let blocks = match (input, matrix) {
            (
                Source::Scores {
                    ids,
                    canvas,
                    block_size,
                    config,
                },
                Some(scores),
            ) if scores.cols == 1 => {
                overlay::raster_blocks(table, &ids, &scores.values, &canvas, block_size, &config)?
            }
            (
                Source::Features {
                    slide_id,
                    feature,
                    canvas,
                    block_size,
                    clip,
                },
                None,
            ) => {
                overlay::rasterize_features(table, &slide_id, &feature, &canvas, block_size, clip)?
            }
            (
                Source::Predictions {
                    mut predictions,
                    slide_id,
                    class,
                    canvas,
                    block_size,
                    clip,
                },
                matrix,
            ) => {
                if let Some(matrix) = matrix {
                    combine(&mut predictions, matrix)?;
                }
                overlay::rasterize_predictions(
                    table,
                    &predictions,
                    &slide_id,
                    class.as_deref(),
                    &canvas,
                    block_size,
                    clip,
                )?
            }
            _ => return Err(invalid("Missing or unexpected overlay score columns.")),
        };
        Ok((BlockIterator(blocks), digest))
    })
    .map_err(native_error)
}

#[pyclass(module = "ov_radiomics._native")]
pub struct BlockIterator(OverlayBlocks);
type Block<'py> = (
    usize,
    usize,
    [f64; 2],
    [f64; 2],
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<u64>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray2<u8>>,
);
#[pymethods]
impl BlockIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Block<'py>>> {
        let Some(block) = py
            .detach(|| self.0.next())
            .transpose()
            .map_err(native_error)?
        else {
            return Ok(None);
        };
        let shape = (block.height, block.width);
        Ok(Some((
            block.x,
            block.y,
            block.origin0,
            block.pixel_size0,
            array2(py, shape, block.values)?,
            array2(py, shape, block.coverage)?,
            array2(py, shape, block.missing)?,
            array2(py, shape, block.alpha)?,
        )))
    }
}
