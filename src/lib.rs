//! Native PyO3 extension module (`rustcv._core`) for `rustcv-python`.

mod buffer;
mod dlpack;
mod error;
#[cfg(feature = "highgui")]
mod highgui;
#[cfg(feature = "imgcodecs")]
mod imgcodecs;
mod imgproc;
mod mat;
mod types;
#[cfg(feature = "camera")]
mod videoio;

use pyo3::prelude::*;

/// Return the active compile-time / runtime SIMD backend name
/// (`"neon"`, `"avx2"`, `"wasm-simd128"`, or `"scalar"`).
#[pyfunction]
fn simd_backend() -> &'static str {
    rustcv::simd_backend()
}

/// Return whether the `parallel` (Rayon) feature is compiled into this build.
#[pyfunction]
fn parallel_enabled() -> bool {
    rustcv::parallel_enabled()
}

/// Configuration for controllable multi-core Rayon execution in `rustcv`.
///
/// `num_threads == 0` enables automatic sizing; `num_threads == 1` forces
/// single-threaded execution; `num_threads >= 2` caps worker concurrency.
#[pyclass(name = "ParallelConfig")]
#[derive(Clone, Debug)]
pub struct PyParallelConfig {
    inner: rustcv::ParallelConfig,
}

#[pymethods]
impl PyParallelConfig {
    #[new]
    #[pyo3(signature = (num_threads = 0, min_pixels = rustcv::DEFAULT_MIN_PARALLEL_PIXELS, min_rows_per_chunk = rustcv::DEFAULT_MIN_ROWS_PER_CHUNK))]
    fn new(num_threads: usize, min_pixels: usize, min_rows_per_chunk: usize) -> Self {
        Self {
            inner: rustcv::ParallelConfig::new()
                .with_num_threads(num_threads)
                .with_min_pixels(min_pixels)
                .with_min_rows_per_chunk(min_rows_per_chunk),
        }
    }

    #[staticmethod]
    fn sequential() -> Self {
        Self {
            inner: rustcv::ParallelConfig::new().with_num_threads(1),
        }
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.inner.num_threads
    }

    #[getter]
    fn min_pixels(&self) -> usize {
        self.inner.min_pixels
    }

    #[getter]
    fn min_rows_per_chunk(&self) -> usize {
        self.inner.min_rows_per_chunk
    }

    fn should_parallelize(&self, rows: usize, cols: usize) -> bool {
        self.inner.should_parallelize(rows, cols)
    }

    fn chunk_rows(&self, total_rows: usize) -> usize {
        self.inner.chunk_rows(total_rows)
    }

    fn __eq__(&self, other: &PyParallelConfig) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "ParallelConfig(num_threads={}, min_pixels={}, min_rows_per_chunk={})",
            self.inner.num_threads, self.inner.min_pixels, self.inner.min_rows_per_chunk
        )
    }
}

/// Return the current global `ParallelConfig`.
#[pyfunction]
fn parallel_config() -> PyParallelConfig {
    PyParallelConfig {
        inner: rustcv::parallel_config(),
    }
}

/// Update the global `ParallelConfig` used by RustCV operators.
#[pyfunction]
fn set_parallel_config(py: Python<'_>, config: &PyParallelConfig) -> PyResult<()> {
    let cfg = config.inner;
    py.allow_threads(|| rustcv::set_parallel_config(cfg))
        .map_err(|e| error::to_py_err(py, e))
}

/// High-resolution monotonic stopwatch mirroring `rustcv::core::tick_meter::TickMeter`.
#[pyclass(name = "TickMeter")]
pub struct PyTickMeter {
    inner: rustcv::core::tick_meter::TickMeter,
}

#[pymethods]
impl PyTickMeter {
    #[new]
    fn new() -> Self {
        Self {
            inner: rustcv::core::tick_meter::TickMeter::new(),
        }
    }

    fn start(&mut self) {
        self.inner.start();
    }

    fn stop(&mut self) {
        self.inner.stop();
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn fps(&self) -> f64 {
        self.inner.get_fps()
    }

    #[getter]
    fn counter(&self) -> u64 {
        self.inner.get_counter()
    }

    #[getter]
    fn time_sec(&self) -> f64 {
        let fps = self.inner.get_fps();
        if fps > 0.0 {
            self.inner.get_counter() as f64 / fps
        } else {
            0.0
        }
    }

    #[getter]
    fn time_milli(&self) -> f64 {
        self.time_sec() * 1_000.0
    }

    #[getter]
    fn time_micro(&self) -> f64 {
        self.time_sec() * 1_000_000.0
    }

    #[getter]
    fn avg_time_milli(&self) -> f64 {
        let count = self.inner.get_counter();
        if count > 0 {
            self.time_milli() / count as f64
        } else {
            0.0
        }
    }
}

/// Native module entry point for `rustcv._core`.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "DEFAULT_MIN_PARALLEL_PIXELS",
        rustcv::DEFAULT_MIN_PARALLEL_PIXELS,
    )?;
    m.add(
        "DEFAULT_MIN_ROWS_PER_CHUNK",
        rustcv::DEFAULT_MIN_ROWS_PER_CHUNK,
    )?;

    error::register_exceptions(m)?;
    types::register_types(m)?;
    mat::register_mat(m)?;
    #[cfg(feature = "imgcodecs")]
    imgcodecs::register_imgcodecs(m)?;
    imgproc::register_imgproc(m)?;
    #[cfg(feature = "camera")]
    videoio::register_videoio(m)?;
    #[cfg(feature = "highgui")]
    highgui::register_highgui(m)?;

    m.add_function(wrap_pyfunction!(simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_config, m)?)?;
    m.add_function(wrap_pyfunction!(set_parallel_config, m)?)?;

    m.add_class::<PyParallelConfig>()?;
    m.add_class::<PyTickMeter>()?;
    Ok(())
}
