//! Python bindings for [`rustcv::highgui`] with proactive Python main-thread
//! affinity enforcement (`WindowError` on non-main threads).

use pyo3::prelude::*;
use rustcv::{highgui, TensorLayout};

use crate::buffer::MatInput;
use crate::error::{to_py_err, WindowError};

/// Verify the caller is running on Python's main thread before touching OS GUI APIs.
fn ensure_python_main_thread(py: Python<'_>) -> PyResult<()> {
    let threading = py.import("threading")?;
    let current = threading.call_method0("current_thread")?;
    let main = threading.call_method0("main_thread")?;
    if !current.is(&main) {
        return Err(WindowError::new_err(
            "rustcv.highgui functions must be called from the Python main thread",
        ));
    }
    Ok(())
}

/// Display a `U8` `HWC` (1/3/4-channel) `Mat` or NumPy array in a named window.
#[pyfunction]
fn imshow(py: Python<'_>, winname: &str, mat: &Bound<'_, PyAny>) -> PyResult<()> {
    ensure_python_main_thread(py)?;
    let input = MatInput::from_any(py, mat, TensorLayout::Hwc)?;
    highgui::imshow(winname, input.as_mat()).map_err(|e| to_py_err(py, e))
}

/// Wait for a key press for up to `delay` milliseconds (`0` waits indefinitely).
#[pyfunction]
#[pyo3(signature = (delay = 0))]
fn wait_key(py: Python<'_>, delay: i32) -> PyResult<i32> {
    ensure_python_main_thread(py)?;
    highgui::wait_key(delay).map_err(|e| to_py_err(py, e))
}

/// Return `True` if the named window is currently open.
#[pyfunction]
fn is_window_open(py: Python<'_>, winname: &str) -> PyResult<bool> {
    ensure_python_main_thread(py)?;
    highgui::is_window_open(winname).map_err(|e| to_py_err(py, e))
}

/// Close and destroy a single named preview window.
#[pyfunction]
fn destroy_window(py: Python<'_>, winname: &str) -> PyResult<()> {
    ensure_python_main_thread(py)?;
    highgui::destroy_window(winname).map_err(|e| to_py_err(py, e))
}

/// Close and destroy all open preview windows.
#[pyfunction]
fn destroy_all_windows(py: Python<'_>) -> PyResult<()> {
    ensure_python_main_thread(py)?;
    highgui::destroy_all_windows().map_err(|e| to_py_err(py, e))
}

/// Register `highgui` functions and key constants on `_core`.
pub fn register_highgui(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("KEY_BACKSPACE", highgui::KEY_BACKSPACE)?;
    m.add("KEY_TAB", highgui::KEY_TAB)?;
    m.add("KEY_ENTER", highgui::KEY_ENTER)?;
    m.add("KEY_ESCAPE", highgui::KEY_ESCAPE)?;
    m.add("KEY_SPACE", highgui::KEY_SPACE)?;
    m.add("KEY_LEFT", highgui::KEY_LEFT)?;
    m.add("KEY_UP", highgui::KEY_UP)?;
    m.add("KEY_RIGHT", highgui::KEY_RIGHT)?;
    m.add("KEY_DOWN", highgui::KEY_DOWN)?;

    m.add_function(wrap_pyfunction!(imshow, m)?)?;
    m.add_function(wrap_pyfunction!(wait_key, m)?)?;
    m.add_function(wrap_pyfunction!(is_window_open, m)?)?;
    m.add_function(wrap_pyfunction!(destroy_window, m)?)?;
    m.add_function(wrap_pyfunction!(destroy_all_windows, m)?)?;
    Ok(())
}
