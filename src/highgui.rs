//! Python bindings for [`rustcv::highgui`] with proactive Python main-thread
//! affinity enforcement (`WindowError` on non-main threads) and responsive
//! `Ctrl+C` (`KeyboardInterrupt`) signal checking during `wait_key`.

use std::cell::RefCell;
use std::collections::HashSet;
use std::time::{Duration, Instant};

use pyo3::prelude::*;
use rustcv::{highgui, TensorLayout};

use crate::buffer::MatInput;
use crate::error::{to_py_err, WindowError};

const SIGNAL_POLL_SLICE_MS: i32 = 20;

thread_local! {
    static TRACKED_WINDOWS: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}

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

fn has_open_windows() -> bool {
    TRACKED_WINDOWS.with(|cell| {
        let mut names = cell.borrow_mut();
        names.retain(|name| highgui::is_window_open(name).unwrap_or(false));
        !names.is_empty()
    })
}

/// Display a `U8` `HWC` (1/3/4-channel) `Mat` or NumPy array in a named window.
#[pyfunction]
fn imshow(py: Python<'_>, winname: &str, mat: &Bound<'_, PyAny>) -> PyResult<()> {
    ensure_python_main_thread(py)?;
    let input = MatInput::from_any(py, mat, TensorLayout::Hwc)?;
    highgui::imshow(winname, input.as_mat()).map_err(|e| to_py_err(py, e))?;
    TRACKED_WINDOWS.with(|cell| {
        cell.borrow_mut().insert(winname.to_string());
    });
    Ok(())
}

/// Wait for a key press for up to `delay` milliseconds (`0` waits indefinitely),
/// checking Python signals (`KeyboardInterrupt`) every 20 ms slice.
#[pyfunction]
#[pyo3(signature = (delay = 0))]
fn wait_key(py: Python<'_>, delay: i32) -> PyResult<i32> {
    ensure_python_main_thread(py)?;
    py.check_signals()?;

    if delay == 1 {
        return highgui::wait_key(1).map_err(|e| to_py_err(py, e));
    }

    if !has_open_windows() {
        return Ok(-1);
    }

    if delay <= 0 {
        loop {
            py.check_signals()?;
            let key = highgui::wait_key(SIGNAL_POLL_SLICE_MS).map_err(|e| to_py_err(py, e))?;
            if key >= 0 {
                return Ok(key);
            }
            if !has_open_windows() {
                return Ok(highgui::KEY_ESCAPE);
            }
        }
    }

    let deadline = Instant::now() + Duration::from_millis(delay as u64);
    loop {
        py.check_signals()?;
        let now = Instant::now();
        if now >= deadline {
            return Ok(-1);
        }
        let rem_ms = (deadline - now)
            .as_millis()
            .min(SIGNAL_POLL_SLICE_MS as u128) as i32;
        let slice_ms = rem_ms.max(1);
        let key = highgui::wait_key(slice_ms).map_err(|e| to_py_err(py, e))?;
        if key >= 0 {
            return Ok(key);
        }
        if !has_open_windows() {
            return Ok(highgui::KEY_ESCAPE);
        }
    }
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
    highgui::destroy_window(winname).map_err(|e| to_py_err(py, e))?;
    TRACKED_WINDOWS.with(|cell| {
        cell.borrow_mut().remove(winname);
    });
    Ok(())
}

/// Close and destroy all open preview windows.
#[pyfunction]
fn destroy_all_windows(py: Python<'_>) -> PyResult<()> {
    ensure_python_main_thread(py)?;
    highgui::destroy_all_windows().map_err(|e| to_py_err(py, e))?;
    TRACKED_WINDOWS.with(|cell| {
        cell.borrow_mut().clear();
    });
    Ok(())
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
