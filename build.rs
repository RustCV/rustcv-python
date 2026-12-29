//! Build script for `rustcv-python`.
//!
//! On macOS, PyO3 extension modules (`cdylib`) are linked with `-undefined dynamic_lookup`
//! so Python symbols resolve at `dlopen` time. When dependencies compile Objective-C code
//! containing `@available(...)` checks (such as `rustcv-camera`'s AVFoundation bridge or
//! `minifb`), Clang emits calls to `___isPlatformVersionAtLeast` from `libclang_rt.osx.a`.
//! Under `-undefined dynamic_lookup`, `ld64` may leave that compiler-rt symbol unresolved
//! instead of pulling it from `libclang_rt.osx.a`, causing `dlopen` failures at import time.
//! Explicitly linking `clang_rt.osx` statically guarantees `___isPlatformVersionAtLeast`
//! is embedded in `_core.*.so` for both native and cross-compiled macOS wheels.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        link_macos_clang_rt();
    }
}

fn link_macos_clang_rt() {
    let output = std::process::Command::new("clang")
        .arg("--print-file-name=libclang_rt.osx.a")
        .output()
        .expect("failed to invoke `clang --print-file-name=libclang_rt.osx.a` on macOS");

    assert!(
        output.status.success(),
        "`clang --print-file-name=libclang_rt.osx.a` failed with status {}",
        output.status
    );

    let lib_path = String::from_utf8(output.stdout)
        .expect("non-UTF-8 path from clang")
        .trim()
        .to_string();

    let path = std::path::Path::new(&lib_path);
    assert!(
        path.is_file(),
        "expected macOS compiler-rt archive at `{lib_path}`, but it does not exist"
    );

    let dir = path
        .parent()
        .expect("libclang_rt.osx.a path has no parent directory");

    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
