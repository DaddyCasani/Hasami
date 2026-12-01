//! `ort` dynamically links `libwebgpu_dawn` (WebGPU/Vulkan). Without an rpath, the binary only
//! finds it if it is in `LD_LIBRARY_PATH`. A path relative to the executable is added so it
//! works by placing the library next to `hasami` (or in `../lib`). On Windows DLLs are
//! searched next to the `.exe` by default.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        }
        Ok("macos") => {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path");
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path/../lib");
        }
        _ => {}
    }
}
