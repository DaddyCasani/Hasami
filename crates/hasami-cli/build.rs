//! `ort` enlaza dinámicamente `libwebgpu_dawn` (WebGPU/Vulkan). Sin un rpath, el binario solo la
//! encuentra si está en `LD_LIBRARY_PATH`. Se añade una ruta relativa al ejecutable para que
//! funcione colocando la librería junto a `hasami` (o en `../lib`). En Windows las DLL se
//! buscan junto al `.exe` por defecto.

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
