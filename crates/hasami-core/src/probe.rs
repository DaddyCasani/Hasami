//! Modelo ONNX mínimo generado en memoria.
//!
//! Sirve para dos cosas sin necesidad de descargar pesos reales:
//!
//! - `hasami doctor`: comprobar que WebGPU/CPU se registran correctamente.
//! - Tests de la tubería completa (entrada `[1,3,S,S]` -> máscara `[1,1,S,S]`).
//!
//! El grafo es `y = ReduceMean(x, axes=[1], keepdims=1)` (brillo medio por píxel), con `Cast`
//! opcionales a FLOAT16 en la entrada y/o la salida (el ONNX oficial de BEN2 devuelve FLOAT16).

use crate::models::Dtype;

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn int(field: u64, v: i64, out: &mut Vec<u8>) {
    varint(field << 3, out);
    varint(v as u64, out);
}

fn bytes(field: u64, b: &[u8], out: &mut Vec<u8>) {
    varint((field << 3) | 2, out);
    varint(b.len() as u64, out);
    out.extend_from_slice(b);
}

fn string(field: u64, s: &str, out: &mut Vec<u8>) {
    bytes(field, s.as_bytes(), out);
}

fn value_info(name: &str, elem_type: i64, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let mut dim = Vec::new();
        int(1, *d, &mut dim); // Dimension.dim_value
        bytes(1, &dim, &mut shape); // TensorShapeProto.dim
    }
    let mut tensor = Vec::new();
    int(1, elem_type, &mut tensor); // 1 = FLOAT, 10 = FLOAT16
    bytes(2, &shape, &mut tensor);
    let mut ty = Vec::new();
    bytes(1, &tensor, &mut ty); // TypeProto.tensor_type
    let mut vi = Vec::new();
    string(1, name, &mut vi);
    bytes(2, &ty, &mut vi);
    vi
}

fn cast_node(from: &str, to_name: &str, node_name: &str, to_type: i64) -> Vec<u8> {
    let mut to = Vec::new();
    string(1, "to", &mut to);
    int(20, 2, &mut to); // type = INT
    int(3, to_type, &mut to);
    let mut cast = Vec::new();
    string(1, from, &mut cast);
    string(2, to_name, &mut cast);
    string(3, node_name, &mut cast);
    string(4, "Cast", &mut cast);
    bytes(5, &to, &mut cast);
    cast
}

const fn elem_type(dtype: Dtype) -> i64 {
    match dtype {
        Dtype::Fp32 => 1,
        Dtype::Fp16 => 10,
    }
}

/// Modelo `y = ReduceMean(x, axes=[1], keepdims=1)`: `[1,3,H,W] -> [1,1,H,W]`.
///
/// `input`/`output` fijan el tipo de los tensores del grafo; el cálculo siempre es en f32 y se
/// añaden `Cast` en los bordes cuando hace falta (BEN2 oficial: entrada fp32, salida fp16).
pub fn mean_over_channels(height: i64, width: i64, input: Dtype, output: Dtype) -> Vec<u8> {
    let mut axes = Vec::new();
    string(1, "axes", &mut axes);
    int(20, 7, &mut axes); // type = INTS
    int(8, 1, &mut axes); // ints = [1]
    let mut keepdims = Vec::new();
    string(1, "keepdims", &mut keepdims);
    int(20, 2, &mut keepdims); // type = INT
    int(3, 1, &mut keepdims);

    let reduce_in = if input == Dtype::Fp16 { "xf" } else { "x" };
    let reduce_out = if output == Dtype::Fp16 { "m" } else { "y" };
    let mut node = Vec::new();
    string(1, reduce_in, &mut node);
    string(2, reduce_out, &mut node);
    string(3, "mean", &mut node);
    string(4, "ReduceMean", &mut node);
    bytes(5, &axes, &mut node);
    bytes(5, &keepdims, &mut node);

    // Los nodos del grafo deben ir en orden topológico.
    let mut graph = Vec::new();
    if input == Dtype::Fp16 {
        bytes(1, &cast_node("x", "xf", "cast_in", 1), &mut graph);
    }
    bytes(1, &node, &mut graph);
    if output == Dtype::Fp16 {
        bytes(1, &cast_node("m", "y", "cast_out", 10), &mut graph);
    }
    string(2, "g", &mut graph);
    bytes(
        11,
        &value_info("x", elem_type(input), &[1, 3, height, width]),
        &mut graph,
    );
    bytes(
        12,
        &value_info("y", elem_type(output), &[1, 1, height, width]),
        &mut graph,
    );

    let mut opset = Vec::new();
    string(1, "", &mut opset);
    int(2, 13, &mut opset);

    let mut model = Vec::new();
    int(1, 7, &mut model); // ir_version
    string(2, "hasami-probe", &mut model);
    bytes(7, &graph, &mut model);
    bytes(8, &opset, &mut model);
    model
}

/// Utilidades compartidas por los tests de la crate.
#[cfg(test)]
pub(crate) mod testing {
    use std::path::PathBuf;

    use super::*;
    use crate::models::{ModelDtypes, OutputKind, SegmentationSpec};

    /// Contrato coherente con [`mean_over_channels`]: entrada `[h, w]`, sin normalización,
    /// salida ya en probabilidad.
    pub fn spec(height: u32, width: u32, input: Dtype, output: Dtype) -> SegmentationSpec {
        SegmentationSpec {
            input_size: [height, width],
            mean: [0.0; 3],
            std: [1.0; 3],
            output: OutputKind::Probability,
            dtype: ModelDtypes { input, output },
            min_max_normalize: false,
        }
    }

    /// Escribe el modelo sintético que corresponde a `spec` y devuelve su ruta.
    pub fn write_model(dir: &std::path::Path, spec: &SegmentationSpec) -> PathBuf {
        let path = dir.join("probe.onnx");
        let [h, w] = spec.input_size.map(i64::from);
        std::fs::write(
            &path,
            mean_over_channels(h, w, spec.dtype.input, spec.dtype.output),
        )
        .unwrap();
        path
    }
}
