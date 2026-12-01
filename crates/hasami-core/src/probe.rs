//! Modelo ONNX mínimo generado en memoria.
//!
//! Sirve para dos cosas sin necesidad de descargar pesos reales:
//!
//! - `hasami doctor`: comprobar que WebGPU/CPU se registran correctamente.
//! - Tests de la tubería completa (entrada `[1,3,S,S]` -> máscara `[1,1,S,S]`).
//!
//! El grafo es `y = ReduceMean(x, axes=[1], keepdims=1)` (brillo medio por píxel), con un
//! `Cast` opcional a FLOAT16 en la salida, como hace el ONNX oficial de BEN2.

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

/// Modelo `y = ReduceMean(x, axes=[1], keepdims=1)`: `[1,3,S,S] -> [1,1,S,S]`.
///
/// Con `fp16_output` añade un `Cast` a FLOAT16 en la salida.
pub fn mean_over_channels(size: i64, fp16_output: bool) -> Vec<u8> {
    let mut axes = Vec::new();
    string(1, "axes", &mut axes);
    int(20, 7, &mut axes); // type = INTS
    int(8, 1, &mut axes); // ints = [1]
    let mut keepdims = Vec::new();
    string(1, "keepdims", &mut keepdims);
    int(20, 2, &mut keepdims); // type = INT
    int(3, 1, &mut keepdims);

    let mut node = Vec::new();
    string(1, "x", &mut node);
    string(2, if fp16_output { "m" } else { "y" }, &mut node);
    string(3, "mean", &mut node);
    string(4, "ReduceMean", &mut node);
    bytes(5, &axes, &mut node);
    bytes(5, &keepdims, &mut node);

    let mut graph = Vec::new();
    bytes(1, &node, &mut graph);
    if fp16_output {
        let mut to = Vec::new();
        string(1, "to", &mut to);
        int(20, 2, &mut to); // type = INT
        int(3, 10, &mut to); // FLOAT16
        let mut cast = Vec::new();
        string(1, "m", &mut cast);
        string(2, "y", &mut cast);
        string(3, "cast", &mut cast);
        string(4, "Cast", &mut cast);
        bytes(5, &to, &mut cast);
        bytes(1, &cast, &mut graph);
    }
    string(2, "g", &mut graph);
    bytes(11, &value_info("x", 1, &[1, 3, size, size]), &mut graph);
    let out_type = if fp16_output { 10 } else { 1 };
    bytes(
        12,
        &value_info("y", out_type, &[1, 1, size, size]),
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
