//! Minimal ONNX model generated in memory.
//!
//! It serves two purposes without downloading real weights:
//!
//! - `hasami doctor`: check that WebGPU/CPU register correctly.
//! - Tests of the whole pipeline (input `[1,3,S,S]` -> mask `[1,1,S,S]`).
//!
//! The graph is `y = ReduceMean(x, axes=[1], keepdims=1)` (mean brightness per pixel), with optional `Cast`
//! to FLOAT16 on the input and/or the output (the official BEN2 ONNX returns FLOAT16).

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

/// Model `y = ReduceMean(x, axes=[1], keepdims=1)`: `[1,3,H,W] -> [1,1,H,W]`.
///
/// `input`/`output` fix the type of the graph tensors; the computation is always f32 and
/// `Cast`s are added at the edges when needed (official BEN2: fp32 input, fp16 output).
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

    // The graph nodes must be in topological order.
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

fn f32_scalar_initializer(name: &str, value: f32) -> Vec<u8> {
    let mut tensor = Vec::new();
    int(2, 1, &mut tensor); // data_type = FLOAT (empty dims = scalar)
    string(8, name, &mut tensor);
    bytes(9, &value.to_le_bytes(), &mut tensor);
    tensor
}

fn binary_node(op: &str, a: &str, b: &str, out_name: &str, node_name: &str) -> Vec<u8> {
    let mut node = Vec::new();
    string(1, a, &mut node);
    string(1, b, &mut node);
    string(2, out_name, &mut node);
    string(3, node_name, &mut node);
    string(4, op, &mut node);
    node
}

fn unary_node(op: &str, a: &str, out_name: &str, node_name: &str) -> Vec<u8> {
    let mut node = Vec::new();
    string(1, a, &mut node);
    string(2, out_name, &mut node);
    string(3, node_name, &mut node);
    string(4, op, &mut node);
    node
}

/// Contrast-sensitive segmentation model:
/// `y = Sigmoid((ReduceMean(x, axes=[1], keepdims=1) - threshold) * gain)` (`[1,3,H,W] -> [1,1,H,W]`).
///
/// Pixels whose channel mean is below `threshold` output near 0; pixels above `threshold` output
/// near 1. Used to test shadow-lift preprocessing on dark-on-black inputs.
pub fn contrast_sensitive_mask(height: i64, width: i64, threshold: f32, gain: f32) -> Vec<u8> {
    let mut axes = Vec::new();
    string(1, "axes", &mut axes);
    int(20, 7, &mut axes); // type = INTS
    int(8, 1, &mut axes);
    let mut keepdims = Vec::new();
    string(1, "keepdims", &mut keepdims);
    int(20, 2, &mut keepdims);
    int(3, 1, &mut keepdims);

    let mut mean_node = Vec::new();
    string(1, "x", &mut mean_node);
    string(2, "m", &mut mean_node);
    string(3, "mean", &mut mean_node);
    string(4, "ReduceMean", &mut mean_node);
    bytes(5, &axes, &mut mean_node);
    bytes(5, &keepdims, &mut mean_node);

    let mut graph = Vec::new();
    bytes(1, &mean_node, &mut graph);
    bytes(
        1,
        &binary_node("Sub", "m", "thresh", "d", "sub"),
        &mut graph,
    );
    bytes(1, &binary_node("Mul", "d", "gain", "s", "mul"), &mut graph);
    bytes(1, &unary_node("Sigmoid", "s", "y", "sig"), &mut graph);
    string(2, "g", &mut graph);
    bytes(5, &f32_scalar_initializer("thresh", threshold), &mut graph);
    bytes(5, &f32_scalar_initializer("gain", gain), &mut graph);
    bytes(
        11,
        &value_info("x", elem_type(Dtype::Fp32), &[1, 3, height, width]),
        &mut graph,
    );
    bytes(
        12,
        &value_info("y", elem_type(Dtype::Fp32), &[1, 1, height, width]),
        &mut graph,
    );

    let mut opset = Vec::new();
    string(1, "", &mut opset);
    int(2, 13, &mut opset);

    let mut model = Vec::new();
    int(1, 7, &mut model);
    string(2, "hasami-probe-contrast", &mut model);
    bytes(7, &graph, &mut model);
    bytes(8, &opset, &mut model);
    model
}

/// A tensor dimension: fixed, or dynamic with a symbolic name.
#[derive(Debug, Clone, Copy)]
enum Dim {
    Fixed(i64),
    Dynamic(&'static str),
}

fn value_info_dyn(name: &str, elem_type: i64, dims: &[Dim]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let mut dim = Vec::new();
        match d {
            Dim::Fixed(v) => int(1, *v, &mut dim), // Dimension.dim_value
            Dim::Dynamic(p) => string(2, p, &mut dim), // Dimension.dim_param
        }
        bytes(1, &dim, &mut shape);
    }
    let mut tensor = Vec::new();
    int(1, elem_type, &mut tensor);
    bytes(2, &shape, &mut tensor);
    let mut ty = Vec::new();
    bytes(1, &tensor, &mut ty);
    let mut vi = Vec::new();
    string(1, name, &mut vi);
    bytes(2, &ty, &mut vi);
    vi
}

fn string_attribute(name: &str, value: &str) -> Vec<u8> {
    let mut attr = Vec::new();
    string(1, name, &mut attr);
    bytes(4, value.as_bytes(), &mut attr); // AttributeProto.s
    int(20, 3, &mut attr); // type = STRING
    attr
}

/// Interpolation used by [`upsample`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleMode {
    /// Every input pixel becomes a `scale x scale` block (position independent, so a tiled
    /// run must match a whole-image run exactly).
    Nearest,
    /// Bilinear interpolation.
    Linear,
}

/// Model standing in for an upscaling network: `[1,3,H,W] -> [1,3,scale*H,scale*W]` with
/// **dynamic** `H` and `W` (like the converted SPAN model), built with an ONNX `Resize` node.
pub fn upsample(scale: u32, mode: UpsampleMode, input: Dtype, output: Dtype) -> Vec<u8> {
    let (mode_name, coordinates) = match mode {
        UpsampleMode::Nearest => ("nearest", "asymmetric"),
        UpsampleMode::Linear => ("linear", "half_pixel"),
    };
    let mut resize = Vec::new();
    let resize_in = if input == Dtype::Fp16 { "xf" } else { "x" };
    let resize_out = if output == Dtype::Fp16 { "m" } else { "y" };
    string(1, resize_in, &mut resize);
    string(1, "", &mut resize); // roi: not used
    string(1, "scales", &mut resize);
    string(2, resize_out, &mut resize);
    string(3, "resize", &mut resize);
    string(4, "Resize", &mut resize);
    bytes(5, &string_attribute("mode", mode_name), &mut resize);
    bytes(
        5,
        &string_attribute("coordinate_transformation_mode", coordinates),
        &mut resize,
    );
    if mode == UpsampleMode::Nearest {
        bytes(5, &string_attribute("nearest_mode", "floor"), &mut resize);
    }

    // `scales` = [1, 1, scale, scale] as an f32 initializer.
    let mut scales = Vec::new();
    int(1, 4, &mut scales); // dims = [4]
    int(2, 1, &mut scales); // data_type = FLOAT
    string(8, "scales", &mut scales);
    let raw: Vec<u8> = [1.0f32, 1.0, scale as f32, scale as f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    bytes(9, &raw, &mut scales); // raw_data

    let mut graph = Vec::new();
    if input == Dtype::Fp16 {
        bytes(1, &cast_node("x", "xf", "cast_in", 1), &mut graph);
    }
    bytes(1, &resize, &mut graph);
    if output == Dtype::Fp16 {
        bytes(1, &cast_node("m", "y", "cast_out", 10), &mut graph);
    }
    string(2, "g", &mut graph);
    bytes(5, &scales, &mut graph); // initializer
    let dims_in = [
        Dim::Fixed(1),
        Dim::Fixed(3),
        Dim::Dynamic("h"),
        Dim::Dynamic("w"),
    ];
    let dims_out = [
        Dim::Fixed(1),
        Dim::Fixed(3),
        Dim::Dynamic("oh"),
        Dim::Dynamic("ow"),
    ];
    bytes(
        11,
        &value_info_dyn("x", elem_type(input), &dims_in),
        &mut graph,
    );
    bytes(
        12,
        &value_info_dyn("y", elem_type(output), &dims_out),
        &mut graph,
    );

    let mut opset = Vec::new();
    string(1, "", &mut opset);
    int(2, 13, &mut opset);

    let mut model = Vec::new();
    int(1, 7, &mut model);
    string(2, "hasami-probe-upsample", &mut model);
    bytes(7, &graph, &mut model);
    bytes(8, &opset, &mut model);
    model
}

/// Utilities shared by the crate's tests.
#[cfg(test)]
pub(crate) mod testing {
    use std::path::PathBuf;

    use super::*;
    use crate::models::{ModelDtypes, OutputKind, SegmentationSpec};

    /// Contract consistent with [`mean_over_channels`]: `[h, w]` input, no normalization,
    /// output already a probability.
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

    /// Writes the synthetic model that corresponds to `spec` and returns its path.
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
