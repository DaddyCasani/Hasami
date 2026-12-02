//! SVG assembly: turns the tracer's document into a small, Figma-friendly file.
//!
//! The tracer's own writer is used only to encode each path (`d` attribute, with the requested
//! number of decimals). Everything around it is ours: a `viewBox`, one `<g id>` per run of
//! same-color shapes, the fill as an attribute on every path, and nothing else: no XML comment,
//! no metadata, no `<style>`, no classes, no filters, no transforms.

use std::fmt::Write as _;

use vtracer::{
    PointF64,
    ir::{Paint, PathCmd, Shape, VectorDoc},
    svg::SvgWriter,
};

/// Counts of what was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvgSummary {
    pub shapes: usize,
    /// Distinct fill colors.
    pub colors: usize,
}

/// Moves every point of the document by `(dx, dy)`.
pub fn translate(doc: &mut VectorDoc, dx: f64, dy: f64) {
    let shift = |p: &mut PointF64| {
        p.x += dx;
        p.y += dy;
    };
    for shape in &mut doc.shapes {
        for sub in &mut shape.path.subpaths {
            for cmd in &mut sub.commands {
                match cmd {
                    PathCmd::MoveTo(p) | PathCmd::LineTo(p) => shift(p),
                    PathCmd::CubicTo(a, b, c) => {
                        shift(a);
                        shift(b);
                        shift(c);
                    }
                    PathCmd::Close => {}
                }
            }
        }
    }
}

/// The `d` attribute of one shape, encoded by the tracer's writer.
fn path_data(shape: &Shape, doc: &VectorDoc, precision: u32) -> Option<String> {
    let single = VectorDoc {
        width: doc.width,
        height: doc.height,
        shapes: vec![shape.clone()],
    };
    let writer = SvgWriter {
        relative: true,
        shorthands: false,
        precision: Some(precision),
    };
    let text = writer.write(&single);
    let start = text.find(" d=\"")? + 4;
    let end = start + text[start..].find('"')?;
    let d = &text[start..end];
    (!d.is_empty()).then(|| d.to_owned())
}

fn fill_of(shape: &Shape) -> String {
    match shape.paint {
        Paint::Solid(c) => c.to_hex_string().to_ascii_lowercase(),
    }
}

/// Builds the SVG text.
///
/// `view` is the coordinate space of the paths (the traced raster) and `size` the size the file
/// declares; they differ for pixel art traced at native resolution and shown enlarged.
pub fn assemble(
    doc: &VectorDoc,
    view: (u32, u32),
    size: (u32, u32),
    precision: u32,
    group_layers: bool,
) -> (String, SvgSummary) {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        size.0, size.1, view.0, view.1
    );

    let mut colors: Vec<String> = Vec::new();
    let mut shapes = 0usize;
    let mut open_fill: Option<String> = None;
    let mut layer = 0usize;
    for shape in &doc.shapes {
        let Some(d) = path_data(shape, doc, precision) else {
            continue;
        };
        let fill = fill_of(shape);
        if !colors.contains(&fill) {
            colors.push(fill.clone());
        }
        if group_layers && open_fill.as_deref() != Some(fill.as_str()) {
            if open_fill.is_some() {
                out.push_str("</g>\n");
            }
            layer += 1;
            let _ = writeln!(
                out,
                "<g id=\"layer-{layer}-{}\">",
                fill.trim_start_matches('#')
            );
            open_fill = Some(fill.clone());
        }
        let _ = writeln!(out, "<path d=\"{d}\" fill=\"{fill}\"/>");
        shapes += 1;
    }
    if open_fill.is_some() {
        out.push_str("</g>\n");
    }
    out.push_str("</svg>\n");
    (
        out,
        SvgSummary {
            shapes,
            colors: colors.len(),
        },
    )
}

#[cfg(test)]
mod tests {
    use vtracer::{Color, PointF64, ir::MultiPath, ir::SubPath};

    use super::*;

    fn square(x: f64, y: f64, s: f64, color: Color) -> Shape {
        let p = |x, y| PointF64 { x, y };
        Shape {
            paint: Paint::Solid(color),
            path: MultiPath {
                subpaths: vec![SubPath {
                    commands: vec![
                        PathCmd::MoveTo(p(x, y)),
                        PathCmd::LineTo(p(x + s, y)),
                        PathCmd::LineTo(p(x + s, y + s)),
                        PathCmd::LineTo(p(x, y + s)),
                        PathCmd::Close,
                    ],
                }],
            },
        }
    }

    fn doc() -> VectorDoc {
        VectorDoc {
            width: 20,
            height: 10,
            shapes: vec![
                square(0.0, 0.0, 4.0, Color::new(255, 0, 0)),
                square(5.0, 0.0, 4.0, Color::new(255, 0, 0)),
                square(10.0, 0.0, 4.0, Color::new(0, 0, 255)),
                square(15.0, 0.0, 4.0, Color::new(255, 0, 0)),
            ],
        }
    }

    #[test]
    fn groups_consecutive_same_color_shapes_with_unique_readable_ids() {
        let (svg, summary) = assemble(&doc(), (20, 10), (20, 10), 2, true);
        assert_eq!(
            summary,
            SvgSummary {
                shapes: 4,
                colors: 2
            }
        );
        assert!(svg.contains("viewBox=\"0 0 20 10\""));
        assert!(svg.contains("<g id=\"layer-1-ff0000\">"));
        assert!(svg.contains("<g id=\"layer-2-0000ff\">"));
        assert!(svg.contains("<g id=\"layer-3-ff0000\">"));
        assert_eq!(svg.matches("<g ").count(), 3);
        assert_eq!(svg.matches("</g>").count(), 3);
        // Fill is inline on every path.
        assert_eq!(svg.matches("fill=\"#").count(), 4);
        for banned in [
            "<style",
            "class=",
            "<metadata",
            "<!--",
            "<?xml",
            "transform",
            "filter",
        ] {
            assert!(!svg.contains(banned), "found {banned}");
        }
    }

    #[test]
    fn declared_size_can_differ_from_the_view_box() {
        let (svg, _) = assemble(&doc(), (20, 10), (320, 160), 0, false);
        assert!(svg.contains("width=\"320\" height=\"160\" viewBox=\"0 0 20 10\""));
        assert!(!svg.contains("<g "));
    }

    #[test]
    fn translate_moves_every_command() {
        let mut d = doc();
        translate(&mut d, 0.0, -1.0);
        match d.shapes[0].path.subpaths[0].commands[0] {
            PathCmd::MoveTo(p) => assert_eq!((p.x, p.y), (0.0, -1.0)),
            ref other => panic!("{other:?}"),
        }
    }

    #[test]
    fn precision_is_honoured() {
        let mut d = doc();
        d.shapes = vec![square(0.123456, 0.0, 2.76543, Color::new(1, 2, 3))];
        let (low, _) = assemble(&d, (20, 10), (20, 10), 1, true);
        let (high, _) = assemble(&d, (20, 10), (20, 10), 4, true);
        // The tracer's writer drops the leading zero: `.1`, not `0.1`.
        assert!(low.contains("M.1,") && !low.contains(".12"), "{low}");
        assert!(high.contains("M.1235,"), "{high}");
    }
}
