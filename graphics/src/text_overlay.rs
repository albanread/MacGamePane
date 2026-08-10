//! Layer 3: a genuinely separate, always-composited-last text/HUD layer —
//! distinct from [`crate::sprites`], so text survives whatever
//! [`crate::indexed_pane::IndexedPane`] clears happen underneath it (unlike
//! `IndexedPane.mod`'s own `Text`, which draws directly into the indexed
//! pane itself, `docs/DESIGN.md` §"Text overlay").
//!
//! **Font**: a real 5x7 dot-matrix font (5 columns wide, 7 rows tall per
//! glyph). Covered characters: uppercase `A`-`Z`, digits `0`-`9`, space, and
//! the punctuation `. , : - ' ! ? ( ) / + < > &`. Lowercase `a`-`z` render via
//! their uppercase glyphs (retro titles are conventionally all-caps). Any
//! character with no glyph renders as a hollow placeholder box — visibly
//! present and correctly spaced, never silently dropped.
//!
//! Each glyph is a `[u8; 7]`: one byte per row, top to bottom, where bits
//! 4..0 are the five columns left to right (bit 4 = leftmost). [`draw_text`]
//! takes a `scale` (>= 1) that blocks each font pixel into a `scale`x`scale`
//! square, so one font serves both a scale-1 HUD and a scale-3+ title.
//!
//! [`draw_text`]: TextOverlay::draw_text

/// Glyph geometry, in un-scaled font pixels.
pub const GLYPH_W: u32 = 5; // columns per glyph
pub const GLYPH_H: u32 = 7; // rows per glyph
/// Horizontal advance per character = glyph width + one spacing column.
const GLYPH_ADVANCE: u32 = GLYPH_W + 1;

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; float2 uv; };

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    float2 pos = positions[vid];
    out.pos = float4(pos, 0.0, 1.0);
    out.uv = float2((pos.x + 1.0) * 0.5, 1.0 - (pos.y + 1.0) * 0.5);
    return out;
}

fragment float4 fmain(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest);
    return tex.sample(s, in.uv);
}
"#;

// Font tables. Each glyph is `GLYPH_H` rows top-to-bottom; each row's bits
// 4..0 are the `GLYPH_W` columns left-to-right (bit 4 = leftmost, bit 0 =
// rightmost). Read a row in binary to see the glyph, e.g. 0x0E == 0b01110 ==
// ".###.".
pub type Glyph = [u8; GLYPH_H as usize];

/// `0`-`9`, indexed by `digit - '0'`.
const DIGIT_GLYPHS: [Glyph; 10] = [
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 0  (ring with a diagonal)
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 1
    [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // 2
    [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 4
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 5
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // 6
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 8
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // 9
];

/// `A`-`Z`, indexed by `letter - 'A'`.
const LETTER_GLYPHS: [Glyph; 26] = [
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // A
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // B
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // C
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // D
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // E
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // F
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E], // G
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // H
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // I
    [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // L
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // M
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // N
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // O
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // P
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // Q
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // R
    [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E], // S
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // W
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // X
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // Y
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // Z
];

/// Rendered for any character without a real glyph: a hollow box, so an
/// unsupported character is visibly present (right position, right width)
/// rather than silently missing.
const PLACEHOLDER_GLYPH: Glyph = [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F];

/// The 5x7 bitmask for `ch`. Lowercase folds to uppercase; anything without a
/// dedicated glyph falls back to [`PLACEHOLDER_GLYPH`]. Space is blank.
/// The 5x7 bitmap for `ch` (rows top-to-bottom, bit 4 = leftmost column).
/// Public so `direct_pane`'s sibling text plane can bake the same font into a
/// GPU atlas — one font, two renderers, no second table to drift.
pub fn glyph_for(ch: char) -> Glyph {
    let up = ch.to_ascii_uppercase();
    match up {
        ' ' => [0; 7],
        '0'..='9' => DIGIT_GLYPHS[up as usize - '0' as usize],
        'A'..='Z' => LETTER_GLYPHS[up as usize - 'A' as usize],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x06, 0x04, 0x08],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '-' => [0, 0, 0, 0x0E, 0, 0, 0],
        '\'' => [0x04, 0x04, 0x08, 0, 0, 0, 0],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0, 0x04],
        '(' => [0x04, 0x08, 0x10, 0x10, 0x10, 0x08, 0x04],
        ')' => [0x04, 0x02, 0x01, 0x01, 0x01, 0x02, 0x04],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '<' => [0x01, 0x02, 0x04, 0x08, 0x04, 0x02, 0x01],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '&' => [0x0C, 0x12, 0x12, 0x0C, 0x15, 0x12, 0x0D],
        _ => PLACEHOLDER_GLYPH,
    }
}

pub struct TextOverlay {
    width: u32,
    height: u32,
    buffer: Vec<u8>, // RGBA8, width*height*4
    texture: metal::Texture,
    dirty: bool,
    pipeline: metal::RenderPipelineState,
}

impl TextOverlay {
    pub fn new(device: &metal::Device, width: u32, height: u32) -> Result<Self, String> {
        let tex_desc = metal::TextureDescriptor::new();
        tex_desc.set_pixel_format(metal::MTLPixelFormat::RGBA8Unorm);
        tex_desc.set_width(width as u64);
        tex_desc.set_height(height as u64);
        tex_desc.set_usage(metal::MTLTextureUsage::ShaderRead);
        let texture = device.new_texture(&tex_desc);

        let options = metal::CompileOptions::new();
        let library = device.new_library_with_source(SHADER, &options)?;
        let vertex_fn = library.get_function("vmain", None)?;
        let fragment_fn = library.get_function("fmain", None)?;
        let desc = metal::RenderPipelineDescriptor::new();
        desc.set_vertex_function(Some(&vertex_fn));
        desc.set_fragment_function(Some(&fragment_fn));
        let color = desc
            .color_attachments()
            .object_at(0)
            .ok_or("no color attachment slot 0")?;
        color.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        color.set_blending_enabled(true);
        color.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
        color.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
        color.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        color.set_source_alpha_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        color.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        color.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        let pipeline = device.new_render_pipeline_state(&desc)?;

        Ok(Self {
            width,
            height,
            buffer: vec![0u8; (width * height * 4) as usize],
            texture,
            dirty: true,
            pipeline,
        })
    }

    pub fn clear(&mut self) {
        self.buffer.fill(0);
        self.dirty = true;
    }

    fn set_pixel(&mut self, x: i64, y: i64, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        self.buffer[i] = r;
        self.buffer[i + 1] = g;
        self.buffer[i + 2] = b;
        self.buffer[i + 3] = 255;
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_rect_px(&mut self, x: i64, y: i64, w: i64, h: i64, r: u8, g: u8, b: u8) {
        for row in y..y + h {
            for col in x..x + w {
                self.set_pixel(col, row, r, g, b);
            }
        }
    }

    /// Draws `text` at `(x, y)` (top-left, in pixels) in the 5x7 dot-matrix
    /// font, colour `(r, g, b)`. `scale` (clamped to `>= 1`) blocks each font
    /// pixel into a `scale`x`scale` square. See this module's doc comment for
    /// the covered character set.
    ///
    /// Layout, for callers positioning text:
    /// * horizontal advance per character = `(5 + 1) * scale` pixels
    ///   (= `GLYPH_ADVANCE * scale`), so a string of `n` chars spans
    ///   `n * GLYPH_ADVANCE * scale` px (the trailing spacing column included).
    /// * glyph height = `7 * scale` pixels (`GLYPH_H * scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(&mut self, x: i64, y: i64, text: &str, r: u8, g: u8, b: u8, scale: u32) {
        let scale = scale.max(1);
        let advance = (GLYPH_ADVANCE * scale) as i64;
        for (i, ch) in text.chars().enumerate() {
            let cell_x = x + i as i64 * advance;
            self.draw_char(cell_x, y, ch, r, g, b, scale);
        }
        self.dirty = true;
    }

    /// Renders the single glyph for `ch` at `(x, y)` (its top-left corner),
    /// each font pixel drawn as a `scale`x`scale` block.
    #[allow(clippy::too_many_arguments)]
    fn draw_char(&mut self, x: i64, y: i64, ch: char, r: u8, g: u8, b: u8, scale: u32) {
        let s = scale as i64;
        let rows = glyph_for(ch);
        for (row, &mask) in rows.iter().enumerate() {
            for col in 0..GLYPH_W {
                // bit (GLYPH_W - 1) is the leftmost column.
                if mask & (1 << (GLYPH_W - 1 - col)) != 0 {
                    let px = x + col as i64 * s;
                    let py = y + row as i64 * s;
                    self.fill_rect_px(px, py, s, s, r, g, b);
                }
            }
        }
    }

    pub fn upload(&mut self) {
        if !self.dirty {
            return;
        }
        let region = metal::MTLRegion::new_2d(0, 0, self.width as u64, self.height as u64);
        self.texture.replace_region(
            region,
            0,
            self.buffer.as_ptr() as *const std::ffi::c_void,
            (self.width * 4) as u64,
        );
        self.dirty = false;
    }

    /// Composites over `target`. Always `Load` — this is the topmost layer.
    pub fn render(&self, command_buffer: &metal::CommandBufferRef, target: &metal::TextureRef) {
        let pass_desc = metal::RenderPassDescriptor::new();
        let color = pass_desc
            .color_attachments()
            .object_at(0)
            .expect("color attachment slot 0");
        color.set_texture(Some(target));
        color.set_load_action(metal::MTLLoadAction::Load);
        color.set_store_action(metal::MTLStoreAction::Store);
        let encoder = command_buffer.new_render_command_encoder(pass_desc);
        encoder.set_render_pipeline_state(&self.pipeline);
        encoder.set_fragment_texture(0, Some(&self.texture));
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_overlay() -> TextOverlay {
        let device = metal::Device::system_default().expect("no Metal device on this machine");
        TextOverlay::new(&device, 320, 240).unwrap()
    }

    fn pixel(overlay: &TextOverlay, x: u32, y: u32) -> (u8, u8, u8, u8) {
        let i = ((y * overlay.width + x) * 4) as usize;
        (
            overlay.buffer[i],
            overlay.buffer[i + 1],
            overlay.buffer[i + 2],
            overlay.buffer[i + 3],
        )
    }

    #[test]
    fn clear_zeroes_the_whole_buffer() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "0", 255, 0, 0, 1);
        overlay.clear();
        assert_eq!(pixel(&overlay, 0, 0), (0, 0, 0, 0));
    }

    #[test]
    fn letter_a_lights_the_expected_pixels() {
        // 'A' glyph = [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11].
        // Row 0 = 0x0E = ".###."  -> cols 1,2,3 lit; cols 0,4 dark.
        // Row 3 = 0x1F = "#####"  -> the crossbar, all five columns lit.
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "A", 255, 0, 0, 1);
        assert_eq!(pixel(&overlay, 0, 0).3, 0, "A: top-left corner is dark");
        assert_eq!(pixel(&overlay, 4, 0).3, 0, "A: top-right corner is dark");
        assert_eq!(pixel(&overlay, 2, 0), (255, 0, 0, 255), "A: top-center lit");
        assert_eq!(pixel(&overlay, 0, 3).3, 255, "A: crossbar left lit");
        assert_eq!(pixel(&overlay, 4, 3).3, 255, "A: crossbar right lit");
    }

    #[test]
    fn digit_zero_is_a_ring_with_a_hollow_interior() {
        // '0' glyph = [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E].
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "0", 200, 100, 50, 1);
        // Row 0 = 0x0E = ".###."  -> center column lit.
        assert_eq!(pixel(&overlay, 2, 0).3, 255, "0: top edge lit");
        // Row 1 = 0x11 = "#...#"  -> left edge lit, interior hollow.
        assert_eq!(pixel(&overlay, 0, 1).3, 255, "0: left edge lit");
        assert_eq!(pixel(&overlay, 2, 1).3, 0, "0: interior is hollow");
    }

    #[test]
    fn space_leaves_its_cell_untouched() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, " ", 255, 255, 255, 1);
        for y in 0..GLYPH_H {
            for x in 0..GLYPH_ADVANCE {
                assert_eq!(pixel(&overlay, x, y).3, 0);
            }
        }
    }

    #[test]
    fn characters_advance_by_glyph_advance_pixels_at_scale_one() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "AA", 255, 0, 0, 1);
        // The second 'A' starts at x = GLYPH_ADVANCE (= 6); its top-center
        // font pixel (col 2) is therefore at x = 6 + 2 = 8.
        assert_eq!(GLYPH_ADVANCE, 6);
        assert_eq!(pixel(&overlay, (GLYPH_ADVANCE + 2) as u32, 0).3, 255);
    }

    #[test]
    fn scale_blocks_each_font_pixel_into_a_square() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "A", 0, 255, 0, 3);
        // 'A' top-center font pixel is col 2, row 0. At scale 3 it becomes the
        // 3x3 block spanning x in [6, 9), y in [0, 3).
        for yy in 0..3 {
            for xx in 6..9 {
                assert_eq!(pixel(&overlay, xx, yy), (0, 255, 0, 255));
            }
        }
        // The dark top-left font pixel (col 0, row 0) stays dark across its
        // whole 3x3 block.
        for yy in 0..3 {
            for xx in 0..3 {
                assert_eq!(pixel(&overlay, xx, yy).3, 0);
            }
        }
    }

    #[test]
    fn unknown_character_renders_the_hollow_placeholder_box() {
        // '%' has no glyph -> PLACEHOLDER_GLYPH (a hollow box).
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "%", 255, 255, 255, 1);
        // Top edge (row 0 = 0x1F) fully lit; interior (row 1, col 2) hollow.
        assert_eq!(pixel(&overlay, 0, 0).3, 255, "placeholder: top-left lit");
        assert_eq!(pixel(&overlay, 4, 0).3, 255, "placeholder: top-right lit");
        assert_eq!(pixel(&overlay, 2, 1).3, 0, "placeholder: hollow interior");
    }

    #[test]
    fn lowercase_folds_to_the_uppercase_glyph() {
        let mut upper = test_overlay();
        let mut lower = test_overlay();
        upper.draw_text(0, 0, "A", 255, 255, 255, 1);
        lower.draw_text(0, 0, "a", 255, 255, 255, 1);
        assert_eq!(upper.buffer, lower.buffer, "'a' should render as 'A'");
    }
}
