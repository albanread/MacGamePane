//! Layer 3: a genuinely separate, always-composited-last text/HUD layer —
//! distinct from [`crate::sprites`], so text survives whatever
//! [`crate::indexed_pane::IndexedPane`] clears happen underneath it (unlike
//! `IndexedPane.mod`'s own `Text`, which draws directly into the indexed
//! pane itself, `docs/DESIGN.md` §"Text overlay").
//!
//! **Font scope, deliberately limited**: digits `0`-`9`, space, `:`, and `-`
//! render as real, correctly-shaped seven-segment glyphs (the standard
//! segment-bitmask table used across countless seven-segment-display
//! projects — `0x3F`/`0x06`/`0x5B`/... for `0`-`9` — chosen because it's
//! well-established and easy to verify correct, unlike hand-drawn dot-matrix
//! letterforms, which are easy to get subtly wrong with no way to visually
//! check them here). Any other character (including the whole alphabet)
//! renders as a solid placeholder block — present and correctly spaced, not
//! silently dropped, but not a real letterform. Good enough for score/timer/
//! status HUD text; a real font is future work, not an architecture change
//! (`docs/DESIGN.md`'s deferred list).

const CELL_W: u32 = 8;
const CELL_H: u32 = 12;
const THICKNESS: u32 = 2;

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

/// Segment bitmask per digit (bit0=a/top, bit1=b/top-right, bit2=c/bottom-
/// right, bit3=d/bottom, bit4=e/bottom-left, bit5=f/top-left, bit6=g/middle)
/// — the standard seven-segment lookup table.
const DIGIT_SEGMENTS: [u8; 10] = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F];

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
        let color = desc.color_attachments().object_at(0).ok_or("no color attachment slot 0")?;
        color.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        color.set_blending_enabled(true);
        color.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
        color.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
        color.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        color.set_source_alpha_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        color.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        color.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        let pipeline = device.new_render_pipeline_state(&desc)?;

        Ok(Self { width, height, buffer: vec![0u8; (width * height * 4) as usize], texture, dirty: true, pipeline })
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

    /// Draws `text` at `(x, y)` (top-left, in pixels) in one monospaced
    /// `CELL_W`x`CELL_H` cell per character, colour `(r, g, b)`. See this
    /// module's doc comment for exactly which characters get a real
    /// seven-segment glyph vs. a placeholder block.
    pub fn draw_text(&mut self, x: i64, y: i64, text: &str, r: u8, g: u8, b: u8) {
        for (i, ch) in text.chars().enumerate() {
            let cell_x = x + i as i64 * CELL_W as i64;
            self.draw_char(cell_x, y, ch, r, g, b);
        }
        self.dirty = true;
    }

    fn draw_char(&mut self, x: i64, y: i64, ch: char, r: u8, g: u8, b: u8) {
        let w = CELL_W as i64;
        let h = CELL_H as i64;
        let t = THICKNESS as i64;
        match ch {
            ' ' => {}
            ':' => {
                self.fill_rect_px(x + w / 2 - t / 2, y + h / 3, t, t, r, g, b);
                self.fill_rect_px(x + w / 2 - t / 2, y + 2 * h / 3, t, t, r, g, b);
            }
            '-' => {
                self.fill_rect_px(x, y + h / 2 - t / 2, w, t, r, g, b);
            }
            '0'..='9' => {
                let segs = DIGIT_SEGMENTS[ch as usize - '0' as usize];
                let half_h = h / 2;
                if segs & 0x01 != 0 {
                    self.fill_rect_px(x, y, w, t, r, g, b); // a: top
                }
                if segs & 0x02 != 0 {
                    self.fill_rect_px(x + w - t, y, t, half_h, r, g, b); // b: top-right
                }
                if segs & 0x04 != 0 {
                    self.fill_rect_px(x + w - t, y + half_h, t, half_h, r, g, b); // c: bottom-right
                }
                if segs & 0x08 != 0 {
                    self.fill_rect_px(x, y + h - t, w, t, r, g, b); // d: bottom
                }
                if segs & 0x10 != 0 {
                    self.fill_rect_px(x, y + half_h, t, half_h, r, g, b); // e: bottom-left
                }
                if segs & 0x20 != 0 {
                    self.fill_rect_px(x, y, t, half_h, r, g, b); // f: top-left
                }
                if segs & 0x40 != 0 {
                    self.fill_rect_px(x, y + half_h - t / 2, w, t, r, g, b); // g: middle
                }
            }
            _ => {
                // Placeholder: a hollow box, so an unsupported character is
                // visibly present (right position, right width) rather than
                // silently missing.
                self.fill_rect_px(x, y, w, t, r, g, b);
                self.fill_rect_px(x, y + h - t, w, t, r, g, b);
                self.fill_rect_px(x, y, t, h, r, g, b);
                self.fill_rect_px(x + w - t, y, t, h, r, g, b);
            }
        }
    }

    pub fn upload(&mut self) {
        if !self.dirty {
            return;
        }
        let region = metal::MTLRegion::new_2d(0, 0, self.width as u64, self.height as u64);
        self.texture.replace_region(region, 0, self.buffer.as_ptr() as *const std::ffi::c_void, (self.width * 4) as u64);
        self.dirty = false;
    }

    /// Composites over `target`. Always `Load` — this is the topmost layer.
    pub fn render(&self, command_buffer: &metal::CommandBufferRef, target: &metal::TextureRef) {
        let pass_desc = metal::RenderPassDescriptor::new();
        let color = pass_desc.color_attachments().object_at(0).expect("color attachment slot 0");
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
        (overlay.buffer[i], overlay.buffer[i + 1], overlay.buffer[i + 2], overlay.buffer[i + 3])
    }

    #[test]
    fn clear_zeroes_the_whole_buffer() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "0", 255, 0, 0);
        overlay.clear();
        assert_eq!(pixel(&overlay, 0, 0), (0, 0, 0, 0));
    }

    #[test]
    fn digit_zero_lights_the_outer_ring_not_the_middle() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "0", 200, 100, 50);
        // Top segment (a) should be lit.
        assert_eq!(pixel(&overlay, 2, 0).3, 255);
        // Middle segment (g) should NOT be lit for '0'.
        let mid_y = (CELL_H / 2) as u32;
        assert_eq!(pixel(&overlay, 2, mid_y).3, 0, "0 has no middle segment");
    }

    #[test]
    fn digit_one_only_lights_the_right_side() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "1", 200, 100, 50);
        // Top segment (a) should NOT be lit for '1'.
        assert_eq!(pixel(&overlay, 2, 0).3, 0, "1 has no top segment");
        // Top-right column should be lit.
        assert_eq!(pixel(&overlay, (CELL_W - 1) as u32, 2).3, 255);
    }

    #[test]
    fn space_leaves_its_cell_untouched() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, " ", 255, 255, 255);
        for y in 0..CELL_H {
            for x in 0..CELL_W {
                assert_eq!(pixel(&overlay, x, y).3, 0);
            }
        }
    }

    #[test]
    fn characters_advance_by_one_cell_width_each() {
        let mut overlay = test_overlay();
        overlay.draw_text(0, 0, "00", 255, 0, 0);
        // Second '0's top segment should start at x = CELL_W.
        assert_eq!(pixel(&overlay, CELL_W as u32, 0).3, 255);
    }
}
