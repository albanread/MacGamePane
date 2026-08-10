//! The text plane: a character screen the host writes straight into, the way
//! `direct_pane` is a pixel screen the host writes straight into.
//!
//! `TextOverlay` is the same font rendered the other way round — you send it
//! `draw_text` calls and it rasterises glyphs into an RGBA buffer it keeps.
//! That layer is *retained*, which makes redrawing it every frame quietly
//! expensive: one call per string, every frame, for a picture that usually has
//! not changed. A HUD of a hundred numbers is a hundred calls a frame, and the
//! only defence is remembering not to.
//!
//! This plane removes the defence by removing the calls. It is a grid of
//! CELLS in an `MTLStorageModeShared` buffer — four bytes each — and a shader
//! that samples a font atlas to draw them. Writing a character is a byte
//! store. There is no call to make too often, and a whole text screen is one
//! `memcpy`, which is what makes an instant help page or menu possible.
//!
//! **The cell**: `[char, fg, bg, flags]`.
//! - `char` — ASCII. **Zero means "unused"**, and an unused cell draws
//!   *nothing at all*, not a black square. That rule is what lets this plane
//!   exist over every pane always: a demo that never touches it sees no
//!   difference. Use space (32) with an opaque background to paint a block.
//! - `fg`, `bg` — palette indices into this plane's own 256-entry palette,
//!   which starts as the same default sixteen at slots 16..31 that `GamePane`
//!   uses, so the familiar colour constants mean what they say.
//! - `flags` — bit 0 sets a TRANSPARENT background, so text can sit over the
//!   picture rather than in a box.
//!
//! **Geometry**: cells are `GLYPH_W + 1` by `GLYPH_H + 1` — 6x8 — the glyph
//! plus one column and one row of leading, so adjacent characters and stacked
//! lines do not touch. A 320x240 viewport is therefore 53x30 cells.
//!
//! The honest limit, recorded here because it decides what this plane is FOR:
//! a grid snaps glyphs to 6-pixel boundaries. It cannot place a digit centred
//! in a 16-pixel square, or a card's rank at +3,+4 inside a 34-pixel card.
//! Object-attached glyphs stay pixel art in the picture itself. This plane is
//! for text *screens* — HUDs, menus, help pages, consoles, listings.

use crate::text_overlay::{glyph_for, GLYPH_H, GLYPH_W};

/// Cell pitch: the glyph plus one pixel of leading on each axis.
pub const CELL_W: u32 = GLYPH_W + 1;
pub const CELL_H: u32 = GLYPH_H + 1;
/// Bytes per cell — `[char, fg, bg, flags]`.
pub const CELL_BYTES: usize = 4;
/// `flags` bit 0: draw no background, letting the picture below show through.
pub const FLAG_TRANSPARENT_BG: u8 = 1;

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
struct U { float vw; float vh; float cols; float rows; };
vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };
    VOut o;
    o.pos = float4(p[vid], 0, 1);
    o.uv = float2((p[vid].x + 1) * 0.5, 1.0 - (p[vid].y + 1) * 0.5);
    return o;
}
fragment float4 fmain(VOut in [[stage_in]],
                      constant U& u [[buffer(0)]],
                      constant uchar4* cells [[buffer(1)]],
                      constant float4* pal [[buffer(2)]],
                      texture2d<uint> atlas [[texture(0)]]) {
    uint px = uint(in.uv.x * u.vw);
    uint py = uint(in.uv.y * u.vh);
    uint col = px / 6u, row = py / 8u;
    if (col >= uint(u.cols) || row >= uint(u.rows)) return float4(0, 0, 0, 0);
    uchar4 cell = cells[row * uint(u.cols) + col];
    // char 0 is an unused cell: draw nothing, so an untouched plane is
    // invisible over whatever is beneath it.
    if (cell.x == 0) return float4(0, 0, 0, 0);
    uint gx = px % 6u, gy = py % 8u;
    bool inGlyph = (gx < 5u) && (gy < 7u);
    uint bit = 0;
    if (inGlyph) bit = atlas.read(uint2(gx, uint(cell.x) * 7u + gy)).r;
    if (bit != 0) return float4(pal[cell.y].rgb, 1.0);
    if ((cell.w & 1u) != 0u) return float4(0, 0, 0, 0);
    return float4(pal[cell.z].rgb, 1.0);
}
"#;

#[repr(C)]
struct Uniforms {
    vw: f32,
    vh: f32,
    cols: f32,
    rows: f32,
}

pub struct TextPlane {
    cols: u32,
    rows: u32,
    viewport_w: u32,
    viewport_h: u32,
    cells: metal::Buffer,
    palette: Vec<[f32; 4]>,
    palette_buffer: metal::Buffer,
    palette_dirty: bool,
    atlas: metal::Texture,
    pipeline: metal::RenderPipelineState,
}

impl TextPlane {
    pub fn new(
        device: &metal::DeviceRef,
        viewport_w: u32,
        viewport_h: u32,
    ) -> Result<Self, String> {
        let cols = (viewport_w / CELL_W).max(1);
        let rows = (viewport_h / CELL_H).max(1);

        let cells = device.new_buffer(
            (cols as usize * rows as usize * CELL_BYTES) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        // Zeroed: every cell starts "unused", so the plane is invisible until
        // something is written into it.
        unsafe {
            std::ptr::write_bytes(
                cells.contents() as *mut u8,
                0,
                cols as usize * rows as usize * CELL_BYTES,
            );
        }

        // The font atlas: 256 glyphs stacked vertically, GLYPH_W wide and
        // GLYPH_H tall each, one byte per pixel (0 or 1). Baked once from the
        // SAME table `TextOverlay` rasterises from — one font, two renderers.
        let atlas_desc = metal::TextureDescriptor::new();
        atlas_desc.set_pixel_format(metal::MTLPixelFormat::R8Uint);
        atlas_desc.set_width(GLYPH_W as u64);
        atlas_desc.set_height((GLYPH_H * 256) as u64);
        atlas_desc.set_usage(metal::MTLTextureUsage::ShaderRead);
        atlas_desc.set_storage_mode(metal::MTLStorageMode::Shared);
        let atlas = device.new_texture(&atlas_desc);
        let mut bytes = vec![0u8; (GLYPH_W * GLYPH_H * 256) as usize];
        for ch in 0u32..256 {
            let g = glyph_for(char::from_u32(ch).unwrap_or(' '));
            for (r, rowbits) in g.iter().enumerate() {
                for c in 0..GLYPH_W {
                    // bit (GLYPH_W - 1) is the leftmost column, matching
                    // `TextOverlay::draw_char`'s own reading of the table.
                    let on = rowbits & (1 << (GLYPH_W - 1 - c)) != 0;
                    let y = ch * GLYPH_H + r as u32;
                    bytes[(y * GLYPH_W + c) as usize] = u8::from(on);
                }
            }
        }
        atlas.replace_region(
            metal::MTLRegion::new_2d(0, 0, GLYPH_W as u64, (GLYPH_H * 256) as u64),
            0,
            bytes.as_ptr() as *const std::ffi::c_void,
            GLYPH_W as u64,
        );

        // The palette starts as GamePane's own default sixteen at 16..31, so
        // `fg: 23` really is white and a demo's existing colour constants
        // carry over. Everything else is white rather than black: an unset
        // index should be visible, not a mystery.
        let mut palette = vec![[1.0f32, 1.0, 1.0, 1.0]; 256];
        palette[0] = [0.0, 0.0, 0.0, 1.0];
        const DEFAULT16: [[u8; 3]; 16] = [
            [0, 0, 0],
            [29, 43, 83],
            [126, 37, 83],
            [0, 135, 81],
            [171, 82, 54],
            [95, 87, 79],
            [194, 195, 199],
            [255, 241, 232],
            [255, 0, 77],
            [255, 163, 0],
            [255, 236, 39],
            [0, 228, 54],
            [41, 173, 255],
            [131, 118, 156],
            [255, 119, 168],
            [255, 204, 170],
        ];
        for (i, c) in DEFAULT16.iter().enumerate() {
            palette[16 + i] = [
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                1.0,
            ];
        }
        let palette_buffer = device.new_buffer(
            (256 * std::mem::size_of::<[f32; 4]>()) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );

        let options = metal::CompileOptions::new();
        let library = device.new_library_with_source(SHADER, &options)?;
        let vertex_fn = library.get_function("vmain", None)?;
        let fragment_fn = library.get_function("fmain", None)?;
        let desc = metal::RenderPipelineDescriptor::new();
        desc.set_vertex_function(Some(&vertex_fn));
        desc.set_fragment_function(Some(&fragment_fn));
        let att = desc
            .color_attachments()
            .object_at(0)
            .ok_or("no color attachment slot 0")?;
        att.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        // Blending, because this plane sits OVER the picture: an unused cell
        // and a transparent background both emit alpha 0 and must leave what
        // is underneath alone.
        att.set_blending_enabled(true);
        att.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        att.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        att.set_source_alpha_blend_factor(metal::MTLBlendFactor::SourceAlpha);
        att.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
        let pipeline = device.new_render_pipeline_state(&desc)?;

        Ok(Self {
            cols,
            rows,
            viewport_w,
            viewport_h,
            cells,
            palette,
            palette_buffer,
            palette_dirty: true,
            atlas,
            pipeline,
        })
    }

    pub fn cols(&self) -> u32 {
        self.cols
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    /// The cell grid itself. Cell `(col, row)` is at
    /// `(row * cols + col) * CELL_BYTES`.
    pub fn cells_ptr(&self) -> *mut u8 {
        self.cells.contents() as *mut u8
    }
    pub fn cells_len(&self) -> usize {
        self.cols as usize * self.rows as usize * CELL_BYTES
    }

    pub fn set_rgb(&mut self, index: u8, r: u8, g: u8, b: u8) {
        self.palette[index as usize] =
            [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        self.palette_dirty = true;
    }

    /// Blank every cell — the plane goes invisible again.
    pub fn clear(&mut self) {
        unsafe { std::ptr::write_bytes(self.cells_ptr(), 0, self.cells_len()) };
    }

    pub fn render(&mut self, command_buffer: &metal::CommandBufferRef, target: &metal::TextureRef) {
        if self.palette_dirty {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.palette.as_ptr(),
                    self.palette_buffer.contents() as *mut [f32; 4],
                    self.palette.len(),
                );
            }
            self.palette_dirty = false;
        }
        let uniforms = Uniforms {
            vw: self.viewport_w as f32,
            vh: self.viewport_h as f32,
            cols: self.cols as f32,
            rows: self.rows as f32,
        };
        let pass_desc = metal::RenderPassDescriptor::new();
        let color = pass_desc
            .color_attachments()
            .object_at(0)
            .expect("color attachment slot 0");
        color.set_texture(Some(target));
        // Load, never Clear: this plane composites over whatever drew before it.
        color.set_load_action(metal::MTLLoadAction::Load);
        color.set_store_action(metal::MTLStoreAction::Store);

        let encoder = command_buffer.new_render_command_encoder(pass_desc);
        encoder.set_render_pipeline_state(&self.pipeline);
        let ptr = &uniforms as *const Uniforms as *const std::ffi::c_void;
        encoder.set_fragment_bytes(0, std::mem::size_of::<Uniforms>() as u64, ptr);
        encoder.set_fragment_buffer(1, Some(&self.cells), 0);
        encoder.set_fragment_buffer(2, Some(&self.palette_buffer), 0);
        encoder.set_fragment_texture(0, Some(&self.atlas));
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_divides_the_viewport_into_six_by_eight_cells() {
        let Some(device) = metal::Device::system_default() else {
            return;
        };
        let plane = TextPlane::new(&device, 320, 240).expect("plane");
        assert_eq!((plane.cols(), plane.rows()), (53, 30), "320/6 and 240/8");
        assert_eq!(plane.cells_len(), 53 * 30 * 4);
        // Never zero, however small the viewport.
        let tiny = TextPlane::new(&device, 3, 3).expect("plane");
        assert_eq!((tiny.cols(), tiny.rows()), (1, 1));
    }

    #[test]
    fn a_fresh_plane_is_entirely_unused_cells() {
        // The rule that lets this plane sit over every pane: untouched means
        // invisible, so adding it changes nothing for a demo that ignores it.
        let Some(device) = metal::Device::system_default() else {
            return;
        };
        let plane = TextPlane::new(&device, 320, 240).expect("plane");
        let p = plane.cells_ptr();
        unsafe {
            assert!((0..plane.cells_len()).all(|i| *p.add(i) == 0));
        }
    }

    #[test]
    fn cells_are_writable_and_clear_blanks_them() {
        let Some(device) = metal::Device::system_default() else {
            return;
        };
        let mut plane = TextPlane::new(&device, 320, 240).expect("plane");
        let p = plane.cells_ptr();
        // 'A' white-on-transparent at (2, 1).
        let at = ((1 * plane.cols() + 2) as usize) * CELL_BYTES;
        unsafe {
            *p.add(at) = b'A';
            *p.add(at + 1) = 23;
            *p.add(at + 2) = 0;
            *p.add(at + 3) = FLAG_TRANSPARENT_BG;
            assert_eq!(*p.add(at), b'A');
        }
        plane.clear();
        unsafe { assert_eq!(*p.add(at), 0, "clear must blank every cell") };
    }
}
