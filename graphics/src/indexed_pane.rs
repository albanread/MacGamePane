//! Layer 1: an 8-bit palette-indexed framebuffer with per-line palettes,
//! an overscan world buffer bigger than the viewport (panned by the
//! compositor), and 8 named buffer slots (front/back/6 asset).
//!
//! Palette math ported exactly from MacModula2's `IndexedPane.mod` (indices
//! 1..15 are per-scanline, 16 colours each; indices 16..255 are global, 240
//! shared; index 0 is always transparent — `docs/DESIGN.md` has the exact
//! line citations). The 8-slot buffer array (front=0, back=1, asset=2..7)
//! is modeled on SuperTerminalMetal's `MetalRenderer`'s `loresTextures[8]`
//! layout — MacModula2's own `IndexedPane` has no multi-buffer concept at
//! all, confirmed by the same research. The overscan world-buffer-bigger-
//! than-viewport, scrolled by the compositor, is new: neither reference has
//! it exactly this way (SuperTerminalMetal uses a `Camera`/tile-culling
//! model instead of one big sampled buffer).
//!
//! CPU-side draw calls (`pset`/`fill_rect`/etc.) write into a plain `Vec<u8>`
//! mirror of the active buffer; [`IndexedPane::upload`] pushes whatever's
//! dirty to the GPU before [`IndexedPane::render`] composites it.

pub const NUM_BUFFERS: usize = 8;
pub const FRONT: usize = 0;
pub const BACK: usize = 1;
/// Transparent — never written to by any draw call's *intent*, but nothing
/// stops a caller from passing it; `Cls(0)` is exactly how a buffer is
/// cleared to "fully see-through."
pub const TRANSPARENT: u8 = 0;

const HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; float2 uv; };
struct Uniforms { float scroll_x; float scroll_y; float viewport_w; float viewport_h; };

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    float2 pos = positions[vid];
    out.pos = float4(pos, 0.0, 1.0);
    out.uv = float2((pos.x + 1.0) * 0.5, 1.0 - (pos.y + 1.0) * 0.5);
    return out;
}

fragment float4 fmain(VOut in [[stage_in]],
                       constant Uniforms& u [[buffer(0)]],
                       texture2d<uint> indexTex [[texture(0)]],
                       constant uchar4* palette [[buffer(1)]]) {
    uint screenX = uint(in.uv.x * u.viewport_w);
    uint screenY = uint(in.uv.y * u.viewport_h);
    uint worldX = uint(int(screenX) + int(u.scroll_x));
    uint worldY = uint(int(screenY) + int(u.scroll_y));
    uint ci = indexTex.read(uint2(worldX, worldY)).r;
    if (ci == 0u) { discard_fragment(); }
    uint k;
    if (ci < 16u) { k = screenY * 16u + ci; } else { k = uint(u.viewport_h) * 16u + (ci - 16u); }
    // The palette is RGBA BYTES, not floats: four bytes an entry instead of
    // sixteen, no conversion when a demo sets a colour, and — the reason it
    // matters — a layout a guest VM can write directly with ordinary byte
    // stores. Normalising here is one divide in the shader.
    return float4(palette[k]) / 255.0;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    scroll_x: f32,
    scroll_y: f32,
    viewport_w: f32,
    viewport_h: f32,
}

pub struct IndexedPane {
    pub(crate) world_width: u32,
    pub(crate) world_height: u32,
    viewport_width: u32,
    viewport_height: u32,
    scroll_x: u32,
    scroll_y: u32,
    active: usize,
    /// CPU-side mirrors, one `world_width * world_height` byte buffer per
    /// slot. `pub(crate)` so `blitter.rs` can update both a blit's CPU
    /// mirror and its GPU texture atomically — see that module's doc
    /// comment for why a blit can't just dispatch a compute kernel alone.
    pub(crate) buffers: Vec<Vec<u8>>,
    pub(crate) textures: Vec<metal::Texture>,
    pub(crate) dirty: Vec<bool>,
    /// `viewport_height * 16` per-line entries, then 240 global entries.
    /// Entry count. The palette itself lives ONLY in `palette_buffer` — see
    /// `set_rgb`.
    palette_len: usize,
    palette_buffer: metal::Buffer,
    pipeline: metal::RenderPipelineState,
}

impl IndexedPane {
    pub fn new(
        device: &metal::Device,
        world_width: u32,
        world_height: u32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Self, String> {
        if world_width < viewport_width || world_height < viewport_height {
            return Err(
                "world size must be >= viewport size (that's the overscan margin)".to_string(),
            );
        }

        let tex_desc = metal::TextureDescriptor::new();
        tex_desc.set_pixel_format(metal::MTLPixelFormat::R8Uint);
        tex_desc.set_width(world_width as u64);
        tex_desc.set_height(world_height as u64);
        // ShaderWrite too, not just ShaderRead: `blitter.rs`'s compute
        // kernels read AND write these same textures directly (a bitblt
        // between two buffer slots), not just the render pipeline's
        // read-only sample in `Self::render`.
        tex_desc
            .set_usage(metal::MTLTextureUsage::ShaderRead | metal::MTLTextureUsage::ShaderWrite);
        let textures: Vec<metal::Texture> = (0..NUM_BUFFERS)
            .map(|_| device.new_texture(&tex_desc))
            .collect();
        let buffers: Vec<Vec<u8>> = (0..NUM_BUFFERS)
            .map(|_| vec![0u8; (world_width * world_height) as usize])
            .collect();

        let palette_len = (viewport_height as usize) * 16 + 240;
        // The palette lives HERE and nowhere else. There is no CPU mirror to
        // upload, because there is nothing to upload FROM: `set_rgb` writes
        // these bytes, and so does a guest through `palette_ptr`. One buffer,
        // one truth, and no way for a per-frame upload to copy a stale copy
        // over a guest's work — which is exactly what a mirror would have done
        // the moment the guest started writing.
        let palette_buffer = device.new_buffer(
            (palette_len * 4) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let p = palette_buffer.contents() as *mut u8;
            for i in 0..palette_len {
                std::ptr::write(p.add(i * 4 + 3), 255); // opaque
                std::ptr::write(p.add(i * 4), 0);
                std::ptr::write(p.add(i * 4 + 1), 0);
                std::ptr::write(p.add(i * 4 + 2), 0);
            }
        }

        let options = metal::CompileOptions::new();
        let library = device.new_library_with_source(HEADER, &options)?;
        let vertex_fn = library.get_function("vmain", None)?;
        let fragment_fn = library.get_function("fmain", None)?;
        let desc = metal::RenderPipelineDescriptor::new();
        desc.set_vertex_function(Some(&vertex_fn));
        desc.set_fragment_function(Some(&fragment_fn));
        desc.color_attachments()
            .object_at(0)
            .ok_or("no color attachment slot 0")?
            .set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        let pipeline = device.new_render_pipeline_state(&desc)?;

        let mut pane = Self {
            world_width,
            world_height,
            viewport_width,
            viewport_height,
            scroll_x: 0,
            scroll_y: 0,
            active: FRONT,
            buffers,
            textures,
            dirty: vec![true; NUM_BUFFERS],
            palette_len,
            palette_buffer,
            pipeline,
        };
        pane.load_default_palette();
        Ok(pane)
    }

    pub fn set_active(&mut self, slot: usize) {
        assert!(slot < NUM_BUFFERS, "buffer slot out of range");
        self.active = slot;
    }

    pub fn swap_buffers(&mut self) {
        self.buffers.swap(FRONT, BACK);
        self.textures.swap(FRONT, BACK);
        self.dirty.swap(FRONT, BACK);
        if self.active == FRONT {
            self.active = BACK;
        } else if self.active == BACK {
            self.active = FRONT;
        }
    }

    /// Pans the world-buffer window the compositor reads from. Clamped so
    /// the viewport never reads outside the world buffer — the "6 asset
    /// buffers ... scrolling smoothly in all directions" ask is this: draw
    /// once into a world-sized buffer, then just move this offset instead
    /// of redrawing.
    pub fn set_scroll(&mut self, x: i64, y: i64) {
        let max_x = (self.world_width - self.viewport_width) as i64;
        let max_y = (self.world_height - self.viewport_height) as i64;
        self.scroll_x = x.clamp(0, max_x) as u32;
        self.scroll_y = y.clamp(0, max_y) as u32;
    }

    pub fn scroll(&self) -> (u32, u32) {
        (self.scroll_x, self.scroll_y)
    }

    // ---- palette ------------------------------------------------------

    /// Global colour, index in 16..=255.
    pub fn set_rgb(&mut self, index: u8, r: u8, g: u8, b: u8) {
        assert!(index >= 16, "index 0..15 are per-line — use set_line_rgb");
        let k = (self.viewport_height as usize) * 16 + (index as usize - 16);
        self.write_palette(k, r, g, b);
    }

    /// Per-scanline colour, index in 1..=15 (0 is always transparent, never
    /// assignable), `line` in `0..viewport_height`.
    pub fn set_line_rgb(&mut self, line: u32, index: u8, r: u8, g: u8, b: u8) {
        assert!(
            (1..16).contains(&index),
            "index 1..15 are per-line — use set_rgb for 16..255"
        );
        assert!(line < self.viewport_height, "line out of range");
        let k = (line as usize) * 16 + index as usize;
        self.write_palette(k, r, g, b);
    }

    /// Store one entry into the shared buffer — the single place the palette
    /// is written from this side.
    fn write_palette(&mut self, k: usize, r: u8, g: u8, b: u8) {
        if k >= self.palette_len {
            return;
        }
        // SAFETY: `k` is bounds-checked against the entry count the buffer was
        // allocated for, and the buffer is shared, CPU-writable memory owned
        // by this pane for its whole life.
        unsafe {
            let p = (self.palette_buffer.contents() as *mut u8).add(k * 4);
            std::ptr::write(p, r);
            std::ptr::write(p.add(1), g);
            std::ptr::write(p.add(2), b);
            std::ptr::write(p.add(3), 255);
        }
    }

    /// The palette buffer itself — GPU-shared RGBA bytes a guest can write
    /// directly, which is what turns per-frame palette work from a command
    /// per entry into a store per byte (the copper-bars case: 240 commands a
    /// frame became none).
    ///
    /// Layout, and it is worth stating exactly because a writer has to
    /// address it: `viewport_height` groups of 16 PER-LINE entries first, so
    /// line `y`'s colour index `i` (1..15) is entry `y * 16 + i`; then the 240
    /// GLOBAL entries, so index `c` (16..255) is entry
    /// `viewport_height * 16 + (c - 16)`. Four bytes each, R G B A, and A
    /// should be 255 — the shader divides all four by 255.
    pub fn palette_ptr(&self) -> *mut u8 {
        self.palette_buffer.contents() as *mut u8
    }

    /// Total palette entries: `viewport_height * 16 + 240`.
    pub fn palette_entries(&self) -> usize {
        self.palette_len
    }

    /// Where the 240 global entries begin, in ENTRIES.
    pub fn palette_global_base(&self) -> usize {
        (self.viewport_height as usize) * 16
    }

    /// A basic, functional starting palette: a 16-step per-line grayscale
    /// ramp (so per-line effects are visible without any setup) and a
    /// simple 240-entry hue wheel for the global colours.
    pub fn load_default_palette(&mut self) {
        for line in 0..self.viewport_height {
            for index in 1u8..16 {
                let v = index as f32 / 15.0;
                self.set_line_rgb(
                    line,
                    index,
                    (v * 255.0) as u8,
                    (v * 255.0) as u8,
                    (v * 255.0) as u8,
                );
            }
        }
        for i in 0u16..240 {
            let hue = i as f32 / 240.0;
            let (r, g, b) = hsv_to_rgb(hue, 1.0, 1.0);
            self.set_rgb(16 + i as u8, r, g, b);
        }
    }

    // ---- pane drawing (world coordinates; index 0 = transparent) -----

    fn buffer_index(&self, x: i64, y: i64) -> Option<usize> {
        if x < 0 || y < 0 || x >= self.world_width as i64 || y >= self.world_height as i64 {
            return None;
        }
        Some((y as usize) * (self.world_width as usize) + (x as usize))
    }

    /// Unchecked version for `blitter.rs`, which validates whole rectangles
    /// against world bounds itself up front rather than per-pixel.
    pub(crate) fn buffer_index_unchecked(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.world_width as usize) + (x as usize)
    }

    pub fn cls(&mut self, index: u8) {
        self.buffers[self.active].fill(index);
        self.dirty[self.active] = true;
    }

    pub fn pset(&mut self, x: i64, y: i64, index: u8) {
        if let Some(i) = self.buffer_index(x, y) {
            self.buffers[self.active][i] = index;
            self.dirty[self.active] = true;
        }
    }

    /// Overwrites the active buffer from a caller slice of palette indices
    /// (row-major, `world_width * world_height` bytes) in one copy — the bulk
    /// path for CPU-generated frames (e.g. a software rasteriser) that would
    /// otherwise cost one `pset` per pixel. Robust to any length: extra bytes
    /// are ignored, and a short slice fills only the prefix (the tail keeps its
    /// previous contents). `upload` then pushes the whole buffer to the GPU.
    pub fn blit(&mut self, data: &[u8]) {
        let buf = &mut self.buffers[self.active];
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        self.dirty[self.active] = true;
    }

    pub fn pget(&self, x: i64, y: i64) -> u8 {
        self.buffer_index(x, y)
            .map(|i| self.buffers[self.active][i])
            .unwrap_or(TRANSPARENT)
    }

    pub fn fill_rect(&mut self, x: i64, y: i64, w: i64, h: i64, index: u8) {
        for row in y..y + h {
            for col in x..x + w {
                self.pset(col, row, index);
            }
        }
    }

    /// Bresenham.
    pub fn line(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, index: u8) {
        let (mut x0, mut y0) = (x0, y0);
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.pset(x0, y0, index);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Midpoint circle, outline only.
    pub fn circle(&mut self, cx: i64, cy: i64, r: i64, index: u8) {
        let mut x = r;
        let mut y = 0;
        let mut err = 0;
        while x >= y {
            for (dx, dy) in [
                (x, y),
                (y, x),
                (-y, x),
                (-x, y),
                (-x, -y),
                (-y, -x),
                (y, -x),
                (x, -y),
            ] {
                self.pset(cx + dx, cy + dy, index);
            }
            y += 1;
            err += 1 + 2 * y;
            if 2 * (err - x) + 1 > 0 {
                x -= 1;
                err += 1 - 2 * x;
            }
        }
    }

    /// Filled disc: circle's midpoint test, drawing horizontal spans instead
    /// of outline points.
    pub fn disc(&mut self, cx: i64, cy: i64, r: i64, index: u8) {
        let mut x = r;
        let mut y = 0;
        let mut err = 0;
        while x >= y {
            self.fill_rect(cx - x, cy + y, 2 * x + 1, 1, index);
            self.fill_rect(cx - x, cy - y, 2 * x + 1, 1, index);
            self.fill_rect(cx - y, cy + x, 2 * y + 1, 1, index);
            self.fill_rect(cx - y, cy - x, 2 * y + 1, 1, index);
            y += 1;
            err += 1 + 2 * y;
            if 2 * (err - x) + 1 > 0 {
                x -= 1;
                err += 1 - 2 * x;
            }
        }
    }

    // ---- GPU upload + composite ----------------------------------------

    /// Pushes whatever CPU-side data (any buffer's pixels, or the palette)
    /// changed since the last call up to the GPU. Call once per frame
    /// before [`Self::render`].
    pub fn upload(&mut self) {
        for slot in 0..NUM_BUFFERS {
            if !self.dirty[slot] {
                continue;
            }
            let region =
                metal::MTLRegion::new_2d(0, 0, self.world_width as u64, self.world_height as u64);
            self.textures[slot].replace_region(
                region,
                0,
                self.buffers[slot].as_ptr() as *const std::ffi::c_void,
                self.world_width as u64,
            );
            self.dirty[slot] = false;
        }
    }

    /// Composites the FRONT buffer (at the current scroll offset) into
    /// `target`. `load_action` is almost always `Load` (so this draws over
    /// whatever `ShaderPane` already put there) — `Clear` only makes sense
    /// if this pane is the bottommost layer in a given frame.
    pub fn render(
        &self,
        command_buffer: &metal::CommandBufferRef,
        target: &metal::TextureRef,
        load_action: metal::MTLLoadAction,
    ) {
        let uniforms = Uniforms {
            scroll_x: self.scroll_x as f32,
            scroll_y: self.scroll_y as f32,
            viewport_w: self.viewport_width as f32,
            viewport_h: self.viewport_height as f32,
        };

        let pass_desc = metal::RenderPassDescriptor::new();
        let color = pass_desc
            .color_attachments()
            .object_at(0)
            .expect("color attachment slot 0");
        color.set_texture(Some(target));
        color.set_load_action(load_action);
        color.set_store_action(metal::MTLStoreAction::Store);

        let encoder = command_buffer.new_render_command_encoder(pass_desc);
        encoder.set_render_pipeline_state(&self.pipeline);
        let uniforms_ptr = &uniforms as *const Uniforms as *const std::ffi::c_void;
        encoder.set_fragment_bytes(0, std::mem::size_of::<Uniforms>() as u64, uniforms_ptr);
        encoder.set_fragment_texture(0, Some(&self.textures[FRONT]));
        encoder.set_fragment_buffer(1, Some(&self.palette_buffer), 0);
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();
    }
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match (i as i64).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    ((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pane() -> IndexedPane {
        let device = metal::Device::system_default().expect("no Metal device on this machine");
        IndexedPane::new(&device, 640, 480, 320, 240).unwrap()
    }

    #[test]
    fn pset_pget_round_trips_within_the_active_buffer() {
        let mut pane = test_pane();
        pane.set_active(BACK);
        pane.pset(10, 20, 7);
        assert_eq!(pane.pget(10, 20), 7);
        pane.set_active(FRONT);
        assert_eq!(
            pane.pget(10, 20),
            TRANSPARENT,
            "FRONT is a separate buffer from BACK"
        );
    }

    #[test]
    fn blit_bulk_copies_indices_and_is_length_safe() {
        let mut pane = test_pane();
        let mut data = vec![0u8; 640 * 480];
        data[0] = 5; // (0,0)
        data[1] = 9; // (1,0)
        pane.blit(&data);
        assert_eq!(pane.pget(0, 0), 5);
        assert_eq!(pane.pget(1, 0), 9);
        // A short slice fills only the prefix; an over-long one is truncated —
        // neither panics.
        pane.blit(&[42]);
        assert_eq!(pane.pget(0, 0), 42);
        pane.blit(&vec![7u8; 640 * 480 + 100]);
        assert_eq!(pane.pget(0, 0), 7);
    }

    #[test]
    fn out_of_bounds_pset_is_a_no_op_not_a_panic() {
        let mut pane = test_pane();
        pane.pset(-1, -1, 5);
        pane.pset(10_000, 10_000, 5);
        assert_eq!(pane.pget(-1, -1), TRANSPARENT);
    }

    #[test]
    fn cls_fills_the_whole_active_buffer() {
        let mut pane = test_pane();
        pane.cls(3);
        assert_eq!(pane.pget(0, 0), 3);
        assert_eq!(pane.pget(639, 479), 3);
    }

    #[test]
    fn fill_rect_covers_exactly_its_rectangle() {
        let mut pane = test_pane();
        pane.fill_rect(10, 10, 5, 5, 9);
        assert_eq!(pane.pget(10, 10), 9);
        assert_eq!(pane.pget(14, 14), 9);
        assert_eq!(pane.pget(15, 15), TRANSPARENT);
        assert_eq!(pane.pget(9, 9), TRANSPARENT);
    }

    #[test]
    fn swap_buffers_exchanges_front_and_back_content() {
        let mut pane = test_pane();
        pane.set_active(FRONT);
        pane.cls(1);
        pane.set_active(BACK);
        pane.cls(2);
        pane.swap_buffers();
        pane.set_active(FRONT);
        assert_eq!(
            pane.pget(0, 0),
            2,
            "old BACK content is now visible as FRONT"
        );
    }

    #[test]
    fn scroll_is_clamped_to_the_overscan_margin() {
        let mut pane = test_pane(); // world 640x480, viewport 320x240
        pane.set_scroll(-100, -100);
        assert_eq!(pane.scroll(), (0, 0));
        pane.set_scroll(10_000, 10_000);
        assert_eq!(pane.scroll(), (320, 240)); // world_size - viewport_size
    }

    #[test]
    fn palette_index_math_matches_the_per_line_vs_global_split() {
        // Reads the SHARED BUFFER, because that is now the only copy: the
        // palette has no CPU mirror to check against, which is precisely what
        // stops an upload ever clobbering a guest's direct writes.
        let mut pane = test_pane();
        let entry = |pane: &IndexedPane, k: usize| -> [u8; 4] {
            // SAFETY: k is within palette_entries, and the buffer is shared
            // CPU-readable memory owned by the pane.
            unsafe {
                let p = pane.palette_ptr().add(k * 4);
                [*p, *p.add(1), *p.add(2), *p.add(3)]
            }
        };

        pane.set_line_rgb(5, 3, 10, 20, 30);
        assert_eq!(entry(&pane, 5 * 16 + 3), [10, 20, 30, 255]);

        pane.set_rgb(200, 40, 50, 60);
        let k_global = pane.palette_global_base() + (200 - 16);
        assert_eq!(entry(&pane, k_global), [40, 50, 60, 255]);
        assert_eq!(
            pane.palette_global_base(),
            (pane.viewport_height as usize) * 16,
            "the globals begin after every line's sixteen"
        );
        assert_eq!(
            pane.palette_entries(),
            (pane.viewport_height as usize) * 16 + 240
        );
    }

    #[test]
    #[should_panic]
    fn set_line_rgb_rejects_index_0_and_global_range() {
        let mut pane = test_pane();
        pane.set_line_rgb(0, 0, 1, 2, 3); // index 0 is never per-line-assignable
    }
}
