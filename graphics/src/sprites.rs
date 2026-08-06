//! Layer 2: 16-colour, multi-frame sprites, each with its own palette,
//! composited over the indexed pane with per-instance scale/rotation/alpha.
//! API shape (`define_sprite`/`add_frame`/`place`/`move_to`/`set_scale`/
//! `set_rotation`/`set_alpha`/`set_frame`/`animate`/`hit`) mirrors
//! MacModula2's `IndexedPane.mod`; the GPU-side data layout (one texture +
//! one small palette per sprite *definition*, persisted and only re-touched
//! when actually redefined) mirrors SuperTerminalMetal's `SpriteIndexed`
//! (`docs/DESIGN.md` has both citations).
//!
//! Sprite instance positions are in **world** coordinates (the same space
//! [`crate::indexed_pane::IndexedPane`]'s buffers live in), anchored at the
//! sprite's *center* (not top-left) — a natural pivot for rotation. The quad
//! for each visible instance is transformed entirely on the CPU (scale,
//! rotation, world-to-screen via the pane's current scroll offset, then
//! screen-to-NDC) into 4 vertex positions per draw — simpler to get right
//! than doing the same math in the vertex shader, at the cost of one small
//! draw call per sprite rather than a single instanced draw. Fine for the
//! sprite counts a v1 needs; revisit if a real game needs hundreds at once.

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn { float2 pos; float2 uv; };
struct VOut { float4 pos [[position]]; float2 uv; };
struct Uniforms { float alpha; };

vertex VOut vmain(constant VIn* verts [[buffer(0)]], uint vid [[vertex_id]]) {
    VOut out;
    out.pos = float4(verts[vid].pos, 0.0, 1.0);
    out.uv = verts[vid].uv;
    return out;
}

fragment float4 fmain(VOut in [[stage_in]],
                       constant Uniforms& u [[buffer(0)]],
                       texture2d<uint> indexTex [[texture(0)]],
                       constant float4* palette [[buffer(1)]]) {
    uint2 size = uint2(indexTex.get_width(), indexTex.get_height());
    uint2 texel = uint2(in.uv.x * float(size.x), in.uv.y * float(size.y));
    uint ci = indexTex.read(texel).r;
    if (ci == 0u) { discard_fragment(); }
    float4 c = palette[ci];
    c.a *= u.alpha;
    return c;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FragUniforms {
    alpha: f32,
}

pub struct SpriteDef {
    width: u32,
    height: u32,
    frame_textures: Vec<metal::Texture>,
    palette: [[f32; 4]; 16],
    palette_buffer: metal::Buffer,
    palette_dirty: bool,
}

pub struct SpriteInstance {
    def: usize,
    /// World-space center.
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub rotation_degrees: f64,
    pub alpha: f64,
    pub frame: usize,
    pub visible: bool,
    animate_fps: f64,
    anim_accum_secs: f64,
}

pub struct Sprites {
    device: metal::Device,
    defs: Vec<SpriteDef>,
    instances: Vec<SpriteInstance>,
    pipeline: metal::RenderPipelineState,
}

impl Sprites {
    pub fn new(device: &metal::Device) -> Result<Self, String> {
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
            device: device.clone(),
            defs: Vec::new(),
            instances: Vec::new(),
            pipeline,
        })
    }

    /// Defines sprite `id`'s first frame from `rows`: '/'-separated text
    /// rows, each row a string of hex-digit characters (`0`..`f`, `.` as a
    /// synonym for `0`/transparent) — matches `IndexedPane.mod`'s
    /// `DefineSprite` text format exactly. Returns the numeric handle to
    /// pass to [`Self::place`]/[`Self::add_frame`]/etc. `None` on a
    /// malformed (non-rectangular, or empty) sprite sheet.
    pub fn define_sprite(&mut self, rows: &str) -> Option<usize> {
        let (width, height, pixels) = parse_sprite_rows(rows)?;
        let tex_desc = metal::TextureDescriptor::new();
        tex_desc.set_pixel_format(metal::MTLPixelFormat::R8Uint);
        tex_desc.set_width(width as u64);
        tex_desc.set_height(height as u64);
        tex_desc.set_usage(metal::MTLTextureUsage::ShaderRead);
        let texture = self.device.new_texture(&tex_desc);
        let region = metal::MTLRegion::new_2d(0, 0, width as u64, height as u64);
        texture.replace_region(
            region,
            0,
            pixels.as_ptr() as *const std::ffi::c_void,
            width as u64,
        );

        let palette = [[0.0f32, 0.0, 0.0, 1.0]; 16];
        let palette_buffer = self.device.new_buffer_with_data(
            palette.as_ptr() as *const std::ffi::c_void,
            (16 * std::mem::size_of::<[f32; 4]>()) as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        self.defs.push(SpriteDef {
            width,
            height,
            frame_textures: vec![texture],
            palette,
            palette_buffer,
            palette_dirty: false,
        });
        Some(self.defs.len() - 1)
    }

    /// Appends another frame to `id` (same `rows` format, must match the
    /// first frame's width/height).
    pub fn add_frame(&mut self, id: usize, rows: &str) -> bool {
        let Some(def) = self.defs.get(id) else {
            return false;
        };
        let Some((width, height, pixels)) = parse_sprite_rows(rows) else {
            return false;
        };
        if width != def.width || height != def.height {
            return false;
        }
        let tex_desc = metal::TextureDescriptor::new();
        tex_desc.set_pixel_format(metal::MTLPixelFormat::R8Uint);
        tex_desc.set_width(width as u64);
        tex_desc.set_height(height as u64);
        tex_desc.set_usage(metal::MTLTextureUsage::ShaderRead);
        let texture = self.device.new_texture(&tex_desc);
        let region = metal::MTLRegion::new_2d(0, 0, width as u64, height as u64);
        texture.replace_region(
            region,
            0,
            pixels.as_ptr() as *const std::ffi::c_void,
            width as u64,
        );
        self.defs[id].frame_textures.push(texture);
        true
    }

    pub fn sprite_rgb(&mut self, id: usize, index: u8, r: u8, g: u8, b: u8) {
        if let Some(def) = self.defs.get_mut(id) {
            if (index as usize) < 16 {
                def.palette[index as usize] =
                    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
                def.palette_dirty = true;
            }
        }
    }

    /// Creates a new instance of definition `def`, returning its handle.
    pub fn place(&mut self, def: usize, x: f64, y: f64) -> usize {
        self.instances.push(SpriteInstance {
            def,
            x,
            y,
            scale: 1.0,
            rotation_degrees: 0.0,
            alpha: 1.0,
            frame: 0,
            visible: true,
            animate_fps: 0.0,
            anim_accum_secs: 0.0,
        });
        self.instances.len() - 1
    }

    pub fn move_to(&mut self, inst: usize, x: f64, y: f64) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.x = x;
            i.y = y;
        }
    }

    pub fn set_scale(&mut self, inst: usize, s: f64) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.scale = s;
        }
    }

    pub fn set_rotation(&mut self, inst: usize, degrees: f64) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.rotation_degrees = degrees;
        }
    }

    pub fn set_alpha(&mut self, inst: usize, a: f64) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.alpha = a.clamp(0.0, 1.0);
        }
    }

    pub fn set_frame(&mut self, inst: usize, frame: usize) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.frame = frame;
        }
    }

    /// `fps` > 0 auto-cycles frames on every [`Self::tick`]; `0` stops.
    pub fn animate(&mut self, inst: usize, fps: f64) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.animate_fps = fps;
        }
    }

    pub fn show(&mut self, inst: usize) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.visible = true;
        }
    }

    pub fn hide(&mut self, inst: usize) {
        if let Some(i) = self.instances.get_mut(inst) {
            i.visible = false;
        }
    }

    pub fn sprite_x(&self, inst: usize) -> f64 {
        self.instances.get(inst).map(|i| i.x).unwrap_or(0.0)
    }

    pub fn sprite_y(&self, inst: usize) -> f64 {
        self.instances.get(inst).map(|i| i.y).unwrap_or(0.0)
    }

    /// Advances auto-animating instances by `dt` seconds. Call once per
    /// frame before [`Self::render`].
    pub fn tick(&mut self, dt: f64) {
        for i in &mut self.instances {
            if i.animate_fps <= 0.0 {
                continue;
            }
            let frame_count = self.defs[i.def].frame_textures.len();
            if frame_count <= 1 {
                continue;
            }
            i.anim_accum_secs += dt;
            let frame_period = 1.0 / i.animate_fps;
            while i.anim_accum_secs >= frame_period {
                i.anim_accum_secs -= frame_period;
                i.frame = (i.frame + 1) % frame_count;
            }
        }
    }

    /// Bounding-box overlap between two instances' current (scaled) extents.
    pub fn hit(&self, a: usize, b: usize) -> bool {
        let (Some(ia), Some(ib)) = (self.instances.get(a), self.instances.get(b)) else {
            return false;
        };
        let da = &self.defs[ia.def];
        let db = &self.defs[ib.def];
        let (aw, ah) = (da.width as f64 * ia.scale, da.height as f64 * ia.scale);
        let (bw, bh) = (db.width as f64 * ib.scale, db.height as f64 * ib.scale);
        let (a_min_x, a_max_x) = (ia.x - aw / 2.0, ia.x + aw / 2.0);
        let (a_min_y, a_max_y) = (ia.y - ah / 2.0, ia.y + ah / 2.0);
        let (b_min_x, b_max_x) = (ib.x - bw / 2.0, ib.x + bw / 2.0);
        let (b_min_y, b_max_y) = (ib.y - bh / 2.0, ib.y + bh / 2.0);
        a_min_x < b_max_x && a_max_x > b_min_x && a_min_y < b_max_y && a_max_y > b_min_y
    }

    /// Composites every visible instance over `target`, subtracting
    /// `(scroll_x, scroll_y)` (the pane's current world-scroll offset, so
    /// sprites placed in world coordinates scroll naturally with the
    /// background) and using `(viewport_w, viewport_h)` to map screen pixels
    /// to NDC. Always `MTLLoadAction::Load` — sprites composite over
    /// whatever the indexed pane already drew.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        command_buffer: &metal::CommandBufferRef,
        target: &metal::TextureRef,
        scroll_x: f64,
        scroll_y: f64,
        viewport_w: f64,
        viewport_h: f64,
    ) {
        for def in &mut self.defs {
            if def.palette_dirty {
                let ptr = def.palette_buffer.contents() as *mut [f32; 4];
                unsafe { std::ptr::copy_nonoverlapping(def.palette.as_ptr(), ptr, 16) };
                def.palette_dirty = false;
            }
        }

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

        for instance in &self.instances {
            if !instance.visible {
                continue;
            }
            let def = &self.defs[instance.def];
            let verts = quad_vertices(instance, def, scroll_x, scroll_y, viewport_w, viewport_h);
            let verts_ptr = verts.as_ptr() as *const std::ffi::c_void;
            encoder.set_vertex_bytes(
                0,
                (verts.len() * std::mem::size_of::<Vertex>()) as u64,
                verts_ptr,
            );
            let uniforms = FragUniforms {
                alpha: instance.alpha as f32,
            };
            let uniforms_ptr = &uniforms as *const FragUniforms as *const std::ffi::c_void;
            encoder.set_fragment_bytes(0, std::mem::size_of::<FragUniforms>() as u64, uniforms_ptr);
            let frame = instance.frame.min(def.frame_textures.len() - 1);
            encoder.set_fragment_texture(0, Some(&def.frame_textures[frame]));
            encoder.set_fragment_buffer(1, Some(&def.palette_buffer), 0);
            encoder.draw_primitives(metal::MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        encoder.end_encoding();
    }
}

fn quad_vertices(
    instance: &SpriteInstance,
    def: &SpriteDef,
    scroll_x: f64,
    scroll_y: f64,
    viewport_w: f64,
    viewport_h: f64,
) -> [Vertex; 4] {
    let hw = def.width as f64 * instance.scale / 2.0;
    let hh = def.height as f64 * instance.scale / 2.0;
    let theta = instance.rotation_degrees.to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let screen_cx = instance.x - scroll_x;
    let screen_cy = instance.y - scroll_y;

    // Triangle-strip order: top-left, top-right, bottom-left, bottom-right.
    let corners = [
        (-hw, -hh, 0.0, 0.0),
        (hw, -hh, 1.0, 0.0),
        (-hw, hh, 0.0, 1.0),
        (hw, hh, 1.0, 1.0),
    ];
    corners.map(|(lx, ly, u, v)| {
        let rx = lx * cos_t - ly * sin_t;
        let ry = lx * sin_t + ly * cos_t;
        let screen_x = screen_cx + rx;
        let screen_y = screen_cy + ry;
        let ndc_x = (screen_x / viewport_w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_y / viewport_h) * 2.0;
        Vertex {
            pos: [ndc_x as f32, ndc_y as f32],
            uv: [u, v],
        }
    })
}

/// `rows`: '/'-separated text rows, each row a string of hex digits
/// (`0`-`9`,`a`-`f`, case-insensitive) or `.` (synonym for `0`). All rows
/// must be the same length. Returns `(width, height, pixels)`.
fn parse_sprite_rows(rows: &str) -> Option<(u32, u32, Vec<u8>)> {
    let lines: Vec<&str> = rows.split('/').collect();
    if lines.is_empty() || lines[0].is_empty() {
        return None;
    }
    let width = lines[0].len();
    if lines.iter().any(|l| l.len() != width) {
        return None;
    }
    let mut pixels = Vec::with_capacity(width * lines.len());
    for line in &lines {
        for c in line.chars() {
            let v = if c == '.' { 0 } else { c.to_digit(16)? as u8 };
            pixels.push(v);
        }
    }
    Some((width as u32, lines.len() as u32, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_sprites() -> (metal::Device, Sprites) {
        let device = metal::Device::system_default().expect("no Metal device on this machine");
        let sprites = Sprites::new(&device).unwrap();
        (device, sprites)
    }

    #[test]
    fn parse_sprite_rows_reads_hex_digits_and_dot_as_transparent() {
        let (w, h, px) = parse_sprite_rows("1.2/.3.").unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(px, vec![1, 0, 2, 0, 3, 0]);
    }

    #[test]
    fn parse_sprite_rows_rejects_ragged_rows() {
        assert!(parse_sprite_rows("12/3").is_none());
    }

    #[test]
    fn define_and_place_a_sprite() {
        let (_device, mut sprites) = test_sprites();
        let def = sprites.define_sprite("1./.2").expect("valid 2x2 sprite");
        let inst = sprites.place(def, 100.0, 100.0);
        assert_eq!(sprites.sprite_x(inst), 100.0);
        assert_eq!(sprites.sprite_y(inst), 100.0);
    }

    #[test]
    fn add_frame_rejects_mismatched_size() {
        let (_device, mut sprites) = test_sprites();
        let def = sprites.define_sprite("11/11").expect("valid 2x2 sprite");
        assert!(!sprites.add_frame(def, "111")); // 3x1, not 2x2
        assert!(sprites.add_frame(def, "22/22"));
    }

    #[test]
    fn animate_cycles_frames_over_time() {
        let (_device, mut sprites) = test_sprites();
        let def = sprites.define_sprite("11/11").unwrap();
        sprites.add_frame(def, "22/22");
        let inst = sprites.place(def, 0.0, 0.0);
        sprites.animate(inst, 2.0); // 2 fps -> 0.5s per frame
        assert_eq!(sprites.instances[inst].frame, 0);
        sprites.tick(0.6);
        assert_eq!(sprites.instances[inst].frame, 1);
    }

    #[test]
    fn hit_detects_overlapping_and_separate_instances() {
        let (_device, mut sprites) = test_sprites();
        let def = sprites.define_sprite("1111/1111/1111/1111").unwrap(); // 4x4
        let a = sprites.place(def, 0.0, 0.0);
        let b = sprites.place(def, 2.0, 2.0); // overlaps (4x4 boxes, centers 2 apart)
        let c = sprites.place(def, 100.0, 100.0); // far away
        assert!(sprites.hit(a, b));
        assert!(!sprites.hit(a, c));
    }
}
