//! The direct framebuffer: a palette-indexed screen the HOST writes straight
//! into, with no command protocol, no upload and no copy.
//!
//! `IndexedPane` is retained mode — you send it drawing operations and it keeps
//! a CPU buffer, which it uploads to a texture each present. That is the right
//! shape for sprites and shapes, and the wrong one for full-frame CPU
//! rendering (a plasma, a raycaster, a live Julia set), where every pixel
//! changes every frame and there is nothing small to send. For those, this pane
//! hands out a pointer and gets out of the way.
//!
//! Why it works: Apple Silicon is unified memory, so an `MTLStorageModeShared`
//! buffer's `contents()` is ordinary CPU-writable memory, and a LINEAR texture
//! view over that same buffer (`newTextureWithDescriptor:offset:bytesPerRow:`)
//! is what the shader samples. The bytes the host writes ARE the bytes the GPU
//! reads. Nothing copies them, and no thread owns the write — Metal does not
//! care which thread stores into a shared buffer; what has thread affinity is
//! command encoding and presenting, neither of which happens here.
//!
//! Ported from MACDART's `GpDirectPane` (`macdart/cocoa/gamepane/gp_engine.mm`,
//! designed in its `GAMEPANE_PLAN.md` §6b), which is a working implementation
//! of exactly this. Three things are taken from it rather than re-derived,
//! because each is the kind of detail that is only obvious after it has bitten
//! someone:
//!
//! 1. **The stride is not the width.** `bytesPerRow` for a buffer-backed
//!    texture must be a multiple of the format's linear alignment, so a row
//!    occupies [`DirectPane::stride`] bytes even when only `width` of them are
//!    visible, and a writer addresses `fb[y * stride + x]`. This is why the
//!    stride is a public question and not an internal detail.
//! 2. **Three rotating buffers, and no fence.** The host writes the buffer at
//!    `write`; [`DirectPane::render`] draws that one and then advances the
//!    index. Three-deep means the buffer being written is at least two frames
//!    past the GPU's last read of it, which is what makes tearing a
//!    non-problem without a completion handler. (One is the obvious upgrade if
//!    measurement ever shows a tear; it is not needed to be correct here.)
//! 3. **The palette lives in its own shared buffer** and is sampled by the
//!    fragment shader, so index-to-colour and palette cycling cost nothing per
//!    frame — the same trick `IndexedPane` already uses for its own palette.

/// Rotating write buffers. Three is the number that lets the host write one
/// while the GPU may still be reading the one before it, with a frame of slack
/// left over; see the module note.
const NUM_BUFFERS: usize = 3;

const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
struct U { float w; float h; };
vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };
    VOut o;
    o.pos = float4(p[vid], 0, 1);
    o.uv = float2((p[vid].x + 1) * 0.5, 1.0 - (p[vid].y + 1) * 0.5);
    return o;
}
fragment float4 fmain(VOut in [[stage_in]],
                      constant U& u [[buffer(0)]],
                      texture2d<uint> idx [[texture(0)]],
                      constant float4* pal [[buffer(1)]]) {
    uint x = uint(in.uv.x * u.w), y = uint(in.uv.y * u.h);
    if (x >= uint(u.w)) x = uint(u.w) - 1;
    if (y >= uint(u.h)) y = uint(u.h) - 1;
    return pal[idx.read(uint2(x, y)).r];
}
"#;

#[repr(C)]
struct Uniforms {
    w: f32,
    h: f32,
}

pub struct DirectPane {
    width: u32,
    height: u32,
    /// Bytes per row — rounded up to the device's linear-texture alignment, so
    /// NOT necessarily `width`. Every writer needs this.
    stride: usize,
    buffers: Vec<metal::Buffer>,
    textures: Vec<metal::Texture>,
    /// Which buffer the host is currently writing. Advanced by `render`.
    write: usize,
    palette: Vec<[f32; 4]>,
    palette_buffer: metal::Buffer,
    palette_dirty: bool,
    pipeline: metal::RenderPipelineState,
}

impl DirectPane {
    pub fn new(device: &metal::DeviceRef, width: u32, height: u32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("direct pane needs a non-zero size".to_string());
        }
        // The alignment the device demands for a buffer-backed R8Uint texture.
        // Rounding the row up to it is what makes `newTextureWithDescriptor:
        // offset:bytesPerRow:` legal at all, and it is where the stride comes
        // from.
        let align = device
            .minimum_linear_texture_alignment_for_pixel_format(metal::MTLPixelFormat::R8Uint)
            .max(1) as usize;
        let stride = (width as usize).div_ceil(align) * align;

        let tex_desc = metal::TextureDescriptor::new();
        tex_desc.set_pixel_format(metal::MTLPixelFormat::R8Uint);
        tex_desc.set_width(width as u64);
        tex_desc.set_height(height as u64);
        tex_desc.set_usage(metal::MTLTextureUsage::ShaderRead);
        tex_desc.set_storage_mode(metal::MTLStorageMode::Shared);

        let mut buffers = Vec::with_capacity(NUM_BUFFERS);
        let mut textures = Vec::with_capacity(NUM_BUFFERS);
        for _ in 0..NUM_BUFFERS {
            let buf = device.new_buffer(
                (stride * height as usize) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            // Zero it: a fresh buffer is whatever the allocator had, and a
            // demo's first frame should be a colour, not garbage.
            unsafe {
                std::ptr::write_bytes(buf.contents() as *mut u8, 0, stride * height as usize);
            }
            let tex = buf.new_texture_with_descriptor(&tex_desc, 0, stride as u64);
            buffers.push(buf);
            textures.push(tex);
        }

        let palette = vec![[0.0f32, 0.0, 0.0, 1.0]; 256];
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
        desc.color_attachments()
            .object_at(0)
            .ok_or("no color attachment slot 0")?
            .set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        let pipeline = device.new_render_pipeline_state(&desc)?;

        Ok(Self {
            width,
            height,
            stride,
            buffers,
            textures,
            write: 0,
            palette,
            palette_buffer,
            palette_dirty: true,
            pipeline,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    /// Bytes per row. A writer addresses `fb[y * stride() + x]`.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The buffer the host should write RIGHT NOW. Changes after every
    /// [`render`](Self::render).
    ///
    /// Prefer [`buffer_ptrs`](Self::buffer_ptrs) when the writer is a separate
    /// thread or VM: it cannot observe this rotation at the instant the
    /// renderer performs it, so handing it "the current one" races — it starts
    /// the next frame before the rotation happens and writes the buffer being
    /// displayed. Publish the whole set and let both sides pick by frame count
    /// instead.
    pub fn backbuffer_ptr(&self) -> *mut u8 {
        self.buffers[self.write].contents() as *mut u8
    }

    /// How many buffers rotate.
    pub fn buffer_count(&self) -> usize {
        NUM_BUFFERS
    }

    /// EVERY buffer, in rotation order. `render` draws buffer `n % count` for
    /// the `n`th frame, so a writer that counts its own frames the same way
    /// agrees about which buffer is safe to write with no synchronisation
    /// between them.
    pub fn buffer_ptrs(&self) -> Vec<*mut u8> {
        self.buffers
            .iter()
            .map(|b| b.contents() as *mut u8)
            .collect()
    }

    /// Total writable bytes in the current buffer — `stride * height`, which
    /// is what bounds a length-checked view handed to guest code.
    pub fn buffer_len(&self) -> usize {
        self.stride * self.height as usize
    }

    pub fn set_rgb(&mut self, index: u8, r: u8, g: u8, b: u8) {
        self.palette[index as usize] = [
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            1.0,
        ];
        self.palette_dirty = true;
    }

    /// Draw the buffer the host just wrote, then rotate so the next thing it
    /// writes is a buffer the GPU is not reading.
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
        let drawn = self.write;

        let uniforms = Uniforms {
            w: self.width as f32,
            h: self.height as f32,
        };
        let pass_desc = metal::RenderPassDescriptor::new();
        let color = pass_desc
            .color_attachments()
            .object_at(0)
            .expect("color attachment slot 0");
        color.set_texture(Some(target));
        color.set_load_action(metal::MTLLoadAction::Clear);
        color.set_store_action(metal::MTLStoreAction::Store);
        color.set_clear_color(metal::MTLClearColor::new(0.0, 0.0, 0.0, 1.0));

        let encoder = command_buffer.new_render_command_encoder(pass_desc);
        encoder.set_render_pipeline_state(&self.pipeline);
        let ptr = &uniforms as *const Uniforms as *const std::ffi::c_void;
        encoder.set_fragment_bytes(0, std::mem::size_of::<Uniforms>() as u64, ptr);
        encoder.set_fragment_texture(0, Some(&self.textures[drawn]));
        encoder.set_fragment_buffer(1, Some(&self.palette_buffer), 0);
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();

        self.write = (drawn + 1) % NUM_BUFFERS;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stride rule, which is the whole reason `stride()` is public: it is
    /// the width rounded UP to the device's alignment, never less than the
    /// width, and the buffer is big enough for every row at that stride.
    #[test]
    fn stride_is_the_width_rounded_up_to_the_devices_alignment() {
        let Some(device) = metal::Device::system_default() else {
            return; // no Metal device (CI); nothing to assert
        };
        let align = device
            .minimum_linear_texture_alignment_for_pixel_format(metal::MTLPixelFormat::R8Uint)
            .max(1) as usize;
        // 321 is deliberately awkward — a width that is almost certainly not a
        // multiple of the alignment, which is the case a demo assuming
        // `y * width + x` gets wrong.
        for width in [1u32, 64, 320, 321] {
            let pane = DirectPane::new(&device, width, 8).expect("pane");
            assert!(
                pane.stride() >= width as usize,
                "stride must cover the width"
            );
            assert_eq!(pane.stride() % align, 0, "stride must be aligned");
            assert!(
                pane.stride() < width as usize + align,
                "stride must be the NEXT multiple up, not further"
            );
            assert_eq!(pane.buffer_len(), pane.stride() * 8);
        }
    }

    /// Writes through `backbuffer_ptr` are visible in the buffer — the whole
    /// contract, checked without a GPU in the loop.
    #[test]
    fn the_backbuffer_pointer_is_writable_memory() {
        let Some(device) = metal::Device::system_default() else {
            return;
        };
        let mut pane = DirectPane::new(&device, 16, 4).expect("pane");
        let len = pane.buffer_len();
        let ptr = pane.backbuffer_ptr();
        unsafe {
            for i in 0..len {
                *ptr.add(i) = (i % 256) as u8;
            }
            for i in 0..len {
                assert_eq!(*ptr.add(i), (i % 256) as u8);
            }
        }
        // A fresh pane starts zeroed, so a demo's first frame is a colour.
        let pane2 = DirectPane::new(&device, 16, 4).expect("pane");
        let p2 = pane2.backbuffer_ptr();
        unsafe {
            assert!((0..pane2.buffer_len()).all(|i| *p2.add(i) == 0));
        }
        let _ = &mut pane;
    }
}
