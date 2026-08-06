//! Layer 0: a full-screen Metal fragment-shader background, driven by a
//! user-supplied MSL fragment function `fmain`. Ported conceptually from
//! MacModula2's `ShaderPane.mod` (which compiles the same way — a
//! runtime-compiled MSL library, `Uniforms{time, aspect, params[8]}` bound
//! at buffer index 0 — this is the one piece SuperTerminalMetal's own
//! renderer has no equivalent of at all, confirmed by an Explore agent this
//! session; `docs/DESIGN.md` §1 has the full citation).
//!
//! No vertex buffer: the vertex shader generates a screen-covering triangle
//! from `vertex_id` alone (the standard "big triangle" full-screen-pass
//! trick), so a `ShaderPane` needs nothing besides the fragment source.

use std::time::Instant;

const HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; float2 uv; };
struct Uniforms { float time; float aspect; float p[8]; };

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    float2 pos = positions[vid];
    out.pos = float4(pos, 0.0, 1.0);
    out.uv = float2((pos.x + 1.0) * 0.5, 1.0 - (pos.y + 1.0) * 0.5);
    return out;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Uniforms {
    time: f32,
    aspect: f32,
    params: [f32; 8],
}

pub struct ShaderPane {
    pipeline: metal::RenderPipelineState,
    uniforms: Uniforms,
    start_time: Instant,
}

impl ShaderPane {
    /// Compiles `title`'s window pixel format against `frag_msl` — a
    /// `fragment float4 fmain(VOut in [[stage_in]], constant Uniforms& u
    /// [[buffer(0)]])` body (the type names `VOut`/`Uniforms` come from the
    /// header this function prepends; the caller supplies only `fmain`
    /// itself, matching `ShaderPane.mod`'s own contract).
    pub fn new(device: &metal::Device, frag_msl: &str) -> Result<Self, String> {
        let source = format!("{HEADER}\n{frag_msl}");
        let options = metal::CompileOptions::new();
        let library = device.new_library_with_source(&source, &options)?;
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
            pipeline,
            uniforms: Uniforms {
                time: 0.0,
                aspect: 1.0,
                params: [0.0; 8],
            },
            start_time: Instant::now(),
        })
    }

    /// Sets `u.p[i]` (`i` in 0..8), matching `ShaderPane.mod`'s `SetParam`.
    pub fn set_param(&mut self, i: usize, v: f32) {
        if i < self.uniforms.params.len() {
            self.uniforms.params[i] = v;
        }
    }

    pub fn set_aspect(&mut self, aspect: f32) {
        self.uniforms.aspect = aspect;
    }

    pub fn time(&self) -> f32 {
        self.start_time.elapsed().as_secs_f32()
    }

    /// Clears `target` and draws the full-screen shader pass into it —
    /// always `MTLLoadAction::Clear`, since this is layer 0: whatever it
    /// draws is the base every other layer composites over.
    pub fn render(&mut self, command_buffer: &metal::CommandBufferRef, target: &metal::TextureRef) {
        self.uniforms.time = self.time();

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
        let uniforms_ptr = &self.uniforms as *const Uniforms as *const std::ffi::c_void;
        encoder.set_fragment_bytes(0, std::mem::size_of::<Uniforms>() as u64, uniforms_ptr);
        encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
        encoder.end_encoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trivial_solid_color_shader_compiles_and_renders_one_frame() {
        let Some(device) = metal::Device::system_default() else {
            eprintln!("skipping: no Metal device on this machine");
            return;
        };
        let mut pane = ShaderPane::new(
            &device,
            "fragment float4 fmain(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]]) { return float4(u.p[0], 0.0, 0.0, 1.0); }",
        )
        .expect("trivial shader should compile");
        pane.set_param(0, 0.5);
        assert_eq!(pane.uniforms.params[0], 0.5);

        let desc = metal::TextureDescriptor::new();
        desc.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        desc.set_width(4);
        desc.set_height(4);
        desc.set_usage(metal::MTLTextureUsage::RenderTarget);
        let texture = device.new_texture(&desc);

        let queue = device.new_command_queue();
        let command_buffer = queue.new_command_buffer();
        pane.render(command_buffer, &texture);
        command_buffer.commit();
        command_buffer.wait_until_completed();
    }

    #[test]
    fn a_shader_missing_fmain_fails_to_compile_with_a_clear_error() {
        let Some(device) = metal::Device::system_default() else {
            eprintln!("skipping: no Metal device on this machine");
            return;
        };
        let result = ShaderPane::new(&device, "// no fmain here");
        assert!(result.is_err());
    }
}
