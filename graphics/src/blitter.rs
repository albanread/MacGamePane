//! GPU compute-shader "bitblt" between any two [`IndexedPane`] buffer slots:
//! unconditional copy, transparent (colour-keyed, index 0 = skip) copy, a
//! bitwise minterm (AND/OR/XOR) combine with the destination, and a
//! rectangular clear. Ported conceptually from SuperTerminalMetal's
//! `MetalRenderer` blitter compute pipelines (`blitterCopyPipeline`/
//! `blitterTransparentPipeline`/`blitterMintermPipeline`/
//! `blitterClearPipeline`) — MacModula2's `IndexedPane` has no blit concept
//! at all (`docs/DESIGN.md` has the exact citations for both).
//!
//! **Every blit here also updates the destination slot's CPU-side mirror**,
//! not just its GPU texture. Reason: [`IndexedPane::upload`] only pushes
//! whatever's CPU-dirty to the GPU — if a blit wrote *only* to the GPU
//! texture, the next `upload()` call for an unrelated CPU-side draw call on
//! that same slot would silently stomp the blit's result with stale CPU
//! data. Applying the identical operation on both sides costs one extra
//! CPU-side pass over the (typically small) blit rectangle, which is cheap
//! next to actually correct behaviour.

use crate::indexed_pane::IndexedPane;

const KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BlitParams {
    uint src_x, src_y, dst_x, dst_y, w, h, op, value;
};

kernel void blit_copy(texture2d<uint, access::read> src [[texture(0)]],
                       texture2d<uint, access::write> dst [[texture(1)]],
                       constant BlitParams& p [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint v = src.read(uint2(p.src_x + gid.x, p.src_y + gid.y)).r;
    dst.write(uint4(v, 0, 0, 0), uint2(p.dst_x + gid.x, p.dst_y + gid.y));
}

kernel void blit_transparent(texture2d<uint, access::read> src [[texture(0)]],
                              texture2d<uint, access::read_write> dst [[texture(1)]],
                              constant BlitParams& p [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint v = src.read(uint2(p.src_x + gid.x, p.src_y + gid.y)).r;
    if (v == 0u) return;
    dst.write(uint4(v, 0, 0, 0), uint2(p.dst_x + gid.x, p.dst_y + gid.y));
}

kernel void blit_minterm(texture2d<uint, access::read> src [[texture(0)]],
                          texture2d<uint, access::read_write> dst [[texture(1)]],
                          constant BlitParams& p [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint s = src.read(uint2(p.src_x + gid.x, p.src_y + gid.y)).r;
    uint2 dpos = uint2(p.dst_x + gid.x, p.dst_y + gid.y);
    uint d = dst.read(dpos).r;
    uint result;
    if (p.op == 0u) { result = s & d; }
    else if (p.op == 1u) { result = s | d; }
    else if (p.op == 2u) { result = s ^ d; }
    else { result = s; }
    dst.write(uint4(result, 0, 0, 0), dpos);
}

kernel void blit_clear(texture2d<uint, access::write> dst [[texture(0)]],
                        constant BlitParams& p [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    dst.write(uint4(p.value, 0, 0, 0), uint2(p.dst_x + gid.x, p.dst_y + gid.y));
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct BlitParams {
    src_x: u32,
    src_y: u32,
    dst_x: u32,
    dst_y: u32,
    w: u32,
    h: u32,
    op: u32,
    value: u32,
}

/// Bitwise combine with the destination — the classic Amiga-blitter
/// "minterm" idea, scoped down to the three operations actually useful for
/// index-buffer compositing (a full 256-minterm 3-input blitter is out of
/// scope — `docs/DESIGN.md`'s deferred list).
#[derive(Clone, Copy)]
pub enum MintermOp {
    And = 0,
    Or = 1,
    Xor = 2,
}

pub struct Blitter {
    copy_pipeline: metal::ComputePipelineState,
    transparent_pipeline: metal::ComputePipelineState,
    minterm_pipeline: metal::ComputePipelineState,
    clear_pipeline: metal::ComputePipelineState,
}

impl Blitter {
    pub fn new(device: &metal::Device) -> Result<Self, String> {
        let options = metal::CompileOptions::new();
        let library = device.new_library_with_source(KERNELS, &options)?;
        let make = |name: &str| -> Result<metal::ComputePipelineState, String> {
            let f = library.get_function(name, None)?;
            device.new_compute_pipeline_state_with_function(&f)
        };
        Ok(Self {
            copy_pipeline: make("blit_copy")?,
            transparent_pipeline: make("blit_transparent")?,
            minterm_pipeline: make("blit_minterm")?,
            clear_pipeline: make("blit_clear")?,
        })
    }

    /// Unconditional copy of a `w`x`h` rectangle.
    #[allow(clippy::too_many_arguments)]
    pub fn copy(
        &self,
        pane: &mut IndexedPane,
        command_buffer: &metal::CommandBufferRef,
        src_slot: usize,
        dst_slot: usize,
        src_x: u32,
        src_y: u32,
        dst_x: u32,
        dst_y: u32,
        w: u32,
        h: u32,
    ) {
        let params = BlitParams {
            src_x,
            src_y,
            dst_x,
            dst_y,
            w,
            h,
            op: 0,
            value: 0,
        };
        self.dispatch(
            command_buffer,
            &self.copy_pipeline,
            Some(&pane.textures[src_slot]),
            &pane.textures[dst_slot],
            params,
        );
        for row in 0..h {
            for col in 0..w {
                let v =
                    pane.buffers[src_slot][pane.buffer_index_unchecked(src_x + col, src_y + row)];
                let i = pane.buffer_index_unchecked(dst_x + col, dst_y + row);
                pane.buffers[dst_slot][i] = v;
            }
        }
        pane.dirty[dst_slot] = false;
    }

    /// Copy, but index 0 in the source is treated as "leave the destination
    /// pixel alone" — the standard sprite-style transparent blit.
    #[allow(clippy::too_many_arguments)]
    pub fn transparent_copy(
        &self,
        pane: &mut IndexedPane,
        command_buffer: &metal::CommandBufferRef,
        src_slot: usize,
        dst_slot: usize,
        src_x: u32,
        src_y: u32,
        dst_x: u32,
        dst_y: u32,
        w: u32,
        h: u32,
    ) {
        let params = BlitParams {
            src_x,
            src_y,
            dst_x,
            dst_y,
            w,
            h,
            op: 0,
            value: 0,
        };
        self.dispatch(
            command_buffer,
            &self.transparent_pipeline,
            Some(&pane.textures[src_slot]),
            &pane.textures[dst_slot],
            params,
        );
        for row in 0..h {
            for col in 0..w {
                let v =
                    pane.buffers[src_slot][pane.buffer_index_unchecked(src_x + col, src_y + row)];
                if v == 0 {
                    continue;
                }
                let i = pane.buffer_index_unchecked(dst_x + col, dst_y + row);
                pane.buffers[dst_slot][i] = v;
            }
        }
        pane.dirty[dst_slot] = false;
    }

    /// Bitwise-combines `src` into `dst` per [`MintermOp`].
    #[allow(clippy::too_many_arguments)]
    pub fn minterm(
        &self,
        pane: &mut IndexedPane,
        command_buffer: &metal::CommandBufferRef,
        src_slot: usize,
        dst_slot: usize,
        src_x: u32,
        src_y: u32,
        dst_x: u32,
        dst_y: u32,
        w: u32,
        h: u32,
        op: MintermOp,
    ) {
        let params = BlitParams {
            src_x,
            src_y,
            dst_x,
            dst_y,
            w,
            h,
            op: op as u32,
            value: 0,
        };
        self.dispatch(
            command_buffer,
            &self.minterm_pipeline,
            Some(&pane.textures[src_slot]),
            &pane.textures[dst_slot],
            params,
        );
        for row in 0..h {
            for col in 0..w {
                let s =
                    pane.buffers[src_slot][pane.buffer_index_unchecked(src_x + col, src_y + row)];
                let i = pane.buffer_index_unchecked(dst_x + col, dst_y + row);
                let d = pane.buffers[dst_slot][i];
                pane.buffers[dst_slot][i] = match op {
                    MintermOp::And => s & d,
                    MintermOp::Or => s | d,
                    MintermOp::Xor => s ^ d,
                };
            }
        }
        pane.dirty[dst_slot] = false;
    }

    /// Fills a `w`x`h` rectangle of `dst_slot` with `value` (a raw palette
    /// index — pass 0 to clear-to-transparent).
    #[allow(clippy::too_many_arguments)]
    pub fn clear(
        &self,
        pane: &mut IndexedPane,
        command_buffer: &metal::CommandBufferRef,
        dst_slot: usize,
        dst_x: u32,
        dst_y: u32,
        w: u32,
        h: u32,
        value: u8,
    ) {
        let params = BlitParams {
            src_x: 0,
            src_y: 0,
            dst_x,
            dst_y,
            w,
            h,
            op: 0,
            value: value as u32,
        };
        self.dispatch(
            command_buffer,
            &self.clear_pipeline,
            None,
            &pane.textures[dst_slot],
            params,
        );
        for row in 0..h {
            for col in 0..w {
                let i = pane.buffer_index_unchecked(dst_x + col, dst_y + row);
                pane.buffers[dst_slot][i] = value;
            }
        }
        pane.dirty[dst_slot] = false;
    }

    fn dispatch(
        &self,
        command_buffer: &metal::CommandBufferRef,
        pipeline: &metal::ComputePipelineStateRef,
        src: Option<&metal::TextureRef>,
        dst: &metal::TextureRef,
        params: BlitParams,
    ) {
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        match src {
            Some(src) => {
                encoder.set_texture(0, Some(src));
                encoder.set_texture(1, Some(dst));
            }
            None => encoder.set_texture(0, Some(dst)),
        }
        let params_ptr = &params as *const BlitParams as *const std::ffi::c_void;
        encoder.set_bytes(0, std::mem::size_of::<BlitParams>() as u64, params_ptr);
        let threads_per_group = metal::MTLSize::new(16, 16, 1);
        let groups = metal::MTLSize::new(
            (params.w as u64).div_ceil(16),
            (params.h as u64).div_ceil(16),
            1,
        );
        encoder.dispatch_thread_groups(groups, threads_per_group);
        encoder.end_encoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexed_pane::{BACK, FRONT};

    fn setup() -> (metal::Device, metal::CommandQueue, IndexedPane, Blitter) {
        let device = metal::Device::system_default().expect("no Metal device on this machine");
        let queue = device.new_command_queue();
        let pane = IndexedPane::new(&device, 64, 64, 32, 32).unwrap();
        let blitter = Blitter::new(&device).unwrap();
        (device, queue, pane, blitter)
    }

    #[test]
    fn copy_moves_pixels_from_one_slot_to_another_on_the_cpu_mirror() {
        let (_device, queue, mut pane, blitter) = setup();
        pane.set_active(BACK);
        pane.fill_rect(0, 0, 4, 4, 9);
        let cb = queue.new_command_buffer();
        blitter.copy(&mut pane, cb, BACK, FRONT, 0, 0, 10, 10, 4, 4);
        cb.commit();
        cb.wait_until_completed();

        pane.set_active(FRONT);
        assert_eq!(pane.pget(10, 10), 9);
        assert_eq!(pane.pget(13, 13), 9);
        assert_eq!(pane.pget(14, 14), 0);
    }

    #[test]
    fn transparent_copy_skips_index_zero_source_pixels() {
        let (_device, queue, mut pane, blitter) = setup();
        pane.set_active(FRONT);
        pane.fill_rect(20, 20, 4, 4, 5); // pre-existing dest content

        pane.set_active(BACK);
        pane.cls(0); // all-transparent source
        pane.pset(1, 1, 7); // one opaque pixel amid transparency

        let cb = queue.new_command_buffer();
        blitter.transparent_copy(&mut pane, cb, BACK, FRONT, 0, 0, 20, 20, 4, 4);
        cb.commit();
        cb.wait_until_completed();

        pane.set_active(FRONT);
        assert_eq!(
            pane.pget(21, 21),
            7,
            "the one opaque source pixel should land"
        );
        assert_eq!(
            pane.pget(20, 20),
            5,
            "transparent source pixels must not overwrite dest"
        );
    }

    #[test]
    fn minterm_and_masks_the_destination_by_the_source() {
        let (_device, queue, mut pane, blitter) = setup();
        pane.set_active(FRONT);
        pane.fill_rect(0, 0, 2, 2, 0b1111_1111u8.min(255));
        pane.set_active(BACK);
        pane.fill_rect(0, 0, 2, 2, 0b0000_1111);

        let cb = queue.new_command_buffer();
        blitter.minterm(&mut pane, cb, BACK, FRONT, 0, 0, 0, 0, 2, 2, MintermOp::And);
        cb.commit();
        cb.wait_until_completed();

        pane.set_active(FRONT);
        assert_eq!(pane.pget(0, 0), 255 & 0b0000_1111);
    }

    #[test]
    fn clear_fills_the_rectangle_with_the_given_index() {
        let (_device, queue, mut pane, blitter) = setup();
        pane.set_active(FRONT);
        pane.fill_rect(0, 0, 10, 10, 3);

        let cb = queue.new_command_buffer();
        blitter.clear(&mut pane, cb, FRONT, 2, 2, 3, 3, 0);
        cb.commit();
        cb.wait_until_completed();

        assert_eq!(pane.pget(3, 3), 0);
        assert_eq!(
            pane.pget(0, 0),
            3,
            "outside the cleared rect stays untouched"
        );
    }
}
