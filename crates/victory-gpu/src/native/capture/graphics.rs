//! A title pipeline's graphics state ([`super::Graphics`]) for a capture: every field, in order.
//! A module of `state` (declared there by path) so that it reaches the private fields; each
//! struct is taken apart without `..`, so a field added to one does not build until it is
//! written here too.

use super::{Graphics, Guess, Input, TargetBlend};
use crate::native::capture::wire::{Bad, Dec, Wire};

impl Wire for TargetBlend {
    fn put(&self, out: &mut Vec<u8>) {
        let TargetBlend { enable, src, dst, op, src_alpha, dst_alpha, op_alpha, mask } = *self;
        enable.put(out);
        [src, dst, op, src_alpha, dst_alpha, op_alpha].put(out);
        mask.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let enable = Wire::get(from)?;
        let [src, dst, op, src_alpha, dst_alpha, op_alpha] = <[u32; 6]>::get(from)?;
        Ok(TargetBlend { enable, src, dst, op, src_alpha, dst_alpha, op_alpha, mask: Wire::get(from)? })
    }
}

impl Wire for Input {
    fn put(&self, out: &mut Vec<u8>) {
        let Input { name, index, format, slot, offset, per_instance } = self;
        name.put(out);
        [*index, *format, *slot, *offset].put(out);
        per_instance.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let name = Wire::get(from)?;
        let [index, format, slot, offset] = <[u32; 4]>::get(from)?;
        Ok(Input { name, index, format, slot, offset, per_instance: Wire::get(from)? })
    }
}

impl Wire for Guess {
    fn put(&self, out: &mut Vec<u8>) {
        let Guess { strides, rect } = self;
        strides.put(out);
        rect.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(Guess { strides: Wire::get(from)?, rect: Wire::get(from)? })
    }
}

impl Wire for Graphics {
    fn put(&self, out: &mut Vec<u8>) {
        let Graphics {
            independent,
            blend,
            fill,
            cull,
            front_ccw,
            bias,
            depth_clip,
            depth_enable,
            depth_write,
            depth_func,
            stencil_enable,
            stencil_masks,
            stencil_faces,
            inputs,
            topology_type,
            rt_formats,
            depth_format,
            samples,
            bound,
            guess,
            rect,
            conservative,
        } = self;
        independent.put(out);
        blend.put(out);
        [*fill, *cull].put(out);
        front_ccw.put(out);
        (bias.0, bias.1, bias.2).put(out);
        [*depth_clip, *depth_enable, *depth_write].put(out);
        depth_func.put(out);
        stencil_enable.put(out);
        (stencil_masks.0, stencil_masks.1).put(out);
        stencil_faces.put(out);
        inputs.put(out);
        topology_type.put(out);
        rt_formats.put(out);
        depth_format.put(out);
        samples.put(out);
        bound.put(out);
        guess.put(out);
        rect.put(out);
        // Last, and read only when present: captures made before the field existed end here.
        conservative.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        let independent = Wire::get(g)?;
        let blend = Wire::get(g)?;
        let [fill, cull] = <[u32; 2]>::get(g)?;
        let front_ccw = Wire::get(g)?;
        let bias = Wire::get(g)?;
        let [depth_clip, depth_enable, depth_write] = <[bool; 3]>::get(g)?;
        Ok(Graphics {
            independent,
            blend,
            fill,
            cull,
            front_ccw,
            bias,
            depth_clip,
            depth_enable,
            depth_write,
            depth_func: Wire::get(g)?,
            stencil_enable: Wire::get(g)?,
            stencil_masks: Wire::get(g)?,
            stencil_faces: Wire::get(g)?,
            inputs: Wire::get(g)?,
            topology_type: Wire::get(g)?,
            rt_formats: Wire::get(g)?,
            depth_format: Wire::get(g)?,
            samples: Wire::get(g)?,
            bound: Wire::get(g)?,
            guess: Wire::get(g)?,
            rect: Wire::get(g)?,
            conservative: if g.bytes.is_empty() { 0 } else { Wire::get(g)? },
        })
    }
}
