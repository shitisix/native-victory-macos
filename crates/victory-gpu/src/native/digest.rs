//! A 128-bit digest of title memory, to tell whether a texture's bytes changed since they were
//! last read: four lanes of folded 64 x 64 -> 128-bit multiplications over 64 bytes at a time
//! (the shape of the 7900 XTX fork's `texture::digest`, made incremental).
//!
//! Not a cryptographic hash, and not to be used as one: each digest is only compared with
//! earlier digests of the same texture's memory (or of its samples), never as a key across
//! textures or kept across runs. blake3 cost 0.44 s of the reading threads' time a second of
//! world under Rosetta; this is plain scalar code (one `mul` and a few xors, adds and rotates a
//! word), which Rosetta translates to `mul`/`umulh` and keeps fast. Nobody makes textures to
//! collide: a change that keeps the digest has a chance of about 2^-64 per comparison.
//!
//! Fed in pieces ([`Digester::update`]) it gives the same digest as fed whole ([`digest`]), so
//! the scanner, which reads a texture 1 MiB at a time, and a submission, which reads it whole,
//! agree on unchanged memory.

/// See the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digest(pub u128);

const K: [u64; 8] = [
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
    0x1d8e_4e27_c47d_124f,
    0xeb44_acca_b455_d165,
    0x9e37_79b9_7f4a_7c15,
    0xc2b2_ae3d_27d4_eb4f,
];

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    p as u64 ^ (p >> 64) as u64
}

#[inline(always)]
fn word(b: &[u8; 64], i: usize) -> u64 {
    u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().expect("8 bytes"))
}

/// The digest of bytes given in any number of pieces.
#[derive(Clone)]
pub struct Digester {
    lanes: [u64; 4],
    /// Bytes of an unfinished block, `held` of them.
    tail: [u8; 64],
    held: usize,
    len: u64,
}

impl Default for Digester {
    fn default() -> Self {
        Digester { lanes: [K[0], K[1], K[2], K[3]], tail: [0; 64], held: 0, len: 0 }
    }
}

impl Digester {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    fn step(lanes: &mut [u64; 4], block: &[u8; 64]) {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(block, 2 * i);
            let b = word(block, 2 * i + 1);
            // What went in is added again: a product with a factor of zero forgets neither the
            // lane nor the block.
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    }

    pub fn update(&mut self, mut bytes: &[u8]) -> &mut Self {
        self.len = self.len.wrapping_add(bytes.len() as u64);
        if self.held > 0 {
            let n = (64 - self.held).min(bytes.len());
            self.tail[self.held..self.held + n].copy_from_slice(&bytes[..n]);
            self.held += n;
            bytes = &bytes[n..];
            if self.held < 64 {
                return self;
            }
            let tail = self.tail;
            Self::step(&mut self.lanes, &tail);
            self.held = 0;
        }
        let (blocks, rest) = bytes.as_chunks::<64>();
        let mut lanes = self.lanes;
        for block in blocks {
            Self::step(&mut lanes, block);
        }
        self.lanes = lanes;
        self.tail[..rest.len()].copy_from_slice(rest);
        self.held = rest.len();
        self
    }

    pub fn finish(&self) -> Digest {
        let mut lanes = self.lanes;
        let mut last = [0u8; 64];
        last[..self.held].copy_from_slice(&self.tail[..self.held]);
        Self::step(&mut lanes, &last);
        let len = self.len;
        let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
        let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
        Digest(u128::from(low) << 64 | u128::from(high))
    }
}

/// The digest of `bytes`.
pub fn digest(bytes: &[u8]) -> Digest {
    Digester::new().update(bytes).finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize) -> Vec<u8> {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect()
    }

    #[test]
    fn every_single_bit_change_changes_the_digest() {
        for n in [1, 7, 63, 64, 65, 200, 4096 + 13] {
            let mut b = bytes(n);
            let d = digest(&b);
            for i in 0..n {
                for bit in 0..8 {
                    b[i] ^= 1 << bit;
                    assert_ne!(digest(&b), d, "{n} bytes, byte {i} bit {bit}");
                    b[i] ^= 1 << bit;
                }
            }
            assert_eq!(digest(&b), d);
        }
        // Zeros: a texture's usual first content, and trailing zeros of another length.
        let zeros = vec![0u8; 1 << 16];
        let d = digest(&zeros);
        for i in [0, 1, 4095, 4096, 65535] {
            let mut z = zeros.clone();
            z[i] = 1;
            assert_ne!(digest(&z), d, "byte {i}");
        }
        assert_ne!(digest(&zeros[..100]), digest(&zeros[..101]));
        assert_ne!(digest(&[]), digest(&[0]));
    }

    #[test]
    fn swapped_words_and_blocks_change_the_digest() {
        let b = bytes(256);
        let mut w = b.clone();
        w[..8].copy_from_slice(&b[8..16]);
        w[8..16].copy_from_slice(&b[..8]);
        assert_ne!(digest(&w), digest(&b));
        let mut blocks = b.clone();
        blocks[..64].copy_from_slice(&b[64..128]);
        blocks[64..128].copy_from_slice(&b[..64]);
        assert_ne!(digest(&blocks), digest(&b));
    }

    /// Fed in pieces of any size it gives the digest of the whole.
    #[test]
    fn pieces_give_the_digest_of_the_whole() {
        let b = bytes(3 * 4096 + 17);
        let whole = digest(&b);
        for piece in [1, 3, 63, 64, 65, 256, 1000, 4096] {
            let mut d = Digester::new();
            for p in b.chunks(piece) {
                d.update(p);
            }
            assert_eq!(d.finish(), whole, "pieces of {piece}");
        }
    }
}
