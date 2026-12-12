//! Zero-crate system `libz` FFI (zlib-1 + gzip) and RFC 6234 SHA-256 hex digest.

use std::os::raw::{c_char, c_int, c_uchar, c_uint, c_ulong, c_void};

#[repr(C)]
struct ZStream {
    next_in: *const c_uchar,
    avail_in: c_uint,
    total_in: c_ulong,
    next_out: *mut c_uchar,
    avail_out: c_uint,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: *const c_void,
    zfree: *const c_void,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

#[link(name = "z")]
extern "C" {
    fn compressBound(source_len: c_ulong) -> c_ulong;
    fn compress2(
        dest: *mut c_uchar,
        dest_len: *mut c_ulong,
        source: *const c_uchar,
        source_len: c_ulong,
        level: c_int,
    ) -> c_int;
    fn deflateInit2_(
        strm: *mut ZStream,
        level: c_int,
        method: c_int,
        window_bits: c_int,
        mem_level: c_int,
        strategy: c_int,
        version: *const c_char,
        stream_size: c_int,
    ) -> c_int;
    fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
    fn deflateEnd(strm: *mut ZStream) -> c_int;
    fn zlibVersion() -> *const c_char;
}

const Z_OK: c_int = 0;
const Z_STREAM_END: c_int = 1;
const Z_FINISH: c_int = 4;
const Z_DEFLATED: c_int = 8;
const Z_DEFAULT_STRATEGY: c_int = 0;

/// Compress bytes with standard zlib header/trailer (matching `zlib.compress(data, level)`).
pub fn zlib_compress(data: &[u8], level: i32) -> Vec<u8> {
    unsafe {
        let bound = compressBound(data.len() as c_ulong) as usize + 64;
        let mut out = vec![0u8; bound];
        let mut dest_len = bound as c_ulong;
        let rc = compress2(
            out.as_mut_ptr(),
            &mut dest_len,
            if data.is_empty() {
                std::ptr::null()
            } else {
                data.as_ptr()
            },
            data.len() as c_ulong,
            level as c_int,
        );
        assert_eq!(rc, Z_OK, "zlib compress2 failed with code {rc}");
        out.truncate(dest_len as usize);
        out
    }
}

/// Compress bytes as a valid single gzip member (`windowBits = 15 + 16 = 31`),
/// matching Python `gzip.compress(data, compresslevel=level, mtime=0)`.
pub fn gzip_compress(data: &[u8], level: i32) -> Vec<u8> {
    unsafe {
        let mut strm: ZStream = std::mem::zeroed();
        let rc = deflateInit2_(
            &mut strm,
            level as c_int,
            Z_DEFLATED,
            31, // 15 + 16 = gzip wrapper with mtime=0
            8,
            Z_DEFAULT_STRATEGY,
            zlibVersion(),
            std::mem::size_of::<ZStream>() as c_int,
        );
        assert_eq!(rc, Z_OK, "zlib deflateInit2_ failed with code {rc}");
        let bound = compressBound(data.len() as c_ulong) as usize + 128;
        let mut out = vec![0u8; bound];
        strm.next_in = if data.is_empty() {
            std::ptr::null()
        } else {
            data.as_ptr()
        };
        strm.avail_in = data.len() as c_uint;
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len() as c_uint;

        let mut status = deflate(&mut strm, Z_FINISH);
        while status == Z_OK {
            let written = strm.total_out as usize;
            let new_len = out.len() * 2;
            out.resize(new_len, 0);
            strm.next_out = out.as_mut_ptr().add(written);
            strm.avail_out = (new_len - written) as c_uint;
            status = deflate(&mut strm, Z_FINISH);
        }
        let total = strm.total_out as usize;
        deflateEnd(&mut strm);
        assert_eq!(status, Z_STREAM_END, "zlib deflate failed with code {status}");
        out.truncate(total);
        out
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

#[inline]
fn sha256_compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            chunk[i * 4],
            chunk[i * 4 + 1],
            chunk[i * 4 + 2],
            chunk[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha256_compress_shani(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::x86_64::*;

    let mask = _mm_set_epi64x(0x0c0d0e0f08090a0bu64 as i64, 0x0405060700010203u64 as i64);
    let tmp = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr() as *const __m128i), 0xB1);
    let mut efgh = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().add(4) as *const __m128i), 0x1B);
    let mut abef = _mm_alignr_epi8(tmp, efgh, 8);
    let mut cdgh = _mm_blend_epi16(efgh, tmp, 0xF0);

    for chunk in blocks.chunks_exact(64) {
        let abef_save = abef;
        let cdgh_save = cdgh;
        let ptr = chunk.as_ptr();

        let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), mask);
        let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), mask);
        let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), mask);
        let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), mask);

        macro_rules! r4 {
            ($k0:expr, $k1:expr, $k2:expr, $k3:expr, $m:expr) => {{
                let msg = _mm_add_epi32($m, _mm_set_epi32($k3 as i32, $k2 as i32, $k1 as i32, $k0 as i32));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
                let msg = _mm_shuffle_epi32(msg, 0x0E);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);
            }};
        }
        macro_rules! sched {
            ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                $m0 = _mm_sha256msg1_epu32($m0, $m1);
                let t = _mm_alignr_epi8($m3, $m2, 4);
                $m0 = _mm_add_epi32($m0, t);
                $m0 = _mm_sha256msg2_epu32($m0, $m3);
            }};
        }

        // Rounds 0..16
        r4!(0x428a2f98u32, 0x71374491u32, 0xb5c0fbcfu32, 0xe9b5dba5u32, msg0);
        r4!(0x3956c25bu32, 0x59f111f1u32, 0x923f82a4u32, 0xab1c5ed5u32, msg1);
        r4!(0xd807aa98u32, 0x12835b01u32, 0x243185beu32, 0x550c7dc3u32, msg2);
        r4!(0x72be5d74u32, 0x80deb1feu32, 0x9bdc06a7u32, 0xc19bf174u32, msg3);

        // Rounds 16..32
        sched!(msg0, msg1, msg2, msg3);
        r4!(0xe49b69c1u32, 0xefbe4786u32, 0x0fc19dc6u32, 0x240ca1ccu32, msg0);
        sched!(msg1, msg2, msg3, msg0);
        r4!(0x2de92c6fu32, 0x4a7484aau32, 0x5cb0a9dcu32, 0x76f988dau32, msg1);
        sched!(msg2, msg3, msg0, msg1);
        r4!(0x983e5152u32, 0xa831c66du32, 0xb00327c8u32, 0xbf597fc7u32, msg2);
        sched!(msg3, msg0, msg1, msg2);
        r4!(0xc6e00bf3u32, 0xd5a79147u32, 0x06ca6351u32, 0x14292967u32, msg3);

        // Rounds 32..48
        sched!(msg0, msg1, msg2, msg3);
        r4!(0x27b70a85u32, 0x2e1b2138u32, 0x4d2c6dfcu32, 0x53380d13u32, msg0);
        sched!(msg1, msg2, msg3, msg0);
        r4!(0x650a7354u32, 0x766a0abbu32, 0x81c2c92eu32, 0x92722c85u32, msg1);
        sched!(msg2, msg3, msg0, msg1);
        r4!(0xa2bfe8a1u32, 0xa81a664bu32, 0xc24b8b70u32, 0xc76c51a3u32, msg2);
        sched!(msg3, msg0, msg1, msg2);
        r4!(0xd192e819u32, 0xd6990624u32, 0xf40e3585u32, 0x106aa070u32, msg3);

        // Rounds 48..64
        sched!(msg0, msg1, msg2, msg3);
        r4!(0x19a4c116u32, 0x1e376c08u32, 0x2748774cu32, 0x34b0bcb5u32, msg0);
        sched!(msg1, msg2, msg3, msg0);
        r4!(0x391c0cb3u32, 0x4ed8aa4au32, 0x5b9cca4fu32, 0x682e6ff3u32, msg1);
        sched!(msg2, msg3, msg0, msg1);
        r4!(0x748f82eeu32, 0x78a5636fu32, 0x84c87814u32, 0x8cc70208u32, msg2);
        sched!(msg3, msg0, msg1, msg2);
        r4!(0x90befffau32, 0xa4506cebu32, 0xbef9a3f7u32, 0xc67178f2u32, msg3);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
    }

    let t0 = _mm_shuffle_epi32(abef, 0x1B);
    efgh = _mm_shuffle_epi32(cdgh, 0xB1);
    let abcd = _mm_blend_epi16(t0, efgh, 0xF0);
    let efgh_out = _mm_alignr_epi8(efgh, t0, 8);
    _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, abcd);
    _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, efgh_out);
}

#[inline]
fn sha256_compress_blocks(h: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe {
                sha256_compress_shani(h, blocks);
            }
            return;
        }
    }
    for c in blocks.chunks_exact(64) {
        let blk: &[u8; 64] = c.try_into().unwrap();
        sha256_compress(h, blk);
    }
}

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                sha256_compress_blocks(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        let full_len = data.len() & !63;
        if full_len > 0 {
            sha256_compress_blocks(&mut self.h, &data[..full_len]);
            data = &data[full_len..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            sha256_compress_blocks(&mut self.h, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        sha256_compress_blocks(&mut self.h, &blk);

        let mut s = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut s, "{word:08x}");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let big: Vec<u8> = (0..50000usize).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        // Verify hardware SHA-NI matches software fallback bit-for-bit!
        let mut sw = [
            0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
            0x1f83d9ab, 0x5be0cd19,
        ];
        let mut padded = big.clone();
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&((big.len() as u64) * 8).to_be_bytes());
        for c in padded.chunks_exact(64) {
            sha256_compress(&mut sw, c.try_into().unwrap());
        }
        let mut sw_hex = String::new();
        for w in sw {
            use std::fmt::Write;
            let _ = write!(&mut sw_hex, "{w:08x}");
        }
        assert_eq!(sha256_hex(&big), sw_hex);
    }
}

/// Pure-Rust SHA-256 returning lowercase 64-char hex string (matching `hashlib.sha256().hexdigest()`).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

pub fn sha256_hex_parts(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize_hex()
}
