//! Castagnoli CRC32C (`0x82F63B78` reflected polynomial) for `SHF1` header and payload checks.

const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = build_table();

/// Compute incremental Castagnoli CRC32C over `bytes`, starting from `crc_init` (pass `0` initially).
#[inline]
pub fn crc32c_update(crc_init: u32, bytes: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("sse4.2") {
        // SAFETY: check SSE4.2 and the required folding features below.
        // Each kernel reads full chunks and handles its own tail.
        unsafe {
            if bytes.len() >= 768 && available!("pclmulqdq") {
                if bytes.len() >= 4096
                    && available!("avx512f")
                    && available!("avx512bw")
                    && available!("avx512vl")
                    && available!("vpclmulqdq")
                {
                    return wide_crc(crc_init, bytes);
                }
                return parallel_crc(crc_init, bytes);
            }
            return hardware_crc(crc_init, bytes);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        #[cfg(feature = "std")]
        let crc = std::arch::is_aarch64_feature_detected!("crc");
        #[cfg(not(feature = "std"))]
        let crc = cfg!(target_feature = "crc");
        if crc {
            // SAFETY: CRC extension checked and loads use complete arrays.
            return unsafe { arm_crc(crc_init, bytes) };
        }
    }
    scalar_crc(crc_init, bytes)
}

fn scalar_crc(crc_init: u32, bytes: &[u8]) -> u32 {
    let mut crc = !crc_init;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Compute Castagnoli CRC32C over `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_update(0, bytes)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
use core::arch::x86_64::*;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse4.2")]
fn hardware_crc(init: u32, bytes: &[u8]) -> u32 {
    let mut crc = u64::from(!init);
    let (words, tail) = bytes.as_chunks::<8>();
    for &word in words {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(word));
    }
    let mut crc = crc as u32;
    for &b in tail {
        crc = _mm_crc32_u8(crc, b);
    }
    !crc
}

// The final CRC instruction reduces the 64-bit product and shifts by eight
// bytes. Precompute the remaining zero-byte shifts of the reflected unit.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const fn shift_factor(distance: usize) -> i64 {
    let mut v = 1u32;
    let mut i = 8;
    while i < distance {
        v = (v >> 8) ^ CRC32C_TABLE[(v & 255) as usize];
        i += 1;
    }
    v as i64
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse4.2,pclmulqdq")]
fn parallel_crc(init: u32, bytes: &[u8]) -> u32 {
    const A: i64 = shift_factor(512);
    const B: i64 = shift_factor(256);
    let mut a = u64::from(!init);
    let (groups, tail) = bytes.as_chunks::<768>();
    for group in groups {
        let (words, _) = group.as_chunks::<8>();
        let (mut b, mut c) = (0, 0);
        for i in 0..32 {
            a = _mm_crc32_u64(a, u64::from_le_bytes(words[i]));
            b = _mm_crc32_u64(b, u64::from_le_bytes(words[i + 32]));
            c = _mm_crc32_u64(c, u64::from_le_bytes(words[i + 64]));
        }
        let x = _mm_clmulepi64_si128::<0>(_mm_cvtsi64_si128(a as i64), _mm_cvtsi64_si128(A));
        let y = _mm_clmulepi64_si128::<0>(_mm_cvtsi64_si128(b as i64), _mm_cvtsi64_si128(B));
        a = c ^ _mm_crc32_u64(0, _mm_cvtsi128_si64(_mm_xor_si128(x, y)) as u64);
    }
    hardware_crc(!(a as u32), tail)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "crc")]
fn arm_crc(init: u32, bytes: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd};
    let (words, tail) = bytes.as_chunks::<8>();
    let mut crc = !init;
    for &word in words {
        crc = __crc32cd(crc, u64::from_le_bytes(word));
    }
    for &b in tail {
        crc = __crc32cb(crc, b);
    }
    !crc
}

// Fold sixteen independent 128-bit lanes forward by 256 bytes per iteration.
// Reducing the low product as a 16-byte block already shifts it eight bytes
// farther than the high word, hence the two different reflected factors.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,vpclmulqdq,sse4.2")]
fn wide_crc(init: u32, bytes: &[u8]) -> u32 {
    const LO: i64 = shift_factor(256 + 8);
    const HI: i64 = shift_factor(256);
    let (groups, tail) = bytes.as_chunks::<256>();
    let (first, rest) = groups.split_first().expect("at least one CRC block");
    let factors = _mm512_set_epi64(HI, LO, HI, LO, HI, LO, HI, LO);
    let mut state = [_mm512_setzero_si512(); 4];
    // SAFETY: dispatch checks all features. Each load/store spans one complete
    // 64-byte chunk of a 256-byte array, without alignment requirements.
    let mut last = [0u8; 256];
    unsafe {
        for (v, chunk) in state.iter_mut().zip(first.as_chunks::<64>().0) {
            *v = _mm512_loadu_si512(chunk.as_ptr().cast());
        }
        state[0] = _mm512_xor_si512(state[0], _mm512_maskz_set1_epi32(1, !init as i32));
        for group in rest {
            for (v, chunk) in state.iter_mut().zip(group.as_chunks::<64>().0) {
                let lo = _mm512_clmulepi64_epi128::<0>(*v, factors);
                let hi = _mm512_clmulepi64_epi128::<0x11>(*v, factors);
                *v = _mm512_ternarylogic_epi64::<0x96>(
                    lo,
                    hi,
                    _mm512_loadu_si512(chunk.as_ptr().cast()),
                );
            }
        }
        for (v, chunk) in state.into_iter().zip(last.as_chunks_mut::<64>().0) {
            _mm512_storeu_si512(chunk.as_mut_ptr().cast(), v);
        }
    }
    hardware_crc(hardware_crc(u32::MAX, &last), tail)
}

#[test]
fn simd_parity_crc_unaligned_and_incremental() {
    let data: alloc::vec::Vec<_> = (0..10000).map(|i| ((i * 71) ^ (i >> 3)) as u8).collect();
    assert_eq!(crc32c(b"123456789"), 0xe3069283);
    for n in (0..35).chain([255, 767, 768, 769, 1536, 2051, 4095, 4096, 4097, 8192, 9993]) {
        let s = &data[3..3 + n];
        let reference = scalar_crc(123, s);
        assert_eq!(reference, crc32c_update(123, s), "length {n}");
        assert_eq!(
            reference,
            crc32c_update(crc32c_update(123, &s[..n / 2]), &s[n / 2..])
        );
    }
}
