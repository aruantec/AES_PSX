//! Binary savestate codec shared by every device.
//!
//! Little-endian, no padding. `R` never panics on truncated or corrupt
//! input: reads past the end yield zeros and clear `ok`, so loaders can
//! stay straight-line and check `ok` once at the end.

pub struct W(pub Vec<u8>);

impl W {
    pub fn new() -> Self {
        Self(Vec::with_capacity(4 << 20))
    }
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i16(&mut self, v: i16) {
        self.u16(v as u16);
    }
    pub fn i32(&mut self, v: i32) {
        self.u32(v as u32);
    }
    pub fn i64(&mut self, v: i64) {
        self.u64(v as u64);
    }
    pub fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }
    /// Fixed-size data (length known to the loader).
    pub fn raw(&mut self, v: &[u8]) {
        self.0.extend_from_slice(v);
    }
    /// Length-prefixed data.
    pub fn blob(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.raw(v);
    }
    pub fn u16s(&mut self, v: &[u16]) {
        for &x in v {
            self.u16(x);
        }
    }
    pub fn u32s(&mut self, v: &[u32]) {
        for &x in v {
            self.u32(x);
        }
    }
}

pub struct R<'a> {
    b: &'a [u8],
    p: usize,
    pub ok: bool,
}

impl<'a> R<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0, ok: true }
    }
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut o = [0u8; N];
        match self.b.get(self.p..self.p + N) {
            Some(s) => {
                o.copy_from_slice(s);
                self.p += N;
            }
            None => self.ok = false,
        }
        o
    }
    pub fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
    pub fn i16(&mut self) -> i16 {
        self.u16() as i16
    }
    pub fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
    pub fn i64(&mut self) -> i64 {
        self.u64() as i64
    }
    pub fn bool(&mut self) -> bool {
        self.u8() != 0
    }
    pub fn raw_into(&mut self, dst: &mut [u8]) {
        match self.b.get(self.p..self.p + dst.len()) {
            Some(s) => {
                dst.copy_from_slice(s);
                self.p += dst.len();
            }
            None => self.ok = false,
        }
    }
    pub fn blob(&mut self) -> Vec<u8> {
        let n = self.u32() as usize;
        match self.b.get(self.p..self.p.saturating_add(n)) {
            Some(s) if self.ok => {
                self.p += n;
                s.to_vec()
            }
            _ => {
                self.ok = false;
                Vec::new()
            }
        }
    }
    pub fn u16s(&mut self, dst: &mut [u16]) {
        for d in dst {
            *d = self.u16();
        }
    }
    pub fn u32s(&mut self, dst: &mut [u32]) {
        for d in dst {
            *d = self.u32();
        }
    }
    pub fn at_end(&self) -> bool {
        self.p == self.b.len()
    }
}

/// FNV-1a over the payload — catches truncation and bit rot cheaply.
pub fn checksum(b: &[u8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &x in b {
        h ^= x as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_truncation_never_panics() {
        let mut w = W::new();
        w.u8(7);
        w.u32(0xDEAD_BEEF);
        w.i64(-5);
        w.blob(&[1, 2, 3]);
        let mut r = R::new(&w.0);
        assert_eq!(r.u8(), 7);
        assert_eq!(r.u32(), 0xDEAD_BEEF);
        assert_eq!(r.i64(), -5);
        assert_eq!(r.blob(), vec![1, 2, 3]);
        assert!(r.ok && r.at_end());
        let mut r = R::new(&w.0[..6]);
        let _ = (r.u8(), r.u32(), r.i64());
        assert!(!r.ok);
        // Absurd blob length must not allocate or panic.
        let mut r = R::new(&[0xFF, 0xFF, 0xFF, 0xFF, 1]);
        assert!(r.blob().is_empty() && !r.ok);
    }
}
