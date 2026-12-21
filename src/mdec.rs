//! MDEC — macroblock decoder used for FMV.
//!
//!   0x1F801820 W: command/parameter FIFO   R: data-out FIFO
//!   0x1F801824 W: control                  R: status
//!
//! Commands (bits 29-31):
//!   1 decode: bits 27-28 depth (0=4bpp 1=8bpp 2=24bpp 3=15bpp),
//!     26 signed output, 25 set bit15, 0-15 parameter word count
//!   2 quant tables (bit0: +chroma table) — 16 or 32 words
//!   3 IDCT scale matrix — 32 words (64 signed halfwords)
//!
//! Input is a stream of RLE-coded 8x8 blocks (Cr, Cb, Y1..Y4 per
//! colour macroblock, a single Y block in monochrome modes). Each
//! block goes through dequantization, a separable 8x8 IDCT with the
//! uploaded matrix, then YCbCr→RGB into the output FIFO.

use std::collections::VecDeque;

/// Scan position k → matrix index (standard 8x8 zig-zag order).
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Copy, PartialEq)]
enum State {
    Idle,
    Decode,
    QuantTable,
    ScaleTable,
}

pub struct Mdec {
    state: State,
    /// Remaining parameter words for the current command.
    remaining: u32,
    cmd: u32,
    halfwords: VecDeque<u16>,
    table_buf: Vec<u32>,
    quant_y: [u8; 64],
    quant_c: [u8; 64],
    scale: [i16; 64],
    out: VecDeque<u32>,
    dma_in: bool,
    dma_out: bool,
    /// Block currently being assembled (for status bits 16-18).
    block_idx: u32,
}

impl Mdec {
    pub fn new() -> Self {
        Self {
            state: State::Idle,
            remaining: 0,
            cmd: 0,
            halfwords: VecDeque::new(),
            table_buf: Vec::new(),
            quant_y: [1; 64],
            quant_c: [1; 64],
            scale: [0; 64],
            out: VecDeque::new(),
            dma_in: false,
            dma_out: false,
            block_idx: 4,
        }
    }

    fn depth(&self) -> u32 {
        (self.cmd >> 27) & 3
    }

    pub fn read_stat(&self) -> u32 {
        let mut s = 0u32;
        if self.out.is_empty() {
            s |= 1 << 31;
        }
        // Keep the command busy until decoded output has also been
        // consumed. FF9's strip uploader polls bit 29 to decide whether
        // the next 16-pixel slice belongs to the current movie frame.
        if self.state != State::Idle || !self.out.is_empty() {
            s |= 1 << 29;
        }
        if self.dma_in && self.state != State::Idle {
            s |= 1 << 28;
        }
        if self.dma_out && !self.out.is_empty() {
            s |= 1 << 27;
        }
        s |= ((self.cmd >> 25) & 0xF) << 23;
        s |= (self.block_idx & 7) << 16;
        s |= self.remaining.wrapping_sub(1) & 0xFFFF;
        s
    }

    pub fn write_ctrl(&mut self, v: u32) {
        if v & (1 << 31) != 0 {
            self.state = State::Idle;
            self.remaining = 0;
            self.cmd = 0;
            self.halfwords.clear();
            self.out.clear();
            self.block_idx = 4;
        }
        self.dma_in = v & (1 << 30) != 0;
        self.dma_out = v & (1 << 29) != 0;
    }

    pub fn read_data(&mut self) -> u32 {
        self.out.pop_front().unwrap_or(0)
    }

    pub fn out_len(&self) -> usize {
        self.out.len()
    }

    // Sony PlayStation File Formats, "Decoding Speed", table 1-5.
    // Model sustained throughput. Startup latency and bus contention
    // aren't specified. Assume equal work per 8x8 block for mono.
    fn output_cycles(&self, words: u64) -> u64 {
        const MACROBLOCKS_PER_SECOND: u64 = 9_000;
        // One colour macroblock contains six transforms and 16x16
        // pixels. Six mono blocks each produce 8x8 pixels.
        let words_per_macroblock = match self.depth() {
            0 => 6 * 8 * 8 * 4 / 32,
            1 => 6 * 8 * 8 * 8 / 32,
            2 => 16 * 16 * 24 / 32,
            _ => 16 * 16 * 16 / 32, // 15-bit RGB packed in halfwords
        };
        (words * crate::timers::SYSCLK).div_ceil(MACROBLOCKS_PER_SECOND * words_per_macroblock)
    }

    /// Cost of a single isolated word, rounded up to a CPU cycle.
    pub fn out_cycles_per_word(&self) -> u32 {
        self.output_cycles(1) as u32
    }

    /// Time to drain the next DMA slice. Difference the two FIFO
    /// budgets so splitting a strip doesn't add a rounding error per
    /// slice. The FIFO length already survives save and restore.
    pub(crate) fn out_dma_cycles(&self, words: u32) -> u32 {
        let queued = self.out.len() as u64;
        let cycles = self.output_cycles(queued) - self.output_cycles(queued - u64::from(words));
        u32::try_from(cycles).unwrap_or(u32::MAX)
    }

    pub fn write_cmd(&mut self, v: u32) {
        if self.state != State::Idle && self.remaining > 0 {
            self.param(v);
            return;
        }
        self.cmd = v;
        if std::env::var_os("PSX_MDEC_LOG").is_some() {
            eprintln!("mdec cmd {v:08x} cmd={} depth={} signed={} b15={} words={}",
                v >> 29, (v >> 27) & 3, (v >> 26) & 1, (v >> 25) & 1, v & 0xFFFF);
        }
        match v >> 29 {
            1 => {
                self.state = State::Decode;
                self.remaining = v & 0xFFFF;
                // Keep pending halfwords: the input FIFO is a continuous
                // stream — a block may straddle two decode commands.
            }
            2 => {
                self.state = State::QuantTable;
                self.remaining = if v & 1 != 0 { 32 } else { 16 };
                self.table_buf.clear();
            }
            3 => {
                self.state = State::ScaleTable;
                self.remaining = 32;
                self.table_buf.clear();
            }
            _ => {
                self.state = State::Idle;
                self.remaining = 0;
            }
        }
        if self.remaining == 0 {
            self.state = State::Idle;
        }
    }

    fn param(&mut self, v: u32) {
        self.remaining -= 1;
        match self.state {
            State::Decode => {
                self.halfwords.push_back(v as u16);
                self.halfwords.push_back((v >> 16) as u16);
                self.decode_ready();
            }
            State::QuantTable | State::ScaleTable => self.table_buf.push(v),
            State::Idle => {}
        }
        if self.remaining == 0 {
            match self.state {
                State::QuantTable => {
                    let bytes: Vec<u8> = self
                        .table_buf
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect();
                    self.quant_y.copy_from_slice(&bytes[..64]);
                    if bytes.len() >= 128 {
                        self.quant_c.copy_from_slice(&bytes[64..128]);
                    }
                }
                State::ScaleTable => {
                    for (i, w) in self.table_buf.iter().enumerate() {
                        self.scale[i * 2] = *w as u16 as i16;
                        self.scale[i * 2 + 1] = (*w >> 16) as u16 as i16;
                    }
                }
                _ => {}
            }
            self.state = State::Idle;
        }
    }

    /// Try to pull one RLE block from the input queue. Returns None
    /// when the block isn't complete yet (input left untouched).
    fn take_block(&mut self, quant: &[u8; 64]) -> Option<[i32; 64]> {
        let mut i = 0usize;
        let hw = &self.halfwords;
        while i < hw.len() && hw[i] == 0xFE00 {
            i += 1;
        }
        if i >= hw.len() {
            return None;
        }
        // scan for the end of this block first
        let mut k = 0usize;
        let mut j = i + 1;
        loop {
            if j >= hw.len() {
                return None;
            }
            k += ((hw[j] >> 10) & 0x3F) as usize + 1;
            j += 1;
            if k > 63 {
                break;
            }
        }
        let sext = |n: u16| ((n as i32) << 22) >> 22;
        let mut blk = [0i32; 64];
        let first = hw[i];
        let q = ((first >> 10) & 0x3F) as i32;
        let mut val = sext(first & 0x3FF) * quant[0] as i32;
        let mut k = 0usize;
        let mut p = i + 1;
        loop {
            if q == 0 {
                val = sext(hw[p - 1] & 0x3FF) * 2;
            }
            let v = val.clamp(-0x400, 0x3FF);
            blk[if q > 0 { ZIGZAG[k] } else { k }] = v;
            let n = hw[p];
            p += 1;
            k += ((n >> 10) & 0x3F) as usize + 1;
            if k > 63 {
                break;
            }
            val = (sext(n & 0x3FF) * quant[k] as i32 * q + 4) / 8;
        }
        self.halfwords.drain(..p);
        self.idct(&mut blk);
        Some(blk)
    }

    /// Find the first halfword after a complete RLE block, skipping
    /// input padding. This lets color_block verify a full macroblock
    /// before consuming any input.
    fn block_end(&self, mut pos: usize) -> Option<usize> {
        while pos < self.halfwords.len() && self.halfwords[pos] == 0xFE00 {
            pos += 1;
        }
        if pos >= self.halfwords.len() {
            return None;
        }
        let mut coefficients = 0usize;
        let mut next = pos + 1;
        loop {
            if next >= self.halfwords.len() {
                return None;
            }
            coefficients += ((self.halfwords[next] >> 10) & 0x3F) as usize + 1;
            next += 1;
            if coefficients > 63 {
                return Some(next);
            }
        }
    }

    fn idct(&self, blk: &mut [i32; 64]) {
        let mut tmp = [0i64; 64];
        // rows: tmp = blk · S  (S indexed [z*8 + x])
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0i64;
                for z in 0..8 {
                    sum += blk[y + z * 8] as i64 * self.scale[x + z * 8] as i64;
                }
                tmp[x + y * 8] = sum;
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0i64;
                for z in 0..8 {
                    sum += tmp[y + z * 8] * self.scale[x + z * 8] as i64;
                }
                // each pass scales by 2^-16 (matrix is 2x orthonormal
                // in 1.15 fixed point)
                // the hardware saturates every IDCT output to a signed byte
                blk[x + y * 8] = (((sum + (1 << 31)) >> 32) as i32).clamp(-128, 127);
            }
        }
    }

    fn decode_ready(&mut self) {
        loop {
            let ok = match self.depth() {
                0 | 1 => self.mono_block(),
                _ => self.color_block(),
            };
            if !ok {
                break;
            }
        }
    }

    fn mono_block(&mut self) -> bool {
        let q = self.quant_y;
        let Some(y) = self.take_block(&q) else {
            return false;
        };
        let signed = self.cmd & (1 << 26) != 0;
        let px: Vec<u8> = y
            .iter()
            .map(|&v| {
                let v = v.clamp(-128, 127);
                (if signed { v } else { v + 128 }) as u8
            })
            .collect();
        if self.depth() == 1 {
            for c in px.chunks_exact(4) {
                self.out
                    .push_back(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        } else {
            for c in px.chunks_exact(8) {
                let mut w = 0u32;
                for (i, b) in c.iter().enumerate() {
                    w |= ((*b >> 4) as u32) << (i * 4);
                }
                self.out.push_back(w);
            }
        }
        true
    }

    fn color_block(&mut self) -> bool {
        // need Cr, Cb, Y1..Y4 = 6 complete blocks before emitting;
        // check completeness without copying the input FIFO.
        let mut pos = 0usize;
        for _ in 0..6 {
            pos = match self.block_end(pos) {
                Some(end) => end,
                None => return false,
            };
        }
        let (qy, qc) = (self.quant_y, self.quant_c);
        let mut blocks = Vec::with_capacity(6);
        for b in 0..6 {
            self.block_idx = [4, 5, 0, 1, 2, 3][b];
            match self.take_block(if b < 2 { &qc } else { &qy }) {
                Some(x) => blocks.push(x),
                None => return false,
            }
        }
        let (cr, cb) = (&blocks[0], &blocks[1]);
        let signed = self.cmd & (1 << 26) != 0;
        let bit15 = if self.cmd & (1 << 25) != 0 {
            0x8000u16
        } else {
            0
        };
        let mut rgb = [[0u8; 3]; 256];
        for (bi, yb) in blocks[2..].iter().enumerate() {
            let (bx, by) = ((bi & 1) * 8, (bi >> 1) * 8);
            for y in 0..8 {
                for x in 0..8 {
                    let ci = ((by + y) / 2) * 8 + (bx + x) / 2;
                    let (r_, b_) = (cr[ci] as f32, cb[ci] as f32);
                    let r = 1.402 * r_;
                    let g = -0.3437 * b_ - 0.7143 * r_;
                    let b = 1.772 * b_;
                    let l = yb[y * 8 + x] as f32;
                    let cv = |c: f32| {
                        let v = (l + c).round().clamp(-128.0, 127.0) as i32;
                        (if signed { v } else { v + 128 }) as u8
                    };
                    rgb[(by + y) * 16 + bx + x] = [cv(r), cv(g), cv(b)];
                }
            }
        }
        if self.depth() == 2 {
            let bytes: Vec<u8> = rgb.iter().flatten().copied().collect();
            for c in bytes.chunks_exact(4) {
                self.out
                    .push_back(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        } else {
            let px: Vec<u16> = rgb
                .iter()
                .map(|p| {
                    let c = |v: u8| {
                        ((if signed {
                            (v as i8 as i32 + 128) as u8
                        } else {
                            v
                        }) >> 3) as u16
                    };
                    c(p[0]) | c(p[1]) << 5 | c(p[2]) << 10 | bit15
                })
                .collect();
            for c in px.chunks_exact(2) {
                self.out.push_back(c[0] as u32 | (c[1] as u32) << 16);
            }
        }
        self.block_idx = 4;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::Mdec;

    #[test]
    fn busy_stays_set_until_decoded_output_is_drained() {
        let mut m = Mdec::new();
        // One 15bpp color macroblock: Cr, Cb, Y1..Y4. Each block is a
        // DC coefficient followed by an end-of-block run.
        m.write_cmd(0x3800_0006);
        let block = 0xFC00_0400;
        for _ in 0..6 {
            m.write_cmd(block);
        }

        assert_eq!(m.read_stat() & (1 << 29), 1 << 29);
        assert!(m.out_len() > 0);
        while m.out_len() > 0 {
            m.read_data();
        }
        assert_eq!(m.read_stat() & (1 << 29), 0);
    }

    #[test]
    fn dma_paces_a_vertical_strip_in_all_output_formats() {
        // A 320x240 frame at 30 Hz has 20 strips of 16x240 pixels.
        // One strip takes 15 colour macroblocks or 90 mono transforms.
        let strip_cycles = crate::timers::SYSCLK / (30 * 20);
        for (depth, words) in [(0, 720), (1, 1440), (2, 2880), (3, 1920)] {
            let mut emu = crate::Emulator::new(vec![0; 512 * 1024]);
            emu.bus.mdec.write_ctrl(1 << 29);
            emu.bus.mdec.write_cmd((1 << 29) | (depth << 27) | 90);
            for _ in 0..90 {
                emu.bus.mdec.write_cmd(0xfe00_0400);
            }
            assert_eq!(emu.bus.mdec.out_len(), words);
            assert_eq!(u64::from(emu.bus.mdec.out_dma_cycles(words as u32)), strip_cycles);

            // Split the strip at non-integral cycle boundaries. Verify
            // CHCR stays busy until each scheduled completion.
            emu.bus.dma.write32(0x70, 8 << 4);
            while emu.bus.mdec.out_len() > 0 {
                let count = emu.bus.mdec.out_len().min(32) as u32;
                emu.bus.dma.write32(0x14, count);
                emu.bus.dma.write32(0x18, (1 << 28) | (1 << 24));
                emu.run_dma();
                let end = emu.bus.dma.finishing[1].unwrap();
                assert!(end > emu.cycles);
                emu.bus.dma.tick(end - 1);
                assert_ne!(emu.bus.dma.read32(0x18) & (1 << 24), 0);
                emu.bus.dma.tick(end);
                assert_eq!(emu.bus.dma.read32(0x18) & (1 << 24), 0);
                emu.cycles = end;
            }
            assert_eq!(emu.cycles, strip_cycles, "depth {depth}");
        }
    }

    #[test]
    fn incomplete_color_macroblock_is_not_consumed() {
        let mut m = Mdec::new();
        m.write_cmd(0x3800_0006);
        for _ in 0..5 {
            m.write_cmd(0xFC00_0400);
        }
        assert_eq!(m.halfwords.len(), 10);
        assert_eq!(m.out_len(), 0);
    }
}

impl Mdec {
    pub(crate) fn save_state(&self, w: &mut crate::state::W) {
        w.u8(match self.state {
            State::Idle => 0,
            State::Decode => 1,
            State::QuantTable => 2,
            State::ScaleTable => 3,
        });
        w.u32(self.remaining);
        w.u32(self.cmd);
        w.u32(self.halfwords.len() as u32);
        for &h in &self.halfwords {
            w.u16(h);
        }
        w.u32(self.table_buf.len() as u32);
        w.u32s(&self.table_buf);
        w.raw(&self.quant_y);
        w.raw(&self.quant_c);
        for &s in &self.scale {
            w.i16(s);
        }
        w.u32(self.out.len() as u32);
        for &o in &self.out {
            w.u32(o);
        }
        w.bool(self.dma_in);
        w.bool(self.dma_out);
        w.u32(self.block_idx);
    }

    pub(crate) fn load_state(&mut self, r: &mut crate::state::R) {
        self.state = match r.u8() {
            1 => State::Decode,
            2 => State::QuantTable,
            3 => State::ScaleTable,
            _ => State::Idle,
        };
        self.remaining = r.u32();
        self.cmd = r.u32();
        let n = r.u32() as usize;
        self.halfwords.clear();
        for _ in 0..n.min(1 << 20) {
            let h = r.u16();
            self.halfwords.push_back(h);
        }
        let n = r.u32() as usize;
        self.table_buf.clear();
        for _ in 0..n.min(1 << 10) {
            let v = r.u32();
            self.table_buf.push(v);
        }
        r.raw_into(&mut self.quant_y);
        r.raw_into(&mut self.quant_c);
        for s in &mut self.scale {
            *s = r.i16();
        }
        let n = r.u32() as usize;
        self.out.clear();
        for _ in 0..n.min(1 << 22) {
            let v = r.u32();
            self.out.push_back(v);
        }
        self.dma_in = r.bool();
        self.dma_out = r.bool();
        self.block_idx = r.u32();
    }
}
