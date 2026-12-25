//! AruanPSX — an independent PlayStation emulator core.
//!
//! Design:
//! - Frontend-agnostic: no window/audio/input deps. The host calls
//!   [`Emulator::run_frame`], pulls the display with
//!   [`Emulator::framebuffer`] and audio with [`Emulator::take_audio`],
//!   and feeds pad state back with [`Emulator::set_pad`].
//! - Devices advance with the CPU's cycle count; the video model
//!   produces scanline/blanking edges for timers, GPUSTAT and VBlank.
//! - Save-state hooks for the warm-boot snapshot cache (`snapshot.rs`).
//!
//! ## Smart HD Text
//!
//! Call [`Emulator::set_smart_hd_text`] between frames or launch the host
//! with `PSX_SMART_HD_TEXT=1`. The standalone `play_gpu` example also accepts
//! `--smart-hd-text` with `--res=4x`. At 2x and above, the hardware draw stream
//! smooths runs of small paletted glyphs while retaining their original
//! colors and placement. Precomposed captions and video are left alone.
//! This is a heuristic. Short labels may be skipped and rows of similar
//! icons can resemble lettering.

pub mod bus;
pub mod cdrom;
pub mod cpu;
pub mod disc;
pub mod dma;
mod dynarec;
pub mod gpu;
pub mod textures;
pub mod models;
pub mod gte;
pub mod irq;
pub mod iso;
pub mod mdec;
pub mod pbp;
pub mod sio;
pub mod snapshot;
pub mod spu;
pub mod state;
pub mod timers;

use bus::Bus;
use cpu::Cpu;

/// Legacy fixed output size used by older frontends.
pub const FB_W: usize = 640;
pub const FB_H: usize = 480;

/// Buttons bit map (active-low, pad protocol order):
/// 0 SELECT 3 START 4 UP 5 RIGHT 6 DOWN 7 LEFT
/// 8 L2 9 R2 10 L1 11 R1 12 △ 13 ○ 14 ✕ 15 □
#[derive(Default, Clone, Copy)]
pub struct PadInput(pub u16);

pub mod buttons {
    pub const SELECT: u16 = 1 << 0;
    pub const START: u16 = 1 << 3;
    pub const UP: u16 = 1 << 4;
    pub const RIGHT: u16 = 1 << 5;
    pub const DOWN: u16 = 1 << 6;
    pub const LEFT: u16 = 1 << 7;
    pub const L2: u16 = 1 << 8;
    pub const R2: u16 = 1 << 9;
    pub const L1: u16 = 1 << 10;
    pub const R1: u16 = 1 << 11;
    pub const TRIANGLE: u16 = 1 << 12;
    pub const CIRCLE: u16 = 1 << 13;
    pub const CROSS: u16 = 1 << 14;
    pub const SQUARE: u16 = 1 << 15;
}

/// Scanline / blanking model. Positions are tracked in GPU clock
/// cycles derived from the CPU clock by the exact clock ratio.
struct Video {
    frac: u64,
    line_pos: u32,
    line: u32,
    hblank: bool,
    vblank: bool,
    dot_acc: u32,
    field: bool,
}

impl Video {
    fn new() -> Self {
        Self {
            frac: 0,
            line_pos: 0,
            line: 0,
            hblank: false,
            vblank: false,
            dot_acc: 0,
            field: false,
        }
    }
}

/// PS-X EXE scheduled to replace the BIOS shell (fast boot).
struct PendingExe {
    data: Vec<u8>,
}

pub struct Emulator {
    pub cpu: Cpu,
    pub bus: Bus,
    cycles: u64,
    video: Video,
    arcade_fast_cpu: bool,
    frame_done: bool,
    frames: u64,
    cd_line: bool,
    gpu_irq_line: bool,
    fast_exe: Option<PendingExe>,
    dynarec: dynarec::Dynarec,
}

impl Emulator {
    /// `bios` must be a raw 512 KiB dump.
    pub fn new(bios: Vec<u8>) -> Self {
        let mut bus = Bus::new(bios);
        if std::env::var("PSX_SMART_HD_TEXT").as_deref() == Ok("1") {
            bus.gpu.set_smart_hd_text(true);
        }
        Self {
            cpu: Cpu::new(),
            bus,
            cycles: 0,
            video: Video::new(),
            arcade_fast_cpu: false,
            frame_done: false,
            frames: 0,
            cd_line: false,
            gpu_irq_line: false,
            fast_exe: None,
            dynarec: dynarec::Dynarec::default(),
        }
    }

    /// Configure at board boot. The clock domain belongs to the machine,
    /// independent of the CPU registers and video phase restored from a state.
    pub fn enable_arcade_fast_cpu(&mut self) {
        self.arcade_fast_cpu = true;
    }

    /// Enable or disable native ALU translations; unsupported operations
    /// always continue through the reference interpreter.
    pub fn set_dynarec_enabled(&mut self, enabled: bool) {
        self.dynarec.set_enabled(enabled);
    }

    pub fn dynarec_enabled(&self) -> bool {
        self.dynarec.enabled()
    }

    pub fn dynarec_compiled_op_count(&self) -> usize {
        self.dynarec.compiled_op_count()
    }

    /// Set the GPU's internal polygon-render scale (1x, 2x, 4x, or 8x).
    /// Native VRAM reads and texture sampling stay at hardware resolution.
    pub fn set_internal_resolution_scale(&mut self, scale: u8) -> bool {
        self.bus.gpu.set_internal_scale(scale)
    }

    /// Attach/detach a host-GPU renderer. While active, draw commands
    /// are recorded as ops (see `take_gpu_hw_ops`) and the frontend
    /// owns scaled rasterization + scanout.
    pub fn set_hw_render(&mut self, on: bool) {
        self.bus.gpu.set_hw_render(on);
    }

    pub fn hw_render(&self) -> bool {
        self.bus.gpu.hw_render()
    }

    /// Smooth recognized bitmap lettering in the host GPU stream at 2x and above.
    /// Set between frames. Defaults to off unless PSX_SMART_HD_TEXT=1 at startup.
    /// This is a presentation preference and is never part of a savestate.
    pub fn set_smart_hd_text(&mut self, enabled: bool) {
        self.bus.gpu.set_smart_hd_text(enabled);
    }

    /// The requested preference, including while using a native-resolution fallback.
    pub fn smart_hd_text(&self) -> bool {
        self.bus.gpu.smart_hd_text()
    }

    /// Sub-pixel vertex precision (PGXP-style wobble fix) for the
    /// host-GPU op stream — snapped rasterization is unaffected.
    pub fn set_pgxp(&mut self, on: bool) {
        self.bus.gpu.set_pgxp(on);
    }

    /// Drain the recorded hardware-render op stream for this frame.
    pub fn take_gpu_hw_ops(&mut self) -> Vec<gpu::HwOp> {
        self.bus.gpu.take_hw_ops()
    }

    /// Display crop in native VRAM coords (x0, y0, x1, y1).
    pub fn gpu_display_crop(&self) -> (u32, u32, u32, u32) {
        self.bus.gpu.hw_display_crop()
    }

    /// True while the displayed mode reads packed 24bpp VRAM (FMV);
    /// the hardware path can't present that — fall back to CPU output.
    pub fn gpu_display_is_24bpp(&self) -> bool {
        self.bus.gpu.display_24bpp()
    }

    pub fn insert_disc(&mut self, d: disc::Disc) {
        self.bus.cdrom.insert(d);
    }

    /// Boot `exe` instead of the BIOS shell: the BIOS still runs its
    /// full kernel initialisation; when it hands control to the shell
    /// the executable is loaded and started in its place.
    pub fn set_fast_boot_exe(&mut self, exe: Vec<u8>) {
        self.fast_exe = Some(PendingExe { data: exe });
    }

    /// Fast-boot the disc's boot executable (skips the logo/shell).
    pub fn fast_boot_disc(&mut self) -> bool {
        let exe = {
            let Some(d) = self.bus.cdrom.disc_mut() else {
                return false;
            };
            let Some(cnf) = iso::read_file(d, "SYSTEM.CNF") else {
                return false;
            };
            let Some(path) = iso::boot_path(&cnf) else {
                return false;
            };
            let Some(exe) = iso::read_file(d, &path) else {
                return false;
            };
            exe
        };
        self.set_fast_boot_exe(exe);
        true
    }

    fn start_exe(&mut self, exe: &[u8]) -> bool {
        let Some(info) = iso::parse_exe(exe) else {
            return false;
        };
        let data = &exe[info.data_off.min(exe.len())..];
        let n = (info.load_size as usize).min(data.len());
        let base = info.load_addr & 0x1F_FFFF;
        for (i, b) in data[..n].iter().enumerate() {
            self.bus.ram[(base as usize + i) & (bus::RAM_SIZE - 1)] = *b;
        }
        // memfill (bss) region
        let fill_addr = u32::from_le_bytes(exe[0x28..0x2C].try_into().unwrap());
        let fill_size = u32::from_le_bytes(exe[0x2C..0x30].try_into().unwrap());
        for i in 0..fill_size {
            self.bus.ram[((fill_addr + i) & 0x1F_FFFF) as usize] = 0;
        }
        self.cpu.set_reg(28, info.gp);
        if info.stack_addr != 0 {
            let sp = info.stack_addr.wrapping_add(info.stack_size);
            self.cpu.set_reg(29, sp);
            self.cpu.set_reg(30, sp);
        }
        self.cpu.set_pc(info.pc);
        true
    }

    pub fn set_pad(&mut self, input: PadInput) {
        self.bus.sio.set_buttons(input.0);
    }

    pub fn set_pad_port(&mut self, port: usize, input: PadInput) {
        self.bus.sio.set_buttons_port(port, input.0);
    }

    /// Drain the SPU's mixed stereo output (s16 L/R interleaved at
    /// 44.1 kHz).
    pub fn take_audio(&mut self) -> Vec<i16> {
        match self.bus.expansion.as_mut() {
            Some(board) => board.take_audio(),
            None => self.bus.spu.take_audio(),
        }
    }

    /// Bytes received on the debug TTY (SIO1/DUART + BIOS putchar).
    pub fn tty(&self) -> &str {
        &self.bus.tty
    }

    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Video refresh rate of the current display mode.
    pub fn refresh_rate(&self) -> f64 {
        if self.bus.gpu.is_pal() {
            53_222_400.0 / (3406.0 * 314.0)
        } else {
            53_693_175.0 / (3413.0 * 263.0)
        }
    }

    /// Render the current display into `out` (0x00RRGGBB); returns
    /// (width, height).
    pub fn framebuffer(&mut self, out: &mut Vec<u32>) -> (usize, usize) {
        self.bus.gpu.sync_native_vram();
        self.bus.gpu.display_rgb(out)
    }

    /// Run until the next vblank.
    pub fn run_frame(&mut self) -> bool {
        self.frame_done = false;
        if self.bus.expansion.is_some() && !self.dynarec.enabled() {
            while !self.frame_done {
                self.arcade_batch();
            }
        } else if self.dynarec.enabled() {
            while !self.frame_done {
                self.step_inner::<true>();
            }
        } else {
            while !self.frame_done {
                self.step_inner::<false>();
            }
        }
        if let Some(board) = &mut self.bus.expansion {
            board.finish_frame();
            if board.take_reset() {
                self.cpu = Cpu::new();
            }
        }
        true
    }

    /// N-instruction helper for tests.
    pub fn run_cycles(&mut self, n: u64) {
        if self.dynarec.enabled() {
            for _ in 0..n {
                self.step_inner::<true>();
            }
        } else {
            for _ in 0..n {
                self.step_inner::<false>();
            }
        }
    }

    /// One CPU instruction plus device time.
    pub fn step(&mut self) {
        if self.dynarec.enabled() {
            self.step_inner::<true>();
        } else {
            self.step_inner::<false>();
        }
    }

    #[inline(always)]
    fn step_inner<const USE_DYNAREC: bool>(&mut self) {
        self.bus.now = self.cycles;
        if self.fast_exe.is_some() && self.cpu.fetch_pc() == 0x8003_0000 {
            let exe = self.fast_exe.take().unwrap();
            self.start_exe(&exe.data);
        }
        let n = if USE_DYNAREC {
            self.cpu.step_with_dynarec(&mut self.bus, &mut self.dynarec)
        } else {
            self.cpu.step(&mut self.bus)
        };
        if !self.cpu.tty.is_empty() {
            self.bus.tty.push_str(&self.cpu.tty);
            self.cpu.tty.clear();
        }
        self.cycles += n as u64;
        self.advance(n);
    }

    // Bound a burst by the next blanking edge or serial event. Leave
    // DMA and interrupting counters on the instruction-accurate path.
    fn arcade_batch(&mut self) {
        let edge: u32 = if !self.video.hblank { 2560 } else { 3406 };
        let limit = (edge.saturating_sub(self.video.line_pos) / 2)
            .min(self.bus.sio.next_event.saturating_sub(self.cycles).min(256) as u32);
        if limit < 2 || self.bus.dma.busy() || !self.bus.timers.can_batch() {
            self.step_inner::<false>();
            return;
        }
        let mut elapsed = 0;
        self.bus.io_access = false;
        loop {
            self.bus.now = self.cycles;
            let n = self.cpu.step(&mut self.bus);
            elapsed += n;
            self.cycles += u64::from(n);
            self.bus.deferred_ticks += n;
            if elapsed >= limit || self.bus.io_access || !self.cpu.tty.is_empty() {
                self.bus.tty.push_str(&self.cpu.tty);
                self.cpu.tty.clear();
                break;
            }
        }
        if let Some((addr, value)) = self.bus.timing_write.take() {
            let last = std::mem::take(&mut self.bus.deferred_ticks);
            self.video_tick(elapsed - last);
            self.bus.store32(addr, value);
            self.advance(last);
            return;
        }
        self.bus.timers.tick(std::mem::take(&mut self.bus.deferred_ticks));
        self.advance_devices(elapsed);
    }

    fn advance(&mut self, n: u32) {
        self.bus.timers.tick(n);
        self.advance_devices(n);
    }

    fn advance_devices(&mut self, n: u32) {
        let now = self.cycles;
        self.bus.now = now;
        self.video_tick(n);

        let b = &mut self.bus;
        // Arcade boards supply their own storage, controls and sound hardware.
        if b.expansion.is_none() {
            b.cdrom.tick(now);
            if b.cdrom.irq_line && !self.cd_line {
                b.irq.raise(irq::CDROM);
            }
            self.cd_line = b.cdrom.irq_line;

            b.spu.tick(n, &mut b.cdrom.audio);
            if b.spu.pending_irq {
                b.spu.pending_irq = false;
                b.irq.raise(irq::SPU);
            }
        }

        // The on-chip serial shifter also runs with an arcade expansion.
        b.sio.tick(now);
        if b.sio.pending_irq {
            b.sio.pending_irq = false;
            b.irq.raise(irq::PAD);
        }

        if b.gpu.irq1 && !self.gpu_irq_line {
            b.irq.raise(irq::GPU);
        }
        self.gpu_irq_line = b.gpu.irq1;

        if b.dma.pending != 0 {
            self.run_dma();
        }
        let b = &mut self.bus;
        if b.dma.busy() {
            b.dma.tick(now);
        }
        if b.dma.irq_edge {
            b.dma.irq_edge = false;
            b.irq.raise(irq::DMA);
        }

        if b.timers.pending_irq != 0 {
            b.irq.raise(b.timers.pending_irq);
            b.timers.pending_irq = 0;
        }
    }

    fn video_tick(&mut self, n: u32) {
        let pal = self.bus.gpu.is_pal();
        let v = &mut self.video;
        let (g, line_len, lines) = if pal {
            let scaled = v.frac + n as u64 * 11;
            let clocks = (scaled / 7) as u32;
            v.frac = scaled % 7;
            (clocks, 3406, 314)
        } else {
            let scaled = v.frac + n as u64 * 715_909;
            // System 12 has a faster CPU relative to the same scanout.
            // Approximate its budget at 10/7 of the console clock. Keep
            // the timer, DMA and CPU on one timeline, audio on vblank.
            let (clocks, remainder) = if self.arcade_fast_cpu {
                (scaled / 645_120, scaled % 645_120)
            } else {
                (scaled / 451_584, scaled % 451_584)
            };
            let clocks = clocks as u32;
            v.frac = remainder;
            (clocks, 3413, 263)
        };

        // dot clock for timer 0
        let div = self.bus.gpu.dot_divider();
        v.dot_acc += g;
        let dots = match div {
            4 => {
                let dots = v.dot_acc >> 2;
                v.dot_acc &= 3;
                dots
            }
            5 => {
                let dots = v.dot_acc / 5;
                v.dot_acc %= 5;
                dots
            }
            7 => {
                let dots = v.dot_acc / 7;
                v.dot_acc %= 7;
                dots
            }
            8 => {
                let dots = v.dot_acc >> 3;
                v.dot_acc &= 7;
                dots
            }
            10 => {
                let dots = v.dot_acc / 10;
                v.dot_acc %= 10;
                dots
            }
            _ => unreachable!("unsupported GPU dot divider {div}"),
        };
        if dots > 0 {
            self.bus.timers.dots(dots);
        }

        v.line_pos += g;
        // hblank begins after the visible portion of the line
        const HBLANK_START: u32 = 2560;
        if !v.hblank && v.line_pos >= HBLANK_START {
            v.hblank = true;
            self.bus.timers.set_hblank(true);
        }
        while v.line_pos >= line_len {
            v.line_pos -= line_len;
            v.hblank = false;
            self.bus.timers.set_hblank(false);
            v.line += 1;
            if v.line >= lines {
                v.line = 0;
                v.field = !v.field;
            }
            if v.line_pos >= HBLANK_START {
                v.hblank = true;
                self.bus.timers.set_hblank(true);
            }
            let gpu = &mut self.bus.gpu;
            let (mut top, mut bot) = (gpu.v_range.0 as u32, gpu.v_range.1 as u32);
            if bot <= top || bot > lines {
                (top, bot) = if pal {
                    (0x23, 0x23 + 288)
                } else {
                    (0x10, 0x100)
                };
            }
            let in_vb = v.line < top || v.line >= bot;
            gpu.field_odd = gpu.interlaced() && v.field;
            gpu.odd_line = if gpu.interlaced() {
                v.field
            } else {
                v.line & 1 != 0
            };
            if in_vb != v.vblank {
                v.vblank = in_vb;
                gpu.vblank = in_vb;
                self.bus.timers.set_vblank(in_vb);
                if in_vb {
                    self.bus.irq.raise(irq::VBLANK);
                    gpu.age_pending_native();
                    gpu.rotate_precise();
                    self.frame_done = true;
                    self.frames += 1;
                }
            }
        }
    }

    fn run_dma(&mut self) {
        for ch in 0..7 {
            if self.bus.dma.pending & (1 << ch) == 0 {
                continue;
            }
            if let Some(cost) = self.dma_channel(ch) {
                // Some external controllers rearm PIO as soon as the copy
                // finishes. A synthetic busy period would drop the next request.
                let immediate = ch == 5 && self.bus.expansion.as_ref().is_some_and(|b| b.synchronous_dma());
                let at = if immediate { self.cycles } else { self.cycles + cost as u64 };
                self.bus.dma.started(ch, at);
            }
        }
    }

    /// Move one channel's data. Returns the bus time it took, or None
    /// if the device isn't ready yet (channel stays pending).
    fn dma_channel(&mut self, ch: usize) -> Option<u32> {
        let c = self.bus.dma.ch[ch];
        let b = &mut self.bus;
        let step = c.step();
        let ram_mask = b.ram.len() as u32 - 1;
        if c.mode() == dma::Mode::LinkedList {
            if ch != 2 {
                return Some(1);
            }
            let mut a = c.madr & (ram_mask & !3);
            let mut cost = 0u32;
            for _ in 0..0x10_0000 {
                let hdr = u32::from_le_bytes(b.ram[a as usize..a as usize + 4].try_into().unwrap());
                let count = hdr >> 24;
                for i in 0..count {
                    let p = ((a + 4 + i * 4) & (ram_mask & !3)) as usize;
                    let w = u32::from_le_bytes(b.ram[p..p + 4].try_into().unwrap());
                    b.gpu.gp0(w);
                }
                cost += count + 1;
                if hdr & 0x80_0000 != 0 {
                    break;
                }
                a = hdr & (ram_mask & !3);
            }
            b.dma.ch[ch].madr = 0xFF_FFFF;
            return Some(cost);
        }
        let words = b.dma.word_count(ch);

        let mut cost = words;
        if ch == 1 {
            // MDEC-out: the transfer proceeds only while the MDEC has
            // decoded output. A channel enabled with an idle MDEC has no
            // transfer in flight — complete it immediately so software
            // polling CHCR busy sees an idle channel (the game's stream
            // producer gates sector copies on MDEC-out being idle).
            if b.mdec.out_len() == 0 {
                return Some(0);
            }
            if b.mdec.out_len() < words as usize {
                return None;
            }
            // Data moves now, but defer completion until the decoder
            // could have produced the strip. Bus-speed completion lets
            // Galerians refill its buffers before the GPU consumes them.
            cost = b.mdec.out_dma_cycles(words);
        }
        let mut a = c.madr & (ram_mask & !3);
        let rd = |b: &Bus, a: u32| {
            u32::from_le_bytes(b.ram[a as usize..a as usize + 4].try_into().unwrap())
        };
        // Contiguous ROM transfers can go straight into guest memory.
        if ch == 5 && c.to_ram() && step == 4 && words <= (ram_mask + 1 - a) / 4 {
            if let Some(board) = &mut b.expansion {
                let end = a + words * 4;
                board.dma_into(&mut b.ram[a as usize..end as usize]);
                b.dma.ch[ch].madr = end & ram_mask;
                if c.mode() == dma::Mode::Slice {
                    b.dma.ch[ch].bcr &= 0xffff;
                }
                return Some(words);
            }
        }
        for i in 0..words {
            if ch == 6 {
                let v = if i + 1 == words {
                    0xFF_FFFF
                } else {
                    a.wrapping_sub(4) & ram_mask
                };
                b.ram[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
            } else if c.to_ram() {
                let v = match ch {
                    1 => b.mdec.read_data(),
                    2 => b.gpu.read_data(),
                    3 => b.cdrom.dma_read(),
                    4 => b.spu.dma_read(),
                    5 => b.expansion.as_mut().map_or(0, |device| device.dma_read()),
                    _ => 0,
                };
                b.ram[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
            } else {
                let v = rd(b, a);
                match ch {
                    0 => b.mdec.write_cmd(v),
                    2 => b.gpu.gp0(v),
                    4 => b.spu.dma_write(v),
                    _ => {}
                }
            }
            a = a.wrapping_add(step) & (ram_mask & !3);
        }
        b.dma.ch[ch].madr = a;
        if c.mode() == dma::Mode::Slice {
            b.dma.ch[ch].bcr &= 0xFFFF;
        }
        Some(cost)
    }

    // ---- snapshot hooks (see snapshot.rs) ----
    pub fn state(&self) -> snapshot::State {
        snapshot::State::capture(self)
    }
    pub fn restore(&mut self, st: &snapshot::State) {
        snapshot::State::apply(self, st);
    }
}

const STATE_MAGIC: u32 = 0x5653_5241; // "ARSV"
const STATE_VERSION: u32 = 1;

impl Emulator {
    fn bios_tag(&self) -> [u8; 8] {
        use sha2::Digest;
        let h = sha2::Sha256::digest(&self.bus.bios);
        let mut t = [0u8; 8];
        t.copy_from_slice(&h[..8]);
        t
    }

    /// Serialize the whole machine (CPU, RAM, every device, the video
    /// timing model). The disc itself is not included - a state only
    /// restores into an emulator running the same disc and BIOS.
    pub fn save_state(&mut self) -> Vec<u8> {
        let mut w = state::W::new();
        self.cpu.save_state(&mut w);
        self.bus.save_state(&mut w);
        w.u64(self.cycles);
        w.u64(self.frames);
        w.bool(self.frame_done);
        w.bool(self.cd_line);
        w.bool(self.gpu_irq_line);
        w.u64(self.video.frac);
        w.u32(self.video.line_pos);
        w.u32(self.video.line);
        w.bool(self.video.hblank);
        w.bool(self.video.vblank);
        w.u32(self.video.dot_acc);
        w.bool(self.video.field);
        w.bool(self.fast_exe.is_some());
        if let Some(e) = &self.fast_exe {
            w.blob(&e.data);
        }
        let payload = w.0;
        let mut out = Vec::with_capacity(payload.len() + 24);
        out.extend_from_slice(&STATE_MAGIC.to_le_bytes());
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.bios_tag());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&state::checksum(&payload).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Restore a state produced by `save_state`. The container is
    /// validated (magic, version, BIOS, length, checksum) before any
    /// machine state is touched.
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), &'static str> {
        if data.len() < 24 {
            return Err("savestate too short");
        }
        let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        if u32_at(0) != STATE_MAGIC {
            return Err("not an AruanPSX savestate");
        }
        if u32_at(4) != STATE_VERSION {
            return Err("savestate version mismatch");
        }
        if data[8..16] != self.bios_tag() {
            return Err("savestate was made with a different BIOS");
        }
        let (len, csum) = (u32_at(16) as usize, u32_at(20));
        let Some(payload) = data.get(24..24 + len) else {
            return Err("savestate truncated");
        };
        if state::checksum(payload) != csum {
            return Err("savestate corrupt");
        }
        let mut r = state::R::new(payload);
        self.cpu.load_state(&mut r);
        self.bus.load_state(&mut r);
        self.cycles = r.u64();
        self.frames = r.u64();
        self.frame_done = r.bool();
        self.cd_line = r.bool();
        self.gpu_irq_line = r.bool();
        self.video.frac = r.u64();
        self.video.line_pos = r.u32();
        self.video.line = r.u32();
        self.video.hblank = r.bool();
        self.video.vblank = r.bool();
        self.video.dot_acc = r.u32();
        self.video.field = r.bool();
        self.fast_exe = if r.bool() {
            Some(PendingExe { data: r.blob() })
        } else {
            None
        };
        if !r.ok || !r.at_end() {
            return Err("savestate layout mismatch");
        }
        Ok(())
    }
}
