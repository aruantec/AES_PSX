//! Replay the ps1-tests `gte-fuzz` reference log (captured on real
//! hardware) through the Gte register/command interface. Each test
//! writes all 64 registers, executes one command word, then compares
//! every register read-back against hardware.

use aruanpsx::gte::Gte;

const LOG: &str = include_str!("gte_fuzz_ref.log");

fn parse_hex(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

#[test]
fn gte_fuzz_reference_log() {
    let mut failures = Vec::new();
    let mut test_no = 0usize;
    let mut inputs = [0u32; 64];
    let mut label = String::new();
    let mut read_idx = 0usize;
    let mut cmd = 0u32;

    let run = |inputs: &[u32; 64], label: &str, cmd: u32, no_cmd: bool,
               expected: &[u32; 64], test_no: usize,
               failures: &mut Vec<String>| {
        let mut g = Gte::new();
        for r in 0..32 {
            g.write_data(r as u8, inputs[r]);
        }
        for r in 0..32 {
            g.write_ctrl(r as u8, inputs[32 + r]);
        }
        if !no_cmd {
            g.command(cmd);
        }
        if std::env::var("GTE_DBG").ok().and_then(|s| s.parse::<usize>().ok()) == Some(test_no) {
            let d: Vec<u32> = (0..32).map(|r| g.read_data(r)).collect();
            let c: Vec<u32> = (0..32).map(|r| g.read_ctrl(r)).collect();
            eprintln!("GOT d={d:08x?}\nGOT c={c:08x?}");
        }
        let mut diffs = Vec::new();
        for r in 0..32 {
            let got = g.read_data(r as u8);
            if got != expected[r] {
                diffs.push(format!("  r[{r}]: got {got:08x} want {:08x}", expected[r]));
            }
        }
        for r in 0..32 {
            let got = g.read_ctrl(r as u8);
            if got != expected[32 + r] {
                diffs.push(format!("  r[{}]: got {got:08x} want {:08x}", 32 + r, expected[32 + r]));
            }
        }
        if !diffs.is_empty() {
            failures.push(format!("test {test_no} {label}\n{}", diffs.join("\n")));
        }
    };

    let mut expected = [0u32; 64];
    let mut have_expected = false;
    let mut no_cmd = false;
    for line in LOG.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("-------------- GTE 0x") {
            if have_expected {
                run(&inputs, &label, cmd, no_cmd, &expected, test_no, &mut failures);
                have_expected = false;
            }
            // Section header — cmd=0x40 means pure write/read test
            let n = u32::from_str_radix(&rest[..2], 16).unwrap();
            no_cmd = n > 0x3F;
            continue;
        }
        if let Some(rest) = line.strip_prefix("Test ") {
            if have_expected {
                run(&inputs, &label, cmd, no_cmd, &expected, test_no, &mut failures);
            }
            test_no = rest.parse().unwrap();
            read_idx = 0;
            have_expected = false;
        } else if let Some(rest) = line.strip_prefix("> r[") {
            let (idx, val) = rest.split_once("] = ").unwrap();
            inputs[idx.parse::<usize>().unwrap()] = parse_hex(val);
        } else if line.starts_with("GTE 0x") && !line.starts_with("GTE 0x00") || line.contains("GTE 0x00") {
            if line.starts_with("GTE 0x") && line.contains('(') {
                label = line.to_string();
                let p = line.split_once('(').unwrap().1.trim_end_matches(')');
                let mut sf = 0u32; let mut lm = 0u32; let mut tx = 0u32; let mut vx = 0u32; let mut mx = 0u32;
                for kv in p.split(',') {
                    let (k, v) = kv.trim().split_once('=').unwrap();
                    let v: u32 = v.parse().unwrap();
                    match k {
                        "sf" => sf = v, "lm" => lm = v, "tx" => tx = v,
                        "vx" => vx = v, "mx" => mx = v, _ => {}
                    }
                }
                let op: u32 = line[4..8].trim().strip_prefix("0x")
                    .map(|s| u32::from_str_radix(s, 16).unwrap()).unwrap();
                cmd = 0x4a00_0000 | op | (sf << 19) | (lm << 10)
                    | (tx << 13) | (vx << 15) | (mx << 17);
            }
        } else if let Some(rest) = line.strip_prefix("< r[") {
            let (idx, val) = rest.split_once("] = ").unwrap();
            expected[idx.parse::<usize>().unwrap()] = parse_hex(val);
            read_idx += 1;
            if read_idx == 64 {
                have_expected = true;
            }
        }
    }
    if have_expected {
        run(&inputs, &label, cmd, no_cmd, &expected, test_no, &mut failures);
    }

    eprintln!("{} failures / {test_no} tests", failures.len());
    let limit: usize = std::env::var("GTE_FAIL_LIMIT").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(12);
    for f in failures.iter().take(limit) {
        eprintln!("{f}\n");
    }
    assert!(failures.is_empty());
}
