//! BVH to the same packed SOMA joints the Python checker produces.
//!
//! Motion numbers in these files are plain decimals, so the parser stays in
//! integer digits and never calls the general float parser on the hot path.
//! Forward kinematics is one 3x3 chain per frame. The text never goes to the GPU.

use std::env;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const JOINTS: [&str; 26] = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Head", "LeftShoulder", "LeftArm", "LeftForeArm",
    "LeftHand", "LeftHandThumb1", "LeftHandMiddle1", "RightShoulder", "RightArm", "RightForeArm",
    "RightHand", "RightHandThumb1", "RightHandMiddle1", "LeftLeg", "LeftShin", "LeftFoot",
    "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
];
const SOURCE_FPS: f64 = 120.0;
const TARGET_FPS: f64 = 50.0;

struct Skel {
    parent: Vec<i32>,
    offset: Vec<[f32; 3]>,
    rot_col: Vec<[usize; 3]>,
    pos_col: Vec<[isize; 3]>,
    keep: Vec<usize>,
    order: Vec<usize>,
    n_ch: usize,
}

struct Clip {
    pos: Vec<f32>,
    quat: Vec<f32>,
    frames: usize,
}

fn skip_ws(data: &[u8], i: &mut usize) {
    let n = data.len();
    while *i < n && data[*i] <= b' ' {
        *i += 1;
    }
}

fn next_token<'a>(data: &'a [u8], i: &mut usize) -> Option<&'a [u8]> {
    skip_ws(data, i);
    if *i >= data.len() {
        return None;
    }
    let start = *i;
    while *i < data.len() && data[*i] > b' ' {
        *i += 1;
    }
    Some(&data[start..*i])
}

#[inline(always)]
fn next_f32(data: &[u8], i: &mut usize) -> Option<f32> {
    let n = data.len();
    let mut p = *i;
    while p < n && data[p] <= b' ' {
        p += 1;
    }
    if p >= n {
        return None;
    }
    // Motion values are short decimals (`-12.345678`). The general parser is the fallback
    // for the handful of scientific-notation offsets in the hierarchy.
    if p + 24 < n {
        let v = unsafe { parse_decimal_unchecked(data, &mut p) };
        if let Some(v) = v {
            *i = p;
            return Some(v);
        }
    }
    let (v, used) = fast_float2::parse_partial::<f32, _>(&data[p..]).ok()?;
    *i = p + used;
    Some(v)
}

/// None means "not a plain decimal", and `p` is left unchanged.
#[inline(always)]
unsafe fn parse_decimal_unchecked(data: &[u8], p: &mut usize) -> Option<f32> {
    let start = *p;
    let mut i = start;
    let neg = if *data.get_unchecked(i) == b'-' {
        i += 1;
        true
    } else if *data.get_unchecked(i) == b'+' {
        i += 1;
        false
    } else {
        false
    };
    if !data.get_unchecked(i).is_ascii_digit() {
        return None;
    }
    let mut acc: i64 = 0;
    let mut digits = 0u32;
    while data.get_unchecked(i).is_ascii_digit() {
        if digits >= 9 {
            return None;
        }
        acc = acc * 10 + i64::from(*data.get_unchecked(i) - b'0');
        digits += 1;
        i += 1;
    }
    let mut scale = 1f64;
    if *data.get_unchecked(i) == b'.' {
        i += 1;
        while data.get_unchecked(i).is_ascii_digit() {
            if digits >= 16 {
                return None;
            }
            acc = acc * 10 + i64::from(*data.get_unchecked(i) - b'0');
            scale *= 10.0;
            digits += 1;
            i += 1;
        }
    }
    if *data.get_unchecked(i) == b'e' || *data.get_unchecked(i) == b'E' {
        return None;
    }
    *p = i;
    let mut v = acc as f64 / scale;
    if neg {
        v = -v;
    }
    Some(v as f32)
}

fn euler_zyx(zdeg: f32, ydeg: f32, xdeg: f32) -> [f32; 9] {
    let d2r = std::f32::consts::PI / 180.0;
    let (z, y, x) = (zdeg * d2r, ydeg * d2r, xdeg * d2r);
    let (cz, sz) = (z.cos(), z.sin());
    let (cy, sy) = (y.cos(), y.sin());
    let (cx, sx) = (x.cos(), x.sin());
    [
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx,
    ]
}

fn mat_vec(r: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    ]
}

fn mat_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut c = [0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    c
}

fn mat_to_xyzw(m: &[f32; 9]) -> [f32; 4] {
    let m: [f64; 9] = std::array::from_fn(|i| f64::from(m[i]));
    let tr = m[0] + m[4] + m[8];
    let mut q = [0f64; 4];
    if tr > 0.0 {
        let s = ((tr + 1.0).max(0.0).sqrt() * 2.0).max(1e-12);
        q[3] = 0.25 * s;
        q[0] = (m[7] - m[5]) / s;
        q[1] = (m[2] - m[6]) / s;
        q[2] = (m[3] - m[1]) / s;
    } else if m[0] >= m[4] && m[0] >= m[8] {
        let s = ((m[0] - m[4] - m[8] + 1.0).max(0.0).sqrt() * 2.0).max(1e-12);
        q[0] = 0.25 * s;
        q[3] = (m[7] - m[5]) / s;
        q[1] = (m[3] + m[1]) / s;
        q[2] = (m[6] + m[2]) / s;
    } else if m[4] >= m[8] {
        let s = ((m[4] - m[8] - m[0] + 1.0).max(0.0).sqrt() * 2.0).max(1e-12);
        q[1] = 0.25 * s;
        q[3] = (m[2] - m[6]) / s;
        q[2] = (m[7] + m[5]) / s;
        q[0] = (m[3] + m[1]) / s;
    } else {
        let s = ((m[8] - m[0] - m[4] + 1.0).max(0.0).sqrt() * 2.0).max(1e-12);
        q[2] = 0.25 * s;
        q[3] = (m[3] - m[1]) / s;
        q[0] = (m[6] + m[2]) / s;
        q[1] = (m[7] + m[5]) / s;
    }
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    [
        (q[0] / n) as f32,
        (q[1] / n) as f32,
        (q[2] / n) as f32,
        (q[3] / n) as f32,
    ]
}

fn resample_len(length: usize) -> usize {
    if length <= 1 {
        return length.max(1);
    }
    (((length - 1) as f64) / SOURCE_FPS * TARGET_FPS + 1e-9).floor() as usize + 1
}

/// First index with `i / SOURCE_FPS > dst`, matching `searchsorted(..., side="right")`.
fn search_right(dst: f64, length: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = length;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (mid as f64) / SOURCE_FPS <= dst {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn sample_at(dst: f64, length: usize) -> (usize, f64) {
    let last_t = (length - 1) as f64 / SOURCE_FPS;
    let dst = dst.clamp(0.0, last_t);
    let i0 = search_right(dst, length).saturating_sub(1).min(length - 2);
    let t0 = i0 as f64 / SOURCE_FPS;
    let t1 = (i0 + 1) as f64 / SOURCE_FPS;
    let u = ((dst - t0) / (t1 - t0).max(1e-12)).clamp(0.0, 1.0);
    (i0, u)
}

fn resample_linear(src: &[f32], channels: usize) -> Vec<f32> {
    let length = src.len() / channels;
    let new_len = resample_len(length);
    let mut out = vec![0f32; new_len * channels];
    if length <= 1 || (SOURCE_FPS - TARGET_FPS).abs() < 1e-6 {
        out[..src.len()].copy_from_slice(src);
        return out;
    }
    for n in 0..new_len {
        let (i0, u) = sample_at(n as f64 / TARGET_FPS, length);
        let u = u as f32;
        let a = i0 * channels;
        let b = (i0 + 1) * channels;
        let o = n * channels;
        for c in 0..channels {
            out[o + c] = (1.0 - u) * src[a + c] + u * src[b + c];
        }
    }
    out
}

fn slerp_wxyz(src: &[f32]) -> Vec<f32> {
    let length = src.len() / 4;
    let new_len = resample_len(length);
    if new_len == length {
        return src.to_vec();
    }
    let mut xyzw = vec![0f64; length * 4];
    for i in 0..length {
        xyzw[i * 4] = f64::from(src[i * 4 + 1]);
        xyzw[i * 4 + 1] = f64::from(src[i * 4 + 2]);
        xyzw[i * 4 + 2] = f64::from(src[i * 4 + 3]);
        xyzw[i * 4 + 3] = f64::from(src[i * 4]);
    }
    let mut flip = vec![1f64; length];
    for i in 1..length {
        let d = xyzw[(i - 1) * 4] * xyzw[i * 4]
            + xyzw[(i - 1) * 4 + 1] * xyzw[i * 4 + 1]
            + xyzw[(i - 1) * 4 + 2] * xyzw[i * 4 + 2]
            + xyzw[(i - 1) * 4 + 3] * xyzw[i * 4 + 3];
        flip[i] = if d < 0.0 { -flip[i - 1] } else { flip[i - 1] };
    }
    for i in 0..length {
        for k in 0..4 {
            xyzw[i * 4 + k] *= flip[i];
        }
    }
    let mut out = vec![0f32; new_len * 4];
    for n in 0..new_len {
        let (i0, u) = sample_at(n as f64 / TARGET_FPS, length);
        let a = &xyzw[i0 * 4..i0 * 4 + 4];
        let b = &xyzw[(i0 + 1) * 4..(i0 + 1) * 4 + 4];
        let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).clamp(-1.0, 1.0);
        let omega = d.acos();
        let s = omega.sin();
        let (w0, w1) = if s < 1e-8 {
            (1.0 - u, u)
        } else {
            (((1.0 - u) * omega).sin() / s.max(1e-12), (u * omega).sin() / s.max(1e-12))
        };
        let mut o = [0f64; 4];
        for k in 0..4 {
            o[k] = w0 * a[k] + w1 * b[k];
        }
        let norm = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]).sqrt().max(1e-8);
        // xyzw -> wxyz
        out[n * 4] = (o[3] / norm) as f32;
        out[n * 4 + 1] = (o[0] / norm) as f32;
        out[n * 4 + 2] = (o[1] / norm) as f32;
        out[n * 4 + 3] = (o[2] / norm) as f32;
    }
    out
}

fn line_end(data: &[u8], i: usize) -> usize {
    data[i..].iter().position(|&b| b == b'\n').map(|p| i + p).unwrap_or(data.len())
}

fn parse_skel(head: &[u8]) -> Result<Skel, String> {
    let mut names: Vec<String> = Vec::new();
    let mut parent: Vec<i32> = Vec::new();
    let mut offset: Vec<[f32; 3]> = Vec::new();
    let mut chans: Vec<Vec<String>> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < head.len() {
        let end = line_end(head, i);
        let line = &head[i..end];
        i = (end + 1).min(head.len());
        let s = trim(line);
        if s.starts_with(b"ROOT ") || s.starts_with(b"JOINT ") {
            let name = std::str::from_utf8(s.split(|b| *b <= b' ').nth(1).unwrap_or(b""))
                .map_err(|_| "joint name".to_string())?;
            parent.push(stack.last().copied().map(|v| v as i32).unwrap_or(-1));
            names.push(name.to_string());
            offset.push([0.0; 3]);
            chans.push(Vec::new());
            stack.push(names.len() - 1);
        } else if s.starts_with(b"OFFSET") && !stack.is_empty() {
            let mut k = 0usize;
            let _ = next_token(s, &mut k);
            let mut vals = [0f32; 3];
            for slot in &mut vals {
                *slot = next_f32(s, &mut k).ok_or_else(|| format!("offset {}", names.last().unwrap()))?;
            }
            offset[stack[stack.len() - 1]] = vals;
        } else if s.starts_with(b"CHANNELS") && !stack.is_empty() {
            let mut k = 0usize;
            let _ = next_token(s, &mut k);
            let n = next_token(s, &mut k).ok_or("channels")?.iter().fold(0usize, |a, d| a * 10 + usize::from(d - b'0'));
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                let tok = next_token(s, &mut k).ok_or("channel name")?;
                list.push(std::str::from_utf8(tok).unwrap().to_string());
            }
            chans[stack[stack.len() - 1]] = list;
        } else if s == b"}" && !stack.is_empty() {
            stack.pop();
        }
    }
    let mut rot_col = vec![[0usize; 3]; names.len()];
    let mut pos_col = vec![[-1isize; 3]; names.len()];
    let mut cursor = 0usize;
    for (j, ch) in chans.iter().enumerate() {
        for name in ch {
            match name.as_str() {
                "Xposition" => pos_col[j][0] = cursor as isize,
                "Yposition" => pos_col[j][1] = cursor as isize,
                "Zposition" => pos_col[j][2] = cursor as isize,
                "Zrotation" => rot_col[j][0] = cursor,
                "Yrotation" => rot_col[j][1] = cursor,
                "Xrotation" => rot_col[j][2] = cursor,
                other => return Err(format!("unexpected channel {other}")),
            }
            cursor += 1;
        }
    }
    let mut index = std::collections::HashMap::new();
    for (i, name) in names.iter().enumerate() {
        index.insert(name.as_str(), i);
    }
    let mut keep = Vec::with_capacity(26);
    for name in JOINTS {
        keep.push(*index.get(name).ok_or_else(|| format!("missing {name}"))?);
    }
    let mut need = vec![false; names.len()];
    for &k in &keep {
        let mut j = k as i32;
        while j >= 0 {
            need[j as usize] = true;
            j = parent[j as usize];
        }
    }
    let order: Vec<usize> = (0..names.len()).filter(|&j| need[j]).collect();
    Ok(Skel { parent, offset, rot_col, pos_col, keep, order, n_ch: cursor })
}

fn trim(line: &[u8]) -> &[u8] {
    let a = line.iter().position(|b| *b > b' ').unwrap_or(line.len());
    let b = line.iter().rposition(|b| *b > b' ').map(|p| p + 1).unwrap_or(a);
    &line[a..b]
}

fn load_clip(path: &Path) -> Result<Clip, String> {
    let timed = std::env::var_os("SOMA_TIME").is_some();
    let t0 = Instant::now();
    let raw = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    let t_read = t0.elapsed();
    let cut = raw.windows(6).position(|w| w == b"MOTION").ok_or("no MOTION")?;
    let t1 = Instant::now();
    let skel = parse_skel(&raw[..cut])?;
    let t_skel = t1.elapsed();
    let frames_at = raw[cut..].windows(7).position(|w| w == b"Frames:").ok_or("Frames")? + cut;
    let time_at = raw[frames_at..].windows(11).position(|w| w == b"Frame Time:").ok_or("Frame Time")? + frames_at;
    let data_at = line_end(&raw, time_at) + 1;
    let mut n_frames = 0usize;
    let mut k = b"Frames:".len();
    skip_ws(&raw[frames_at..time_at], &mut k);
    for &b in &raw[frames_at + k..time_at] {
        if b.is_ascii_digit() {
            n_frames = n_frames * 10 + usize::from(b - b'0');
        } else if b > b' ' {
            break;
        }
    }
    let mut tk = b"Frame Time:".len();
    let frame_time = next_f32(&raw[time_at..data_at], &mut tk).ok_or("frame time")?;
    let fps = (1.0 / f64::from(frame_time)).round();
    if (fps - SOURCE_FPS).abs() > 0.5 {
        return Err(format!("{path:?}: {frame_time} is not {SOURCE_FPS} Hz"));
    }
    let expect = n_frames * skel.n_ch;
    let mut motion = Vec::with_capacity(expect);
    let mut i = data_at;
    let t2 = Instant::now();
    while motion.len() < expect {
        motion.push(next_f32(&raw, &mut i).ok_or_else(|| format!("{path:?}: short motion"))?);
    }
    let t_motion = t2.elapsed();
    let t3 = Instant::now();
    let mut pos_src = vec![0f32; n_frames * 26 * 3];
    let mut quat_src = vec![0f32; n_frames * 4];
    let mut world_p = vec![[0f32; 3]; skel.parent.len()];
    let mut world_r = vec![[0f32; 9]; skel.parent.len()];
    for frame in 0..n_frames {
        let row = frame * skel.n_ch;
        for &j in &skel.order {
            let local = if skel.pos_col[j][0] >= 0 {
                [
                    motion[row + skel.pos_col[j][0] as usize],
                    motion[row + skel.pos_col[j][1] as usize],
                    motion[row + skel.pos_col[j][2] as usize],
                ]
            } else {
                skel.offset[j]
            };
            let rc = skel.rot_col[j];
            let rot = euler_zyx(motion[row + rc[0]], motion[row + rc[1]], motion[row + rc[2]]);
            let p = skel.parent[j];
            if p < 0 {
                world_p[j] = local;
                world_r[j] = rot;
            } else {
                let p = p as usize;
                world_p[j] = {
                    let v = mat_vec(&world_r[p], local);
                    [world_p[p][0] + v[0], world_p[p][1] + v[1], world_p[p][2] + v[2]]
                };
                world_r[j] = mat_mul(&world_r[p], &rot);
            }
        }
        let hips = skel.keep[0];
        let hip = world_p[hips];
        for (s, &j) in skel.keep.iter().enumerate() {
            let x = (world_p[j][0] - hip[0]) / 100.0;
            let mut y = (world_p[j][1] - hip[1]) / 100.0;
            let mut z = (world_p[j][2] - hip[2]) / 100.0;
            // Y-up -> Z-up: (x, y, z) -> (x, -z, y)
            let (yy, zz) = (-z, y);
            y = yy;
            z = zz;
            let o = (frame * 26 + s) * 3;
            pos_src[o] = x;
            pos_src[o + 1] = y;
            pos_src[o + 2] = z;
        }
        let q = mat_to_xyzw(&world_r[hips]);
        quat_src[frame * 4] = q[3];
        quat_src[frame * 4 + 1] = q[0];
        quat_src[frame * 4 + 2] = q[1];
        quat_src[frame * 4 + 3] = q[2];
    }
    let t_fk = t3.elapsed();
    let t4 = Instant::now();
    let pos = resample_linear(&pos_src, 26 * 3);
    let quat = slerp_wxyz(&quat_src);
    let frames = pos.len() / (26 * 3);
    if quat.len() != frames * 4 {
        return Err("quat length".into());
    }
    if timed {
        eprintln!(
            "ms read {:.2} skel {:.2} motion {:.2} fk {:.2} resample {:.2}",
            t_read.as_secs_f64() * 1e3,
            t_skel.as_secs_f64() * 1e3,
            t_motion.as_secs_f64() * 1e3,
            t_fk.as_secs_f64() * 1e3,
            t4.elapsed().as_secs_f64() * 1e3,
        );
    }
    Ok(Clip { pos, quat, frames })
}

fn write_one(path: &Path, out: &Path) -> Result<(), String> {
    let clip = load_clip(path)?;
    let mut f = File::create(out).map_err(|e| e.to_string())?;
    f.write_all(&(clip.frames as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&clip.pos.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    f.write_all(&clip.quat.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    println!("{} frames {}", path.display(), clip.frames);
    Ok(())
}

fn collect_bvh(root: &Path, limit: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(v) => v,
            Err(_) => continue,
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("bvh") {
                out.push(p);
            }
        }
    }
    out.sort();
    if limit > 0 && out.len() > limit {
        out.truncate(limit);
    }
    out
}

fn bench(root: &Path, limit: usize, threads: usize) -> Result<(), String> {
    let files = collect_bvh(root, limit);
    if files.is_empty() {
        return Err("no bvh".into());
    }
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= files.len() {
                        break;
                    }
                    load_clip(&files[i]).expect("clip");
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 256 == 0 || n == files.len() {
                        let dt = t0.elapsed().as_secs_f64();
                        println!("soma: {n}/{} clips, {:.0} clips/s", files.len(), n as f64 / dt);
                    }
                }
            });
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    println!("soma: {} clips in {dt:.2}s ({:.0} clips/s)", files.len(), files.len() as f64 / dt);
    Ok(())
}

fn npy_header(descr: &str, shape: &str) -> Vec<u8> {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let base = dict.len() + 1;
    let pad = (64 - ((10 + base) % 64)) % 64;
    let mut header = dict;
    header.extend(std::iter::repeat(' ').take(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend(header.into_bytes());
    debug_assert_eq!(out.len() % 64, 0);
    out
}

fn read_i64_npy(path: &Path) -> Result<Vec<i64>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return Err(format!("{path:?}: not an npy file"));
    }
    let hlen = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let data = &raw[10 + hlen..];
    if data.len() % 8 != 0 {
        return Err(format!("{path:?}: i64 payload is not aligned"));
    }
    Ok(data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

struct Job {
    start: i64,
    frames: i64,
    bvh: PathBuf,
}

fn list_jobs(bvh_root: &Path, qpos_root: &Path, off: &[i64]) -> Result<Vec<Job>, String> {
    let motions = qpos_root.join("motions");
    let mut npz = Vec::new();
    let mut stack = vec![motions.clone()];
    while let Some(dir) = stack.pop() {
        for ent in std::fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("npz") {
                npz.push(p);
            }
        }
    }
    npz.sort();
    if npz.len() + 1 != off.len() {
        return Err(format!("{} npz vs {} offsets", npz.len(), off.len() - 1));
    }
    let mut jobs = Vec::with_capacity(npz.len());
    for (index, path) in npz.iter().enumerate() {
        let rel = path.strip_prefix(&motions).map_err(|_| format!("strip {path:?}"))?;
        let bvh = bvh_root.join(rel).with_extension("bvh");
        jobs.push(Job {
            start: off[index],
            frames: off[index + 1] - off[index],
            bvh,
        });
    }
    Ok(jobs)
}

fn create_npy(path: &Path, descr: &str, shape: &str, bytes: u64) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let header = npy_header(descr, shape);
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    f.write_all(&header).map_err(|e| e.to_string())?;
    f.set_len(header.len() as u64 + bytes).map_err(|e| e.to_string())?;
    Ok(header.len())
}

fn pack(bvh_root: &Path, qpos_root: &Path, out_dir: &Path, limit: usize, threads: usize) -> Result<(), String> {
    let off = read_i64_npy(&qpos_root.join(".pm_qpos_off.npy"))?;
    let mut jobs = list_jobs(bvh_root, qpos_root, &off)?;
    if limit > 0 {
        jobs.truncate(limit);
    }
    let total = if limit == 0 {
        *off.last().unwrap()
    } else {
        jobs.iter().map(|j| j.frames).sum()
    };
    if limit > 0 {
        let mut cursor = 0i64;
        for job in &mut jobs {
            job.start = cursor;
            cursor += job.frames;
        }
    }
    let pos_path = out_dir.join(".pm_soma.npy");
    let quat_path = out_dir.join(".pm_soma_quat.npy");
    let pos_shape = format!("({total}, 26, 3)");
    let quat_shape = format!("({total}, 4)");
    let pos_at = create_npy(&pos_path, "<f4", &pos_shape, total as u64 * 26 * 3 * 4)?;
    let quat_at = create_npy(&quat_path, "<f4", &quat_shape, total as u64 * 4 * 4)?;
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    let n_jobs = jobs.len();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let pos_f = File::options().write(true).open(&pos_path).expect("pos");
                let quat_f = File::options().write(true).open(&quat_path).expect("quat");
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() {
                        break;
                    }
                    let job = &jobs[i];
                    let mut clip = load_clip(&job.bvh).unwrap_or_else(|e| panic!("{e}"));
                    let want = job.frames as usize;
                    if clip.frames != want {
                        // One retarget is shorter than its BVH. Keep the shared 50 Hz clock:
                        // extra human frames are past the end of qpos, missing ones repeat the last pose.
                        eprintln!(
                            "length {}: human {} frames, qpos {want}",
                            job.bvh.display(),
                            clip.frames
                        );
                        let pc = 26 * 3;
                        if clip.frames > want {
                            clip.pos.truncate(want * pc);
                            clip.quat.truncate(want * 4);
                        } else if clip.frames > 0 {
                            let last_p = clip.pos[clip.pos.len() - pc..].to_vec();
                            let last_q = clip.quat[clip.quat.len() - 4..].to_vec();
                            clip.pos.resize(want * pc, 0.0);
                            clip.quat.resize(want * 4, 0.0);
                            for f in clip.frames..want {
                                clip.pos[f * pc..(f + 1) * pc].copy_from_slice(&last_p);
                                clip.quat[f * 4..(f + 1) * 4].copy_from_slice(&last_q);
                            }
                        }
                        clip.frames = want;
                    }
                    let pos_off = pos_at as u64 + job.start as u64 * 26 * 3 * 4;
                    let quat_off = quat_at as u64 + job.start as u64 * 4 * 4;
                    pos_f.write_all_at(&f32_bytes(&clip.pos), pos_off).expect("write pos");
                    quat_f.write_all_at(&f32_bytes(&clip.quat), quat_off).expect("write quat");
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n % 256 == 0 || n == n_jobs {
                        let dt = t0.elapsed().as_secs_f64();
                        println!("soma pack: {n}/{n_jobs} clips, {:.0} clips/s", n as f64 / dt);
                    }
                }
            });
        }
    });
    println!("soma pack: wrote {} and {}", pos_path.display(), quat_path.display());
    Ok(())
}

fn f32_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("bench");
    let result = match cmd {
        "one" => {
            let path = Path::new(arg(&args, "--bvh"));
            let out = Path::new(arg(&args, "--out"));
            write_one(path, out)
        }
        "bench" => {
            let root = Path::new(arg(&args, "--bvh-root"));
            let limit = arg(&args, "--limit").parse::<usize>().unwrap_or(256);
            let threads = arg(&args, "--threads").parse::<usize>().unwrap_or(16);
            bench(root, limit, threads)
        }
        "pack" => {
            let bvh = Path::new(arg(&args, "--bvh-root"));
            let qpos = Path::new(arg(&args, "--qpos-root"));
            let out = Path::new(arg(&args, "--out"));
            let limit = args.windows(2).find(|w| w[0] == "--limit").map(|w| w[1].parse().unwrap()).unwrap_or(0);
            let threads = args.windows(2).find(|w| w[0] == "--threads").map(|w| w[1].parse().unwrap()).unwrap_or(16);
            pack(bvh, qpos, out, limit, threads)
        }
        other => Err(format!("unknown command {other}")),
    };
    if let Err(err) = result {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

fn arg<'a>(args: &'a [String], key: &str) -> &'a str {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str()).unwrap_or_else(|| {
        eprintln!("missing {key}");
        std::process::exit(2);
    })
}
