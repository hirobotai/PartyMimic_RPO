//! One fused pass over a batch of 50 Hz clips: root kinematics plus the baked human root.
//! Matches `MotionLib._cpu_clip` (float32 joint path, float64 human bake).

use std::sync::OnceLock;

unsafe impl Send for KinIn {}
unsafe impl Sync for KinIn {}
unsafe impl Send for KinOut {}
unsafe impl Sync for KinOut {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KinIn {
    pub qpos: *const f32,
    pub n: i32,
    pub joints: i32,
    pub soma: *const f32,
    pub soma_q: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KinOut {
    pub p: *mut f32,
    pub r: *mut f32,
    pub v: *mut f32,
    pub w: *mut f32,
    pub q: *mut f32,
    pub qd: *mut f32,
    pub vl: *mut f32,
    pub wl: *mut f32,
    pub gz: *mut f32,
    pub soma: *mut f32,
    pub sr: *mut f32,
}

struct Basis {
    rx: [[f64; 3]; 3],
    rb: [[f64; 3]; 3],
}

static BASIS: OnceLock<Basis> = OnceLock::new();

#[no_mangle]
pub extern "C" fn page_kin_set_basis(rx: *const f64, rb: *const f64) -> i32 {
    if rx.is_null() || rb.is_null() {
        return 1;
    }
    let mut b = Basis {
        rx: [[0.0; 3]; 3],
        rb: [[0.0; 3]; 3],
    };
    unsafe {
        for i in 0..3 {
            for j in 0..3 {
                b.rx[i][j] = *rx.add(i * 3 + j);
                b.rb[i][j] = *rb.add(i * 3 + j);
            }
        }
    }
    let _ = BASIS.set(b);
    0
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PreadClip {
    pub q_frame: i64,
    pub s_frame: i64,
    pub n: i32,
    pub joints: i32,
}

unsafe impl Send for PreadClip {}
unsafe impl Sync for PreadClip {}

extern "C" {
    fn pread(fd: i32, buf: *mut u8, count: usize, offset: i64) -> isize;
}

#[no_mangle]
pub unsafe extern "C" fn page_kin_pread_batch(
    nclip: i32,
    qfd: i32,
    sfd: i32,
    ufd: i32,
    q_base: i64,
    s_base: i64,
    u_base: i64,
    clips: *const PreadClip,
    outs: *const KinOut,
    workers: i32,
) -> i32 {
    if nclip < 0 || (nclip > 0 && (clips.is_null() || outs.is_null())) {
        return 1;
    }
    let nclip = nclip as usize;
    let jobs: Vec<(PreadClip, KinOut)> = (0..nclip).map(|i| (*clips.add(i), *outs.add(i))).collect();
    let run = |clip: &PreadClip, out: &KinOut| -> i32 {
        bake_pread(clip, qfd, sfd, ufd, q_base, s_base, u_base, out)
    };
    let workers = if workers <= 1 { 1 } else { (workers as usize).clamp(1, nclip.max(1)) };
    if workers == 1 || nclip <= 1 {
        for (clip, out) in &jobs {
            let rc = run(clip, out);
            if rc != 0 {
                return rc;
            }
        }
        return 0;
    }
    let chunk = (nclip + workers - 1) / workers;
    let err = std::sync::atomic::AtomicI32::new(0);
    let flag = &err;
    std::thread::scope(|scope| {
        for c in jobs.chunks(chunk) {
            scope.spawn(move || {
                for (clip, out) in c {
                    if flag.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                        return;
                    }
                    let rc = bake_pread(clip, qfd, sfd, ufd, q_base, s_base, u_base, out);
                    if rc != 0 {
                        flag.store(rc, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    err.load(std::sync::atomic::Ordering::Relaxed)
}

fn bake_pread(clip: &PreadClip, qfd: i32, sfd: i32, ufd: i32, q_base: i64, s_base: i64, u_base: i64, out: &KinOut) -> i32 {
    let n = clip.n as usize;
    let j = clip.joints as usize;
    if n == 0 || (qfd >= 0 && j == 0) {
        return 0;
    }
    let qpos = if qfd >= 0 {
        let mut buf = vec![0f32; n * (7 + j)];
        let bytes = buf.len() * 4;
        let off = q_base + clip.q_frame * ((7 + j) as i64) * 4;
        if !pread_all(qfd, buf.as_mut_ptr() as *mut u8, bytes, off) {
            return 2;
        }
        buf
    } else {
        Vec::new()
    };
    let soma = if sfd >= 0 {
        let mut buf = vec![0f32; n * 26 * 3];
        let off = s_base + clip.s_frame * (26 * 3) * 4;
        if !pread_all(sfd, buf.as_mut_ptr() as *mut u8, buf.len() * 4, off) {
            return 2;
        }
        buf
    } else {
        Vec::new()
    };
    let quat = if sfd >= 0 {
        let mut buf = vec![0f32; n * 4];
        let off = u_base + clip.s_frame * 16;
        if !pread_all(ufd, buf.as_mut_ptr() as *mut u8, buf.len() * 4, off) {
            return 2;
        }
        buf
    } else {
        Vec::new()
    };
    if qfd >= 0 {
        let inp = KinIn {
            qpos: qpos.as_ptr(),
            n: clip.n,
            joints: clip.joints,
            soma: if sfd >= 0 { soma.as_ptr() } else { std::ptr::null() },
            soma_q: if sfd >= 0 { quat.as_ptr() } else { std::ptr::null() },
        };
        bake_one(&inp, out);
    } else if sfd >= 0 {
        let inp = KinIn {
            qpos: std::ptr::null(),
            n: clip.n,
            joints: clip.joints,
            soma: soma.as_ptr(),
            soma_q: quat.as_ptr(),
        };
        bake_human(&inp, out, n);
    }
    0
}

fn pread_all(fd: i32, mut dst: *mut u8, mut n: usize, mut off: i64) -> bool {
    while n > 0 {
        let r = unsafe { pread(fd, dst, n, off) };
        if r <= 0 {
            return false;
        }
        let r = r as usize;
        dst = unsafe { dst.add(r) };
        n -= r;
        off += r as i64;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn page_kin_batch(nclip: i32, ins: *const KinIn, outs: *const KinOut, workers: i32) -> i32 {
    if nclip < 0 || (nclip > 0 && (ins.is_null() || outs.is_null())) {
        return 1;
    }
    let nclip = nclip as usize;
    let jobs: Vec<(KinIn, KinOut)> = (0..nclip)
        .map(|i| (*ins.add(i), *outs.add(i)))
        .collect();
    let workers = if workers <= 1 {
        1
    } else {
        (workers as usize).clamp(1, nclip.max(1))
    };
    if workers == 1 || nclip <= 1 {
        for (inp, out) in &jobs {
            bake_one(inp, out);
        }
        return 0;
    }
    let chunk = (nclip + workers - 1) / workers;
    std::thread::scope(|scope| {
        for c in jobs.chunks(chunk) {
            scope.spawn(move || {
                for (inp, out) in c {
                    bake_one(inp, out);
                }
            });
        }
    });
    0
}

fn bake_one(inp: &KinIn, out: &KinOut) {
    let n = inp.n as usize;
    let j = inp.joints as usize;
    if n == 0 || j == 0 || inp.qpos.is_null() {
        return;
    }
    let stride = 7 + j;
    let qpos = unsafe { std::slice::from_raw_parts(inp.qpos, n * stride) };
    let mut rot = vec![[0f32; 9]; n];
    let p = unsafe { std::slice::from_raw_parts_mut(out.p, n * 3) };
    let r = unsafe { std::slice::from_raw_parts_mut(out.r, n * 9) };
    let v = unsafe { std::slice::from_raw_parts_mut(out.v, n * 3) };
    let w = unsafe { std::slice::from_raw_parts_mut(out.w, n * 3) };
    let q = unsafe { std::slice::from_raw_parts_mut(out.q, n * j) };
    let qd = unsafe { std::slice::from_raw_parts_mut(out.qd, n * j) };
    for t in 0..n {
        let row = &qpos[t * stride..t * stride + stride];
        p[t * 3..t * 3 + 3].copy_from_slice(&row[..3]);
        q[t * j..t * j + j].copy_from_slice(&row[7..]);
        rot[t] = quat_to_mat32([row[3], row[4], row[5], row[6]]);
        r[t * 9..t * 9 + 9].copy_from_slice(&rot[t]);
    }
    grad3(p, v, n);
    gradn(q, qd, n, j);
    w.fill(0.0);
    const DT: f32 = 0.02;
    if n >= 3 {
        for t in 1..n - 1 {
            let rel = matmul_at(rot[t + 1], rot[t - 1]);
            let rv = so3_log(rel);
            w[t * 3] = rv[0] / (2.0 * DT);
            w[t * 3 + 1] = rv[1] / (2.0 * DT);
            w[t * 3 + 2] = rv[2] / (2.0 * DT);
        }
    }
    if n >= 2 {
        let a = so3_log(matmul_at(rot[1], rot[0]));
        let b = so3_log(matmul_at(rot[n - 1], rot[n - 2]));
        w[0] = a[0] / DT;
        w[1] = a[1] / DT;
        w[2] = a[2] / DT;
        w[(n - 1) * 3] = b[0] / DT;
        w[(n - 1) * 3 + 1] = b[1] / DT;
        w[(n - 1) * 3 + 2] = b[2] / DT;
    }
    let vl = unsafe { std::slice::from_raw_parts_mut(out.vl, n * 3) };
    let wl = unsafe { std::slice::from_raw_parts_mut(out.wl, n * 3) };
    let gz = unsafe { std::slice::from_raw_parts_mut(out.gz, n) };
    for t in 0..n {
        let rt = rot[t];
        let vv = [v[t * 3], v[t * 3 + 1], v[t * 3 + 2]];
        let ww = [w[t * 3], w[t * 3 + 1], w[t * 3 + 2]];
        let linv = mat_t_vec(rt, vv);
        let linw = mat_t_vec(rt, ww);
        vl[t * 3..t * 3 + 3].copy_from_slice(&linv);
        wl[t * 3..t * 3 + 3].copy_from_slice(&linw);
        gz[t] = rt[8];
    }
    if !inp.soma.is_null() && !inp.soma_q.is_null() && !out.soma.is_null() && !out.sr.is_null() {
        bake_human(inp, out, n);
    }
}

fn bake_human(inp: &KinIn, out: &KinOut, n: usize) {
    let Some(basis) = BASIS.get() else {
        return;
    };
    let pos = unsafe { std::slice::from_raw_parts(inp.soma, n * 26 * 3) };
    let quat = unsafe { std::slice::from_raw_parts(inp.soma_q, n * 4) };
    let local = unsafe { std::slice::from_raw_parts_mut(out.soma, n * 26 * 3) };
    let sr = unsafe { std::slice::from_raw_parts_mut(out.sr, n * 9) };
    for t in 0..n {
        let q = &quat[t * 4..t * 4 + 4];
        let mut nrm = 0.0f64;
        let qf = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
        for c in qf {
            nrm += c * c;
        }
        nrm = nrm.sqrt().max(1e-12);
        let ry = quat_to_mat64([qf[0] / nrm, qf[1] / nrm, qf[2] / nrm, qf[3] / nrm]);
        let r = mul64(mul64(basis.rx, ry), basis.rb);
        for k in 0..9 {
            sr[t * 9 + k] = r[k / 3][k % 3] as f32;
        }
        for j in 0..26 {
            let p = &pos[(t * 26 + j) * 3..(t * 26 + j) * 3 + 3];
            let x = p[0] as f64;
            let y = p[1] as f64;
            let z = p[2] as f64;
            let o = (t * 26 + j) * 3;
            local[o] = (r[0][0] * x + r[1][0] * y + r[2][0] * z) as f32;
            local[o + 1] = (r[0][1] * x + r[1][1] * y + r[2][1] * z) as f32;
            local[o + 2] = (r[0][2] * x + r[1][2] * y + r[2][2] * z) as f32;
        }
    }
}

fn grad3(x: &[f32], g: &mut [f32], n: usize) {
    g.fill(0.0);
    if n < 2 {
        return;
    }
    const DT: f32 = 0.02;
    for c in 0..3 {
        g[c] = (x[3 + c] - x[c]) / DT;
        g[(n - 1) * 3 + c] = (x[(n - 1) * 3 + c] - x[(n - 2) * 3 + c]) / DT;
    }
    for t in 1..n - 1 {
        for c in 0..3 {
            g[t * 3 + c] = (x[(t + 1) * 3 + c] - x[(t - 1) * 3 + c]) / (2.0 * DT);
        }
    }
}

fn gradn(x: &[f32], g: &mut [f32], n: usize, j: usize) {
    g.fill(0.0);
    if n < 2 {
        return;
    }
    const DT: f32 = 0.02;
    for c in 0..j {
        g[c] = (x[j + c] - x[c]) / DT;
        g[(n - 1) * j + c] = (x[(n - 1) * j + c] - x[(n - 2) * j + c]) / DT;
    }
    for t in 1..n - 1 {
        for c in 0..j {
            g[t * j + c] = (x[(t + 1) * j + c] - x[(t - 1) * j + c]) / (2.0 * DT);
        }
    }
}

fn quat_to_mat32(q: [f32; 4]) -> [f32; 9] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn quat_to_mat64(q: [f64; 4]) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// R_a @ R_b^T, both row-major 3x3.
fn matmul_at(a: [f32; 9], b: [f32; 9]) -> [f32; 9] {
    let mut o = [0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            o[i * 3 + j] = a[i * 3] * b[j * 3] + a[i * 3 + 1] * b[j * 3 + 1] + a[i * 3 + 2] * b[j * 3 + 2];
        }
    }
    o
}

fn mat_t_vec(r: [f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
        r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
        r[2] * v[0] + r[5] * v[1] + r[8] * v[2],
    ]
}

fn mul64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    o
}

fn so3_log(m: [f32; 9]) -> [f32; 3] {
    let q = mat_to_quat(m);
    quat_to_rotvec(q)
}

fn mat_to_quat(m: [f32; 9]) -> [f32; 4] {
    let (m00, m01, m02) = (m[0], m[1], m[2]);
    let (m10, m11, m12) = (m[3], m[4], m[5]);
    let (m20, m21, m22) = (m[6], m[7], m[8]);
    let qw = ((1.0 + m00 + m11 + m22).max(1e-10)).sqrt() / 2.0;
    let qx = ((1.0 + m00 - m11 - m22).max(1e-10)).sqrt() / 2.0;
    let qy = ((1.0 - m00 + m11 - m22).max(1e-10)).sqrt() / 2.0;
    let qz = ((1.0 - m00 - m11 + m22).max(1e-10)).sqrt() / 2.0;
    let cands = [
        [qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)],
        [(m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)],
        [(m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)],
        [(m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz],
    ];
    let scores = [qw, qx, qy, qz];
    let mut idx = 0;
    for i in 1..4 {
        if scores[i] > scores[idx] {
            idx = i;
        }
    }
    let mut q = cands[idx];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    for c in &mut q {
        *c /= n;
    }
    if q[0] < 0.0 {
        for c in &mut q {
            *c = -*c;
        }
    }
    q
}

fn quat_to_rotvec(mut q: [f32; 4]) -> [f32; 3] {
    if q[0] < 0.0 {
        for c in &mut q {
            *c = -*c;
        }
    }
    let v = [q[1], q[2], q[3]];
    let sin_half = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let half = sin_half.atan2(q[0]);
    let scale = if sin_half < 1e-6 {
        2.0 / q[0].max(1e-6)
    } else {
        2.0 * half / (sin_half + 1e-12)
    };
    [v[0] * scale, v[1] * scale, v[2] * scale]
}
