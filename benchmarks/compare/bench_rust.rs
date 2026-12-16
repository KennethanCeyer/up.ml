// Rust (-C opt-level=3 -C target-cpu=native) peer benchmark matching up.ml exact algorithms & FP64 precision
use std::time::Instant;

fn det_fill(n: usize, seed: i64, scale: f64) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for i in 0..n {
        let h = (((i as i64) * 7919 + seed * 104729) % 10007 + 10007) % 10007;
        out[i] = (h as f64 / 10007.0 - 0.5) * scale;
    }
    out
}

fn matmul(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    c.fill(0.0);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let aip = a_row[p];
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += aip * b_row[j];
            }
        }
    }
}

struct Param {
    data: Vec<f64>,
    grad: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Param {
    fn new(data: Vec<f64>) -> Self {
        let n = data.len();
        Self { data, grad: vec![0.0; n], m: vec![0.0; n], v: vec![0.0; n] }
    }
}

fn adamw_step(params: &mut [&mut Param], step: i32, lr: f64, b1: f64, b2: f64, eps: f64, wd: f64) {
    let bc1 = 1.0 - b1.powi(step);
    let bc2 = 1.0 - b2.powi(step);
    for p in params.iter_mut() {
        for i in 0..p.data.len() {
            let g = p.grad[i];
            p.m[i] = b1 * p.m[i] + (1.0 - b1) * g;
            p.v[i] = b2 * p.v[i] + (1.0 - b2) * g * g;
            let mhat = p.m[i] / bc1;
            let vhat = p.v[i] / bc2;
            p.data[i] *= 1.0 - lr * wd;
            p.data[i] -= lr * mhat / (vhat.sqrt() + eps);
        }
    }
}

fn bench_mlp_step() {
    let (b, inp, h, out) = (16, 64, 128, 64);
    let mut w1 = Param::new(det_fill(inp * h, 11, 0.2));
    let mut b1 = Param::new(vec![0.0; h]);
    let mut w2 = Param::new(det_fill(h * out, 12, 0.2));
    let mut b2 = Param::new(vec![0.0; out]);
    let xs = det_fill(b * inp, 13, 1.0);
    let ys = det_fill(b * out, 14, 1.0);
    let mut step = 0i32;

    let mut run_one = || -> f64 {
        w1.grad.fill(0.0); b1.grad.fill(0.0); w2.grad.fill(0.0); b2.grad.fill(0.0);
        let mut z1 = vec![0.0; b * h];
        let mut h1 = vec![0.0; b * h];
        let mut pred = vec![0.0; b * out];
        matmul(&xs, &w1.data, &mut z1, b, inp, h);
        for i in 0..b {
            for j in 0..h {
                let v = z1[i * h + j] + b1.data[j];
                z1[i * h + j] = v;
                h1[i * h + j] = if v > 0.0 { v } else { 0.0 };
            }
        }
        matmul(&h1, &w2.data, &mut pred, b, h, out);
        let mut loss = 0.0;
        let mut dpred = vec![0.0; b * out];
        let scale = 2.0 / (b * out) as f64;
        for i in 0..b {
            for j in 0..out {
                let idx = i * out + j;
                pred[idx] += b2.data[j];
                let d = pred[idx] - ys[idx];
                loss += d * d;
                dpred[idx] = d * scale;
                b2.grad[j] += dpred[idx];
            }
        }
        loss /= (b * out) as f64;
        let mut dh1 = vec![0.0; b * h];
        for i in 0..b {
            for p in 0..h {
                let hp = h1[i * h + p];
                let mut acc = 0.0;
                for j in 0..out {
                    let dp = dpred[i * out + j];
                    w2.grad[p * out + j] += hp * dp;
                    acc += dp * w2.data[p * out + j];
                }
                dh1[i * h + p] = if z1[i * h + p] > 0.0 { acc } else { 0.0 };
            }
        }
        for i in 0..b {
            for j in 0..h { b1.grad[j] += dh1[i * h + j]; }
            for p in 0..inp {
                let xp = xs[i * inp + p];
                for j in 0..h { w1.grad[p * h + j] += xp * dh1[i * h + j]; }
            }
        }
        step += 1;
        adamw_step(&mut [&mut w1, &mut b1, &mut w2, &mut b2], step, 0.003, 0.9, 0.999, 1e-8, 0.01);
        loss
    };

    for _ in 0..5 { run_one(); }
    let mut times = Vec::with_capacity(25);
    let mut checksum = 0.0;
    for _ in 0..25 {
        let t0 = Instant::now();
        checksum = run_one();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("mlp_step,{:.3},{:.3},{:.8}", times[times.len() / 2], times[(times.len() * 95) / 100], checksum);
}

fn bench_rmsnorm_attn() {
    let (s, d, nh, hd) = (32, 64, 4, 16);
    let mut gamma = det_fill(d, 21, 0.4);
    for g in &mut gamma { *g += 1.0; }
    let wq = det_fill(d * d, 22, 0.2);
    let wk = det_fill(d * d, 23, 0.2);
    let wv = det_fill(d * d, 24, 0.2);
    let wo = det_fill(d * d, 25, 0.2);
    let xs = det_fill(s * d, 26, 1.0);
    let inv_scale = 1.0 / (hd as f64).sqrt();

    let run_one = || -> f64 {
        let mut xn = vec![0.0; s * d];
        for r in 0..s {
            let mut sq = 0.0;
            for c in 0..d { sq += xs[r * d + c] * xs[r * d + c]; }
            let ir = 1.0 / (sq / d as f64 + 1e-5).sqrt();
            for c in 0..d { xn[r * d + c] = xs[r * d + c] * ir * gamma[c]; }
        }
        let (mut q, mut k, mut v, mut ctx, mut out) = (vec![0.0; s * d], vec![0.0; s * d], vec![0.0; s * d], vec![0.0; s * d], vec![0.0; s * d]);
        matmul(&xn, &wq, &mut q, s, d, d);
        matmul(&xn, &wk, &mut k, s, d, d);
        matmul(&xn, &wv, &mut v, s, d, d);
        for h in 0..nh {
            let off = h * hd;
            let mut sc = vec![0.0; s];
            for i in 0..s {
                let mut mx = -1e30f64;
                for j in 0..=i {
                    let mut dot = 0.0;
                    for dd in 0..hd { dot += q[i * d + off + dd] * k[j * d + off + dd]; }
                    let val = dot * inv_scale;
                    sc[j] = val;
                    if val > mx { mx = val; }
                }
                let mut sum_e = 0.0;
                for j in 0..=i {
                    let e = (sc[j] - mx).clamp(-30.0, 0.0).exp();
                    sc[j] = e;
                    sum_e += e;
                }
                let inv_s = 1.0 / sum_e.max(1e-12);
                for j in 0..=i {
                    let w = sc[j] * inv_s;
                    for dd in 0..hd { ctx[i * d + off + dd] += w * v[j * d + off + dd]; }
                }
            }
        }
        matmul(&ctx, &wo, &mut out, s, d, d);
        out.iter().sum()
    };

    for _ in 0..10 { run_one(); }
    let mut times = Vec::with_capacity(40);
    let mut checksum = 0.0;
    for _ in 0..40 {
        let t0 = Instant::now();
        checksum = run_one();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("rmsnorm_attn,{:.3},{:.3},{:.8}", times[times.len() / 2], times[(times.len() * 95) / 100], checksum);
}

fn bench_int8_gemv() {
    let (out_dim, in_dim) = (512, 512);
    let weights = det_fill(out_dim * in_dim, 31, 0.4);
    let mut scales = vec![0.0; out_dim];
    let mut qw = vec![0i8; out_dim * in_dim];
    for o in 0..out_dim {
        let mut mx = 1e-8f64;
        for i in 0..in_dim { mx = mx.max(weights[o * in_dim + i].abs()); }
        let sc = mx / 127.0;
        scales[o] = sc;
        let inv = 1.0 / sc;
        for i in 0..in_dim {
            let q = (weights[o * in_dim + i] * inv).round().clamp(-127.0, 127.0) as i8;
            qw[o * in_dim + i] = q;
        }
    }
    let x = det_fill(in_dim, 32, 1.0);
    let matvec = || -> Vec<f64> {
        let mut out = vec![0.0; out_dim];
        for o in 0..out_dim {
            let row = &qw[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0;
            for i in 0..in_dim { acc += (row[i] as f64) * x[i]; }
            out[o] = acc * scales[o];
        }
        out
    };
    for _ in 0..15 { let _ = matvec(); }
    let mut times = Vec::with_capacity(60);
    let mut checksum = 0.0;
    for _ in 0..60 {
        let t0 = Instant::now();
        let y0 = matvec();
        let y1 = matvec();
        let y2 = matvec();
        let y3 = matvec();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        let mut acc = 0.0;
        for i in 0..out_dim { acc += y0[i] + y1[i] + y2[i] + y3[i]; }
        checksum = acc;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("int8_gemv,{:.3},{:.3},{:.8}", times[times.len() / 2], times[(times.len() * 95) / 100], checksum);
}

fn bench_adamw_sweep() {
    let mut p = Param::new(det_fill(65536, 41, 1.0));
    p.grad = det_fill(65536, 42, 0.1);
    let mut step = 0i32;
    for _ in 0..10 { step += 1; adamw_step(&mut [&mut p], step, 0.001, 0.9, 0.999, 1e-8, 0.01); }
    let mut times = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        step += 1;
        adamw_step(&mut [&mut p], step, 0.001, 0.9, 0.999, 1e-8, 0.01);
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let checksum: f64 = p.data.iter().sum();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("adamw_sweep,{:.3},{:.3},{:.8}", times[times.len() / 2], times[(times.len() * 95) / 100], checksum);
}

fn main() {
    bench_mlp_step();
    bench_rmsnorm_attn();
    bench_int8_gemv();
    bench_adamw_sweep();
}
