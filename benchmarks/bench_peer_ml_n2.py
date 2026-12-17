#!/usr/bin/env python3
"""
Fair peer ML library benchmark suite for isolated ephemeral GCP n2-standard-8 (ml-audio profile).
Compares PyTorch CPU, JAX CPU (jit), and ONNX Runtime CPU across EVERY workload with ZERO '-' gaps,
shared deterministic inputs for cross-framework numerical parity checks, warmup >= 5, median of 19 runs,
and isolated subprocess Peak RSS measurement:
  1. mlp_step:        2-layer MLP [16, 64] -> 128 ReLU -> 64 + MSE + Backward + bias-corrected AdamW
  2. matmul_gelu_128: 128x128 Matmul + Bias + tanh-GELU
  3. rmsnorm_mha:     RMSNorm + Causal Multi-Head Self-Attention (seq=32, dim=64, heads=4)
  4. int8_gemv:       4x 512x512 INT8 quantized projections
  5. adamw_sweep:     65,536-weight bias-corrected AdamW parameter update sweep
  6. rss_mb:          Isolated process peak resident memory (MB)
"""
import json
import math
import os
import resource
import statistics
import struct
import subprocess
import sys
import time
import numpy as np


def median_us(fn, warmup=5, iters=19):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return round(statistics.median(ts), 2)


def det_array(shape, salt, scale, dtype=np.float32):
    n = int(np.prod(shape))
    idx = np.arange(1, n + 1, dtype=np.float64)
    arr = np.sin(idx * 0.173 + float(salt) * 1.13) * float(scale)
    return arr.reshape(shape).astype(dtype)


def det_int8_weights():
    o = np.arange(512, dtype=np.int64)[:, None]
    i = np.arange(512, dtype=np.int64)[None, :]
    qws = []
    for p in range(4):
        q = ((o * 17 + i * 31 + p * 7) % 255) - 127
        q[:, 0] = 127
        qws.append(q.astype(np.int8))
    return np.stack(qws, axis=0)  # [4, 512, 512]


def det_int8_input_i8():
    i = np.arange(512, dtype=np.int64)
    return ((i % 7) - 3).astype(np.int8)


def det_adamw_grad(n=65536, dtype=np.float32):
    i = np.arange(n, dtype=np.float64)
    return (0.01 * ((i % 17) - 8.0)).astype(dtype)


def adamw_step_coeffs(step_num, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    bc1 = 1.0 - (b1 ** step_num)
    bc2 = 1.0 - (b2 ** step_num)
    inv_bc1 = 1.0 / bc1
    inv_sqrt_bc2 = math.sqrt(1.0 / bc2)
    eff_step = lr * inv_bc1 / inv_sqrt_bc2
    eff_eps = eps / inv_sqrt_bc2
    return np.float32(eff_step), np.float32(eff_eps)


# --- Minimal zero-dependency ONNX Protobuf builder (IR v7, opset 14) ---
def _varint(v):
    out = bytearray()
    v &= 0xFFFFFFFFFFFFFFFF
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field, wire):
    return _varint((field << 3) | wire)


def _ld(field, payload):
    return _tag(field, 2) + _varint(len(payload)) + payload


def _vi(field, val):
    return _tag(field, 0) + _varint(val)


def _f32(field, val):
    return _tag(field, 5) + struct.pack("<f", val)


def _str(field, s):
    return _ld(field, s.encode("utf-8"))


def _attr_int(name, val):
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return _str(1, name) + _vi(3, val) + _vi(20, 2)


def _attr_float(name, val):
    # AttributeProto: name=1, f=2, type=20 (FLOAT=1)
    return _str(1, name) + _f32(2, val) + _vi(20, 1)


def _attr_ints(name, vals):
    # AttributeProto: name=1, ints=8 (repeated int64), type=20 (INTS=7)
    out = _str(1, name)
    for v in vals:
        out += _vi(8, v)
    return out + _vi(20, 7)


def _node(op, inputs, outputs, attrs=()):
    b = bytearray()
    for i in inputs:
        b += _str(1, i)
    for o in outputs:
        b += _str(2, o)
    b += _str(4, op)
    for a in attrs:
        b += _ld(5, a)
    return bytes(b)


def _tensor_proto(name, arr):
    # TensorProto data_type: 1=FLOAT, 3=INT8, 7=INT64
    dt_map = {np.dtype(np.float32): 1, np.dtype(np.int8): 3, np.dtype(np.int64): 7}
    dt = dt_map[arr.dtype]
    b = bytearray()
    for d in arr.shape:
        b += _vi(1, int(d))
    b += _vi(2, dt)
    b += _str(8, name)
    b += _ld(9, np.ascontiguousarray(arr).tobytes())
    return bytes(b)


def _value_info(name, elem_type, shape):
    shape_b = bytearray()
    for d in shape:
        shape_b += _ld(1, _vi(1, int(d)))
    tt = _vi(1, elem_type) + _ld(2, bytes(shape_b))
    tp = _ld(1, tt)
    return _str(1, name) + _ld(2, tp)


def _build_onnx_model(nodes, inputs, outputs, initializers, opset=14):
    g = bytearray()
    for n in nodes:
        g += _ld(1, n)
    g += _str(2, "upml_bench")
    for init in initializers:
        g += _ld(5, init)
    for inp in inputs:
        g += _ld(11, inp)
    for out in outputs:
        g += _ld(12, out)
    opset_p = _str(1, "") + _vi(2, opset)
    m = _vi(1, 7) + _ld(8, opset_p) + _ld(7, bytes(g))
    return bytes(m)


def verify_numpy_reference():
    """Local pure-NumPy math check confirming parity formulas match benchmarks/bench_up_ml_n2.up."""
    w1 = det_array((64, 128), 1, 0.08, np.float64)
    b1 = np.zeros((128,), dtype=np.float64)
    w2 = det_array((128, 64), 2, 0.08, np.float64)
    b2 = np.zeros((64,), dtype=np.float64)
    x = det_array((16, 64), 3, 0.5, np.float64)
    y = det_array((16, 64), 4, 0.5, np.float64)
    h = np.maximum(0.0, x @ w1 + b1)
    pred = h @ w2 + b2
    diff = pred - y
    mlp_loss = float(np.mean(diff * diff))
    dp = diff * (2.0 / (16 * 64))
    dh = (dp @ w2.T) * (h > 0.0)
    dw1 = x.T @ dh
    eff_step, eff_eps = adamw_step_coeffs(1)
    m1 = 0.1 * dw1
    v1 = 0.001 * (dw1 * dw1)
    w1_new = w1 * (1.0 - 1e-3 * 0.01) - float(eff_step) * m1 / (np.sqrt(v1) + float(eff_eps))
    mlp_w1_sum = float(np.sum(w1_new))

    a128 = det_array((128, 128), 11, 0.08, np.float64)
    w128 = det_array((128, 128), 13, 0.08, np.float64)
    b128 = det_array((128,), 15, 0.02, np.float64)
    z = a128 @ w128 + b128
    c = math.sqrt(2.0 / math.pi)
    mg = 0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * z * z * z)))
    mg_sum = float(np.sum(mg))

    seq_x = det_array((32, 64), 21, 0.2, np.float64)
    wq = det_array((64, 64), 23, 0.1, np.float64)
    wk = det_array((64, 64), 25, 0.1, np.float64)
    wv = det_array((64, 64), 27, 0.1, np.float64)
    rms = 1.0 / np.sqrt(np.mean(seq_x * seq_x, axis=-1, keepdims=True) + 1e-5)
    xn = seq_x * rms
    q = (xn @ wq).reshape(32, 4, 16).transpose(1, 0, 2)
    k = (xn @ wk).reshape(32, 4, 16).transpose(1, 0, 2)
    v = (xn @ wv).reshape(32, 4, 16).transpose(1, 0, 2)
    sc = (q @ k.transpose(0, 2, 1)) / math.sqrt(16.0)
    mask = np.tril(np.ones((32, 32), dtype=bool))[None, :, :]
    sc = np.where(mask, sc, -1e9)
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    attn = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
    mha_sum = float(np.sum(attn @ v))

    qws = det_int8_weights()
    xv = det_int8_input_i8().astype(np.float64) * 0.125
    i8_sum = float(sum(np.sum((qws[p].astype(np.float64) @ xv) * 0.001) for p in range(4)))

    pw = det_array((65536,), 55, 0.1, np.float64)
    pg = det_adamw_grad(65536, np.float64)
    pm = 0.1 * pg
    pv = 0.001 * (pg * pg)
    pw_new = pw * (1.0 - 1e-3 * 0.01) - float(eff_step) * pm / (np.sqrt(pv) + float(eff_eps))
    aw_sum = float(np.sum(pw_new))

    return {
        "parity_mlp_loss": round(mlp_loss, 8),
        "parity_mlp_w1_sum": round(mlp_w1_sum, 6),
        "parity_matmul_gelu_sum": round(mg_sum, 6),
        "parity_rmsnorm_mha_sum": round(mha_sum, 6),
        "parity_int8_gemv_sum": round(i8_sum, 6),
        "parity_adamw_sum": round(aw_sum, 6),
    }


def run_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(1)

    # 1. 2-Layer MLP Train Step ([16, 64] -> 128 ReLU -> 64 MSE + Bwd + AdamW)
    mlp = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
    with torch.no_grad():
        mlp[0].weight.copy_(torch.from_numpy(det_array((64, 128), 1, 0.08).T.copy()))
        mlp[0].bias.zero_()
        mlp[2].weight.copy_(torch.from_numpy(det_array((128, 64), 2, 0.08).T.copy()))
        mlp[2].bias.zero_()
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    tx = torch.from_numpy(det_array((16, 64), 3, 0.5))
    ty = torch.from_numpy(det_array((16, 64), 4, 0.5))

    # Parity step 1
    opt.zero_grad(set_to_none=True)
    loss1 = F.mse_loss(mlp(tx), ty)
    parity_mlp_loss = float(loss1.item())
    loss1.backward()
    opt.step()
    parity_mlp_w1_sum = float(mlp[0].weight.detach().sum().item())

    def mlp_step():
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(mlp(tx), ty)
        loss.backward()
        opt.step()

    # 2. Matmul + Bias + tanh-GELU (128x128)
    a128 = torch.from_numpy(det_array((128, 128), 11, 0.08))
    w128 = torch.from_numpy(det_array((128, 128), 13, 0.08))
    b128 = torch.from_numpy(det_array((128,), 15, 0.02))

    def matmul_gelu():
        return F.gelu(a128 @ w128 + b128, approximate="tanh")

    parity_matmul_gelu_sum = float(matmul_gelu().sum().item())

    # 3. RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, heads=4)
    seq_x = torch.from_numpy(det_array((1, 32, 64), 21, 0.2))
    rn_w = torch.ones(64, dtype=torch.float32)
    wq = torch.from_numpy(det_array((64, 64), 23, 0.1))
    wk = torch.from_numpy(det_array((64, 64), 25, 0.1))
    wv = torch.from_numpy(det_array((64, 64), 27, 0.1))

    def rmsnorm_mha():
        rms = torch.rsqrt(seq_x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        xn = seq_x * rms * rn_w
        q = (xn @ wq).view(1, 32, 4, 16).transpose(1, 2)
        k = (xn @ wk).view(1, 32, 4, 16).transpose(1, 2)
        v = (xn @ wv).view(1, 32, 4, 16).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    parity_rmsnorm_mha_sum = float(rmsnorm_mha().sum().item())

    # 4. INT8 Quantized GEMV (4x 512x512 projections)
    qw = torch.from_numpy(det_int8_weights())
    sc = torch.full((4, 512), 0.001, dtype=torch.float32)
    xv = torch.from_numpy(det_int8_input_i8().astype(np.float32) * 0.125)

    def int8_gemv():
        acc = (qw[0].to(torch.float32) @ xv) * sc[0]
        for i in range(1, 4):
            acc = acc + (qw[i].to(torch.float32) @ xv) * sc[i]
        return acc

    parity_int8_gemv_sum = float(int8_gemv().sum().item())

    # 5. AdamW Parameter Sweep (65,536 weights, exact bias-corrected AdamW)
    pw = torch.nn.Parameter(torch.from_numpy(det_array((65536,), 55, 0.1)))
    pg = torch.from_numpy(det_adamw_grad(65536, np.float32))
    opt_aw = torch.optim.AdamW([pw], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    pw.grad = pg
    opt_aw.step()
    parity_adamw_sum = float(pw.detach().sum().item())

    def adamw_sweep():
        pw.grad = pg
        opt_aw.step()

    return {
        "version": f"PyTorch {torch.__version__} (1 thread)",
        "mlp_step_us": median_us(mlp_step, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "parity": {
            "mlp_loss": round(parity_mlp_loss, 8),
            "mlp_w1_sum": round(parity_mlp_w1_sum, 6),
            "matmul_gelu_sum": round(parity_matmul_gelu_sum, 6),
            "rmsnorm_mha_sum": round(parity_rmsnorm_mha_sum, 6),
            "int8_gemv_sum": round(parity_int8_gemv_sum, 6),
            "adamw_sum": round(parity_adamw_sum, 6),
        },
    }


def run_jax():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import jax
    import jax.numpy as jnp

    # 1. 2-Layer MLP Train Step (jit + value_and_grad + bias-corrected AdamW)
    w1 = jnp.asarray(det_array((64, 128), 1, 0.08))
    b1 = jnp.zeros((128,), dtype=jnp.float32)
    w2 = jnp.asarray(det_array((128, 64), 2, 0.08))
    b2 = jnp.zeros((64,), dtype=jnp.float32)
    tx = jnp.asarray(det_array((16, 64), 3, 0.5))
    ty = jnp.asarray(det_array((16, 64), 4, 0.5))
    params = (w1, b1, w2, b2)
    m_st = tuple(jnp.zeros_like(p) for p in params)
    v_st = tuple(jnp.zeros_like(p) for p in params)

    def mlp_loss(ps, x, y):
        h = jax.nn.relu(x @ ps[0] + ps[1])
        pred = h @ ps[2] + ps[3]
        return jnp.mean((pred - y) ** 2)

    @jax.jit
    def mlp_step_jit(ps, ms, vs, step_num, x, y):
        loss, gs = jax.value_and_grad(mlp_loss)(ps, x, y)
        bc1 = 1.0 - (0.9 ** step_num)
        bc2 = 1.0 - (0.999 ** step_num)
        eff_step = 1e-3 * jnp.sqrt(bc2) / bc1
        eff_eps = 1e-8 * jnp.sqrt(bc2)
        new_ms = tuple(0.9 * m + 0.1 * g for m, g in zip(ms, gs))
        new_vs = tuple(0.999 * v + 0.001 * (g * g) for v, g in zip(vs, gs))
        new_ps = tuple(
            p * (1.0 - 1e-3 * 0.01) - eff_step * nm / (jnp.sqrt(nv) + eff_eps)
            for p, nm, nv in zip(ps, new_ms, new_vs)
        )
        return new_ps, new_ms, new_vs, loss

    st_box = [params, m_st, v_st, 1]
    np_, nm_, nv_, loss1 = mlp_step_jit(st_box[0], st_box[1], st_box[2], jnp.float32(1.0), tx, ty)
    np_[0].block_until_ready()
    parity_mlp_loss = float(loss1)
    parity_mlp_w1_sum = float(jnp.sum(np_[0]))
    st_box = [np_, nm_, nv_, 2]

    def mlp_step():
        np_, nm_, nv_, _ = mlp_step_jit(st_box[0], st_box[1], st_box[2], jnp.float32(st_box[3]), tx, ty)
        np_[0].block_until_ready()
        st_box[0], st_box[1], st_box[2], st_box[3] = np_, nm_, nv_, st_box[3] + 1

    # 2. Matmul + Bias + tanh-GELU (128x128)
    a128 = jnp.asarray(det_array((128, 128), 11, 0.08))
    w128 = jnp.asarray(det_array((128, 128), 13, 0.08))
    b128 = jnp.asarray(det_array((128,), 15, 0.02))

    @jax.jit
    def matmul_gelu_jit(a, w, b):
        return jax.nn.gelu(a @ w + b, approximate=True)

    mg_out = matmul_gelu_jit(a128, w128, b128)
    mg_out.block_until_ready()
    parity_matmul_gelu_sum = float(jnp.sum(mg_out))

    def matmul_gelu():
        matmul_gelu_jit(a128, w128, b128).block_until_ready()

    # 3. RMSNorm + Causal MHA (seq=32, dim=64, heads=4)
    seq_x = jnp.asarray(det_array((32, 64), 21, 0.2))
    rn_w = jnp.ones((64,), dtype=jnp.float32)
    wq = jnp.asarray(det_array((64, 64), 23, 0.1))
    wk = jnp.asarray(det_array((64, 64), 25, 0.1))
    wv = jnp.asarray(det_array((64, 64), 27, 0.1))
    mask = jnp.tril(jnp.ones((32, 32), dtype=bool))

    @jax.jit
    def rmsnorm_mha_jit(x, rw, qm, km, vm):
        rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
        xn = x * rms * rw
        q = (xn @ qm).reshape(32, 4, 16).transpose(1, 0, 2)
        k = (xn @ km).reshape(32, 4, 16).transpose(1, 0, 2)
        v = (xn @ vm).reshape(32, 4, 16).transpose(1, 0, 2)
        scores = jnp.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(16.0)
        scores = jnp.where(mask[None, :, :], scores, -1e9)
        attn = jax.nn.softmax(scores, axis=-1)
        return jnp.matmul(attn, v)

    mha_out = rmsnorm_mha_jit(seq_x, rn_w, wq, wk, wv)
    mha_out.block_until_ready()
    parity_rmsnorm_mha_sum = float(jnp.sum(mha_out))

    def rmsnorm_mha():
        rmsnorm_mha_jit(seq_x, rn_w, wq, wk, wv).block_until_ready()

    # 4. INT8 Quantized GEMV (4x 512x512 projections)
    qw = jnp.asarray(det_int8_weights())
    sc = jnp.full((4, 512), 0.001, dtype=jnp.float32)
    xv = jnp.asarray(det_int8_input_i8().astype(np.float32) * 0.125)

    @jax.jit
    def int8_gemv_jit(q_arr, scales, x):
        acc = (q_arr[0].astype(jnp.float32) @ x) * scales[0]
        for i in range(1, 4):
            acc = acc + (q_arr[i].astype(jnp.float32) @ x) * scales[i]
        return acc

    i8_out = int8_gemv_jit(qw, sc, xv)
    i8_out.block_until_ready()
    parity_int8_gemv_sum = float(jnp.sum(i8_out))

    def int8_gemv():
        int8_gemv_jit(qw, sc, xv).block_until_ready()

    # 5. AdamW Parameter Sweep (65,536 weights, exact bias-corrected AdamW)
    pw = jnp.asarray(det_array((65536,), 55, 0.1))
    pg = jnp.asarray(det_adamw_grad(65536, np.float32))
    pm = jnp.zeros((65536,), dtype=jnp.float32)
    pv = jnp.zeros((65536,), dtype=jnp.float32)

    @jax.jit
    def adamw_jit(w, g, m, v, step_num):
        bc1 = 1.0 - (0.9 ** step_num)
        bc2 = 1.0 - (0.999 ** step_num)
        eff_step = 1e-3 * jnp.sqrt(bc2) / bc1
        eff_eps = 1e-8 * jnp.sqrt(bc2)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        w = w * (1.0 - 1e-3 * 0.01) - eff_step * m / (jnp.sqrt(v) + eff_eps)
        return w, m, v

    nw, nm, nv = adamw_jit(pw, pg, pm, pv, jnp.float32(1.0))
    nw.block_until_ready()
    parity_adamw_sum = float(jnp.sum(nw))
    aw_box = [nw, nm, nv, 2]

    def adamw_sweep():
        nw_, nm_, nv_ = adamw_jit(aw_box[0], pg, aw_box[1], aw_box[2], jnp.float32(aw_box[3]))
        nw_.block_until_ready()
        aw_box[0], aw_box[1], aw_box[2], aw_box[3] = nw_, nm_, nv_, aw_box[3] + 1

    return {
        "version": f"JAX {jax.__version__} (CPU jit, 1 thread)",
        "mlp_step_us": median_us(mlp_step, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "parity": {
            "mlp_loss": round(parity_mlp_loss, 8),
            "mlp_w1_sum": round(parity_mlp_w1_sum, 6),
            "matmul_gelu_sum": round(parity_matmul_gelu_sum, 6),
            "rmsnorm_mha_sum": round(parity_rmsnorm_mha_sum, 6),
            "int8_gemv_sum": round(parity_int8_gemv_sum, 6),
            "adamw_sum": round(parity_adamw_sum, 6),
        },
    }


def _add_adamw_nodes(nodes, p, g, m, v, p_out, m_out, v_out, tag):
    nodes.extend([
        _node("Mul", [m, "b1"], [f"{tag}_mb"]),
        _node("Mul", [g, "ob1"], [f"{tag}_gb"]),
        _node("Add", [f"{tag}_mb", f"{tag}_gb"], [m_out]),
        _node("Mul", [v, "b2"], [f"{tag}_vb"]),
        _node("Mul", [g, g], [f"{tag}_g2"]),
        _node("Mul", [f"{tag}_g2", "ob2"], [f"{tag}_g2b"]),
        _node("Add", [f"{tag}_vb", f"{tag}_g2b"], [v_out]),
        _node("Sqrt", [v_out], [f"{tag}_sv"]),
        _node("Add", [f"{tag}_sv", "eff_eps"], [f"{tag}_den"]),
        _node("Div", [m_out, f"{tag}_den"], [f"{tag}_upd"]),
        _node("Mul", [f"{tag}_upd", "eff_step"], [f"{tag}_st"]),
        _node("Mul", [p, "wd"], [f"{tag}_wd"]),
        _node("Sub", [f"{tag}_wd", f"{tag}_st"], [p_out]),
    ])


def run_ort():
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def make_sess(model_bytes):
        return ort.InferenceSession(model_bytes, sess_options=so, providers=["CPUExecutionProvider"])

    # 1. Full 2-Layer MLP Forward + Backward + Bias-Corrected AdamW (w1, b1, w2, b2)
    w1 = det_array((64, 128), 1, 0.08)
    b1 = np.zeros((128,), dtype=np.float32)
    w2 = det_array((128, 64), 2, 0.08)
    b2 = np.zeros((64,), dtype=np.float32)
    tx = det_array((16, 64), 3, 0.5)
    ty = det_array((16, 64), 4, 0.5)

    mlp_nodes = [
        _node("MatMul", ["x", "w1"], ["z1"]),
        _node("Add", ["z1", "bias1"], ["z1b"]),
        _node("Relu", ["z1b"], ["h"]),
        _node("MatMul", ["h", "w2"], ["z2"]),
        _node("Add", ["z2", "bias2"], ["pred"]),
        _node("Sub", ["pred", "y"], ["diff"]),
        _node("Mul", ["diff", "diff"], ["diff2"]),
        _node("ReduceMean", ["diff2"], ["loss"], [_attr_int("keepdims", 0)]),
        _node("Mul", ["diff", "c2"], ["dp"]),
        _node("Transpose", ["h"], ["hT"], [_attr_ints("perm", [1, 0])]),
        _node("MatMul", ["hT", "dp"], ["dw2"]),
        _node("ReduceSum", ["dp", "ax0"], ["db2"], [_attr_int("keepdims", 0)]),
        _node("Transpose", ["w2"], ["w2T"], [_attr_ints("perm", [1, 0])]),
        _node("MatMul", ["dp", "w2T"], ["dh_raw"]),
        _node("Greater", ["h", "cz"], ["rmask"]),
        _node("Where", ["rmask", "dh_raw", "cz"], ["dh"]),
        _node("Transpose", ["x"], ["xT"], [_attr_ints("perm", [1, 0])]),
        _node("MatMul", ["xT", "dh"], ["dw1"]),
        _node("ReduceSum", ["dh", "ax0"], ["db1"], [_attr_int("keepdims", 0)]),
    ]
    _add_adamw_nodes(mlp_nodes, "w1", "dw1", "mw1", "vw1", "w1_n", "mw1_n", "vw1_n", "w1")
    _add_adamw_nodes(mlp_nodes, "bias1", "db1", "mb1", "vb1", "b1_n", "mb1_n", "vb1_n", "b1")
    _add_adamw_nodes(mlp_nodes, "w2", "dw2", "mw2", "vw2", "w2_n", "mw2_n", "vw2_n", "w2")
    _add_adamw_nodes(mlp_nodes, "bias2", "db2", "mb2", "vb2", "b2_n", "mb2_n", "vb2_n", "b2")

    m_mlp = _build_onnx_model(
        nodes=mlp_nodes,
        inputs=[
            _value_info("x", 1, [16, 64]), _value_info("y", 1, [16, 64]),
            _value_info("w1", 1, [64, 128]), _value_info("bias1", 1, [128]),
            _value_info("w2", 1, [128, 64]), _value_info("bias2", 1, [64]),
            _value_info("mw1", 1, [64, 128]), _value_info("vw1", 1, [64, 128]),
            _value_info("mb1", 1, [128]), _value_info("vb1", 1, [128]),
            _value_info("mw2", 1, [128, 64]), _value_info("vw2", 1, [128, 64]),
            _value_info("mb2", 1, [64]), _value_info("vb2", 1, [64]),
            _value_info("eff_step", 1, []), _value_info("eff_eps", 1, []),
        ],
        outputs=[
            _value_info("loss", 1, []),
            _value_info("w1_n", 1, [64, 128]), _value_info("b1_n", 1, [128]),
            _value_info("w2_n", 1, [128, 64]), _value_info("b2_n", 1, [64]),
            _value_info("mw1_n", 1, [64, 128]), _value_info("vw1_n", 1, [64, 128]),
            _value_info("mb1_n", 1, [128]), _value_info("vb1_n", 1, [128]),
            _value_info("mw2_n", 1, [128, 64]), _value_info("vw2_n", 1, [128, 64]),
            _value_info("mb2_n", 1, [64]), _value_info("vb2_n", 1, [64]),
        ],
        initializers=[
            _tensor_proto("c2", np.array(2.0 / (16 * 64), dtype=np.float32)),
            _tensor_proto("cz", np.array(0.0, dtype=np.float32)),
            _tensor_proto("ax0", np.array([0], dtype=np.int64)),
            _tensor_proto("b1", np.array(0.9, dtype=np.float32)),
            _tensor_proto("ob1", np.array(0.1, dtype=np.float32)),
            _tensor_proto("b2", np.array(0.999, dtype=np.float32)),
            _tensor_proto("ob2", np.array(0.001, dtype=np.float32)),
            _tensor_proto("wd", np.array(1.0 - 1e-3 * 0.01, dtype=np.float32)),
        ],
    )
    s_mlp = make_sess(m_mlp)
    mlp_st = {
        "w1": w1, "bias1": b1, "w2": w2, "bias2": b2,
        "mw1": np.zeros_like(w1), "vw1": np.zeros_like(w1),
        "mb1": np.zeros_like(b1), "vb1": np.zeros_like(b1),
        "mw2": np.zeros_like(w2), "vw2": np.zeros_like(w2),
        "mb2": np.zeros_like(b2), "vb2": np.zeros_like(b2),
        "step": 1,
    }

    def run_mlp_once():
        es, ee = adamw_step_coeffs(mlp_st["step"])
        outs = s_mlp.run(None, {
            "x": tx, "y": ty,
            "w1": mlp_st["w1"], "bias1": mlp_st["bias1"],
            "w2": mlp_st["w2"], "bias2": mlp_st["bias2"],
            "mw1": mlp_st["mw1"], "vw1": mlp_st["vw1"],
            "mb1": mlp_st["mb1"], "vb1": mlp_st["vb1"],
            "mw2": mlp_st["mw2"], "vw2": mlp_st["vw2"],
            "mb2": mlp_st["mb2"], "vb2": mlp_st["vb2"],
            "eff_step": np.array(es, dtype=np.float32),
            "eff_eps": np.array(ee, dtype=np.float32),
        })
        (
            loss_v,
            mlp_st["w1"], mlp_st["bias1"], mlp_st["w2"], mlp_st["bias2"],
            mlp_st["mw1"], mlp_st["vw1"], mlp_st["mb1"], mlp_st["vb1"],
            mlp_st["mw2"], mlp_st["vw2"], mlp_st["mb2"], mlp_st["vb2"],
        ) = outs
        mlp_st["step"] += 1
        return float(loss_v)

    parity_mlp_loss = run_mlp_once()
    parity_mlp_w1_sum = float(np.sum(mlp_st["w1"]))

    # 2. Matmul + Bias + tanh-GELU (128x128)
    a128 = det_array((128, 128), 11, 0.08)
    w128 = det_array((128, 128), 13, 0.08)
    b128 = det_array((128,), 15, 0.02)
    m_mg = _build_onnx_model(
        nodes=[
            _node("MatMul", ["a", "w"], ["mm"]),
            _node("Add", ["mm", "b"], ["z"]),
            _node("Mul", ["z", "z"], ["z2"]),
            _node("Mul", ["z2", "z"], ["z3"]),
            _node("Mul", ["z3", "c044"], ["cz3"]),
            _node("Add", ["z", "cz3"], ["inner"]),
            _node("Mul", ["inner", "s2pi"], ["u"]),
            _node("Tanh", ["u"], ["th"]),
            _node("Add", ["th", "one"], ["tp1"]),
            _node("Mul", ["z", "half"], ["zh"]),
            _node("Mul", ["zh", "tp1"], ["out"]),
        ],
        inputs=[_value_info("a", 1, [128, 128])],
        outputs=[_value_info("out", 1, [128, 128])],
        initializers=[
            _tensor_proto("w", w128), _tensor_proto("b", b128),
            _tensor_proto("c044", np.array(0.044715, dtype=np.float32)),
            _tensor_proto("s2pi", np.array(math.sqrt(2.0 / math.pi), dtype=np.float32)),
            _tensor_proto("one", np.array(1.0, dtype=np.float32)),
            _tensor_proto("half", np.array(0.5, dtype=np.float32)),
        ],
    )
    s_mg = make_sess(m_mg)

    def matmul_gelu():
        return s_mg.run(None, {"a": a128})[0]

    parity_matmul_gelu_sum = float(np.sum(matmul_gelu()))

    # 3. RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, heads=4)
    seq_x = det_array((32, 64), 21, 0.2)
    rn_w = np.ones((64,), dtype=np.float32)
    wq = det_array((64, 64), 23, 0.1)
    wk = det_array((64, 64), 25, 0.1)
    wv = det_array((64, 64), 27, 0.1)
    causal_add = np.where(np.tril(np.ones((32, 32), dtype=bool)), 0.0, -1e9).astype(np.float32)[None, :, :]
    sh_4 = np.array([32, 4, 16], dtype=np.int64)
    m_mha = _build_onnx_model(
        nodes=[
            _node("Mul", ["x", "x"], ["x2"]),
            _node("ReduceMean", ["x2"], ["ms"], [_attr_ints("axes", [-1]), _attr_int("keepdims", 1)]),
            _node("Add", ["ms", "eps"], ["mse"]),
            _node("Sqrt", ["mse"], ["rms"]),
            _node("Div", ["x", "rms"], ["xn0"]),
            _node("Mul", ["xn0", "rnw"], ["xn"]),
            _node("MatMul", ["xn", "wq"], ["q0"]),
            _node("MatMul", ["xn", "wk"], ["k0"]),
            _node("MatMul", ["xn", "wv"], ["v0"]),
            _node("Reshape", ["q0", "sh4"], ["q1"]),
            _node("Reshape", ["k0", "sh4"], ["k1"]),
            _node("Reshape", ["v0", "sh4"], ["v1"]),
            _node("Transpose", ["q1"], ["q"], [_attr_ints("perm", [1, 0, 2])]),
            _node("Transpose", ["k1"], ["kT"], [_attr_ints("perm", [1, 2, 0])]),
            _node("Transpose", ["v1"], ["v"], [_attr_ints("perm", [1, 0, 2])]),
            _node("MatMul", ["q", "kT"], ["sc0"]),
            _node("Mul", ["sc0", "invS"], ["sc1"]),
            _node("Add", ["sc1", "cmask"], ["sc2"]),
            _node("Softmax", ["sc2"], ["attn"], [_attr_int("axis", -1)]),
            _node("MatMul", ["attn", "v"], ["out"]),
        ],
        inputs=[_value_info("x", 1, [32, 64])],
        outputs=[_value_info("out", 1, [4, 32, 16])],
        initializers=[
            _tensor_proto("eps", np.array(1e-5, dtype=np.float32)),
            _tensor_proto("rnw", rn_w), _tensor_proto("wq", wq), _tensor_proto("wk", wk), _tensor_proto("wv", wv),
            _tensor_proto("sh4", sh_4),
            _tensor_proto("invS", np.array(1.0 / math.sqrt(16.0), dtype=np.float32)),
            _tensor_proto("cmask", causal_add),
        ],
    )
    s_mha = make_sess(m_mha)

    def rmsnorm_mha():
        return s_mha.run(None, {"x": seq_x})[0]

    parity_rmsnorm_mha_sum = float(np.sum(rmsnorm_mha()))

    # 4. INT8 Quantized GEMV (4x 512x512 via native ONNX MatMulInteger, exact parity!)
    qx = det_int8_input_i8().reshape(1, 512)
    qws = det_int8_weights()
    # qx represents x / 0.125 and qw represents W / 0.001 => combined scale = 0.000125
    sc_comb = np.full((1, 512), 0.001 * 0.125, dtype=np.float32)
    nodes_q = []
    inits_q = [_tensor_proto("sc", sc_comb)]
    for i in range(4):
        inits_q.append(_tensor_proto(f"qw{i}", np.ascontiguousarray(qws[i].T)))
        nodes_q.append(_node("MatMulInteger", ["qx", f"qw{i}"], [f"yi{i}"]))
        nodes_q.append(_node("Cast", [f"yi{i}"], [f"yf{i}"], [_attr_int("to", 1)]))
        nodes_q.append(_node("Mul", [f"yf{i}", "sc"], [f"yo{i}"]))
    nodes_q.append(_node("Add", ["yo0", "yo1"], ["s01"]))
    nodes_q.append(_node("Add", ["yo2", "yo3"], ["s23"]))
    nodes_q.append(_node("Add", ["s01", "s23"], ["out"]))
    m_i8 = _build_onnx_model(
        nodes=nodes_q,
        inputs=[_value_info("qx", 3, [1, 512])],
        outputs=[_value_info("out", 1, [1, 512])],
        initializers=inits_q,
    )
    s_i8 = make_sess(m_i8)

    def int8_gemv():
        return s_i8.run(None, {"qx": qx})[0]

    parity_int8_gemv_sum = float(np.sum(int8_gemv()))

    # 5. AdamW Parameter Sweep (65,536 weights, exact bias-corrected AdamW)
    pw = det_array((65536,), 55, 0.1)
    pg = det_adamw_grad(65536, np.float32)
    pm = np.zeros((65536,), dtype=np.float32)
    pv = np.zeros((65536,), dtype=np.float32)
    aw_nodes = []
    _add_adamw_nodes(aw_nodes, "w", "g", "m", "v", "w_new", "m_new", "v_new", "aw")
    m_aw = _build_onnx_model(
        nodes=aw_nodes,
        inputs=[
            _value_info("w", 1, [65536]), _value_info("g", 1, [65536]),
            _value_info("m", 1, [65536]), _value_info("v", 1, [65536]),
            _value_info("eff_step", 1, []), _value_info("eff_eps", 1, []),
        ],
        outputs=[
            _value_info("w_new", 1, [65536]), _value_info("m_new", 1, [65536]), _value_info("v_new", 1, [65536]),
        ],
        initializers=[
            _tensor_proto("b1", np.array(0.9, dtype=np.float32)),
            _tensor_proto("ob1", np.array(0.1, dtype=np.float32)),
            _tensor_proto("b2", np.array(0.999, dtype=np.float32)),
            _tensor_proto("ob2", np.array(0.001, dtype=np.float32)),
            _tensor_proto("wd", np.array(1.0 - 1e-3 * 0.01, dtype=np.float32)),
        ],
    )
    s_aw = make_sess(m_aw)
    aw_st = [pw, pm, pv, 1]

    def adamw_sweep():
        es, ee = adamw_step_coeffs(aw_st[3])
        nw, nm, nv = s_aw.run(None, {
            "w": aw_st[0], "g": pg, "m": aw_st[1], "v": aw_st[2],
            "eff_step": np.array(es, dtype=np.float32),
            "eff_eps": np.array(ee, dtype=np.float32),
        })
        aw_st[0], aw_st[1], aw_st[2], aw_st[3] = nw, nm, nv, aw_st[3] + 1

    adamw_sweep()
    parity_adamw_sum = float(np.sum(aw_st[0]))

    return {
        "version": f"ONNX Runtime {ort.__version__} (CPU, 1 thread)",
        "mlp_step_us": median_us(run_mlp_once, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "parity": {
            "mlp_loss": round(parity_mlp_loss, 8),
            "mlp_w1_sum": round(parity_mlp_w1_sum, 6),
            "matmul_gelu_sum": round(parity_matmul_gelu_sum, 6),
            "rmsnorm_mha_sum": round(parity_rmsnorm_mha_sum, 6),
            "int8_gemv_sum": round(parity_int8_gemv_sum, 6),
            "adamw_sum": round(parity_adamw_sum, 6),
        },
    }


def run_tensorflow():
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    # 1. 2-Layer MLP Train Step (Fwd + Bwd + bias-corrected AdamW)
    w1 = tf.Variable(det_array((64, 128), 1, 0.08))
    b1 = tf.Variable(np.zeros((128,), dtype=np.float32))
    w2 = tf.Variable(det_array((128, 64), 2, 0.08))
    b2 = tf.Variable(np.zeros((64,), dtype=np.float32))
    tx = tf.constant(det_array((16, 64), 3, 0.5))
    ty = tf.constant(det_array((16, 64), 4, 0.5))
    params = [w1, b1, w2, b2]
    m_st = [tf.Variable(tf.zeros_like(p)) for p in params]
    v_st = [tf.Variable(tf.zeros_like(p)) for p in params]
    step_v = tf.Variable(1.0, dtype=tf.float32)

    @tf.function
    def mlp_step_fn():
        with tf.GradientTape() as tape:
            h = tf.nn.relu(tf.matmul(tx, w1) + b1)
            pred = tf.matmul(h, w2) + b2
            loss = tf.reduce_mean(tf.square(pred - ty))
        grads = tape.gradient(loss, params)
        s = step_v.read_value()
        bc1 = 1.0 - tf.pow(0.9, s)
        bc2 = 1.0 - tf.pow(0.999, s)
        eff_step = 1e-3 * tf.sqrt(bc2) / bc1
        eff_eps = 1e-8 * tf.sqrt(bc2)
        for p, g, m, v in zip(params, grads, m_st, v_st):
            m.assign(0.9 * m + 0.1 * g)
            v.assign(0.999 * v + 0.001 * tf.square(g))
            p.assign(p * (1.0 - 1e-3 * 0.01) - eff_step * m / (tf.sqrt(v) + eff_eps))
        step_v.assign_add(1.0)
        return loss

    parity_mlp_loss = float(mlp_step_fn().numpy())
    parity_mlp_w1_sum = float(tf.reduce_sum(w1).numpy())

    # 2. Matmul + Bias + tanh-GELU (128x128)
    a128 = tf.constant(det_array((128, 128), 11, 0.08))
    w128 = tf.constant(det_array((128, 128), 13, 0.08))
    b128 = tf.constant(det_array((128,), 15, 0.02))

    @tf.function
    def matmul_gelu_fn():
        return tf.nn.gelu(tf.matmul(a128, w128) + b128, approximate=True)

    parity_matmul_gelu_sum = float(tf.reduce_sum(matmul_gelu_fn()).numpy())

    # 3. RMSNorm + Causal MHA (seq=32, dim=64, heads=4)
    seq_x = tf.constant(det_array((32, 64), 21, 0.2))
    wq = tf.constant(det_array((64, 64), 23, 0.1))
    wk = tf.constant(det_array((64, 64), 25, 0.1))
    wv = tf.constant(det_array((64, 64), 27, 0.1))
    cmask = tf.constant(np.where(np.tril(np.ones((32, 32), dtype=bool)), 0.0, -1e9).astype(np.float32)[None, :, :])

    @tf.function
    def rmsnorm_mha_fn():
        rms = tf.math.rsqrt(tf.reduce_mean(tf.square(seq_x), axis=-1, keepdims=True) + 1e-5)
        xn = seq_x * rms
        q = tf.transpose(tf.reshape(tf.matmul(xn, wq), (32, 4, 16)), (1, 0, 2))
        k = tf.transpose(tf.reshape(tf.matmul(xn, wk), (32, 4, 16)), (1, 0, 2))
        v = tf.transpose(tf.reshape(tf.matmul(xn, wv), (32, 4, 16)), (1, 0, 2))
        sc = tf.matmul(q, k, transpose_b=True) * np.float32(1.0 / math.sqrt(16.0)) + cmask
        attn = tf.nn.softmax(sc, axis=-1)
        return tf.matmul(attn, v)

    parity_rmsnorm_mha_sum = float(tf.reduce_sum(rmsnorm_mha_fn()).numpy())

    # 4. INT8 Quantized GEMV (4x 512x512)
    qw = tf.constant(det_int8_weights())
    xv = tf.constant(det_int8_input_i8().astype(np.float32).reshape(512, 1) * 0.125)

    @tf.function
    def int8_gemv_fn():
        acc = tf.matmul(tf.cast(qw[0], tf.float32), xv) * 0.001
        for i in range(1, 4):
            acc = acc + tf.matmul(tf.cast(qw[i], tf.float32), xv) * 0.001
        return acc

    parity_int8_gemv_sum = float(tf.reduce_sum(int8_gemv_fn()).numpy())

    # 5. AdamW Parameter Sweep (65,536 weights)
    pw = tf.Variable(det_array((65536,), 55, 0.1))
    pg = tf.constant(det_adamw_grad(65536, np.float32))
    pm = tf.Variable(tf.zeros((65536,), dtype=tf.float32))
    pv = tf.Variable(tf.zeros((65536,), dtype=tf.float32))
    aw_s = tf.Variable(1.0, dtype=tf.float32)

    @tf.function
    def adamw_fn():
        s = aw_s.read_value()
        bc1 = 1.0 - tf.pow(0.9, s)
        bc2 = 1.0 - tf.pow(0.999, s)
        eff_step = 1e-3 * tf.sqrt(bc2) / bc1
        eff_eps = 1e-8 * tf.sqrt(bc2)
        pm.assign(0.9 * pm + 0.1 * pg)
        pv.assign(0.999 * pv + 0.001 * tf.square(pg))
        pw.assign(pw * (1.0 - 1e-3 * 0.01) - eff_step * pm / (tf.sqrt(pv) + eff_eps))
        aw_s.assign_add(1.0)

    adamw_fn()
    parity_adamw_sum = float(tf.reduce_sum(pw).numpy())

    return {
        "version": f"TensorFlow {tf.__version__} (CPU graph, 1 thread)",
        "mlp_step_us": median_us(lambda: mlp_step_fn().numpy(), warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(lambda: matmul_gelu_fn().numpy(), warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(lambda: rmsnorm_mha_fn().numpy(), warmup=5, iters=19),
        "int8_gemv_us": median_us(lambda: int8_gemv_fn().numpy(), warmup=5, iters=19),
        "adamw_sweep_us": median_us(lambda: adamw_fn(), warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "parity": {
            "mlp_loss": round(parity_mlp_loss, 8),
            "mlp_w1_sum": round(parity_mlp_w1_sum, 6),
            "matmul_gelu_sum": round(parity_matmul_gelu_sum, 6),
            "rmsnorm_mha_sum": round(parity_rmsnorm_mha_sum, 6),
            "int8_gemv_sum": round(parity_int8_gemv_sum, 6),
            "adamw_sum": round(parity_adamw_sum, 6),
        },
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "--verify-math":
        print(json.dumps(verify_numpy_reference(), indent=2))
    elif mode == "torch":
        print(json.dumps(run_torch()))
    elif mode == "jax":
        print(json.dumps(run_jax()))
    elif mode == "ort":
        print(json.dumps(run_ort()))
    elif mode == "tf":
        print(json.dumps(run_tensorflow()))
    else:
        # Isolate each peer library into its own subprocess for clean RSS & thread isolation!
        out = {}
        for peer in ("torch", "jax", "ort"):
            r = subprocess.run([sys.executable, __file__, peer], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"ERROR running {peer}: {r.stderr}", file=sys.stderr)
                sys.exit(1)
            out[peer] = json.loads(r.stdout.strip().splitlines()[-1])
        # Optional TensorFlow CPU peer (included automatically when installed in bench-venv)
        r_tf = subprocess.run([sys.executable, __file__, "tf"], capture_output=True, text=True)
        if r_tf.returncode == 0:
            lines = [ln for ln in r_tf.stdout.strip().splitlines() if ln.strip().startswith("{")]
            if lines:
                out["tf"] = json.loads(lines[-1])
        print(json.dumps(out, indent=2))
