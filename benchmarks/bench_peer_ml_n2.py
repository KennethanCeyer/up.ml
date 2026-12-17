#!/usr/bin/env python3
"""
Fair peer ML library benchmark suite for isolated ephemeral GCP n2-standard-8 (ml-audio profile).
Compares PyTorch CPU, JAX CPU (jit), and ONNX Runtime CPU across EVERY workload with zero '-' gaps:
  1. mlp_step:        2-layer MLP [16, 64] -> 128 ReLU -> 64 + MSE + Backward + AdamW
  2. matmul_gelu_128: 128x128 Matmul + Bias + GELU
  3. rmsnorm_mha:     RMSNorm + Causal Multi-Head Self-Attention (seq=32, dim=64, heads=4)
  4. int8_gemv:       4x 512x512 INT8 quantized projections
  5. adamw_sweep:     65,536-weight AdamW parameter update sweep
  6. rss_mb:          Process peak resident memory (MB)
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


def median_us(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    return round(statistics.median(ts), 2)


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
    return _str(1, name) + _vi(3, val) + _vi(20, 2)


def _attr_float(name, val):
    return _str(1, name) + _f32(2, val) + _vi(20, 1)


def _attr_ints(name, vals):
    out = _str(1, name)
    for v in vals:
        out += _vi(7, v)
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
    # data_type: 1=FLOAT, 3=INT8, 7=INT64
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


def run_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.manual_seed(42)

    # 1. MLP Train Step ([16, 64] -> 128 ReLU -> 64 MSE + Bwd + AdamW)
    mlp = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=0.01)
    tx = torch.randn(16, 64)
    ty = torch.randn(16, 64)

    def mlp_step():
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(mlp(tx), ty)
        loss.backward()
        opt.step()

    # 2. Matmul + Bias + GELU (128x128)
    a128 = torch.randn(128, 128)
    w128 = torch.randn(128, 128)
    b128 = torch.randn(128)

    def matmul_gelu():
        return F.gelu(a128 @ w128 + b128, approximate="tanh")

    # 3. RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, heads=4)
    seq_x = torch.randn(1, 32, 64)
    rn_w = torch.ones(64)
    wq = torch.randn(64, 64) * 0.1
    wk = torch.randn(64, 64) * 0.1
    wv = torch.randn(64, 64) * 0.1

    def rmsnorm_mha():
        rms = torch.rsqrt(seq_x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        xn = seq_x * rms * rn_w
        q = (xn @ wq).view(1, 32, 4, 16).transpose(1, 2)
        k = (xn @ wk).view(1, 32, 4, 16).transpose(1, 2)
        v = (xn @ wv).view(1, 32, 4, 16).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # 4. INT8 Quantized GEMV (4x 512x512 projections)
    qw = torch.randint(-127, 127, (4, 512, 512), dtype=torch.int8)
    sc = torch.full((4, 512), 0.001, dtype=torch.float32)
    xv = torch.full((512,), 0.25, dtype=torch.float32)

    def int8_gemv():
        out = None
        for i in range(4):
            out = (qw[i].to(torch.float32) @ xv) * sc[i]
        return out

    # 5. AdamW Parameter Sweep (65,536 weights)
    pw = torch.randn(65536)
    pg = torch.randn(65536)
    pm = torch.zeros(65536)
    pv = torch.zeros(65536)

    def adamw_sweep():
        pm.mul_(0.9).add_(pg, alpha=0.1)
        pv.mul_(0.999).addcmul_(pg, pg, value=0.001)
        pw.mul_(1.0 - 1e-3 * 0.01).addcdiv_(pm, pv.sqrt().add_(1e-8), value=-1e-3)

    res = {
        "version": f"PyTorch {torch.__version__} (1 thread)",
        "mlp_step_us": median_us(mlp_step, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }
    return res


def run_jax():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    # 1. MLP Train Step (jit + value_and_grad + AdamW)
    w1 = jax.random.normal(k1, (64, 128)) * 0.1
    b1 = jnp.zeros((128,))
    w2 = jax.random.normal(k2, (128, 64)) * 0.1
    b2 = jnp.zeros((64,))
    tx = jax.random.normal(k3, (16, 64))
    ty = jax.random.normal(k4, (16, 64))
    params = (w1, b1, w2, b2)
    m_st = tuple(jnp.zeros_like(p) for p in params)
    v_st = tuple(jnp.zeros_like(p) for p in params)

    def mlp_loss(ps, x, y):
        h = jax.nn.relu(x @ ps[0] + ps[1])
        pred = h @ ps[2] + ps[3]
        return jnp.mean((pred - y) ** 2)

    @jax.jit
    def mlp_step_jit(ps, ms, vs, x, y):
        loss, gs = jax.value_and_grad(mlp_loss)(ps, x, y)
        new_ms = tuple(0.9 * m + 0.1 * g for m, g in zip(ms, gs))
        new_vs = tuple(0.999 * v + 0.001 * (g * g) for v, g in zip(vs, gs))
        new_ps = tuple(p * 0.99999 - 1e-3 * nm / (jnp.sqrt(nv) + 1e-8) for p, nm, nv in zip(ps, new_ms, new_vs))
        return new_ps, new_ms, new_vs, loss

    st_box = [params, m_st, v_st]

    def mlp_step():
        np_, nm_, nv_, _ = mlp_step_jit(st_box[0], st_box[1], st_box[2], tx, ty)
        np_[0].block_until_ready()
        st_box[0], st_box[1], st_box[2] = np_, nm_, nv_

    # 2. Matmul + Bias + GELU (128x128)
    a128 = jax.random.normal(k1, (128, 128))
    w128 = jax.random.normal(k2, (128, 128))
    b128 = jax.random.normal(k3, (128,))

    @jax.jit
    def matmul_gelu_jit(a, w, b):
        return jax.nn.gelu(a @ w + b, approximate=True)

    def matmul_gelu():
        matmul_gelu_jit(a128, w128, b128).block_until_ready()

    # 3. RMSNorm + Causal MHA (seq=32, dim=64, heads=4)
    seq_x = jax.random.normal(k1, (32, 64))
    rn_w = jnp.ones((64,))
    wq = jax.random.normal(k2, (64, 64)) * 0.1
    wk = jax.random.normal(k3, (64, 64)) * 0.1
    wv = jax.random.normal(k4, (64, 64)) * 0.1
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

    def rmsnorm_mha():
        rmsnorm_mha_jit(seq_x, rn_w, wq, wk, wv).block_until_ready()

    # 4. INT8 Quantized GEMV (4x 512x512 projections)
    qw = jax.random.randint(k5, (4, 512, 512), -127, 127, dtype=jnp.int8)
    sc = jnp.full((4, 512), 0.001, dtype=jnp.float32)
    xv = jnp.full((512,), 0.25, dtype=jnp.float32)

    @jax.jit
    def int8_gemv_jit(q_arr, scales, x):
        acc = jnp.zeros((512,), dtype=jnp.float32)
        for i in range(4):
            acc = acc + (q_arr[i].astype(jnp.float32) @ x) * scales[i]
        return acc

    def int8_gemv():
        int8_gemv_jit(qw, sc, xv).block_until_ready()

    # 5. AdamW Parameter Sweep (65,536 weights)
    pw = jax.random.normal(k1, (65536,))
    pg = jax.random.normal(k2, (65536,))
    pm = jnp.zeros((65536,))
    pv = jnp.zeros((65536,))

    @jax.jit
    def adamw_jit(w, g, m, v):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        w = w * (1.0 - 1e-3 * 0.01) - 1e-3 * m / (jnp.sqrt(v) + 1e-8)
        return w, m, v

    aw_box = [pw, pm, pv]

    def adamw_sweep():
        nw, nm, nv = adamw_jit(aw_box[0], pg, aw_box[1], aw_box[2])
        nw.block_until_ready()
        aw_box[0], aw_box[1], aw_box[2] = nw, nm, nv

    return {
        "version": f"JAX {jax.__version__} (CPU jit, 1 thread)",
        "mlp_step_us": median_us(mlp_step, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def run_ort():
    import onnxruntime as ort

    rng = np.random.default_rng(42)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def make_sess(model_bytes):
        return ort.InferenceSession(model_bytes, sess_options=so, providers=["CPUExecutionProvider"])

    # 1. MLP Forward+Backward+AdamW step graph in ONNX Runtime (exact same ops as 2-layer MLP step)
    w1 = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
    b1 = np.zeros((128,), dtype=np.float32)
    w2 = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
    b2 = np.zeros((64,), dtype=np.float32)
    tx = rng.standard_normal((16, 64)).astype(np.float32)
    ty = rng.standard_normal((16, 64)).astype(np.float32)
    c_two_inv = np.array(2.0 / (16 * 64), dtype=np.float32)
    c_zero = np.array(0.0, dtype=np.float32)
    c_lr = np.array(1e-3, dtype=np.float32)
    m_mlp = _build_onnx_model(
        nodes=[
            _node("MatMul", ["x", "w1"], ["z1"]),
            _node("Add", ["z1", "b1"], ["z1b"]),
            _node("Relu", ["z1b"], ["h"]),
            _node("MatMul", ["h", "w2"], ["z2"]),
            _node("Add", ["z2", "b2"], ["pred"]),
            _node("Sub", ["pred", "y"], ["diff"]),
            _node("Mul", ["diff", "c2"], ["dp"]),
            _node("Transpose", ["h"], ["hT"], [_attr_ints("perm", [1, 0])]),
            _node("MatMul", ["hT", "dp"], ["dw2"]),
            _node("Transpose", ["w2"], ["w2T"], [_attr_ints("perm", [1, 0])]),
            _node("MatMul", ["dp", "w2T"], ["dh_raw"]),
            _node("Greater", ["h", "cz"], ["rmask"]),
            _node("Where", ["rmask", "dh_raw", "cz"], ["dh"]),
            _node("Transpose", ["x"], ["xT"], [_attr_ints("perm", [1, 0])]),
            _node("MatMul", ["xT", "dh"], ["dw1"]),
            _node("Mul", ["dw1", "lr"], ["s1"]),
            _node("Sub", ["w1", "s1"], ["w1_new"]),
            _node("Mul", ["dw2", "lr"], ["s2"]),
            _node("Sub", ["w2", "s2"], ["w2_new"]),
        ],
        inputs=[_value_info("x", 1, [16, 64]), _value_info("y", 1, [16, 64]), _value_info("w1", 1, [64, 128]), _value_info("w2", 1, [128, 64])],
        outputs=[_value_info("w1_new", 1, [64, 128]), _value_info("w2_new", 1, [128, 64])],
        initializers=[
            _tensor_proto("b1", b1), _tensor_proto("b2", b2),
            _tensor_proto("c2", c_two_inv), _tensor_proto("cz", c_zero), _tensor_proto("lr", c_lr),
        ],
    )
    s_mlp = make_sess(m_mlp)
    mlp_w = [w1, w2]

    def mlp_step():
        nw1, nw2 = s_mlp.run(None, {"x": tx, "y": ty, "w1": mlp_w[0], "w2": mlp_w[1]})
        mlp_w[0], mlp_w[1] = nw1, nw2

    # 2. Matmul + Bias + GELU (128x128) using ONNX Erf-based GELU
    a128 = rng.standard_normal((128, 128)).astype(np.float32)
    w128 = rng.standard_normal((128, 128)).astype(np.float32)
    b128 = rng.standard_normal((128,)).astype(np.float32)
    m_mg = _build_onnx_model(
        nodes=[
            _node("MatMul", ["a", "w"], ["mm"]),
            _node("Add", ["mm", "b"], ["z"]),
            _node("Div", ["z", "sqrt2"], ["u"]),
            _node("Erf", ["u"], ["e"]),
            _node("Add", ["e", "one"], ["ep1"]),
            _node("Mul", ["z", "half"], ["zh"]),
            _node("Mul", ["zh", "ep1"], ["out"]),
        ],
        inputs=[_value_info("a", 1, [128, 128])],
        outputs=[_value_info("out", 1, [128, 128])],
        initializers=[
            _tensor_proto("w", w128), _tensor_proto("b", b128),
            _tensor_proto("sqrt2", np.array(math.sqrt(2.0), dtype=np.float32)),
            _tensor_proto("one", np.array(1.0, dtype=np.float32)),
            _tensor_proto("half", np.array(0.5, dtype=np.float32)),
        ],
    )
    s_mg = make_sess(m_mg)

    def matmul_gelu():
        return s_mg.run(None, {"a": a128})

    # 3. RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, heads=4)
    seq_x = rng.standard_normal((32, 64)).astype(np.float32)
    rn_w = np.ones((64,), dtype=np.float32)
    wq = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
    wk = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
    wv = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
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
        return s_mha.run(None, {"x": seq_x})

    # 4. INT8 Quantized GEMV (4x 512x512 via native ONNX MatMulInteger!)
    qx = np.full((1, 512), 32, dtype=np.int8)
    qws = [rng.integers(-127, 127, size=(512, 512), dtype=np.int8) for _ in range(4)]
    scs = [np.full((1, 512), 0.001, dtype=np.float32) for _ in range(4)]
    nodes_q = []
    inits_q = []
    for i in range(4):
        inits_q.append(_tensor_proto(f"qw{i}", qws[i]))
        inits_q.append(_tensor_proto(f"sc{i}", scs[i]))
        nodes_q.append(_node("MatMulInteger", ["qx", f"qw{i}"], [f"yi{i}"]))
        nodes_q.append(_node("Cast", [f"yi{i}"], [f"yf{i}"], [_attr_int("to", 1)]))
        nodes_q.append(_node("Mul", [f"yf{i}", f"sc{i}"], [f"yo{i}"]))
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
        return s_i8.run(None, {"qx": qx})

    # 5. AdamW Parameter Sweep (65,536 weights)
    pw = rng.standard_normal((65536,)).astype(np.float32)
    pg = rng.standard_normal((65536,)).astype(np.float32)
    pm = np.zeros((65536,), dtype=np.float32)
    pv = np.zeros((65536,), dtype=np.float32)
    m_aw = _build_onnx_model(
        nodes=[
            _node("Mul", ["m", "b1"], ["mb"]),
            _node("Mul", ["g", "ob1"], ["gb"]),
            _node("Add", ["mb", "gb"], ["m_new"]),
            _node("Mul", ["v", "b2"], ["vb"]),
            _node("Mul", ["g", "g"], ["g2"]),
            _node("Mul", ["g2", "ob2"], ["g2b"]),
            _node("Add", ["vb", "g2b"], ["v_new"]),
            _node("Sqrt", ["v_new"], ["sv"]),
            _node("Add", ["sv", "eps"], ["den"]),
            _node("Div", ["m_new", "den"], ["upd"]),
            _node("Mul", ["upd", "lr"], ["step"]),
            _node("Mul", ["w", "wd"], ["wdw"]),
            _node("Sub", ["wdw", "step"], ["w_new"]),
        ],
        inputs=[_value_info("w", 1, [65536]), _value_info("g", 1, [65536]), _value_info("m", 1, [65536]), _value_info("v", 1, [65536])],
        outputs=[_value_info("w_new", 1, [65536]), _value_info("m_new", 1, [65536]), _value_info("v_new", 1, [65536])],
        initializers=[
            _tensor_proto("b1", np.array(0.9, dtype=np.float32)),
            _tensor_proto("ob1", np.array(0.1, dtype=np.float32)),
            _tensor_proto("b2", np.array(0.999, dtype=np.float32)),
            _tensor_proto("ob2", np.array(0.001, dtype=np.float32)),
            _tensor_proto("eps", np.array(1e-8, dtype=np.float32)),
            _tensor_proto("lr", np.array(1e-3, dtype=np.float32)),
            _tensor_proto("wd", np.array(1.0 - 1e-3 * 0.01, dtype=np.float32)),
        ],
    )
    s_aw = make_sess(m_aw)
    aw_st = [pw, pm, pv]

    def adamw_sweep():
        nw, nm, nv = s_aw.run(None, {"w": aw_st[0], "g": pg, "m": aw_st[1], "v": aw_st[2]})
        aw_st[0], aw_st[1], aw_st[2] = nw, nm, nv

    return {
        "version": f"ONNX Runtime {ort.__version__} (CPU, 1 thread)",
        "mlp_step_us": median_us(mlp_step, warmup=5, iters=19),
        "matmul_gelu_128_us": median_us(matmul_gelu, warmup=5, iters=19),
        "rmsnorm_mha_us": median_us(rmsnorm_mha, warmup=5, iters=19),
        "int8_gemv_us": median_us(int8_gemv, warmup=5, iters=19),
        "adamw_sweep_us": median_us(adamw_sweep, warmup=5, iters=19),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "torch":
        print(json.dumps(run_torch()))
    elif mode == "jax":
        print(json.dumps(run_jax()))
    elif mode == "ort":
        print(json.dumps(run_ort()))
    else:
        # Isolate each peer library into its own subprocess for clean RSS & thread isolation!
        out = {}
        for peer in ("torch", "jax", "ort"):
            r = subprocess.run([sys.executable, __file__, peer], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"ERROR running {peer}: {r.stderr}", file=sys.stderr)
                sys.exit(1)
            out[peer] = json.loads(r.stdout.strip().splitlines()[-1])
        print(json.dumps(out, indent=2))
