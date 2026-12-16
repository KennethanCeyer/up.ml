#!/usr/bin/env python3
"""
Reproducible Python 3 baseline for up.ml benchmarks.
Implements the exact same mathematical workloads in pure Python 3 (stdlib) so both
runtimes execute identical floating-point operations on the same host CPU.
"""
import json
import math
import time
import resource

def rand_mat(rows, cols, scale=0.1, seed=42):
    st = seed
    out = [0.0] * (rows * cols)
    for i in range(rows * cols):
        st = (st * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (st / 1073741824.0 - 1.0) * scale
    return out

def matmul(a, b, m, k, n):
    out = [0.0] * (m * n)
    for i in range(m):
        a_base = i * k
        c_base = i * n
        for p in range(k):
            aip = a[a_base + p]
            b_base = p * n
            for j in range(n):
                out[c_base + j] += aip * b[b_base + j]
    return out

def bench_autograd(warmup=2, iters=15):
    m = k = n = 64
    a = rand_mat(m, k, 0.1, 42)
    b = rand_mat(k, n, 0.1, 99)
    c0 = math.sqrt(2.0 / math.pi)
    def step():
        c = matmul(a, b, m, k, n)
        # GELU forward + backward + matmul backward
        dc = [0.0] * (m * n)
        inv_n = 1.0 / (m * n)
        for i in range(m * n):
            x = c[i]
            u = c0 * (x + 0.044715 * x * x * x)
            th = math.tanh(max(-15.0, min(15.0, u)))
            sech2 = 1.0 - th * th
            du = c0 * (1.0 + 3.0 * 0.044715 * x * x)
            dc[i] = inv_n * (0.5 * (1.0 + th) + 0.5 * x * sech2 * du)
        # dA = dC @ B^T, dB = A^T @ dC
        da = [0.0] * (m * k)
        for i in range(m):
            for p in range(k):
                acc = 0.0
                for j in range(n):
                    acc += dc[i * n + j] * b[p * n + j]
                da[i * k + p] = acc
        db = [0.0] * (k * n)
        for p in range(k):
            for j in range(n):
                acc = 0.0
                for i in range(m):
                    acc += a[i * k + p] * dc[i * n + j]
                db[p * n + j] = acc
        return da[0] + db[0]
    for _ in range(warmup):
        step()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    return total_ms / iters, iters / (total_ms / 1000.0)

def bench_mlp(warmup=2, iters=15):
    b_sz, d_in, d_hid, d_out = 16, 64, 128, 64
    w1 = rand_mat(d_in, d_hid, 0.1, 7)
    w2 = rand_mat(d_hid, d_out, 0.1, 8)
    xs = rand_mat(b_sz, d_in, 0.5, 9)
    ys = rand_mat(b_sz, d_out, 0.5, 10)
    def step():
        h = matmul(xs, w1, b_sz, d_in, d_hid)
        for i in range(len(h)):
            if h[i] < 0.0:
                h[i] = 0.0
        pred = matmul(h, w2, b_sz, d_hid, d_out)
        # MSE grad + backprop
        sc = 2.0 / len(pred)
        dp = [(pred[i] - ys[i]) * sc for i in range(len(pred))]
        dh = [0.0] * (b_sz * d_hid)
        for i in range(b_sz):
            for p in range(d_hid):
                acc = 0.0
                for j in range(d_out):
                    acc += dp[i * d_out + j] * w2[p * d_out + j]
                dh[i * d_hid + p] = acc if h[i * d_hid + p] > 0.0 else 0.0
        for p in range(d_in):
            for j in range(d_hid):
                acc = 0.0
                for i in range(b_sz):
                    acc += xs[i * d_in + p] * dh[i * d_hid + j]
                w1[p * d_hid + j] -= 0.003 * acc
    for _ in range(warmup):
        step()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    return total_ms / iters, iters / (total_ms / 1000.0)

def bench_llm_token(warmup=2, decode_toks=8):
    # Llama-style 4-layer 128-dim 384-inter 2048-vocab forward step
    vocab, h, inter, layers, heads, kv_heads = 2048, 128, 384, 4, 4, 2
    head_dim = h // heads
    kv_dim = kv_heads * head_dim
    embed = rand_mat(vocab, h, 0.02, 17)
    wq = [rand_mat(h, h, 0.02, 100 + l) for l in range(layers)]
    wk = [rand_mat(kv_dim, h, 0.02, 200 + l) for l in range(layers)]
    wv = [rand_mat(kv_dim, h, 0.02, 300 + l) for l in range(layers)]
    wo = [rand_mat(h, h, 0.02, 400 + l) for l in range(layers)]
    wg = [rand_mat(inter, h, 0.02, 500 + l) for l in range(layers)]
    wu = [rand_mat(inter, h, 0.02, 600 + l) for l in range(layers)]
    wd = [rand_mat(h, inter, 0.02, 700 + l) for l in range(layers)]
    def matvec(w, x, out_d, in_d):
        out = [0.0] * out_d
        for o in range(out_d):
            base = o * in_d
            s = 0.0
            for i in range(in_d):
                s += w[base + i] * x[i]
            out[o] = s
        return out
    def fwd(tok):
        x = embed[tok * h:(tok + 1) * h]
        for l in range(layers):
            q = matvec(wq[l], x, h, h)
            k = matvec(wk[l], x, kv_dim, h)
            v = matvec(wv[l], x, kv_dim, h)
            proj = matvec(wo[l], q, h, h)
            x = [x[i] + proj[i] for i in range(h)]
            g = matvec(wg[l], x, inter, h)
            u = matvec(wu[l], x, inter, h)
            act = [g[i] / (1.0 + math.exp(-max(-20.0, min(20.0, g[i])))) * u[i] for i in range(inter)]
            d = matvec(wd[l], act, h, inter)
            x = [x[i] + d[i] for i in range(h)]
        return matvec(embed, x, vocab, h)
    for w in range(warmup):
        fwd(w + 1)
    t0 = time.perf_counter()
    for s in range(decode_toks):
        logits = fwd((s * 3 + 5) % vocab)
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    return total_ms / decode_toks, decode_toks / (total_ms / 1000.0)

def bench_edge_serving(warmup=10, iters=50):
    w = rand_mat(256, 256, 0.05, 33)
    scales = [1.0] * 256
    qw = [0] * (256 * 256)
    for o in range(256):
        base = o * 256
        mx = max(abs(w[base + i]) for i in range(256)) + 1e-8
        sc = mx / 127.0
        scales[o] = sc
        inv = 1.0 / sc
        for i in range(256):
            qw[base + i] = max(-127, min(127, round(w[base + i] * inv)))
    x = [0.25] * 256
    def req():
        out = [0.0] * 256
        for o in range(256):
            base = o * 256
            s = 0.0
            for i in range(256):
                s += qw[base + i] * x[i]
            out[o] = s * scales[o]
        _ = "data: " + json.dumps({"id": "cmpl-bench", "object": "chat.completion.chunk", "model": "llama-3.2-1b-int8", "choices": [{"index": 0, "delta": {"content": "token"}}]}) + "\n\n"
        _ = json.dumps({"id": "cmpl-bench", "object": "chat.completion", "model": "llama-3.2-1b-int8", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 16, "completion_tokens": 1, "total_tokens": 17}})
        return out[0]
    for _ in range(warmup):
        req()
    t0 = time.perf_counter()
    for _ in range(iters):
        req()
    t1 = time.perf_counter()
    total_us = (t1 - t0) * 1e6
    return total_us / iters, iters / (total_us / 1e6)

if __name__ == "__main__":
    ag_ms, ag_ops = bench_autograd()
    mlp_ms, mlp_steps = bench_mlp()
    llm_ms, llm_toks = bench_llm_token()
    edge_us, edge_rps = bench_edge_serving()
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(json.dumps({
        "autograd_avg_ms": round(ag_ms, 4),
        "autograd_ops_sec": round(ag_ops, 2),
        "mlp_avg_ms": round(mlp_ms, 4),
        "mlp_steps_sec": round(mlp_steps, 2),
        "llama_ms_tok": round(llm_ms, 4),
        "llama_tok_sec": round(llm_toks, 2),
        "edge_avg_us": round(edge_us, 2),
        "edge_req_sec": round(edge_rps, 2),
        "rss_mb": round(rss_mb, 2),
    }))
