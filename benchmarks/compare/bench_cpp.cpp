// C++20 (-O3 -march=native) peer benchmark matching up.ml exact algorithms & FP64 precision
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static std::vector<double> det_fill(int n, int seed, double scale) {
    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) {
        int64_t h = ((int64_t(i) * 7919 + int64_t(seed) * 104729) % 10007 + 10007) % 10007;
        out[i] = (double(h) / 10007.0 - 0.5) * scale;
    }
    return out;
}

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static void matmul(const double* a, const double* b, double* c, int m, int k, int n) {
    std::fill(c, c + m * n, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* ai = a + i * k;
        double* ci = c + i * n;
        for (int p = 0; p < k; ++p) {
            double aip = ai[p];
            const double* bp = b + p * n;
            for (int j = 0; j < n; ++j) {
                ci[j] += aip * bp[j];
            }
        }
    }
}

struct AdamWParam {
    std::vector<double> data, grad, m, v;
    explicit AdamWParam(std::vector<double> d)
        : data(std::move(d)), grad(data.size(), 0.0), m(data.size(), 0.0), v(data.size(), 0.0) {}
};

static void adamw_step(std::vector<AdamWParam*>& params, int step_num, double lr, double b1, double b2, double eps, double wd) {
    double bc1 = 1.0 - std::pow(b1, double(step_num));
    double bc2 = 1.0 - std::pow(b2, double(step_num));
    for (auto* p : params) {
        size_t n = p->data.size();
        for (size_t i = 0; i < n; ++i) {
            double g = p->grad[i];
            p->m[i] = b1 * p->m[i] + (1.0 - b1) * g;
            p->v[i] = b2 * p->v[i] + (1.0 - b2) * g * g;
            double mhat = p->m[i] / bc1;
            double vhat = p->v[i] / bc2;
            p->data[i] *= (1.0 - lr * wd);
            p->data[i] -= lr * mhat / (std::sqrt(vhat) + eps);
        }
    }
}

static void bench_mlp_step() {
    const int B = 16, IN = 64, H = 128, OUT = 64;
    AdamWParam w1(det_fill(IN * H, 11, 0.2));
    AdamWParam b1(std::vector<double>(H, 0.0));
    AdamWParam w2(det_fill(H * OUT, 12, 0.2));
    AdamWParam b2(std::vector<double>(OUT, 0.0));
    std::vector<AdamWParam*> ps = {&w1, &b1, &w2, &b2};
    auto xs = det_fill(B * IN, 13, 1.0);
    auto ys = det_fill(B * OUT, 14, 1.0);

    int step = 0;
    auto run_one = [&]() -> double {
        for (auto* p : ps) std::fill(p->grad.begin(), p->grad.end(), 0.0);
        std::vector<double> z1(B * H, 0.0), h1(B * H, 0.0), pred(B * OUT, 0.0);
        matmul(xs.data(), w1.data.data(), z1.data(), B, IN, H);
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < H; ++j) {
                double v = z1[i * H + j] + b1.data[j];
                z1[i * H + j] = v;
                h1[i * H + j] = v > 0.0 ? v : 0.0;
            }
        matmul(h1.data(), w2.data.data(), pred.data(), B, H, OUT);
        double loss = 0.0;
        std::vector<double> dpred(B * OUT, 0.0);
        double scale = 2.0 / double(B * OUT);
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < OUT; ++j) {
                int idx = i * OUT + j;
                pred[idx] += b2.data[j];
                double d = pred[idx] - ys[idx];
                loss += d * d;
                dpred[idx] = d * scale;
                b2.grad[j] += dpred[idx];
            }
        loss /= double(B * OUT);
        // dW2 = h1^T * dpred, dh1 = dpred * W2^T
        std::vector<double> dh1(B * H, 0.0);
        for (int i = 0; i < B; ++i) {
            for (int p = 0; p < H; ++p) {
                double hp = h1[i * H + p];
                double acc = 0.0;
                for (int j = 0; j < OUT; ++j) {
                    double dp = dpred[i * OUT + j];
                    w2.grad[p * OUT + j] += hp * dp;
                    acc += dp * w2.data[p * OUT + j];
                }
                dh1[i * H + p] = z1[i * H + p] > 0.0 ? acc : 0.0;
            }
        }
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < H; ++j) b1.grad[j] += dh1[i * H + j];
            for (int p = 0; p < IN; ++p) {
                double xp = xs[i * IN + p];
                for (int j = 0; j < H; ++j) w1.grad[p * H + j] += xp * dh1[i * H + j];
            }
        }
        step += 1;
        adamw_step(ps, step, 0.003, 0.9, 0.999, 1e-8, 0.01);
        return loss;
    };

    for (int w = 0; w < 5; ++w) run_one();
    std::vector<double> times;
    double checksum = 0.0;
    for (int it = 0; it < 25; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        checksum = run_one();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::printf("mlp_step,%.3f,%.3f,%.8f\n", times[times.size() / 2], times[(times.size() * 95) / 100], checksum);
}

static void bench_rmsnorm_attn() {
    const int S = 32, D = 64, NH = 4, HD = 16;
    auto gamma = det_fill(D, 21, 0.4);
    for (int i = 0; i < D; ++i) gamma[i] += 1.0;
    auto wq = det_fill(D * D, 22, 0.2);
    auto wk = det_fill(D * D, 23, 0.2);
    auto wv = det_fill(D * D, 24, 0.2);
    auto wo = det_fill(D * D, 25, 0.2);
    auto xs = det_fill(S * D, 26, 1.0);
    double inv_scale = 1.0 / std::sqrt(double(HD));

    auto run_one = [&]() -> double {
        std::vector<double> xn(S * D);
        for (int r = 0; r < S; ++r) {
            double sq = 0.0;
            for (int c = 0; c < D; ++c) sq += xs[r * D + c] * xs[r * D + c];
            double ir = 1.0 / std::sqrt(sq / double(D) + 1e-5);
            for (int c = 0; c < D; ++c) xn[r * D + c] = xs[r * D + c] * ir * gamma[c];
        }
        std::vector<double> q(S * D), k(S * D), v(S * D), ctx(S * D, 0.0), out(S * D);
        matmul(xn.data(), wq.data(), q.data(), S, D, D);
        matmul(xn.data(), wk.data(), k.data(), S, D, D);
        matmul(xn.data(), wv.data(), v.data(), S, D, D);
        for (int h = 0; h < NH; ++h) {
            int off = h * HD;
            std::vector<double> sc(S);
            for (int i = 0; i < S; ++i) {
                double mx = -1e30;
                for (int j = 0; j <= i; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += q[i * D + off + d] * k[j * D + off + d];
                    double s = dot * inv_scale;
                    sc[j] = s;
                    if (s > mx) mx = s;
                }
                double sumE = 0.0;
                for (int j = 0; j <= i; ++j) {
                    double e = std::exp(clamp_d(sc[j] - mx, -30.0, 0.0));
                    sc[j] = e;
                    sumE += e;
                }
                double invS = 1.0 / std::max(1e-12, sumE);
                for (int j = 0; j <= i; ++j) {
                    double w = sc[j] * invS;
                    for (int d = 0; d < HD; ++d) ctx[i * D + off + d] += w * v[j * D + off + d];
                }
            }
        }
        matmul(ctx.data(), wo.data(), out.data(), S, D, D);
        double acc = 0.0;
        for (double val : out) acc += val;
        return acc;
    };

    for (int w = 0; w < 10; ++w) run_one();
    std::vector<double> times;
    double checksum = 0.0;
    for (int it = 0; it < 40; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        checksum = run_one();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::printf("rmsnorm_attn,%.3f,%.3f,%.8f\n", times[times.size() / 2], times[(times.size() * 95) / 100], checksum);
}

static void bench_int8_gemv() {
    const int OUT = 512, IN = 512;
    auto weights = det_fill(OUT * IN, 31, 0.4);
    std::vector<double> scales(OUT);
    std::vector<int8_t> qw(OUT * IN);
    for (int o = 0; o < OUT; ++o) {
        double mx = 1e-8;
        for (int i = 0; i < IN; ++i) mx = std::max(mx, std::abs(weights[o * IN + i]));
        double sc = mx / 127.0;
        scales[o] = sc;
        double inv = 1.0 / sc;
        for (int i = 0; i < IN; ++i) {
            int q = int(std::llround(weights[o * IN + i] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qw[o * IN + i] = int8_t(q);
        }
    }
    auto x = det_fill(IN, 32, 1.0);
    auto matvec = [&]() -> std::vector<double> {
        std::vector<double> out(OUT);
        for (int o = 0; o < OUT; ++o) {
            const int8_t* row = qw.data() + o * IN;
            double acc = 0.0;
            for (int i = 0; i < IN; ++i) acc += double(row[i]) * x[i];
            out[o] = acc * scales[o];
        }
        return out;
    };
    for (int w = 0; w < 15; ++w) { auto y = matvec(); (void)y; }
    std::vector<double> times;
    double checksum = 0.0;
    for (int it = 0; it < 60; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        auto y0 = matvec();
        auto y1 = matvec();
        auto y2 = matvec();
        auto y3 = matvec();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        double acc = 0.0;
        for (int i = 0; i < OUT; ++i) acc += y0[i] + y1[i] + y2[i] + y3[i];
        checksum = acc;
    }
    std::sort(times.begin(), times.end());
    std::printf("int8_gemv,%.3f,%.3f,%.8f\n", times[times.size() / 2], times[(times.size() * 95) / 100], checksum);
}

static void bench_adamw_sweep() {
    AdamWParam p(det_fill(65536, 41, 1.0));
    p.grad = det_fill(65536, 42, 0.1);
    std::vector<AdamWParam*> ps = {&p};
    int step = 0;
    for (int w = 0; w < 10; ++w) { step += 1; adamw_step(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01); }
    std::vector<double> times;
    for (int it = 0; it < 50; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        step += 1;
        adamw_step(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    double checksum = 0.0;
    for (double v : p.data) checksum += v;
    std::sort(times.begin(), times.end());
    std::printf("adamw_sweep,%.3f,%.3f,%.8f\n", times[times.size() / 2], times[(times.size() * 95) / 100], checksum);
}

int main() {
    bench_mlp_step();
    bench_rmsnorm_attn();
    bench_int8_gemv();
    bench_adamw_sweep();
    return 0;
}
