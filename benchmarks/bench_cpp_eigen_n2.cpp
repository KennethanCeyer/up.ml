// Fair C++20 Eigen 3.4 (-O3 -march=native) ML peer benchmark for isolated GCP n2-standard-8.
// Uses identical deterministic inputs and exact bias-corrected AdamW parity formulas as up.ml, PyTorch, JAX, TensorFlow, and ONNX Runtime.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>
#include <vector>
#include <Eigen/Dense>

using MatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VecF = Eigen::Matrix<float, Eigen::Dynamic, 1>;
using RowVecF = Eigen::Matrix<float, 1, Eigen::Dynamic>;

static MatF det_mat(int rows, int cols, int salt, double scale) {
    MatF m(rows, cols);
    int idx = 1;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            m(r, c) = static_cast<float>(std::sin(static_cast<double>(idx) * 0.173 + static_cast<double>(salt) * 1.13) * scale);
            ++idx;
        }
    }
    return m;
}

static RowVecF det_rowvec(int cols, int salt, double scale) {
    RowVecF v(cols);
    for (int c = 0; c < cols; ++c) {
        v(c) = static_cast<float>(std::sin(static_cast<double>(c + 1) * 0.173 + static_cast<double>(salt) * 1.13) * scale);
    }
    return v;
}

template <typename Fn>
static double median_us(Fn fn, int warmup = 5, int iters = 19) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

static void adamw_update_mat(MatF& p, const MatF& g, MatF& m, MatF& v, float eff_step, float eff_eps) {
    m = 0.9f * m + 0.1f * g;
    v = 0.999f * v + 0.001f * g.array().square().matrix();
    p = (p.array() * (1.0f - 1e-3f * 0.01f) - eff_step * m.array() / (v.array().sqrt() + eff_eps)).matrix();
}

static void adamw_update_vec(RowVecF& p, const RowVecF& g, RowVecF& m, RowVecF& v, float eff_step, float eff_eps) {
    m = 0.9f * m + 0.1f * g;
    v = 0.999f * v + 0.001f * g.array().square().matrix();
    p = (p.array() * (1.0f - 1e-3f * 0.01f) - eff_step * m.array() / (v.array().sqrt() + eff_eps)).matrix();
}

int main() {
    Eigen::setNbThreads(1);

    // 1. 2-Layer MLP Train Step ([16, 64] -> 128 ReLU -> 64 + MSE + Bwd + AdamW)
    MatF w1 = det_mat(64, 128, 1, 0.08);
    RowVecF b1 = RowVecF::Zero(128);
    MatF w2 = det_mat(128, 64, 2, 0.08);
    RowVecF b2 = RowVecF::Zero(64);
    MatF mw1 = MatF::Zero(64, 128), vw1 = MatF::Zero(64, 128);
    RowVecF mb1 = RowVecF::Zero(128), vb1 = RowVecF::Zero(128);
    MatF mw2 = MatF::Zero(128, 64), vw2 = MatF::Zero(128, 64);
    RowVecF mb2 = RowVecF::Zero(64), vb2 = RowVecF::Zero(64);
    MatF tx = det_mat(16, 64, 3, 0.5);
    MatF ty = det_mat(16, 64, 4, 0.5);
    int mlp_step_idx = 1;
    double parity_mlp_loss = 0.0;
    double parity_mlp_w1_sum = 0.0;

    auto mlp_step = [&]() {
        MatF z1 = (tx * w1).rowwise() + b1;
        MatF h = z1.cwiseMax(0.0f);
        MatF pred = (h * w2).rowwise() + b2;
        MatF diff = pred - ty;
        double loss = static_cast<double>(diff.array().square().mean());
        MatF dp = diff * (2.0f / static_cast<float>(16 * 64));
        MatF dw2 = h.transpose() * dp;
        RowVecF db2 = dp.colwise().sum();
        MatF dh = (dp * w2.transpose()).array() * (h.array() > 0.0f).cast<float>();
        MatF dw1 = tx.transpose() * dh;
        RowVecF db1 = dh.colwise().sum();

        double bc1 = 1.0 - std::pow(0.9, mlp_step_idx);
        double bc2 = 1.0 - std::pow(0.999, mlp_step_idx);
        float eff_step = static_cast<float>(1e-3 * std::sqrt(bc2) / bc1);
        float eff_eps = static_cast<float>(1e-8 * std::sqrt(bc2));
        adamw_update_mat(w1, dw1, mw1, vw1, eff_step, eff_eps);
        adamw_update_vec(b1, db1, mb1, vb1, eff_step, eff_eps);
        adamw_update_mat(w2, dw2, mw2, vw2, eff_step, eff_eps);
        adamw_update_vec(b2, db2, mb2, vb2, eff_step, eff_eps);
        if (mlp_step_idx == 1) {
            parity_mlp_loss = loss;
            parity_mlp_w1_sum = static_cast<double>(w1.cast<double>().sum());
        }
        ++mlp_step_idx;
    };
    mlp_step();
    double mlp_us = median_us(mlp_step);

    // 2. 128x128 Matmul + Bias + tanh-GELU
    MatF a128 = det_mat(128, 128, 11, 0.08);
    MatF w128 = det_mat(128, 128, 13, 0.08);
    RowVecF b128 = det_rowvec(128, 15, 0.02);
    MatF mg_out(128, 128);
    const float kGeluC = static_cast<float>(std::sqrt(2.0 / M_PI));
    auto matmul_gelu = [&]() {
        MatF z = (a128 * w128).rowwise() + b128;
        auto za = z.array();
        mg_out = (0.5f * za * (1.0f + (kGeluC * (za + 0.044715f * za * za * za)).tanh())).matrix();
    };
    matmul_gelu();
    double parity_mg_sum = static_cast<double>(mg_out.cast<double>().sum());
    double mg_us = median_us(matmul_gelu);

    // 3. RMSNorm + Causal MHA (seq=32, dim=64, heads=4)
    MatF seq_x = det_mat(32, 64, 21, 0.2);
    MatF wq = det_mat(64, 64, 23, 0.1);
    MatF wk = det_mat(64, 64, 25, 0.1);
    MatF wv = det_mat(64, 64, 27, 0.1);
    MatF mha_out(32, 64);
    auto rmsnorm_mha = [&]() {
        MatF xn(32, 64);
        for (int r = 0; r < 32; ++r) {
            float ms = seq_x.row(r).squaredNorm() / 64.0f;
            float inv = 1.0f / std::sqrt(ms + 1e-5f);
            xn.row(r) = seq_x.row(r) * inv;
        }
        MatF q_all = xn * wq;
        MatF k_all = xn * wk;
        MatF v_all = xn * wv;
        const float inv_s = 1.0f / std::sqrt(16.0f);
        for (int h = 0; h < 4; ++h) {
            MatF qh = q_all.block(0, h * 16, 32, 16);
            MatF kh = k_all.block(0, h * 16, 32, 16);
            MatF vh = v_all.block(0, h * 16, 32, 16);
            MatF sc = (qh * kh.transpose()) * inv_s;
            for (int r = 0; r < 32; ++r) {
                float mx = -1e30f;
                for (int c = 0; c <= r; ++c) mx = std::max(mx, sc(r, c));
                float sm = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    if (c <= r) {
                        sc(r, c) = std::exp(sc(r, c) - mx);
                        sm += sc(r, c);
                    } else {
                        sc(r, c) = 0.0f;
                    }
                }
                sc.row(r) /= sm;
            }
            mha_out.block(0, h * 16, 32, 16) = sc * vh;
        }
    };
    rmsnorm_mha();
    double parity_mha_sum = static_cast<double>(mha_out.cast<double>().sum());
    double mha_us = median_us(rmsnorm_mha);

    // 4. INT8 Quantized GEMV (4x 512x512)
    std::vector<Eigen::Matrix<int8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> qws(4);
    for (int p = 0; p < 4; ++p) {
        qws[p].resize(512, 512);
        for (int o = 0; o < 512; ++o) {
            for (int i = 0; i < 512; ++i) {
                int q = ((o * 17 + i * 31 + p * 7) % 255) - 127;
                if (i == 0) q = 127;
                qws[p](o, i) = static_cast<int8_t>(q);
            }
        }
    }
    VecF xv(512);
    for (int i = 0; i < 512; ++i) xv(i) = static_cast<float>((i % 7) - 3) * 0.125f;
    VecF i8_out(512);
    auto int8_gemv = [&]() {
        i8_out.setZero();
        for (int p = 0; p < 4; ++p) {
            i8_out += (qws[p].cast<float>() * xv) * 0.001f;
        }
    };
    int8_gemv();
    double parity_i8_sum = static_cast<double>(i8_out.cast<double>().sum());
    double i8_us = median_us(int8_gemv);

    // 5. AdamW Parameter Sweep (65,536 weights)
    RowVecF pw = det_rowvec(65536, 55, 0.1);
    RowVecF pg(65536);
    for (int i = 0; i < 65536; ++i) pg(i) = static_cast<float>(0.01 * static_cast<double>((i % 17) - 8));
    RowVecF pm = RowVecF::Zero(65536);
    RowVecF pv = RowVecF::Zero(65536);
    int aw_step = 1;
    double parity_aw_sum = 0.0;
    auto adamw_sweep = [&]() {
        double bc1 = 1.0 - std::pow(0.9, aw_step);
        double bc2 = 1.0 - std::pow(0.999, aw_step);
        float eff_step = static_cast<float>(1e-3 * std::sqrt(bc2) / bc1);
        float eff_eps = static_cast<float>(1e-8 * std::sqrt(bc2));
        adamw_update_vec(pw, pg, pm, pv, eff_step, eff_eps);
        if (aw_step == 1) parity_aw_sum = static_cast<double>(pw.cast<double>().sum());
        ++aw_step;
    };
    adamw_sweep();
    double aw_us = median_us(adamw_sweep);

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_mb = static_cast<double>(ru.ru_maxrss) / 1024.0;

    std::cout << std::fixed << std::setprecision(6)
              << "{\n"
              << "  \"version\": \"C++20 Eigen " << EIGEN_WORLD_VERSION << "." << EIGEN_MAJOR_VERSION << "." << EIGEN_MINOR_VERSION << " (-O3 native, 1 thread)\",\n"
              << "  \"mlp_step_us\": " << mlp_us << ",\n"
              << "  \"matmul_gelu_128_us\": " << mg_us << ",\n"
              << "  \"rmsnorm_mha_us\": " << mha_us << ",\n"
              << "  \"int8_gemv_us\": " << i8_us << ",\n"
              << "  \"adamw_sweep_us\": " << aw_us << ",\n"
              << "  \"rss_mb\": " << rss_mb << ",\n"
              << "  \"parity\": {\n"
              << "    \"mlp_loss\": " << parity_mlp_loss << ",\n"
              << "    \"mlp_w1_sum\": " << parity_mlp_w1_sum << ",\n"
              << "    \"matmul_gelu_sum\": " << parity_mg_sum << ",\n"
              << "    \"rmsnorm_mha_sum\": " << parity_mha_sum << ",\n"
              << "    \"int8_gemv_sum\": " << parity_i8_sum << ",\n"
              << "    \"adamw_sum\": " << parity_aw_sum << "\n"
              << "  }\n"
              << "}\n";
    return 0;
}
