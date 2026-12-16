// Java 21 Hotspot JIT peer benchmark matching up.ml exact algorithms & FP64 precision
import java.util.Arrays;

public class BenchJava {
    static double[] detFill(int n, long seed, double scale) {
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            long h = (((long) i * 7919L + seed * 104729L) % 10007L + 10007L) % 10007L;
            out[i] = ((double) h / 10007.0 - 0.5) * scale;
        }
        return out;
    }

    static void matmul(double[] a, double[] b, double[] c, int m, int k, int n) {
        Arrays.fill(c, 0.0);
        for (int i = 0; i < m; i++) {
            int aBase = i * k;
            int cBase = i * n;
            for (int p = 0; p < k; p++) {
                double aip = a[aBase + p];
                int bBase = p * n;
                for (int j = 0; j < n; j++) {
                    c[cBase + j] += aip * b[bBase + j];
                }
            }
        }
    }

    static class Param {
        double[] data, grad, m, v;
        Param(double[] d) {
            this.data = d;
            this.grad = new double[d.length];
            this.m = new double[d.length];
            this.v = new double[d.length];
        }
    }

    static void adamwStep(Param[] params, int step, double lr, double b1, double b2, double eps, double wd) {
        double bc1 = 1.0 - Math.pow(b1, step);
        double bc2 = 1.0 - Math.pow(b2, step);
        for (Param p : params) {
            for (int i = 0; i < p.data.length; i++) {
                double g = p.grad[i];
                p.m[i] = b1 * p.m[i] + (1.0 - b1) * g;
                p.v[i] = b2 * p.v[i] + (1.0 - b2) * g * g;
                double mhat = p.m[i] / bc1;
                double vhat = p.v[i] / bc2;
                p.data[i] *= (1.0 - lr * wd);
                p.data[i] -= lr * mhat / (Math.sqrt(vhat) + eps);
            }
        }
    }

    static double runMlp(Param w1, Param b1, Param w2, Param b2, Param[] ps, double[] xs, double[] ys, int step) {
        int B = 16, IN = 64, H = 128, OUT = 64;
        for (Param p : ps) Arrays.fill(p.grad, 0.0);
        double[] z1 = new double[B * H];
        double[] h1 = new double[B * H];
        double[] pred = new double[B * OUT];
        matmul(xs, w1.data, z1, B, IN, H);
        for (int i = 0; i < B; i++) {
            for (int j = 0; j < H; j++) {
                double v = z1[i * H + j] + b1.data[j];
                z1[i * H + j] = v;
                h1[i * H + j] = v > 0.0 ? v : 0.0;
            }
        }
        matmul(h1, w2.data, pred, B, H, OUT);
        double loss = 0.0;
        double[] dpred = new double[B * OUT];
        double scale = 2.0 / (double) (B * OUT);
        for (int i = 0; i < B; i++) {
            for (int j = 0; j < OUT; j++) {
                int idx = i * OUT + j;
                pred[idx] += b2.data[j];
                double d = pred[idx] - ys[idx];
                loss += d * d;
                dpred[idx] = d * scale;
                b2.grad[j] += dpred[idx];
            }
        }
        loss /= (double) (B * OUT);
        double[] dh1 = new double[B * H];
        for (int i = 0; i < B; i++) {
            for (int p = 0; p < H; p++) {
                double hp = h1[i * H + p];
                double acc = 0.0;
                for (int j = 0; j < OUT; j++) {
                    double dp = dpred[i * OUT + j];
                    w2.grad[p * OUT + j] += hp * dp;
                    acc += dp * w2.data[p * OUT + j];
                }
                dh1[i * H + p] = z1[i * H + p] > 0.0 ? acc : 0.0;
            }
        }
        for (int i = 0; i < B; i++) {
            for (int j = 0; j < H; j++) b1.grad[j] += dh1[i * H + j];
            for (int p = 0; p < IN; p++) {
                double xp = xs[i * IN + p];
                for (int j = 0; j < H; j++) w1.grad[p * H + j] += xp * dh1[i * H + j];
            }
        }
        adamwStep(ps, step, 0.003, 0.9, 0.999, 1e-8, 0.01);
        return loss;
    }

    static void benchMlpStep() {
        // Extra JIT warmup on throwaway model before exact 5+25 timed trajectory
        Param tw1 = new Param(detFill(64 * 128, 11, 0.2));
        Param tb1 = new Param(new double[128]);
        Param tw2 = new Param(detFill(128 * 64, 12, 0.2));
        Param tb2 = new Param(new double[64]);
        Param[] tps = new Param[]{tw1, tb1, tw2, tb2};
        double[] xs = detFill(16 * 64, 13, 1.0);
        double[] ys = detFill(16 * 64, 14, 1.0);
        for (int w = 1; w <= 50; w++) runMlp(tw1, tb1, tw2, tb2, tps, xs, ys, w);

        Param w1 = new Param(detFill(64 * 128, 11, 0.2));
        Param b1 = new Param(new double[128]);
        Param w2 = new Param(detFill(128 * 64, 12, 0.2));
        Param b2 = new Param(new double[64]);
        Param[] ps = new Param[]{w1, b1, w2, b2};
        int step = 0;
        for (int w = 0; w < 5; w++) { step++; runMlp(w1, b1, w2, b2, ps, xs, ys, step); }
        double[] times = new double[25];
        double checksum = 0.0;
        for (int it = 0; it < 25; it++) {
            long t0 = System.nanoTime();
            step++;
            checksum = runMlp(w1, b1, w2, b2, ps, xs, ys, step);
            times[it] = (System.nanoTime() - t0) / 1000.0;
        }
        Arrays.sort(times);
        System.out.printf("mlp_step,%.3f,%.3f,%.8f%n", times[times.length / 2], times[(times.length * 95) / 100], checksum);
    }

    static double runRmsAttn(double[] xs, double[] gamma, double[] wq, double[] wk, double[] wv, double[] wo) {
        int S = 32, D = 64, NH = 4, HD = 16;
        double invScale = 1.0 / Math.sqrt(HD);
        double[] xn = new double[S * D];
        for (int r = 0; r < S; r++) {
            double sq = 0.0;
            for (int c = 0; c < D; c++) sq += xs[r * D + c] * xs[r * D + c];
            double ir = 1.0 / Math.sqrt(sq / D + 1e-5);
            for (int c = 0; c < D; c++) xn[r * D + c] = xs[r * D + c] * ir * gamma[c];
        }
        double[] q = new double[S * D], k = new double[S * D], v = new double[S * D], ctx = new double[S * D], out = new double[S * D];
        matmul(xn, wq, q, S, D, D);
        matmul(xn, wk, k, S, D, D);
        matmul(xn, wv, v, S, D, D);
        for (int h = 0; h < NH; h++) {
            int off = h * HD;
            double[] sc = new double[S];
            for (int i = 0; i < S; i++) {
                double mx = -1e30;
                for (int j = 0; j <= i; j++) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; d++) dot += q[i * D + off + d] * k[j * D + off + d];
                    double val = dot * invScale;
                    sc[j] = val;
                    if (val > mx) mx = val;
                }
                double sumE = 0.0;
                for (int j = 0; j <= i; j++) {
                    double diff = Math.max(-30.0, Math.min(0.0, sc[j] - mx));
                    double e = Math.exp(diff);
                    sc[j] = e;
                    sumE += e;
                }
                double invS = 1.0 / Math.max(1e-12, sumE);
                for (int j = 0; j <= i; j++) {
                    double w = sc[j] * invS;
                    for (int d = 0; d < HD; d++) ctx[i * D + off + d] += w * v[j * D + off + d];
                }
            }
        }
        matmul(ctx, wo, out, S, D, D);
        double acc = 0.0;
        for (double val : out) acc += val;
        return acc;
    }

    static void benchRmsNormAttn() {
        double[] gamma = detFill(64, 21, 0.4);
        for (int i = 0; i < 64; i++) gamma[i] += 1.0;
        double[] wq = detFill(64 * 64, 22, 0.2);
        double[] wk = detFill(64 * 64, 23, 0.2);
        double[] wv = detFill(64 * 64, 24, 0.2);
        double[] wo = detFill(64 * 64, 25, 0.2);
        double[] xs = detFill(32 * 64, 26, 1.0);
        for (int w = 0; w < 60; w++) runRmsAttn(xs, gamma, wq, wk, wv, wo);
        double[] times = new double[40];
        double checksum = 0.0;
        for (int it = 0; it < 40; it++) {
            long t0 = System.nanoTime();
            checksum = runRmsAttn(xs, gamma, wq, wk, wv, wo);
            times[it] = (System.nanoTime() - t0) / 1000.0;
        }
        Arrays.sort(times);
        System.out.printf("rmsnorm_attn,%.3f,%.3f,%.8f%n", times[times.length / 2], times[(times.length * 95) / 100], checksum);
    }

    static double[] int8Matvec(byte[] qw, double[] scales, double[] x, int outDim, int inDim) {
        double[] out = new double[outDim];
        for (int o = 0; o < outDim; o++) {
            int base = o * inDim;
            double acc = 0.0;
            for (int i = 0; i < inDim; i++) acc += (double) qw[base + i] * x[i];
            out[o] = acc * scales[o];
        }
        return out;
    }

    static void benchInt8Gemv() {
        int OUT = 512, IN = 512;
        double[] weights = detFill(OUT * IN, 31, 0.4);
        double[] scales = new double[OUT];
        byte[] qw = new byte[OUT * IN];
        for (int o = 0; o < OUT; o++) {
            double mx = 1e-8;
            for (int i = 0; i < IN; i++) mx = Math.max(mx, Math.abs(weights[o * IN + i]));
            double sc = mx / 127.0;
            scales[o] = sc;
            double inv = 1.0 / sc;
            for (int i = 0; i < IN; i++) {
                int q = (int) Math.round(weights[o * IN + i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qw[o * IN + i] = (byte) q;
            }
        }
        double[] x = detFill(IN, 32, 1.0);
        for (int w = 0; w < 80; w++) int8Matvec(qw, scales, x, OUT, IN);
        double[] times = new double[60];
        double checksum = 0.0;
        for (int it = 0; it < 60; it++) {
            long t0 = System.nanoTime();
            double[] y0 = int8Matvec(qw, scales, x, OUT, IN);
            double[] y1 = int8Matvec(qw, scales, x, OUT, IN);
            double[] y2 = int8Matvec(qw, scales, x, OUT, IN);
            double[] y3 = int8Matvec(qw, scales, x, OUT, IN);
            times[it] = (System.nanoTime() - t0) / 1000.0;
            double acc = 0.0;
            for (int i = 0; i < OUT; i++) acc += y0[i] + y1[i] + y2[i] + y3[i];
            checksum = acc;
        }
        Arrays.sort(times);
        System.out.printf("int8_gemv,%.3f,%.3f,%.8f%n", times[times.length / 2], times[(times.length * 95) / 100], checksum);
    }

    static void benchAdamWSweep() {
        // Extra JIT warmup on throwaway buffer
        Param tp = new Param(detFill(65536, 41, 1.0));
        tp.grad = detFill(65536, 42, 0.1);
        Param[] tps = new Param[]{tp};
        for (int w = 1; w <= 60; w++) adamwStep(tps, w, 0.001, 0.9, 0.999, 1e-8, 0.01);

        Param p = new Param(detFill(65536, 41, 1.0));
        p.grad = detFill(65536, 42, 0.1);
        Param[] ps = new Param[]{p};
        int step = 0;
        for (int w = 0; w < 10; w++) { step++; adamwStep(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01); }
        double[] times = new double[50];
        for (int it = 0; it < 50; it++) {
            long t0 = System.nanoTime();
            step++;
            adamwStep(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01);
            times[it] = (System.nanoTime() - t0) / 1000.0;
        }
        double checksum = 0.0;
        for (double v : p.data) checksum += v;
        Arrays.sort(times);
        System.out.printf("adamw_sweep,%.3f,%.3f,%.8f%n", times[times.length / 2], times[(times.length * 95) / 100], checksum);
    }

    public static void main(String[] args) {
        benchMlpStep();
        benchRmsNormAttn();
        benchInt8Gemv();
        benchAdamWSweep();
    }
}
