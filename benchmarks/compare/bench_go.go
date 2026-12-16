// Go (go build) peer benchmark matching up.ml exact algorithms & FP64 precision
package main

import (
	"fmt"
	"math"
	"sort"
	"time"
)

func detFill(n int, seed int64, scale float64) []float64 {
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		h := ((int64(i)*7919 + seed*104729) % 10007 + 10007) % 10007
		out[i] = (float64(h)/10007.0 - 0.5) * scale
	}
	return out
}

func matmul(a, b, c []float64, m, k, n int) {
	for i := range c {
		c[i] = 0.0
	}
	for i := 0; i < m; i++ {
		aBase := i * k
		cBase := i * n
		for p := 0; p < k; p++ {
			aip := a[aBase+p]
			bBase := p * n
			for j := 0; j < n; j++ {
				c[cBase+j] += aip * b[bBase+j]
			}
		}
	}
}

type Param struct {
	data, grad, m, v []float64
}

func newParam(data []float64) *Param {
	n := len(data)
	return &Param{data: data, grad: make([]float64, n), m: make([]float64, n), v: make([]float64, n)}
}

func adamwStep(params []*Param, step int, lr, b1, b2, eps, wd float64) {
	bc1 := 1.0 - math.Pow(b1, float64(step))
	bc2 := 1.0 - math.Pow(b2, float64(step))
	for _, p := range params {
		for i := range p.data {
			g := p.grad[i]
			p.m[i] = b1*p.m[i] + (1.0-b1)*g
			p.v[i] = b2*p.v[i] + (1.0-b2)*g*g
			mhat := p.m[i] / bc1
			vhat := p.v[i] / bc2
			p.data[i] *= (1.0 - lr*wd)
			p.data[i] -= lr * mhat / (math.Sqrt(vhat) + eps)
		}
	}
}

func benchMlpStep() {
	B, IN, H, OUT := 16, 64, 128, 64
	w1 := newParam(detFill(IN*H, 11, 0.2))
	b1 := newParam(make([]float64, H))
	w2 := newParam(detFill(H*OUT, 12, 0.2))
	b2 := newParam(make([]float64, OUT))
	ps := []*Param{w1, b1, w2, b2}
	xs := detFill(B*IN, 13, 1.0)
	ys := detFill(B*OUT, 14, 1.0)
	step := 0

	runOne := func() float64 {
		for _, p := range ps {
			for i := range p.grad {
				p.grad[i] = 0.0
			}
		}
		z1 := make([]float64, B*H)
		h1 := make([]float64, B*H)
		pred := make([]float64, B*OUT)
		matmul(xs, w1.data, z1, B, IN, H)
		for i := 0; i < B; i++ {
			for j := 0; j < H; j++ {
				v := z1[i*H+j] + b1.data[j]
				z1[i*H+j] = v
				if v > 0.0 {
					h1[i*H+j] = v
				}
			}
		}
		matmul(h1, w2.data, pred, B, H, OUT)
		loss := 0.0
		dpred := make([]float64, B*OUT)
		scale := 2.0 / float64(B*OUT)
		for i := 0; i < B; i++ {
			for j := 0; j < OUT; j++ {
				idx := i*OUT + j
				pred[idx] += b2.data[j]
				d := pred[idx] - ys[idx]
				loss += d * d
				dpred[idx] = d * scale
				b2.grad[j] += dpred[idx]
			}
		}
		loss /= float64(B * OUT)
		dh1 := make([]float64, B*H)
		for i := 0; i < B; i++ {
			for p := 0; p < H; p++ {
				hp := h1[i*H+p]
				acc := 0.0
				for j := 0; j < OUT; j++ {
					dp := dpred[i*OUT+j]
					w2.grad[p*OUT+j] += hp * dp
					acc += dp * w2.data[p*OUT+j]
				}
				if z1[i*H+p] > 0.0 {
					dh1[i*H+p] = acc
				}
			}
		}
		for i := 0; i < B; i++ {
			for j := 0; j < H; j++ {
				b1.grad[j] += dh1[i*H+j]
			}
			for p := 0; p < IN; p++ {
				xp := xs[i*IN+p]
				for j := 0; j < H; j++ {
					w1.grad[p*H+j] += xp * dh1[i*H+j]
				}
			}
		}
		step++
		adamwStep(ps, step, 0.003, 0.9, 0.999, 1e-8, 0.01)
		return loss
	}

	for w := 0; w < 5; w++ {
		runOne()
	}
	times := make([]float64, 0, 25)
	checksum := 0.0
	for it := 0; it < 25; it++ {
		t0 := time.Now()
		checksum = runOne()
		times = append(times, float64(time.Since(t0).Nanoseconds())/1000.0)
	}
	sort.Float64s(times)
	fmt.Printf("mlp_step,%.3f,%.3f,%.8f\n", times[len(times)/2], times[(len(times)*95)/100], checksum)
}

func benchRmsNormAttn() {
	S, D, NH, HD := 32, 64, 4, 16
	gamma := detFill(D, 21, 0.4)
	for i := range gamma {
		gamma[i] += 1.0
	}
	wq := detFill(D*D, 22, 0.2)
	wk := detFill(D*D, 23, 0.2)
	wv := detFill(D*D, 24, 0.2)
	wo := detFill(D*D, 25, 0.2)
	xs := detFill(S*D, 26, 1.0)
	invScale := 1.0 / math.Sqrt(float64(HD))

	runOne := func() float64 {
		xn := make([]float64, S*D)
		for r := 0; r < S; r++ {
			sq := 0.0
			for c := 0; c < D; c++ {
				sq += xs[r*D+c] * xs[r*D+c]
			}
			ir := 1.0 / math.Sqrt(sq/float64(D)+1e-5)
			for c := 0; c < D; c++ {
				xn[r*D+c] = xs[r*D+c] * ir * gamma[c]
			}
		}
		q := make([]float64, S*D)
		k := make([]float64, S*D)
		v := make([]float64, S*D)
		ctx := make([]float64, S*D)
		out := make([]float64, S*D)
		matmul(xn, wq, q, S, D, D)
		matmul(xn, wk, k, S, D, D)
		matmul(xn, wv, v, S, D, D)
		for h := 0; h < NH; h++ {
			off := h * HD
			sc := make([]float64, S)
			for i := 0; i < S; i++ {
				mx := -1e30
				for j := 0; j <= i; j++ {
					dot := 0.0
					for d := 0; d < HD; d++ {
						dot += q[i*D+off+d] * k[j*D+off+d]
					}
					val := dot * invScale
					sc[j] = val
					if val > mx {
						mx = val
					}
				}
				sumE := 0.0
				for j := 0; j <= i; j++ {
					diff := sc[j] - mx
					if diff < -30.0 {
						diff = -30.0
					}
					if diff > 0.0 {
						diff = 0.0
					}
					e := math.Exp(diff)
					sc[j] = e
					sumE += e
				}
				invS := 1.0 / math.Max(1e-12, sumE)
				for j := 0; j <= i; j++ {
					w := sc[j] * invS
					for d := 0; d < HD; d++ {
						ctx[i*D+off+d] += w * v[j*D+off+d]
					}
				}
			}
		}
		matmul(ctx, wo, out, S, D, D)
		acc := 0.0
		for _, val := range out {
			acc += val
		}
		return acc
	}

	for w := 0; w < 10; w++ {
		runOne()
	}
	times := make([]float64, 0, 40)
	checksum := 0.0
	for it := 0; it < 40; it++ {
		t0 := time.Now()
		checksum = runOne()
		times = append(times, float64(time.Since(t0).Nanoseconds())/1000.0)
	}
	sort.Float64s(times)
	fmt.Printf("rmsnorm_attn,%.3f,%.3f,%.8f\n", times[len(times)/2], times[(len(times)*95)/100], checksum)
}

func benchInt8Gemv() {
	OUT, IN := 512, 512
	weights := detFill(OUT*IN, 31, 0.4)
	scales := make([]float64, OUT)
	qw := make([]int8, OUT*IN)
	for o := 0; o < OUT; o++ {
		mx := 1e-8
		for i := 0; i < IN; i++ {
			a := math.Abs(weights[o*IN+i])
			if a > mx {
				mx = a
			}
		}
		sc := mx / 127.0
		scales[o] = sc
		inv := 1.0 / sc
		for i := 0; i < IN; i++ {
			q := int(math.Round(weights[o*IN+i] * inv))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			qw[o*IN+i] = int8(q)
		}
	}
	x := detFill(IN, 32, 1.0)
	matvec := func() []float64 {
		out := make([]float64, OUT)
		for o := 0; o < OUT; o++ {
			base := o * IN
			acc := 0.0
			for i := 0; i < IN; i++ {
				acc += float64(qw[base+i]) * x[i]
			}
			out[o] = acc * scales[o]
		}
		return out
	}
	for w := 0; w < 15; w++ {
		_ = matvec()
	}
	times := make([]float64, 0, 60)
	checksum := 0.0
	for it := 0; it < 60; it++ {
		t0 := time.Now()
		y0 := matvec()
		y1 := matvec()
		y2 := matvec()
		y3 := matvec()
		times = append(times, float64(time.Since(t0).Nanoseconds())/1000.0)
		acc := 0.0
		for i := 0; i < OUT; i++ {
			acc += y0[i] + y1[i] + y2[i] + y3[i]
		}
		checksum = acc
	}
	sort.Float64s(times)
	fmt.Printf("int8_gemv,%.3f,%.3f,%.8f\n", times[len(times)/2], times[(len(times)*95)/100], checksum)
}

func benchAdamWSweep() {
	p := newParam(detFill(65536, 41, 1.0))
	p.grad = detFill(65536, 42, 0.1)
	ps := []*Param{p}
	step := 0
	for w := 0; w < 10; w++ {
		step++
		adamwStep(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01)
	}
	times := make([]float64, 0, 50)
	for it := 0; it < 50; it++ {
		t0 := time.Now()
		step++
		adamwStep(ps, step, 0.001, 0.9, 0.999, 1e-8, 0.01)
		times = append(times, float64(time.Since(t0).Nanoseconds())/1000.0)
	}
	checksum := 0.0
	for _, v := range p.data {
		checksum += v
	}
	sort.Float64s(times)
	fmt.Printf("adamw_sweep,%.3f,%.3f,%.8f\n", times[len(times)/2], times[(len(times)*95)/100], checksum)
}

func main() {
	benchMlpStep()
	benchRmsNormAttn()
	benchInt8Gemv()
	benchAdamWSweep()
}
