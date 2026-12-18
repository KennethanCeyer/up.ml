# Reverse-Mode Autograd, Initialization, Optimizers & AMP Mechanics

This guide walks through the mathematics (in LaTeX) behind reverse-mode automatic differentiation, numerically stable losses, weight initialization, adaptive optimizers, and dynamic AMP loss scaling, paired step by step with runnable `up.ml` implementations.

---

## 1. Reverse-Mode Automatic Differentiation (Vector-Jacobian Products)

### Mathematical Derivation

Given a scalar objective $\mathcal{L} = f(v_K)$ computed as a directed acyclic graph (DAG) of elementary tensor operations $v_k = \phi_k(v_{\text{pa}(k)})$, reverse-mode AD initializes the output adjoint $\bar{v}_K = \frac{\partial \mathcal{L}}{\partial v_K} = 1$ and traverses the tape backwards from $k = K$ down to $1$ using the multivariable chain rule:

$$\bar{v}_i = \frac{\partial \mathcal{L}}{\partial v_i} = \sum_{j \in \text{children}(i)} \bar{v}_j \frac{\partial v_j}{\partial v_i}$$

For a matrix multiplication $Y = X W$ with $X \in \mathbb{R}^{B \times D_{\text{in}}}$ and $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, the exact Vector-Jacobian Products (VJPs) are:

$$\frac{\partial \mathcal{L}}{\partial X} = \bar{Y} W^{\top}, \qquad \frac{\partial \mathcal{L}}{\partial W} = X^{\top} \bar{Y}$$

Why reverse-mode is standard in deep learning: when $\mathcal{L} \in \mathbb{R}$ is scalar and the network has $P$ parameters, a single backward pass computes **all $P$ partial derivatives** in $O(1)$ times the forward cost (compared to $O(P)$ forward passes for finite differences or forward-mode AD).

### Numerical Stability: LogSumExp, `logSoftmaxRows`, and `bceWithLogitsLoss`

Naively evaluating $\ln\sum_c e^{z_c}$ overflows in floating-point arithmetic whenever $z_c > 709$ (FP64) or $z_c > 88$ (FP32). Subtracting the row maximum $m = \max_c z_c$ leaves the mathematical value unchanged while bounding every exponent to $(0, 1]$:

$$\log\operatorname{softmax}(z)_c = (z_c - m) - \ln\!\left(\sum_{j=1}^{C} e^{z_j - m}\right), \qquad \frac{\partial \mathcal{L}}{\partial z_c} = \bar{y}_c - \operatorname{softmax}(z)_c \sum_{j=1}^{C} \bar{y}_j$$

Similarly, `bceWithLogitsLoss(z, y)` avoids taking $\ln(\sigma(z))$ directly by rewriting $-\left[y \ln\sigma(z) + (1-y)\ln(1-\sigma(z))\right]$ into the overflow-free identity:

$$\ell_{\text{BCE}}(z, y) = \max(z, 0) - z y + \ln\!\left(1 + e^{-|z|}\right), \qquad \frac{\partial \ell_{\text{BCE}}}{\partial z} = \sigma(z) - y$$

### Step-by-Step Verification with `numericalGradCheck`

To verify any custom composition of layers against the calculus definition, `numericalGradCheck` perturbs each scalar input $x_i$ using central finite differences:

$$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + \varepsilon e_i) - \mathcal{L}(x - \varepsilon e_i)}{2\varepsilon} + O(\varepsilon^2)$$

1. **Step 1**: Allocate leaf tensor `x` with `requiresGrad = true`.
2. **Step 2**: Pass a scalar closure `func(e, t) -> Tensor` composing `leakyRelu`, `logSoftmaxRows`, and `klDivLoss`.
3. **Step 3**: Confirm `report.passed == true` and inspect `report.maxAbsError` (typically $< 10^{-7}$).

```up
import { AutogradEngine, deviceCpu, numericalGradCheck } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = eng.makeTensor([2, 3], [0.5, -0.4, 1.1, -0.8, 0.2, 0.6], true)
    targetDist = eng.makeTensor([2, 3], [0.2, 0.3, 0.5, 0.1, 0.7, 0.2], false)

    report = numericalGradCheck(eng, x, func(e: AutogradEngine, t: Tensor) -> Tensor {
        h = e.leakyRelu(t, 0.1)
        logP = e.logSoftmaxRows(h)
        return e.klDivLoss(logP, targetDist)
    }, 1e-4, 1e-3)

    print("gradcheck_passed=" + str(report.passed) + " max_abs_err=" + formatFloat(report.maxAbsError, 8))
}
```

---

## 2. Weight Initialization (`Xavier / Glorot` vs `Kaiming / He`)

### Mathematical Derivation

If a linear layer $y = W x$ has independent zero-mean inputs with variance $\operatorname{Var}(x)$ and weights with variance $\operatorname{Var}(W)$, then:

$$\operatorname{Var}(y_j) = n_{\text{in}} \operatorname{Var}(W) \operatorname{Var}(x)$$

To prevent activations and gradients from exploding or vanishing across $L$ layers:

- **Xavier / Glorot Initialization** (symmetric linear / $\tanh$ / sigmoid activations) balances forward ($n_{\text{in}}$) and backward ($n_{\text{out}}$) variance:

$$\operatorname{Var}(W) = \frac{2 \cdot g^2}{n_{\text{in}} + n_{\text{out}}} \implies W \sim \mathcal{U}\!\left(-g\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}},\; g\sqrt{\frac{6}{n_{\text{in}}+n_{\text{out}}}}\right)$$

- **Kaiming / He Initialization** (ReLU / LeakyReLU with negative slope $a$) accounts for half of the pre-activations being attenuated by $a$, requiring an extra factor of $\frac{2}{1+a^2}$:

$$\operatorname{Var}(W) = \frac{2}{(1 + a^2) n_{\text{in}}} \implies W \sim \mathcal{N}\!\left(0,\; \frac{2}{(1 + a^2) n_{\text{in}}}\right)$$

### Step-by-Step Implementation

```up
import { AutogradEngine, LinearLayer, deviceCpu, initConstant, initKaimingNormal, initXavierUniform } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    fcHidden = LinearLayer(eng, 64, 64)
    fcOut = LinearLayer(eng, 64, 4)

    # Step 1: Kaiming normal for LeakyReLU(0.01) hidden layer
    initKaimingNormal(eng, fcHidden.weight, 0.01)
    initConstant(fcHidden.bias, 0.0)

    # Step 2: Xavier uniform for linear output head
    initXavierUniform(eng, fcOut.weight, 1.0)
    initConstant(fcOut.bias, 0.0)

    # Step 3: Verify activation variance remains O(1) after forward pass
    x = eng.randnTensor([16, 64], 1.0, false)
    y = eng.leakyRelu(fcHidden.forward(eng, x), 0.01)
    meanSq = 0.0
    for i in range(y.size) { meanSq += y.data[i] * y.data[i] }
    meanSq /= float(y.size)
    print("hidden_activation_rms=" + formatFloat(sqrt(meanSq), 3))
}
```

---

## 3. Adaptive Optimizers & Learning Rate Schedules

### Mathematical Formulation

1. **AdamW (Decoupled Weight Decay)**: Instead of folding $\lambda \theta$ into the adaptive gradient (which couples weight decay to $1/\sqrt{\hat{v}_t}$), AdamW decays weights directly:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = (1 - \eta_t \lambda)\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

2. **RMSprop**: Tracks an exponential moving average of squared gradients $s_t = \alpha s_{t-1} + (1-\alpha) g_t^2$ and scales updates by $(\sqrt{s_t} + \varepsilon)^{-1}$.

3. **OneCycleLR**: Ramps from $\eta_0 = \eta_{\max} / d_{\text{init}}$ up to $\eta_{\max}$ over $p_{\text{start}} T$ steps, then cosine-anneals down to $\eta_{\min} = \eta_0 / d_{\text{final}}$:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_{\text{warm}}}{T - T_{\text{warm}}}\right)\right)$$

4. **AMP Dynamic Loss Scaling (`GradScaler`)**: Multiplies $\mathcal{L}$ by $S$ before `backward` to prevent FP16 gradient underflow, divides gradients by $S$ before `opt.step()`, halves $S \leftarrow \beta_{\text{back}} S$ if any gradient is non-finite, and doubles $S \leftarrow \beta_{\text{grow}} S$ after $K$ consecutive clean steps.

### Step-by-Step Implementation

```up
import { AdamWOptimizer, AutogradEngine, GradScaler, OneCycleLrScheduler, clipGradValue, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 11)
    w = eng.makeTensor([2], [3.0, -2.0], true)

    # Step 1: Compare AdamW + OneCycleLR vs RMSprop on quadratic f(w) = mean(w^2)
    opt = AdamWOptimizer([w], 0.05, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLrScheduler(0.2, 30, 0.3, 10.0, 100.0)
    scaler = GradScaler(128.0, 2.0, 0.5, 10)

    for step in range(30) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mean(eng.mul(w, w))
        eng.backward(scaler.scaleLoss(eng, loss))
        if scaler.unscaleAndCheck([w]) {
            _ = clipGradValue([w], 2.0)
            _ = sched.stepAdamW(opt)
            opt.step()
            scaler.update(true)
        } else {
            scaler.update(false)
        }
    }
    print("converged_w=[" + formatFloat(w.data[0], 4) + ", " + formatFloat(w.data[1], 4) + "] scale=" + formatFloat(scaler.scale, 1))
}
```
