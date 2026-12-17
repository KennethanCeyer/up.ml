# Reinforcement Learning (LaTeX Theory & Step-by-Step Guide)

`up.ml` ships built-in environments, replay buffers, tabular TD methods, deep value-based agents, on-policy actor-critic agents, off-policy continuous control agents, and critic-free LLM reasoning RL in `src/rl.up`.

---

## 1. Complete Algorithm & Environment Matrix

| Family | Classes / Functions | Action Space | On / Off Policy | Key Mechanism |
| --- | --- | --- | --- | --- |
| **Environments** | `BanditEnv`, `GridWorldEnv`, `CartPoleEnv`, `ContinuousPendulumEnv` | Discrete & Continuous | N/A | Deterministic seeded benchmarks |
| **Tabular TD** | `QLearningAgent`, `SarsaAgent` | Discrete | Off / On | Bellman optimality vs on-policy TD |
| **Value-Based Deep RL** | `DqnAgent`, `DoubleDqnAgent`, `polyakUpdate` | Discrete | Off-policy | Online selection + Polyak target eval |
| **Replay & Exploration** | `ReplayBuffer`, `PrioritizedReplayBuffer`, `EpsilonGreedySchedule` | Any | Off-policy | Uniform ring & proportional PER (`priority^alpha`) |
| **Policy Gradient** | `ReinforceAgent`, `computeDiscountedReturns` | Discrete | On-policy | Monte Carlo returns + variance baseline |
| **Actor-Critic** | `A2cAgent`, `PpoAgent`, `computeGae`, `ppoClippedLoss` | Discrete | On-policy | GAE + multi-epoch clipped surrogate |
| **Continuous Control** | `Td3Agent`, `SacAgent` | Continuous `[-u, u]` | Off-policy | Twin critics (`min(Q1, Q2)`), delayed actor, max-entropy `alpha` |
| **LLM Reasoning RL** | `grpoGroupAdvantages`, `grpoLoss` | Sequence log-probs | On-policy | Critic-free group normalization + KL penalty |

---

## 2. Value-Based RL: Double DQN & Prioritized Experience Replay (PER)

### Mathematical Formulation

Standard DQN overestimates action values because the same network both selects and evaluates $\max_{a'} Q(s', a')$. **Double DQN (`DoubleDqnAgent`)** decouples action selection (online network $\theta$) from value evaluation (Polyak-averaged target network $\theta^-$):

$$y_t^{\text{DoubleDQN}} = r_t + \gamma (1 - d_t)\, Q_{\theta^-}\!\left(s_{t+1},\; \arg\max_{a'} Q_\theta(s_{t+1}, a')\right)$$

$$\theta^- \leftarrow \tau \theta + (1 - \tau) \theta^-$$

**Prioritized Experience Replay (`PrioritizedReplayBuffer`)** samples transition $i$ with probability proportional to its TD-error magnitude raised to $\alpha \in [0, 1]$:

$$P(i) = \frac{(|\delta_i| + \varepsilon)^\alpha}{\sum_k (|\delta_k| + \varepsilon)^\alpha}$$

---

## 3. On-Policy Actor-Critic: GAE & PPO Clipped Surrogate

### Mathematical Formulation

1. **Generalized Advantage Estimation (`computeGae`)** smoothly interpolates between low-variance 1 step TD ($\lambda = 0$) and unbiased Monte Carlo returns ($\lambda = 1$):

$$\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t), \qquad \hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l}$$

2. **PPO Clipped Objective (`ppoClippedLoss`, `PpoAgent`)** constrains the importance ratio $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ inside $[1-\epsilon, 1+\epsilon]$:

$$\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_t\!\left[\min\!\left(\rho_t(\theta)\hat{A}_t,\; \operatorname{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

### Step-by-Step Discrete Control Implementation (Double DQN + PER + PPO)

1. **Step 1**: Instantiate `CartPoleEnv`, `DoubleDqnAgent`, `PrioritizedReplayBuffer`, and `PpoAgent`.
2. **Step 2**: Roll out transitions, compute TD loss with `ddqn.trainStep`, and push TD-prioritized transitions into `per`.
3. **Step 3**: Update `ppo` on the collected trajectory via GAE (`gamma = 0.99`, `lambda = 0.95`).

```up
import { AutogradEngine, CartPoleEnv, DoubleDqnAgent, PpoAgent, PrioritizedReplayBuffer, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    env = CartPoleEnv()
    ddqn = DoubleDqnAgent(eng, 4, 16, 2, 0.005, 0.05)
    ppo = PpoAgent(eng, 4, 16, 2, 0.005, 0.2, 2)
    per = PrioritizedReplayBuffer(128, 0.6, 17)

    st = env.reset()
    sts = List<List<float>>()
    acts = List<int>()
    rews = List<float>()
    dns = List<float>()
    for step in range(16) {
        a = step % 2
        res = env.step(a)
        ns = [res[0], res[1], res[2], res[3]]
        done = res[5] > 0.5
        tdLoss = ddqn.trainStep(st, a, res[4], ns, done, 0.99)
        per.push(st, a, res[4], ns, done, abs(tdLoss) + 0.01)
        sts.push(st)
        acts.push(a)
        rews.push(res[4])
        dns.push(res[5])
        st = done ? env.reset() : ns
    }
    ppoLoss = ppo.updateRollout(sts, acts, rews, dns, 0.99, 0.95)
    print("per_samples=" + str(len(per.sampleIndices(4))) + " ppo_loss=" + formatFloat(ppoLoss, 4))
}
```

---

## 4. Continuous Control: TD3 & Soft Actor-Critic (SAC)

### Mathematical Formulation

- **TD3 (`Td3Agent`)** mitigates continuous Q-overestimation using clipped double Q-learning and delayed policy updates:

$$y_t = r_t + \gamma (1 - d_t) \min_{i=1,2} Q_{\theta_i^-}\!\left(s_{t+1},\; \tilde{a}'\right)$$

- **SAC (`SacAgent`)** augments expected return with policy entropy $\mathcal{H}(\pi(\cdot \mid s_t))$ weighted by temperature $\alpha$:

$$J(\pi) = \sum_{t} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi}\!\left[r(s_t, a_t) + \alpha \mathcal{H}\!\left(\pi(\cdot \mid s_t)\right)\right]$$

### Step-by-Step Continuous Control Implementation

```up
import { AutogradEngine, ContinuousPendulumEnv, SacAgent, Td3Agent, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 19)
    pend = ContinuousPendulumEnv(40)
    td3 = Td3Agent(eng, 3, 12, 2.0, 0.005, 2)
    sac = SacAgent(eng, 3, 12, 2.0, 0.2, 0.005)
    st = pend.reset()
    lastSac = 0.0
    for step in range(8) {
        u = sac.sampleAction(st, 0.15)
        res = pend.step(u)
        ns = [res[0], res[1], res[2]]
        _ = td3.trainStep(st, u, res[3], ns, res[4] > 0.5, 0.99)
        lastSac = sac.trainStep(st, u, res[3], ns, res[4] > 0.5, 0.99)
        st = ns
    }
    print("sac_critic_loss=" + formatFloat(lastSac, 4))
}
```

---

## 5. Group Relative Policy Optimization (GRPO) for Reasoning LLMs

### Mathematical Formulation

Instead of training a separate value network $V_\phi$ (which doubles LLM memory during PPO), **GRPO (`grpoGroupAdvantages`, `grpoLoss`)** samples a group of $G$ completions $\{o_1, \dots, o_G\}$ for the same prompt, computes z-scored group advantages, and adds an analytical Schulman KL regularizer to $\pi_{\text{ref}}$:

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\}) + \varepsilon}$$

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G}\left[\min\!\left(\rho_i \hat{A}_i,\; \operatorname{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$

```up
import { grpoGroupAdvantages, grpoLoss } from up.ml

func main() {
    newLogps = [-1.0, -1.8, -0.7, -1.3]
    oldLogps = [-1.1, -1.7, -0.8, -1.2]
    refLogps = [-1.2, -1.6, -0.9, -1.4]
    groupRewards = [1.0, 0.0, 1.0, 0.5]
    advs = grpoGroupAdvantages(groupRewards)
    loss = grpoLoss(newLogps, oldLogps, refLogps, groupRewards, 0.2, 0.04)
    print("advs:", len(advs), "grpo_loss:", formatFloat(loss, 4))
}
```

See the full runnable showcase and `termrec` demo in [`examples/09_rl_and_llm_alignment/`](../../examples/09_rl_and_llm_alignment/).
