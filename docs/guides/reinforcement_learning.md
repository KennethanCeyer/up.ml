# Reinforcement Learning (Q-Learning, SARSA, DQN, Double DQN, PER, REINFORCE, A2C, PPO, TD3, SAC, GRPO)

`up.ml` ships built-in environments, replay buffers, tabular TD methods, deep value-based agents, on-policy actor-critic agents, off-policy continuous control agents, and critic-free LLM reasoning RL in `src/rl.up`.

## Complete Algorithm & Environment Matrix

| Family | Classes / Functions | Action Space | On / Off Policy | Key Mechanism |
| --- | --- | --- | --- | --- |
| **Environments** | `BanditEnv`, `GridWorldEnv`, `CartPoleEnv`, `ContinuousPendulumEnv` | Discrete & Continuous | — | Deterministic seeded benchmarks |
| **Tabular TD** | `QLearningAgent`, `SarsaAgent` | Discrete | Off / On | Bellman optimality vs on-policy TD |
| **Value-Based Deep RL** | `DqnAgent`, `DoubleDqnAgent`, `polyakUpdate` | Discrete | Off-policy | Online selection + Polyak target eval |
| **Replay & Exploration** | `ReplayBuffer`, `PrioritizedReplayBuffer`, `EpsilonGreedySchedule` | Any | Off-policy | Uniform ring & proportional PER (`priority^alpha`) |
| **Policy Gradient** | `ReinforceAgent`, `computeDiscountedReturns` | Discrete | On-policy | Monte Carlo returns + variance baseline |
| **Actor-Critic** | `A2cAgent`, `PpoAgent`, `computeGae`, `ppoClippedLoss` | Discrete | On-policy | GAE + multi-epoch clipped surrogate |
| **Continuous Control** | `Td3Agent`, `SacAgent` | Continuous `[-u, u]` | Off-policy | Twin critics (`min(Q1, Q2)`), delayed actor, max-entropy `alpha` |
| **LLM Reasoning RL** | `grpoGroupAdvantages`, `grpoLoss` | Sequence log-probs | On-policy | Critic-free group normalization + KL penalty |

## Discrete Control: Double DQN + Prioritized Replay + PPO

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    env = CartPoleEnv()
    ddqn = DoubleDqnAgent(eng, 4, 16, 2, 0.005, 0.05)
    ppo = PpoAgent(eng, 4, 16, 2, 0.005, 0.2, 2)
    per = PrioritizedReplayBuffer(128, 0.6, 17)

    st = env.reset()
    sts = List<List<float>>(); acts = List<int>(); rews = List<float>(); dns = List<float>()
    for step in range(16) {
        a = step % 2
        res = env.step(a)
        ns = [res[0], res[1], res[2], res[3]]
        done = res[5] > 0.5
        tdLoss = ddqn.trainStep(st, a, res[4], ns, done, 0.99)
        per.push(st, a, res[4], ns, done, abs(tdLoss) + 0.01)
        sts.push(st); acts.push(a); rews.push(res[4]); dns.push(res[5])
        st = done ? env.reset() : ns
    }
    ppoLoss = ppo.updateRollout(sts, acts, rews, dns, 0.99, 0.95)
    print("per_samples=" + str(len(per.sampleIndices(4))) + " ppo_loss=" + formatFloat(ppoLoss, 4))
}
```

## Continuous Control: TD3 & Soft Actor-Critic (SAC)

```up
import up.ml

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

## Group Relative Policy Optimization (GRPO)

```up
import up.ml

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
