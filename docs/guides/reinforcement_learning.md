# Reinforcement Learning (REINFORCE, DQN, A2C, PPO, GRPO)

`up.ml` provides built-in control environments (`BanditEnv`, `CartPoleEnv`), Generalized Advantage Estimation (`computeGae`), and policy/value optimization primitives covering classical control and LLM post-training alignment.

## Algorithms Included

| Algorithm | Entry Points | Typical Use Case |
| --- | --- | --- |
| **DQN** | `DqnAgent` (`selectAction`, `trainStep`) | Discrete-action value learning (`CartPoleEnv`) |
| **GAE / A2C** | `computeGae(rewards, values, dones, gamma, lam)` | Actor-critic variance reduction |
| **PPO** | `ppoClippedLoss(newLogps, oldLogps, advantages, clipEps)` | Clipped surrogate policy optimization |
| **GRPO** | `grpoGroupAdvantages(groupRewards)`, `grpoLoss(...)` | Critic-free group-relative RL for LLM reasoning & alignment |

## Group Relative Policy Optimization (GRPO)

GRPO samples a group of `G` completions per prompt, normalizes rewards within the group to form critic-free advantages, and optimizes a clipped surrogate objective regularized by a KL divergence penalty to a reference policy:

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

## DQN Control Loop

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    env = CartPoleEnv()
    agent = DqnAgent(eng, 4, 32, 2, 1e-3)
    state = env.reset()
    totalReward = 0.0
    for step in range(40) {
        act = agent.selectAction(state, 0.1)
        res = env.step(act)
        nextState = [res[0], res[1], res[2], res[3]]
        totalReward += res[4]
        _ = agent.trainStep(state, act, res[4], nextState, res[5] > 0.5, 0.99)
        state = nextState
        if res[5] > 0.5 { state = env.reset() }
    }
    print("total_reward:", formatFloat(totalReward, 1))
}
```
