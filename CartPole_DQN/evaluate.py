# evaluate_and_plot.py
import gymnasium as gym
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from agent import DQNAgent
from configs import ENV_NAME, SEED, EVA_DIR, DEVICE

def evaluate_model(model_path, n_episodes=100, render=False):
    env = gym.make(ENV_NAME)
    try:
        env.reset(seed=SEED)
        env.action_space.seed(SEED)
    except Exception:
        pass

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = DQNAgent(obs_dim, act_dim, replay_capacity=1)  # small buffer not used
    agent.load(model_path, map_location=torch.device(DEVICE))

    rewards = []
    q_vals = []
    for ep in range(n_episodes):
        state, _ = env.reset()
        done = False
        ep_r = 0.0
        while not done:
            a, _ = agent.act(state, deterministic=True)
            step = env.step(a)
            if len(step) == 5:
                next_s, r, terminated, truncated, _ = step
                done = bool(terminated or truncated)
            else:
                next_s, r, done, _ = step
            # log greedy q
            with torch.no_grad():
                import torch as _t
                s_t = _t.tensor(state, dtype=_t.float32).unsqueeze(0).to(agent.device)
                q = agent.policy_net(s_t).cpu().numpy().squeeze()
                q_vals.append(q)
            state = next_s
            ep_r += r
        rewards.append(ep_r)

    env.close()
    rewards = np.array(rewards)
    q_vals = np.array(q_vals)  # shape (timesteps, action_dim)
    # ensure eva dir
    os.makedirs(EVA_DIR, exist_ok=True)

    # report
    avg = rewards.mean()
    std = rewards.std()
    success_rate = np.mean(rewards >= 195.0)
    report_path = os.path.join(EVA_DIR, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("====== CartPole-v1 DQN Evaluation Report ======\n")
        f.write(f"平均奖励: {avg:.2f}\n")
        f.write(f"标准差: {std:.2f}\n")
        f.write(f"成功率(≥195): {success_rate*100:.1f}%\n")
        f.write(f"判定结果: {'✅ 达到目标' if avg>=195 else '❌ 未达到目标'}\n\n")
        f.write("奖励样本（前100）:\n")
        f.write(", ".join([f"{r:.1f}" for r in rewards[:100]]))

    # plot reward curve + hist
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(rewards)
    plt.axhline(195, color='r', linestyle='--')
    plt.title("Episode Rewards")
    plt.xlabel("Episode")
    plt.subplot(1,2,2)
    plt.hist(rewards, bins=20)
    plt.title("Reward Distribution")
    plt.savefig(os.path.join(EVA_DIR, "eval_rewards.png"), dpi=200)
    plt.close()

    # plot Q hist (flatten)
    if q_vals.size > 0:
        plt.figure(figsize=(6,4))
        plt.hist(q_vals.flatten(), bins=40)
        plt.title("Greedy Q-values Histogram (all steps)")
        plt.savefig(os.path.join(EVA_DIR, "eval_q_hist.png"), dpi=200)
        plt.close()

    print(f"[INFO] Eval saved to {EVA_DIR}")
    return rewards, avg, std
