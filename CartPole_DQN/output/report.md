# 强化学习与博弈论第三次作业：DQN算法解决CartPole问题

## 一、实验目标
使用Deep Q-Network (DQN)算法解决OpenAI Gymnasium中的CartPole-v1环境，使智能体学习平衡车杆的策略。

## 二、实验要求
- 实现完整的DQN算法，包含经验回放、目标网络、ε-greedy探索策略等核心组件
- 在1000个训练回合内达到连续100回合平均奖励≥195的成功标准
- 分析训练过程的稳定性与收敛性
- 评估模型在测试环境中的泛化能力

## 三、实验原理
### （一）强化学习基础
**马尔可夫决策过程（MDP）**：CartPole问题可以建模为MDP，包含：
- 状态空间S：小车位置、速度、杆子角度、角速度（4维连续空间）
- 动作空间A：左移(0)、右移(1)（2维离散空间）
- 状态转移概率P：环境动力学
- 奖励函数R：每步存活奖励+1

**贝尔曼方程**：Q-learning的核心理论基础
```txt
Q(s,a) = E[r + γ * maxₐ' Q(s',a') | s,a]
```

### （二）DQN算法核心创新
**经验回放（Experience Replay）**
```py
class ReplayBuffer:
    def push(self, state, action, reward, next_state, done):
        # 存储经验元组(s,a,r,s',done)
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        # 随机采样打破数据相关性
        return random.sample(self.buffer, batch_size)
```
- 目的：打破时间序列相关性，提高数据效率
- 原理：将经验存储在循环缓冲区中，训练时随机采样

**目标网络（Target Network）**
- 目的：稳定Q值目标计算，防止振荡发散
- 原理：使用独立的目标网络计算TD目标，定期更新

**深度Q-Net结构**
```py
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=64):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
```

### （三）损失函数
**TD误差损失函数**
```py
current_q = q_network(states).gather(1, actions)
max_next_q = target_network(next_states).max(1)[0]
target_q = rewards + (1 - dones) * gamma * max_next_q
loss = F.mse_loss(current_q, target_q.detach())
```

## 四、项目框架与核心实现
### （一）项目框架
```txt
dqn_cartpole/
├── src/
│   ├── agent.py           # DQN智能体实现
│   ├── model.py           # Q网络定义
│   ├── replay.py          # 经验回放缓冲区
│   └── trainer.py         # 训练流程控制
├── configs.py             # 超参数配置
├── utils.py               # 工具函数
├── run.py                 # 主执行脚本
└── evaluate_and_plot.py   # 评估与可视化
```

### （二）核心类与函数实现
#### DQNAgent类（agent.py）
```py
class DQNAgent:
    def __init__(self, obs_dim, action_dim, replay_capacity):
        self.policy_net = QNetwork(obs_dim, action_dim)
        self.target_net = QNetwork(obs_dim, action_dim)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.replay = ReplayBuffer(replay_capacity)
    def act(self, state, training=True):
        """ε-greedy动作选择"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                return self.policy_net(state).argmax().item()
    def learn_step(self):
        """核心学习算法"""
        if len(self.replay) < BATCH_SIZE:
            return None
        # 经验采样
        states, actions, rewards, next_states, dones = self.replay.sample(BATCH_SIZE)
        # 计算当前Q值和目标Q值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + GAMMA * next_q * (1 - dones)
        # 计算损失并优化
        loss = F.mse_loss(current_q.squeeze(), target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()
```

#### Trainer类（trainer.py）
```py
class Trainer:
    def train_episode(self):
        state = self.env.reset()
        total_reward = 0
        
        for t in range(MAX_STEPS):
            # 选择并执行动作
            action = self.agent.act(state)
            next_state, reward, done, _ = self.env.step(action)
            # 存储经验
            self.agent.replay.push(state, action, reward, next_state, done)
            # 学习更新
            if len(self.agent.replay) > BATCH_SIZE:
                loss = self.agent.learn_step()
                self.losses.append(loss)
            state = next_state
            total_reward += reward           
            if done:
                break        
        return total_reward
```

### 评估函数（evaluate_and_plot.py）
```py
def evaluate_model(model_path, n_episodes=100):
    """模型性能评估"""
    agent = DQNAgent(obs_dim, action_dim, 1000)
    agent.load(model_path)
    rewards = []
    for episode in range(n_episodes):
        state = env.reset()
        episode_reward = 0
        while True:
            action = agent.act(state, training=False)
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state
            if done:
                break
        rewards.append(episode_reward)
    # 计算统计指标
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    success_rate = np.mean([r >= 195 for r in rewards]) * 100
    return mean_reward, std_reward, success_rate
```

## 五、训练结果展示与分析
### （一）关键性能指标
根据训练报告，模型表现出色：
```txt
============================================================
DQN TRAINING ANALYSIS REPORT
============================================================
Total Training Episodes: 474
Final Average Reward (last 100 episodes): 195.41
Maximum Episode Reward: 500.0
Reward Stability (std of last 50 episodes): 174.42
Model Converged Around Episode: 427
Performance Rating: EXCELLENT  - Task Solved!
============================================================

```
- 最终性能: 最后100回合平均奖励195.41 
- 最佳表现: 单回合最高奖励500.0（环境上限）
- 收敛速度: 约427回合达到收敛

### （二）训练曲线分析
![alt text](image.png)
#### 1. 奖励进度曲线
- 蓝色曲线（每回合奖励）：显示明显的学习趋势，从低奖励快速上升到高奖励区域
- 红色曲线（20回合移动平均）：平滑显示整体进步趋势，最终稳定在195分以上
- 绿色虚线（目标阈值）：在427回合左右被稳定超越，表明任务成功解决

#### 2. 损失函数曲线
- 损失值出现较大波动，前期下降后出现振荡
- 训练过程存在不稳定性，可能与学习率设置或梯度爆炸有关

#### 3. Q值进展曲线
- Q值呈现上升趋势，反映对状态价值估计的改进
- 曲线存在一定波动，与损失函数的振荡模式相对应

#### 4. 探索率衰减曲线
- 衰减模式：从ε=1.0（完全探索）平滑衰减到ε≈0.01（主要利用）
 
## 六、实验总结
本实验成功应用深度Q网络（DQN）算法解决CartPole-v1控制问题，通过实现经验回放、目标网络与ε-greedy探索等核心机制，在1000回合以内（474回合）达到目标（195.41的平均奖励）。

训练过程中出现的损失振荡和较高奖励方差表明算法在稳定性方面仍有优化空间。然而，实验验证了DQN在处理离散动作空间问题上的有效性，Q值函数的稳定上升趋势反映了智能体对状态价值估计的持续改进。
