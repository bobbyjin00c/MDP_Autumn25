import numpy as np
import torch
import torch.nn.functional as F
import os
from model import QNetwork
from configs import DEVICE, LR, GAMMA, BATCH_SIZE, TARGET_SOFT_TAU, EPS_START, EPS_END, EPS_DECAY_STEPS, GRAD_CLIP
from replay import ReplayBuffer

class DQNAgent:
    def __init__(self, obs_dim, action_dim, replay_capacity):
        self.device = torch.device(DEVICE)
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.policy_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=LR)

        self.replay = ReplayBuffer(replay_capacity)

        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE
        self.tau = TARGET_SOFT_TAU

        # epsilon schedule state
        self.eps_start = EPS_START
        self.eps_end = EPS_END
        self.eps_decay_steps = EPS_DECAY_STEPS
        self.total_steps = 0

    def epsilon_by_step(self):
        """指数衰减探索率"""
        if self.total_steps >= self.eps_decay_steps:
            return self.eps_end
        
        fraction = self.total_steps / self.eps_decay_steps
        eps = self.eps_start + (self.eps_end - self.eps_start) * fraction
        return max(eps, self.eps_end)

    def act(self, state, deterministic=False):
        eps = self.epsilon_by_step()
        
        if (not deterministic) and (np.random.random() < eps):
            return np.random.randint(self.action_dim), eps
            
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax(dim=1).item()
            
        return action, eps

    def push_transition(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def soft_update(self):
        """Soft update target network"""
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )

    def learn_step(self):
        """执行一次学习步骤"""
        if len(self.replay) < self.batch_size:
            return None
            
        # 采样经验
        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 当前Q值
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN目标计算
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # 计算损失
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # 优化步骤
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), GRAD_CLIP)
        self.optimizer.step()
        
        # 软更新目标网络
        self.soft_update()
        
        # 增加步数
        self.total_steps += 1

        # 返回训练指标
        with torch.no_grad():
            avg_q = current_q_values.mean().item()
            
        return loss.item(), avg_q

    def save(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps
        }, path)

    def load(self, path, map_location=None):
        """加载模型"""
        if map_location is None:
            map_location = self.device
            
        checkpoint = torch.load(path, map_location=map_location)
        
        self.policy_net.load_state_dict(checkpoint["policy_state"])
        self.target_net.load_state_dict(checkpoint.get("target_state", checkpoint["policy_state"]))
        
        if "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except:
                print("Warning: Optimizer state loading failed, using fresh optimizer")
                
        if "total_steps" in checkpoint:
            self.total_steps = checkpoint["total_steps"]