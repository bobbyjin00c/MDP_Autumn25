import os
import numpy as np
import gymnasium as gym
from collections import deque
import matplotlib.pyplot as plt
from tqdm import trange
from configs import *
from utils import set_global_seed, make_logger, ensure_dir
from agent import DQNAgent

class Trainer:
    def __init__(self, cfg_module):
        self.cfg = cfg_module
        set_global_seed(self.cfg.SEED)
        self.logger = make_logger(logfile=os.path.join(self.cfg.LOG_DIR, "train.log"))
        ensure_dir(self.cfg.SAVE_DIR)
        ensure_dir(self.cfg.EVA_DIR)
        ensure_dir(self.cfg.LOG_DIR)

        # env
        self.env = gym.make(self.cfg.ENV_NAME)
        # seed new API
        try:
            self.env.reset(seed=self.cfg.SEED)
            self.env.action_space.seed(self.cfg.SEED)
        except Exception:
            pass

        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.n

        self.agent = DQNAgent(obs_dim, act_dim, replay_capacity=self.cfg.REPLAY_CAPACITY)
        self.total_episodes = 0

        # tracking
        self.episode_rewards = []
        self.episode_losses = []
        self.episode_avg_qs = []
        self.episode_epsilons = []
        self.moving_avg_rewards = deque(maxlen=self.cfg.EARLY_STOP_WINDOW)

    def populate_replay_buffer(self, min_size=MIN_REPLAY_SIZE):
        """Pre-populate replay buffer with random experiences"""
        self.logger.info(f"Pre-populating replay buffer, target size: {min_size}")
        
        state, _ = self.env.reset(seed=self.cfg.SEED)
        for _ in trange(min_size, desc="Filling buffer"):
            action = self.env.action_space.sample()
            
            step_result = self.env.step(action)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, info = step_result
                
            self.agent.push_transition(state, action, reward, next_state, float(done))
            
            if done:
                state, _ = self.env.reset()
            else:
                state = next_state

    def train_episode(self):
        """Train for one episode"""
        state, _ = self.env.reset()
        episode_reward = 0.0
        episode_losses = []
        episode_avg_qs = []
        done = False
        steps = 0
        
        while not done and steps < self.cfg.MAX_STEPS_PER_EPISODE:
            # Select action
            action, epsilon = self.agent.act(state)
            
            # Execute action
            step_result = self.env.step(action)
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, info = step_result
            
            # Store experience
            self.agent.push_transition(state, action, reward, next_state, float(done))
            
            # Learning step
            learn_result = self.agent.learn_step()
            if learn_result is not None:
                loss, avg_q = learn_result
                episode_losses.append(loss)
                episode_avg_qs.append(avg_q)
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if done:
                break
                
        return episode_reward, episode_losses, episode_avg_qs, epsilon

    def train(self):
        """Main training loop"""
        self.logger.info("Starting DQN training")
        
        # Pre-populate buffer
        if len(self.agent.replay) < self.cfg.MIN_REPLAY_SIZE:
            self.populate_replay_buffer(self.cfg.MIN_REPLAY_SIZE)
        
        progress_bar = trange(1, self.cfg.NUM_EPISODES + 1, desc="Training Progress")
        
        for episode in progress_bar:
            # Train one episode
            episode_reward, episode_losses, episode_avg_qs, epsilon = self.train_episode()
            
            # Record metrics
            self.episode_rewards.append(episode_reward)
            self.episode_losses.append(np.mean(episode_losses) if episode_losses else 0.0)
            self.episode_avg_qs.append(np.mean(episode_avg_qs) if episode_avg_qs else 0.0)
            self.episode_epsilons.append(epsilon)
            self.moving_avg_rewards.append(episode_reward)
            self.total_episodes += 1
            
            # Logging
            if episode % 10 == 0:  # Log every 10 episodes
                moving_avg = np.mean(self.moving_avg_rewards)
                self.logger.info(
                    f"Episode {episode:4d} | "
                    f"Reward: {episode_reward:6.1f} | "
                    f"Loss: {self.episode_losses[-1]:.4f} | "
                    f"Avg Q: {self.episode_avg_qs[-1]:.3f} | "
                    f"Epsilon: {epsilon:.3f} | "
                    f"Moving Avg: {moving_avg:6.2f}"
                )
                
                # Update progress bar description
                progress_bar.set_description(
                    f"R: {episode_reward:.0f}, Avg: {moving_avg:.1f}, ε: {epsilon:.3f}"
                )
            
            # Periodic save
            if episode % self.cfg.SAVE_EVERY == 0:
                checkpoint_path = os.path.join(self.cfg.SAVE_DIR, f"dqn_episode_{episode}.pt")
                try:
                    self.agent.save(checkpoint_path)
                    self.logger.info(f"Model saved: {checkpoint_path}")
                except Exception as e:
                    self.logger.error(f"Save failed: {e}")
            
            # Early stopping check
            if (len(self.moving_avg_rewards) == self.cfg.EARLY_STOP_WINDOW and 
                np.mean(self.moving_avg_rewards) >= self.cfg.EARLY_STOP_AVG_REWARD):
                self.logger.info(
                    f"Task solved! Episode {episode}, "
                    f"Average reward: {np.mean(self.moving_avg_rewards):.2f}"
                )
                solved_path = os.path.join(self.cfg.SAVE_DIR, "dqn_solved.pt")
                self.agent.save(solved_path)
                break
        
        # Save final model after training
        final_path = os.path.join(self.cfg.SAVE_DIR, "dqn_final.pt")
        try:
            self.agent.save(final_path)
            self.logger.info(f"Final model saved: {final_path}")
        except Exception as e:
            self.logger.error(f"Final save failed: {e}")
        
        # Save training plots
        self._save_training_plots()
        
        self.env.close()

    def _save_training_plots(self):
        """Save training curves - English version"""
        ensure_dir(self.cfg.EVA_DIR)
        
        episodes = range(1, len(self.episode_rewards) + 1)
        
        # Create English version plots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Reward Curve (Top-left)
        ax1.plot(episodes, self.episode_rewards, alpha=0.6, color='blue', label='Episode Reward', linewidth=1)
        if len(self.episode_rewards) >= 20:
            moving_avg = np.convolve(self.episode_rewards, np.ones(20)/20, mode='valid')
            ax1.plot(episodes[19:], moving_avg, 'red', label='20-Episode Moving Avg', linewidth=2)
        ax1.axhline(y=self.cfg.EARLY_STOP_AVG_REWARD, color='green', linestyle='--', 
                   label=f'Target Score ({self.cfg.EARLY_STOP_AVG_REWARD})', linewidth=2)
        ax1.set_xlabel('Training Episodes')
        ax1.set_ylabel('Reward')
        ax1.set_title('Training Reward Progress')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(bottom=0)
        
        # 2. Loss Curve (Top-right)
        ax2.plot(episodes, self.episode_losses, color='orange', linewidth=1.5)
        ax2.set_xlabel('Training Episodes')
        ax2.set_ylabel('Loss Value')
        ax2.set_title('Training Loss Curve')
        ax2.grid(True, alpha=0.3)
        
        # 3. Q-value Curve (Bottom-left)
        ax3.plot(episodes, self.episode_avg_qs, color='purple', linewidth=1.5)
        ax3.set_xlabel('Training Episodes')
        ax3.set_ylabel('Average Q-value')
        ax3.set_title('Average Q-value Progression')
        ax3.grid(True, alpha=0.3)
        
        # 4. Exploration Rate Curve (Bottom-right)
        ax4.plot(episodes, self.episode_epsilons, color='brown', linewidth=1.5)
        ax4.set_xlabel('Training Episodes')
        ax4.set_ylabel('Exploration Rate (ε)')
        ax4.set_title('Exploration Rate Decay')
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.cfg.EVA_DIR, 'training_curves_english.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate analysis report
        self._generate_analysis_report()
        
        # Save data
        np.savez(
            os.path.join(self.cfg.EVA_DIR, 'training_data.npz'),
            rewards=self.episode_rewards,
            losses=self.episode_losses,
            avg_qs=self.episode_avg_qs,
            epsilons=self.episode_epsilons
        )
        
        self.logger.info(f"Training plots and analysis saved to: {self.cfg.EVA_DIR}")

    def _generate_analysis_report(self):
        """Generate training analysis report"""
        if len(self.episode_rewards) == 0:
            return
            
        # Calculate key metrics
        final_episodes = self.episode_rewards[-100:] if len(self.episode_rewards) >= 100 else self.episode_rewards
        final_avg_reward = np.mean(final_episodes)
        max_reward = max(self.episode_rewards)
        
        # Find convergence point
        convergence_episode = None
        for i in range(20, len(self.episode_rewards)):
            if np.mean(self.episode_rewards[i-20:i]) > 190:
                convergence_episode = i
                break
        
        # Training stability analysis
        stable_rewards = self.episode_rewards[-50:] if len(self.episode_rewards) >= 50 else self.episode_rewards
        reward_stability = np.std(stable_rewards)
        
        # Generate report file
        report_path = os.path.join(self.cfg.EVA_DIR, 'training_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("DQN TRAINING ANALYSIS REPORT\n")
            f.write("=" * 60 + "\n")
            f.write(f"Total Training Episodes: {len(self.episode_rewards)}\n")
            f.write(f"Final Average Reward (last 100 episodes): {final_avg_reward:.2f}\n")
            f.write(f"Maximum Episode Reward: {max_reward}\n")
            f.write(f"Reward Stability (std of last 50 episodes): {reward_stability:.2f}\n")
            
            if convergence_episode:
                f.write(f"Model Converged Around Episode: {convergence_episode}\n")
            else:
                f.write("Model did not fully converge within training episodes\n")
            
            # Performance rating
            if final_avg_reward >= 195:
                rating = "EXCELLENT 🎉 - Task Solved!"
            elif final_avg_reward >= 180:
                rating = "GOOD ✅ - Near Solution"
            elif final_avg_reward >= 150:
                rating = "FAIR ⚠️ - Needs Improvement"
            else:
                rating = "POOR ❌ - Significant Issues"
                
            f.write(f"Performance Rating: {rating}\n")
            f.write("=" * 60 + "\n")
            
            # Training recommendations
            f.write("\nTRAINING RECOMMENDATIONS:\n")
            if reward_stability > 50:
                f.write("🔧 High reward variance detected - Consider:\n")
                f.write("   • Lower learning rate (try 0.0001)\n")
                f.write("   • Increase batch size (128+)\n")
                f.write("   • Add gradient clipping\n\n")
                
            if final_avg_reward < 180:
                f.write("🔧 Suboptimal performance - Suggestions:\n")
                f.write("   • Increase replay buffer size\n")
                f.write("   • Adjust exploration decay schedule\n")
                f.write("   • Try Double DQN or Dueling DQN\n\n")
                
            if len(self.episode_losses) > 20 and np.mean(self.episode_losses[-20:]) > 1.0:
                f.write("🔧 High training loss - Consider:\n")
                f.write("   • Check for gradient explosion\n")
                f.write("   • Verify target network updates\n")
                f.write("   • Review reward scaling\n")
        
        self.logger.info(f"Training analysis report saved: {report_path}")