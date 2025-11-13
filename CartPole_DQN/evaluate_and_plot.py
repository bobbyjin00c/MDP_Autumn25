import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from agent import DQNAgent
from configs import ENV_NAME, DEVICE
from utils import ensure_dir
import os
def evaluate_model(model_path, n_episodes=100, render=False, save_dir="eva"):
    """Evaluate trained model - English version"""
    ensure_dir(save_dir)
    
    # Create environment
    env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Create agent and load model
    agent = DQNAgent(obs_dim, action_dim, replay_capacity=1000)
    agent.load(model_path)
    
    episode_rewards = []
    
    print(f"Evaluating model over {n_episodes} episodes...")
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        done = False
        
        while not done:
            if render:
                env.render()
                
            action, _ = agent.act(state, deterministic=True)
            step_result = env.step(action)
            
            if len(step_result) == 5:
                next_state, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                next_state, reward, done, info = step_result
                
            state = next_state
            episode_reward += reward
            
            if done:
                break
                
        episode_rewards.append(episode_reward)
        
        if (episode + 1) % 10 == 0:
            current_avg = np.mean(episode_rewards)
            print(f"Evaluation progress: {episode + 1}/{n_episodes}, Current average: {current_avg:.2f}")
    
    env.close()
    
    # Calculate statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    min_reward = min(episode_rewards)
    max_reward = max(episode_rewards)
    success_rate = sum(r >= 195 for r in episode_rewards) / n_episodes * 100
    
    # Create English version evaluation plots
    plt.figure(figsize=(12, 8))
    
    # Main plot: Reward curve
    plt.subplot(2, 1, 1)
    plt.plot(episode_rewards, alpha=0.7, color='blue', linewidth=1.5, label='Episode Reward')
    plt.axhline(y=mean_reward, color='red', linestyle='-', 
               label=f'Mean Reward: {mean_reward:.2f}', linewidth=2)
    plt.axhline(y=mean_reward + std_reward, color='red', linestyle='--', 
               alpha=0.5, label='±1 Standard Deviation')
    plt.axhline(y=mean_reward - std_reward, color='red', linestyle='--', alpha=0.5)
    plt.fill_between(range(len(episode_rewards)), 
                    mean_reward - std_reward, 
                    mean_reward + std_reward, 
                    alpha=0.2, color='red')
    plt.xlabel('Evaluation Episodes')
    plt.ylabel('Reward')
    plt.title(f'Model Evaluation Results ({n_episodes} Episodes)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot: Reward distribution histogram
    plt.subplot(2, 1, 2)
    plt.hist(episode_rewards, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.axvline(x=mean_reward, color='red', linestyle='--', 
               label=f'Mean: {mean_reward:.2f}')
    plt.xlabel('Reward Value')
    plt.ylabel('Frequency')
    plt.title('Reward Distribution Histogram')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/evaluation_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save evaluation report
    eval_report_path = f"{save_dir}/evaluation_report.txt"
    with open(eval_report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("MODEL EVALUATION REPORT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Evaluation Episodes: {n_episodes}\n")
        f.write(f"Mean Reward: {mean_reward:.2f}\n")
        f.write(f"Reward Standard Deviation: {std_reward:.2f}\n")
        f.write(f"Minimum Reward: {min_reward}\n")
        f.write(f"Maximum Reward: {max_reward}\n")
        f.write(f"Success Rate (>195): {success_rate:.1f}%\n")
        f.write(f"95% Confidence Interval: [{mean_reward-1.96*std_reward:.2f}, {mean_reward+1.96*std_reward:.2f}]\n")
        
        # Performance assessment
        f.write("\n" + "=" * 30 + "\n")
        f.write("PERFORMANCE ASSESSMENT\n")
        f.write("=" * 30 + "\n")
        
        if mean_reward >= 195:
            f.write("🎉 EXCELLENT - Model successfully solves the CartPole task!\n")
            f.write("   The agent maintains balance consistently.\n")
        elif mean_reward >= 180:
            f.write("✅ GOOD - Model performs well but has room for improvement\n")
            f.write("   Consider fine-tuning hyperparameters for better stability.\n")
        elif mean_reward >= 150:
            f.write("⚠️  FAIR - Model shows learning but needs significant improvement\n")
            f.write("   Review training process and hyperparameter selection.\n")
        else:
            f.write("❌ POOR - Model requires substantial improvement\n")
            f.write("   Consider retraining with different configurations.\n")
        
        # Detailed analysis
        f.write("\n" + "=" * 30 + "\n")
        f.write("DETAILED ANALYSIS\n")
        f.write("=" * 30 + "\n")
        f.write(f"Reward Stability (std): {std_reward:.2f}\n")
        if std_reward > 100:
            f.write("   High variance detected - training may be unstable\n")
        elif std_reward > 50:
            f.write("   Moderate variance - typical for reinforcement learning\n")
        else:
            f.write("   Good stability - consistent performance\n")
            
        f.write(f"Success Rate: {success_rate:.1f}%\n")
        if success_rate >= 90:
            f.write("   Excellent reliability\n")
        elif success_rate >= 70:
            f.write("   Good reliability\n")
        else:
            f.write("   Needs improvement in consistency\n")
    
    # Save evaluation data
    np.savez(f"{save_dir}/evaluation_data.npz", 
             rewards=episode_rewards,
             mean_reward=mean_reward,
             std_reward=std_reward,
             min_reward=min_reward,
             max_reward=max_reward,
             success_rate=success_rate)
    
    print(f"Evaluation completed: Mean reward = {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Success rate: {success_rate:.1f}%")
    print(f"Evaluation report saved to: {eval_report_path}")
    
    return episode_rewards, mean_reward, std_reward

def plot_comparison(models_data, save_dir="eva"):
    """Plot comparison of multiple models"""
    ensure_dir(save_dir)
    
    plt.figure(figsize=(12, 6))
    
    for model_name, rewards in models_data.items():
        episodes = range(len(rewards))
        plt.plot(episodes, rewards, label=model_name, alpha=0.7)
    
    plt.xlabel('Training Episodes')
    plt.ylabel('Reward')
    plt.title('Model Comparison - Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=195, color='red', linestyle='--', label='Success Threshold')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Model comparison plot saved to: {save_dir}/model_comparison.png")

if __name__ == "__main__":
    # Example usage
    latest_model = "checkpoints/dqn_final.pt"
    if os.path.exists(latest_model):
        rewards, mean, std = evaluate_model(latest_model, n_episodes=50)
        print(f"Evaluation completed. Mean: {mean:.2f}, Std: {std:.2f}")
    else:
        print("No trained model found. Please train a model first.")