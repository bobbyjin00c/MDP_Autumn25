import os

SEED = 42
ENV_NAME = "CartPole-v1"

# ======================
# Training Control
# ======================
NUM_EPISODES = 1000
MAX_STEPS_PER_EPISODE = 500

# ======================
# Replay Buffer
# ======================
REPLAY_CAPACITY = 100000
BATCH_SIZE = 128
MIN_REPLAY_SIZE = 2000

# ======================
# Optimization
# ======================
GAMMA = 0.99
LR = 5e-4
GRAD_CLIP = 10.0

# ======================
# Exploration
# ======================
EPS_START = 1.0
EPS_END = 0.01  # 更低的探索率
EPS_DECAY_STEPS = 10000

# ======================
# Target Network
# ======================
TARGET_SOFT_TAU = 0.005  # 更平滑的更新

# ======================
# Early Stop
# ======================
EARLY_STOP_AVG_REWARD = 195.0
EARLY_STOP_WINDOW = 100

# ======================
# Directories
# ======================
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
SAVE_DIR = "checkpoints"
EVA_DIR = "eva"
LOG_DIR = "logs"
SAVE_EVERY = 100

# ======================
# New: Training Monitoring
# ======================
LOG_INTERVAL = 10  # 每10个episode记录一次