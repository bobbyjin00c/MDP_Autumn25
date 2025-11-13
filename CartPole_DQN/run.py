# run.py
import argparse
import os
import torch
from trainer import Trainer
from evaluate_and_plot import evaluate_model
from configs import SAVE_DIR, EVA_DIR, LOG_DIR, ENV_NAME
from utils import ensure_dir

def get_latest_checkpoint(save_dir):
    """获取最新checkpoint路径"""
    if not os.path.exists(save_dir):
        return None
    ckpts = [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".pt")]
    if not ckpts:
        return None
    ckpts.sort(key=os.path.getmtime)
    return ckpts[-1]

def main():
    parser = argparse.ArgumentParser(description="DQN Runner")
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "eval", "continue"],
                        help="运行模式: train / eval / continue")
    parser.add_argument("--model", type=str, default=None,
                        help="模型文件路径（用于eval或continue）")
    parser.add_argument("--episodes", type=int, default=None,
                        help="评估时的回合数 (默认100)")
    parser.add_argument("--device", type=str, default=None,
                        help="可选，指定运行设备 cuda/cpu")
    args = parser.parse_args()

    ensure_dir(SAVE_DIR)
    ensure_dir(EVA_DIR)
    ensure_dir(LOG_DIR)

    if args.mode == "train":
        print(f"[INFO] 启动训练模式，环境：{ENV_NAME}")
        trainer = Trainer(__import__('configs'))
        trainer.train()

    elif args.mode == "continue":
        # 继续训练模式，加载已有checkpoint
        ckpt_path = args.model or get_latest_checkpoint(SAVE_DIR)
        if not ckpt_path:
            print("[WARN] 未找到可用的checkpoint，自动切换为train模式。")
            trainer = Trainer(__import__('configs'))
        else:
            print(f"[INFO] 从 {ckpt_path} 加载模型，继续训练。")
            trainer = Trainer(__import__('configs'))
            trainer.agent.load(ckpt_path)
        trainer.train()

    elif args.mode == "eval":
        ckpt_path = args.model or get_latest_checkpoint(SAVE_DIR)
        if not ckpt_path:
            print("[ERROR] 未找到可用模型，请先训练。")
            return
        print(f"[INFO] 评估模型：{ckpt_path}")
        rewards, avg, std = evaluate_model(
            model_path=ckpt_path,
            n_episodes=args.episodes or 100,
            render=False
        )
        print(f"[RESULT] 平均奖励={avg:.2f} ± {std:.2f}")
        print(f"[INFO] 评估图像与报告已保存到 {EVA_DIR}")

    else:
        print("[ERROR] mode 参数无效，应为 train / eval / continue")

if __name__ == "__main__":
    main()
