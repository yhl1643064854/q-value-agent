"""Train Q-value model with Step-Level DPO.

Usage:
    python scripts/train_q_model.py \
        --pref_data data/mcts_output/preference_data_clean.jsonl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.factory import load_config
from data.preference_builder import PreferenceBuilder
from training.step_dpo import StepDPOTrainer


def main():
    parser = argparse.ArgumentParser(description="Train Q-value model with step-level DPO")
    parser.add_argument(
        "--pref_data",
        default="data/mcts_output/preference_data_clean.jsonl",
        help="Path to cleaned preference_data JSONL",
    )
    parser.add_argument(
        "--config_path",
        default=None,
        help="Optional path to config.yaml",
    )
    parser.add_argument(
        "--output_dir",
        default="./checkpoints/step_dpo",
        help="Where to save training outputs",
    )
    parser.add_argument(
        "--quantize_4bit",
        action="store_true",
        help="Enable 4-bit quantization for training/reference models",
    )
    args = parser.parse_args()

    cfg = load_config(args.config_path)
    q_cfg = cfg.get("q_model", {})

    # Build DPO dataset from preference pairs.
    builder = PreferenceBuilder(args.pref_data)
    stats = builder.stats()
    print("=" * 60)
    print("Preference Data Stats")
    print("=" * 60)
    print(f"  Count: {stats.get('count', 0)}")
    print(f"  Avg Q diff: {stats.get('avg_q_diff', 0.0):.3f}")
    if stats.get("count", 0) == 0:
        raise ValueError("No preference data found. Please check --pref_data path.")

    dataset = builder.build_dataset(format_type="dpo")

    trainer = StepDPOTrainer(
        model_path=q_cfg.get("model_path", "Qwen/Qwen2.5-1.5B-Instruct"),
        beta=q_cfg.get("beta", 0.1),
        learning_rate=q_cfg.get("learning_rate", 5e-7),
        batch_size=q_cfg.get("batch_size", 8),
        gradient_accumulation_steps=cfg.get("training", {}).get("gradient_accumulation_steps", 4),
        num_epochs=q_cfg.get("num_epochs", 2),
        use_lora=q_cfg.get("use_lora", True),
        lora_r=q_cfg.get("lora_r", 16),
        lora_alpha=q_cfg.get("lora_alpha", 32),
        lora_dropout=q_cfg.get("lora_dropout", 0.05),
        output_dir=args.output_dir,
        quantize_4bit=args.quantize_4bit,
    )
    trainer.train(dataset=dataset, eval_dataset=None)

    print("\nTraining completed.")
    print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

