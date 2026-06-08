"""Run MCTS data collection for step-level preference data.

Usage:
    # Collect with API agent:
    python scripts/run_mcts.py --backbone gpt-4o-mini --num_samples 100

    # Collect with local agent:
    python scripts/run_mcts.py --backbone qwen2.5-7b-instruct --num_samples 100

    # Resume collection:
    python scripts/run_mcts.py --resume --output_dir data/mcts_output
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Run MCTS data collection")
    parser.add_argument("--backbone", default=None,
                        help="LLM backbone for agent (default: read from config.yaml)")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of instructions to collect data for")
    parser.add_argument("--mcts_iterations", type=int, default=30,
                        help="MCTS iterations per instruction")
    parser.add_argument("--num_actions", type=int, default=5,
                        help="Candidate actions per MCTS expansion")
    parser.add_argument("--max_steps", type=int, default=7,
                        help="Max decision steps per episode")
    parser.add_argument("--output_dir", default="data/mcts_output",
                        help="Output directory for collected data")
    parser.add_argument("--split", default="train",
                        help="Dataset split to use")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Initialize agent (credentials resolved from config.yaml)
    from agents.factory import build_agent
    agent = build_agent(backbone=args.backbone)

    print("=" * 60)
    print("MCTS Data Collection")
    print("=" * 60)
    print(f"  Backbone: {agent.backbone}")
    print(f"  Num samples: {args.num_samples}")
    print(f"  MCTS iterations: {args.mcts_iterations}")
    print(f"  Num actions: {args.num_actions}")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Output: {args.output_dir}")

    # Initialize environment
    from environments.hotpotqa_env import HotPotQAEnvironment
    env_kwargs = {
        "split": args.split,
        "max_steps": args.max_steps,
        "reward_type": "f1",
        "seed": args.seed,
    }

    # Initialize MCTS collector
    from mcts.collector import MCTSCollector
    collector = MCTSCollector(
        agent=agent,
        env_class=HotPotQAEnvironment,
        env_kwargs=env_kwargs,
        num_iterations=args.mcts_iterations,
        num_actions=args.num_actions,
        exploration_weight=1.0,
        max_rollout_depth=args.max_steps,
        max_tree_depth=args.max_steps,
    )

    # Get instructions from dataset
    from datasets import load_dataset
    print("\nLoading HotPotQA dataset...")
    dataset = load_dataset("hotpot_qa", "distractor", split=args.split)

    # Select subset
    import random
    random.seed(args.seed)
    indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
    instructions = [dataset[i]["question"] for i in indices]

    print(f"Collected {len(instructions)} instructions")

    # Run MCTS collection
    print("\nStarting MCTS collection...")
    start_time = time.time()

    output_path = Path(args.output_dir) / "preference_data.jsonl"
    results = collector.collect_batch(
        instructions=instructions,
        output_path=str(output_path),
    )

    elapsed = time.time() - start_time
    print(f"\nCollection completed in {elapsed:.1f}s ({elapsed/len(results):.1f}s per sample)")

    # Save final results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save summary
    summary = {
        "backbone": agent.backbone,
        "num_samples": len(results),
        "mcts_iterations": args.mcts_iterations,
        "num_actions": args.num_actions,
        "avg_reward": sum(r["best_reward"] for r in results) / len(results),
        "total_preference_pairs": sum(len(r["preference_data"]) for r in results),
        "elapsed_seconds": elapsed,
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {output_dir}")
    print(f"  preference_data.jsonl: {summary['total_preference_pairs']} pairs")
    print(f"  summary.json")


if __name__ == "__main__":
    main()
