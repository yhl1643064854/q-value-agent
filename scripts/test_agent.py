"""Test script for Phase 1: Verify HotPotQA environment and ReAct agent.

Usage:
    # Test environment only (no LLM needed):
    python scripts/test_agent.py --mode env

    # Test with API agent (needs OPENAI_API_KEY):
    python scripts/test_agent.py --mode agent --backbone gpt-4o-mini

    # Test with local agent (loads from local model path by default):
    python scripts/test_agent.py --mode agent

    # Run full evaluation (n episodes):
    python scripts/test_agent.py --mode eval --num_episodes 10
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

DEFAULT_LOCAL_MODEL_PATH = (
    "/root/autodl-tmp/Qwen2.5/text-generation-webui/models/Qwen2.5-7B-Instruct"
)


def test_environment():
    """Test the HotPotQA environment without any LLM."""
    print("=" * 60)
    print("Testing HotPotQA Environment")
    print("=" * 60)

    from environments.hotpotqa_env import HotPotQAEnvironment

    # Initialize environment
    env = HotPotQAEnvironment(split="validation", max_steps=7, seed=42)

    # Test 1: Reset
    print("\n--- Test 1: Reset ---")
    obs = env.reset()
    print(f"Instruction: {env.instruction}")
    print(f"Ground truth: {env.ground_truth}")
    print(f"Observation preview: {obs[:200]}...")
    print("PASS: Environment reset works")

    # Test 2: Search action
    print("\n--- Test 2: Search Action ---")
    # Extract a keyword from the question for search
    query = env.instruction.split("?")[0].split()[:5]
    query_str = " ".join(query)
    result = env.step(f"search[{query_str}]")
    print(f"Search query: {query_str}")
    print(f"Observation: {result.observation[:300]}...")
    print(f"Reward: {result.reward}, Done: {result.done}")
    print("PASS: Search action works")

    # Test 3: Click action (try to click on a title from search results)
    print("\n--- Test 3: Click Action ---")
    # Extract first title from observation
    import re
    title_match = re.search(r"^\s*\d+\.\s*(.+)$", result.observation, re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip()
        click_result = env.step(f"click[{title}]")
        print(f"Clicked: {title}")
        print(f"Observation: {click_result.observation[:300]}...")
        print("PASS: Click action works")
    else:
        print("SKIP: No title found in search results")

    # Test 4: Finish action
    print("\n--- Test 4: Finish Action ---")
    finish_result = env.step(f"finish[{env.ground_truth}]")
    print(f"Answer: {env.ground_truth}")
    print(f"Reward: {finish_result.reward:.2f}")
    print(f"Done: {finish_result.done}")
    assert finish_result.done, "Finish should set done=True"
    assert finish_result.reward > 0, "Correct answer should have positive reward"
    print("PASS: Finish action works")

    # Test 5: Clone (for MCTS)
    print("\n--- Test 5: Clone ---")
    env.reset()
    env.step(f"search[test]")
    cloned = env.clone()
    assert cloned.step_count == env.step_count, "Clone should preserve step count"
    print("PASS: Clone works")

    # Test 6: Invalid action
    print("\n--- Test 6: Invalid Action ---")
    env.reset()
    invalid_result = env.step("invalid_action")
    print(f"Observation: {invalid_result.observation}")
    print("PASS: Invalid action handled")

    print("\n" + "=" * 60)
    print("All environment tests passed!")
    print("=" * 60)


def test_agent(backbone: str = None, model_path: str = None):
    """Test the ReAct agent with a few examples."""
    from environments.hotpotqa_env import HotPotQAEnvironment
    from agents.factory import build_agent

    # Initialize agent (credentials resolved from config.yaml)
    agent = build_agent(
        backbone=backbone or "local",
        model_path=model_path,
    )

    print("=" * 60)
    print(f"Testing ReAct Agent (backbone={agent.backbone})")
    print("=" * 60)
    print(f"Agent: {agent}")

    # Initialize environment
    env = HotPotQAEnvironment(split="validation", max_steps=7, seed=42)

    # Run 3 episodes
    for ep in range(3):
        print(f"\n{'='*40} Episode {ep+1} {'='*40}")
        obs = env.reset()
        print(f"Question: {env.instruction}")
        print(f"Ground truth: {env.ground_truth}")
        history = []

        for step in range(env.max_steps):
            # Generate action
            action = agent.generate_action(
                env.instruction, history, temperature=0.7
            )
            print(f"\nStep {step+1}: {action}")

            # Execute action
            result = env.step(action)
            print(f"Observation: {result.observation[:200]}...")

            # Update history
            history.append({
                "action": action,
                "observation": result.observation,
            })

            if result.done:
                print(f"\nFinal reward: {result.reward:.2f}")
                break

    print("\n" + "=" * 60)
    print("Agent test completed!")
    print("=" * 60)


def run_evaluation(backbone: str = None, model_path: str = None, num_episodes: int = 10):
    """Run a full evaluation over multiple episodes."""
    from environments.hotpotqa_env import HotPotQAEnvironment
    from agents.factory import build_agent

    agent = build_agent(
        backbone=backbone or "local",
        model_path=model_path,
    )
    backbone = agent.backbone

    print("=" * 60)
    print(f"Evaluating ReAct Agent (backbone={backbone}, episodes={num_episodes})")
    print("=" * 60)

    env = HotPotQAEnvironment(split="validation", max_steps=7, seed=42)

    rewards = []
    trajectories = []

    for ep in range(num_episodes):
        obs = env.reset()
        history = []
        trajectory = {"instruction": env.instruction, "ground_truth": env.ground_truth, "steps": []}

        for step in range(env.max_steps):
            action = agent.generate_action(env.instruction, history, temperature=0.7)
            result = env.step(action)

            trajectory["steps"].append({
                "action": action,
                "observation": result.observation,
                "reward": result.reward,
            })
            history.append({"action": action, "observation": result.observation})

            if result.done:
                trajectory["final_reward"] = result.reward
                break

        rewards.append(trajectory.get("final_reward", 0.0))
        trajectories.append(trajectory)
        print(f"Episode {ep+1}/{num_episodes}: reward={trajectory.get('final_reward', 0.0):.2f} "
              f"(question: {env.instruction[:60]}...)")

    avg_reward = sum(rewards) / len(rewards)
    print(f"\n{'='*60}")
    print(f"Results: {num_episodes} episodes")
    print(f"Average reward: {avg_reward:.3f}")
    print(f"Success rate (reward > 0.5): {sum(1 for r in rewards if r > 0.5) / len(rewards):.1%}")
    print(f"{'='*60}")

    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    results_path = output_dir / f"eval_{backbone}_{num_episodes}ep.json"
    with open(results_path, "w") as f:
        json.dump({
            "backbone": backbone,
            "num_episodes": num_episodes,
            "avg_reward": avg_reward,
            "rewards": rewards,
            "trajectories": trajectories,
        }, f, indent=2)
    print(f"Results saved to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Test HotPotQA environment and ReAct agent")
    parser.add_argument("--mode", choices=["env", "agent", "eval"], default="env",
                        help="Test mode: 'env' for environment only, 'agent' for agent test, 'eval' for evaluation")
    parser.add_argument("--backbone", default=None,
                        help="LLM backbone for agent (default: 'local' for agent/eval modes)")
    parser.add_argument(
        "--model_path",
        default=DEFAULT_LOCAL_MODEL_PATH,
        help="Path to local HuggingFace model (default: Qwen2.5-7B-Instruct on disk)",
    )
    parser.add_argument("--num_episodes", type=int, default=10,
                        help="Number of episodes for evaluation")
    args = parser.parse_args()

    if args.mode == "env":
        test_environment()
    elif args.mode == "agent":
        test_agent(args.backbone, args.model_path)
    elif args.mode == "eval":
        run_evaluation(args.backbone, args.model_path, args.num_episodes)


if __name__ == "__main__":
    main()
