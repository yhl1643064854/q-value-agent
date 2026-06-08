"""Evaluation module for comparing agent methods.

Provides standardized evaluation across:
- Vanilla agent (greedy / single sample)
- Best-of-N (BoN) agent (samples n, picks best by reward)
- Q-value guided agent (samples n, picks best by Q-value)
"""

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm


class Evaluator:
    """Evaluates different agent methods on a set of instructions.

    Args:
        env_class: Environment class
        env_kwargs: Environment initialization arguments
        max_steps: Maximum steps per episode
    """

    def __init__(self, env_class, env_kwargs: dict = None, max_steps: int = 7):
        self.env_class = env_class
        self.env_kwargs = env_kwargs or {}
        self.max_steps = max_steps

    def evaluate_vanilla(
        self, agent, instructions: list[str], temperature: float = 0.7
    ) -> dict:
        """Evaluate vanilla agent (single action per step).

        Args:
            agent: LLM agent.
            instructions: List of test instructions.
            temperature: Sampling temperature.

        Returns:
            Evaluation results dict.
        """
        return self._run_evaluation(
            agent, instructions, "vanilla", temperature=temperature
        )

    def evaluate_bon(
        self,
        agent,
        instructions: list[str],
        n: int = 5,
        temperature: float = 0.8,
    ) -> dict:
        """Evaluate Best-of-N agent.

        Samples n complete trajectories and selects the one
        with the highest environment reward.

        Args:
            agent: LLM agent.
            instructions: List of test instructions.
            n: Number of trajectories to sample.
            temperature: Sampling temperature.

        Returns:
            Evaluation results dict.
        """
        results = {"method": f"BoN(n={n})", "episodes": []}

        for instruction in tqdm(instructions, desc=f"BoN(n={n})"):
            best_reward = -1
            best_trajectory = None

            for _ in range(n):
                env = self.env_class(**self.env_kwargs)
                obs = env.reset(instruction=instruction)
                history = []
                trajectory = []

                for step in range(self.max_steps):
                    action = agent.generate_action(instruction, history, temperature)
                    result = env.step(action)
                    trajectory.append({"action": action, "observation": result.observation})
                    history.append({"action": action, "observation": result.observation})

                    if result.done:
                        if result.reward > best_reward:
                            best_reward = result.reward
                            best_trajectory = trajectory
                        break

            results["episodes"].append({
                "instruction": instruction,
                "reward": best_reward,
                "trajectory": best_trajectory,
            })

        results["avg_reward"] = np.mean([e["reward"] for e in results["episodes"]])
        results["success_rate"] = np.mean([1 for e in results["episodes"] if e["reward"] > 0.5])
        return results

    def evaluate_q_guided(
        self,
        q_guided_agent,
        instructions: list[str],
        temperature: float = 0.8,
    ) -> dict:
        """Evaluate Q-value guided agent.

        Args:
            q_guided_agent: QGuidedAgent instance.
            instructions: List of test instructions.
            temperature: Sampling temperature.

        Returns:
            Evaluation results dict.
        """
        return self._run_evaluation(
            q_guided_agent, instructions, "Q-guided", temperature=temperature
        )

    def _run_evaluation(
        self,
        agent,
        instructions: list[str],
        method_name: str,
        temperature: float = 0.7,
    ) -> dict:
        """Run evaluation for a given agent."""
        results = {"method": method_name, "episodes": []}

        for instruction in tqdm(instructions, desc=method_name):
            env = self.env_class(**self.env_kwargs)
            obs = env.reset(instruction=instruction)
            history = []
            trajectory = []

            for step in range(self.max_steps):
                action = agent.generate_action(instruction, history, temperature)
                result = env.step(action)
                trajectory.append({
                    "action": action,
                    "observation": result.observation[:200],  # Truncate for storage
                })
                history.append({"action": action, "observation": result.observation})

                if result.done:
                    break

            reward = result.reward if result.done else 0.0
            results["episodes"].append({
                "instruction": instruction,
                "ground_truth": getattr(env, "ground_truth", ""),
                "reward": reward,
                "num_steps": len(trajectory),
                "trajectory": trajectory,
            })

        rewards = [e["reward"] for e in results["episodes"]]
        results["avg_reward"] = float(np.mean(rewards))
        results["success_rate"] = float(np.mean([r > 0.5 for r in rewards]))
        results["num_episodes"] = len(rewards)

        return results

    def compare_methods(
        self,
        instructions: list[str],
        methods: dict,
    ) -> dict:
        """Compare multiple methods on the same instructions.

        Args:
            instructions: List of test instructions.
            methods: Dict mapping method name to evaluation function.
                     e.g., {"vanilla": lambda: eval_vanilla(...), ...}

        Returns:
            Comparison results dict.
        """
        comparison = {"instructions": instructions, "methods": {}}

        for name, eval_fn in methods.items():
            print(f"\nEvaluating {name}...")
            result = eval_fn()
            comparison["methods"][name] = result
            print(f"  {name}: avg_reward={result['avg_reward']:.3f}")

        return comparison

    @staticmethod
    def save_results(results: dict, path: str):
        """Save evaluation results to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results saved to {path}")

    @staticmethod
    def print_comparison(comparison: dict):
        """Print a formatted comparison table."""
        print("\n" + "=" * 60)
        print("Evaluation Results")
        print("=" * 60)
        print(f"{'Method':<25} {'Avg Reward':<12} {'Success Rate':<12}")
        print("-" * 60)
        for name, result in comparison["methods"].items():
            print(
                f"{name:<25} {result['avg_reward']:<12.3f} "
                f"{result.get('success_rate', 0):<12.1%}"
            )
        print("=" * 60)
