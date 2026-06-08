"""MCTS Collector: Collects trajectories with Q-value annotations.

This module implements the full MCTS data collection pipeline:
1. For each task instruction, run MCTS to explore trajectories
2. Annotate each step with Q-values
3. Construct step-level preference data for DPO training
"""

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

from .tree import MCTSNode, MCTSTree


class MCTSCollector:
    """Collects decision-making trajectories using MCTS.

    For each instruction:
    1. Initialize MCTS tree
    2. Run m iterations of: select -> expand -> evaluate -> backpropagate
    3. Extract best trajectory and Q-value annotations
    4. Construct step-level preference data

    Args:
        agent: LLM agent for generating actions
        env_class: Environment class (will be instantiated per instruction)
        env_kwargs: Keyword arguments for environment initialization
        num_iterations: Number of MCTS iterations per instruction (m)
        num_actions: Number of candidate actions per expansion (n)
        exploration_weight: η in UCT formula
        max_rollout_depth: Maximum depth for rollout evaluation
        max_tree_depth: Maximum tree depth
    """

    def __init__(
        self,
        agent,
        env_class,
        env_kwargs: dict = None,
        num_iterations: int = 30,
        num_actions: int = 5,
        exploration_weight: float = 1.0,
        max_rollout_depth: int = 7,
        max_tree_depth: int = 10,
    ):
        self.agent = agent
        self.env_class = env_class
        self.env_kwargs = env_kwargs or {}
        self.num_iterations = num_iterations
        self.num_actions = num_actions
        self.exploration_weight = exploration_weight
        self.max_rollout_depth = max_rollout_depth
        self.max_tree_depth = max_tree_depth
        self._shared_env = None

    def _get_shared_env(self):
        """Lazily create and reuse a single environment instance.

        HotPotQA environment initialization is expensive because it loads
        the dataset and builds a large title index. Reusing one instance
        across instructions avoids repeating that setup for every sample.
        """
        if self._shared_env is None:
            self._shared_env = self.env_class(**self.env_kwargs)
        return self._shared_env

    def collect_for_instruction(self, instruction: str) -> dict:
        """Run MCTS for a single instruction and collect annotated trajectories.

        Args:
            instruction: The task instruction/question.

        Returns:
            Dict containing:
                - instruction: The task instruction
                - best_trajectory: Best trajectory found
                - best_reward: Reward of best trajectory
                - tree_stats: MCTS tree statistics
                - preference_data: Step-level preference pairs
        """
        tree = MCTSTree(
            exploration_weight=self.exploration_weight,
            num_actions=self.num_actions,
            max_depth=self.max_tree_depth,
        )

        # Initialize environment and tree (reusing a shared env instance)
        env = self._get_shared_env()
        initial_obs = env.reset(instruction=instruction)
        tree.initialize(instruction, initial_obs)

        # Run MCTS iterations
        for iteration in range(self.num_iterations):
            # Clone environment for this iteration
            iter_env = env.clone()

            # 1. Selection: navigate to a leaf node
            node = tree.select()

            # Replay environment to the selected node's state
            iter_env = self._replay_to_node(env, node)

            # Check if node is terminal
            if node.is_terminal or iter_env.done:
                node.is_terminal = True
                if node.reward <= 0:
                    node.reward = (
                        iter_env.get_reward()
                        if hasattr(iter_env, "get_reward")
                        else 0.0
                    )
                tree.backpropagate(node, node.reward)
                continue

            # 2. Expansion: sample n candidate actions
            if node.depth >= self.max_tree_depth:
                node.is_terminal = True
                tree.backpropagate(node, 0.0)
                continue

            candidates = self.agent.generate_candidates(
                instruction=instruction,
                history=node.history,
                n=self.num_actions,
                temperature=0.8,
            )

            # Remove duplicate actions
            seen = set()
            unique_candidates = []
            for action in candidates:
                if action not in seen:
                    seen.add(action)
                    unique_candidates.append(action)
            candidates = unique_candidates

            # Expand each candidate
            for action in candidates:
                child_env = iter_env.clone()
                result = child_env.step(action)

                child = node.add_child(
                    action=action,
                    observation=result.observation,
                    is_terminal=result.done,
                    reward=result.reward if result.done else 0.0,
                )

                # 3. Evaluation: rollout from expanded node
                if result.done:
                    # Terminal node: use the actual reward
                    child.is_terminal = True
                    child.reward = result.reward
                    tree.backpropagate(child, result.reward)
                else:
                    # Non-terminal: rollout to get estimated value
                    rollout_reward = self._rollout(
                        child_env, instruction, child.history
                    )
                    child.reward = rollout_reward
                    tree.backpropagate(child, rollout_reward)

        # Extract results
        best_trajectory = tree.get_best_trajectory()
        best_reward = max(
            (t["reward"] for t in tree.get_all_trajectories()),
            default=0.0,
        )

        # Compute Q-values for each node
        q_values = self._compute_q_values(tree)

        # Construct preference data
        preference_data = self._construct_preference_data(tree, instruction)

        return {
            "instruction": instruction,
            "ground_truth": getattr(env, "ground_truth", ""),
            "best_trajectory": best_trajectory,
            "best_reward": best_reward,
            "tree_stats": {
                "num_nodes": self._count_nodes(tree.root),
                "num_terminal": self._count_terminal(tree.root),
                "num_iterations": self.num_iterations,
            },
            "q_values": q_values,
            "preference_data": preference_data,
        }

    def collect_batch(
        self,
        instructions: list[str],
        output_path: str = None,
    ) -> list[dict]:
        """Run MCTS collection for a batch of instructions.

        Args:
            instructions: List of task instructions.
            output_path: Optional path to save results incrementally.

        Returns:
            List of result dicts, one per instruction.
        """
        results = []
        all_preference_data = []

        for i, instruction in enumerate(tqdm(instructions, desc="MCTS Collection")):
            try:
                result = self.collect_for_instruction(instruction)
                results.append(result)
                all_preference_data.extend(result["preference_data"])

                # Save incrementally
                if output_path and (i + 1) % 10 == 0:
                    self._save_results(results, all_preference_data, output_path)

                # Progress info
                if (i + 1) % 5 == 0:
                    avg_reward = np.mean([r["best_reward"] for r in results])
                    avg_prefs = np.mean([len(r["preference_data"]) for r in results])
                    print(
                        f"  [{i+1}/{len(instructions)}] "
                        f"avg_reward={avg_reward:.3f}, "
                        f"avg_prefs/sample={avg_prefs:.1f}"
                    )

            except Exception as e:
                print(f"  Error on instruction {i}: {e}")
                continue

        # Final save
        if output_path:
            self._save_results(results, all_preference_data, output_path)

        # Release the shared environment to avoid holding large objects
        # after collection is complete.
        self._shared_env = None

        return results

    def _replay_to_node(self, base_env, node: MCTSNode):
        """Replay environment actions to reach a node's state."""
        env = base_env.clone()
        for step in node.history:
            env.step(step["action"])
        return env

    def _rollout(
        self, env, instruction: str, history: list[dict]
    ) -> float:
        """Perform a rollout from the current state to estimate value.

        The agent takes random or heuristic actions until terminal state
        or max rollout depth is reached.

        Returns:
            Estimated reward (0 if not terminal).
        """
        rollout_env = env.clone()
        rollout_history = list(history)

        for step in range(self.max_rollout_depth - len(history)):
            if rollout_env.done:
                break

            # Use agent with high temperature for diverse rollouts
            action = self.agent.generate_action(
                instruction, rollout_history, temperature=1.0
            )
            result = rollout_env.step(action)
            rollout_history.append({"action": action, "observation": result.observation})

            if result.done:
                return result.reward

        # Non-terminal rollout gets a fixed negative reward
        return 0.0

    def _compute_q_values(self, tree: MCTSTree) -> list[dict]:
        """Compute Q-values for all non-terminal nodes.

        Q(s_t, a_t) = V(s_{t+1}) (with deterministic transition assumption)

        Returns:
            List of dicts with state info and Q-values for each action.
        """
        q_values = []

        def dfs(node):
            if node.children:
                for child in node.children:
                    q_values.append({
                        "depth": node.depth,
                        "state_history": node.history,
                        "action": child.action,
                        "q_value": child.V,
                        "visit_count": child.N,
                        "is_terminal": child.is_terminal,
                    })
                    dfs(child)

        if tree.root:
            dfs(tree.root)

        return q_values

    def _construct_preference_data(
        self, tree: MCTSTree, instruction: str
    ) -> list[dict]:
        """Construct step-level preference data from the MCTS tree.

        For each depth in the best trajectory:
        - Preferred action: action from the best trajectory
        - Dispreferred action: action with lowest Q-value at that depth

        Returns:
            List of preference dicts suitable for DPO training.
        """
        preference_data = []

        # Find terminal node with highest reward
        all_trajectories = tree.get_all_trajectories()
        if not all_trajectories:
            return []

        best_traj_data = max(all_trajectories, key=lambda t: t["reward"])
        best_trajectory = best_traj_data["trajectory"]
        best_reward = best_traj_data["reward"]

        if best_reward <= 0:
            return []

        # For each step in the best trajectory
        for t in range(len(best_trajectory)):
            # Find the node at depth t in the tree
            node = self._find_node_at_depth(tree.root, t)
            if node is None or not node.children:
                continue

            # Preferred action: from best trajectory
            preferred_action = best_trajectory[t]["action"]

            # Find dispreferred action: lowest Q-value among siblings
            dispreferred_action = None
            min_q = float("inf")

            for child in node.children:
                if child.action != preferred_action and child.V < min_q:
                    min_q = child.V
                    dispreferred_action = child.action

            if dispreferred_action is None:
                continue

            # Get the shared context (history up to step t)
            context = best_trajectory[:t] if t > 0 else []

            preference_data.append({
                "instruction": instruction,
                "context": context,
                "preferred_action": preferred_action,
                "dispreferred_action": dispreferred_action,
                "preferred_q": max(c.V for c in node.children if c.action == preferred_action),
                "dispreferred_q": min_q,
                "step": t,
            })

        return preference_data

    def _find_node_at_depth(self, node: MCTSNode, depth: int) -> Optional[MCTSNode]:
        """Find a node at the specified depth in the tree."""
        if node.depth == depth:
            return node
        for child in node.children:
            result = self._find_node_at_depth(child, depth)
            if result is not None:
                return result
        return None

    def _count_nodes(self, node: MCTSNode) -> int:
        """Count total nodes in tree."""
        count = 1
        for child in node.children:
            count += self._count_nodes(child)
        return count

    def _count_terminal(self, node: MCTSNode) -> int:
        """Count terminal nodes in tree."""
        if node.is_terminal:
            return 1
        count = 0
        for child in node.children:
            count += self._count_terminal(child)
        return count

    def _save_results(
        self, results: list[dict], preference_data: list[dict], output_path: str
    ):
        """Save collection results to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save preference data (for DPO training)
        pref_path = path.parent / "preference_data.jsonl"
        with open(pref_path, "w") as f:
            for pref in preference_data:
                f.write(json.dumps(pref) + "\n")

        # Save summary
        summary_path = path.parent / "collection_summary.json"
        summary = {
            "num_instructions": len(results),
            "num_preference_pairs": len(preference_data),
            "avg_reward": float(np.mean([r["best_reward"] for r in results])),
            "avg_prefs_per_instruction": len(preference_data) / max(len(results), 1),
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"  Saved {len(preference_data)} preference pairs to {pref_path}")
