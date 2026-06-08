"""MCTS Tree structure for trajectory collection and Q-value estimation.

Implements the Monte Carlo Tree Search algorithm from the paper:
- Selection: UCT-based node selection
- Expansion: LLM samples n candidate actions
- Evaluation: Rollout to terminal or max depth
- Backpropagation: Update V(s) and N(s)
"""

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MCTSNode:
    """A node in the Monte Carlo search tree.

    Each node represents a state in the agent's decision process.
    Edges represent actions taken to reach child nodes.

    Attributes:
        state_key: Unique identifier for this state (hash of history)
        action: The action that led to this node (None for root)
        parent: Parent node reference
        children: List of child nodes
        V: State value (average reward from subtree)
        N: Visit count
        depth: Depth in tree (root = 0)
        is_terminal: Whether this is a terminal state
        reward: Terminal reward (only set for terminal nodes)
        observation: Environment observation at this state
    """
    state_key: str = ""
    action: Optional[str] = None
    parent: Optional["MCTSNode"] = None
    children: list = field(default_factory=list)
    V: float = 0.0
    N: int = 0
    depth: int = 0
    is_terminal: bool = False
    reward: float = 0.0
    observation: str = ""

    # History up to this node (for replaying environment state)
    history: list = field(default_factory=list)

    def uct_value(self, exploration_weight: float = 1.0) -> float:
        """Compute UCT (Upper Confidence bounds applied to Trees) value.

        UCT(s) = V(s) + η * sqrt(ln(N_parent) / N(s))

        Args:
            exploration_weight: η parameter controlling exploration vs exploitation.

        Returns:
            UCT value for this node.
        """
        if self.N == 0:
            return float("inf")  # Unvisited nodes have infinite priority

        if self.parent is None:
            return self.V

        return self.V + exploration_weight * math.sqrt(
            math.log(self.parent.N) / self.N
        )

    def best_child(self, exploration_weight: float = 1.0) -> "MCTSNode":
        """Select child with highest UCT value."""
        if not self.children:
            return self
        return max(
            self.children,
            key=lambda c: c.uct_value(exploration_weight),
        )

    def best_child_greedy(self) -> "MCTSNode":
        """Select child with highest value (no exploration)."""
        if not self.children:
            return self
        return max(self.children, key=lambda c: c.V)

    def add_child(self, action: str, observation: str, **kwargs) -> "MCTSNode":
        """Add a child node for the given action."""
        child = MCTSNode(
            action=action,
            parent=self,
            depth=self.depth + 1,
            observation=observation,
            history=self.history + [{"action": action, "observation": observation}],
            **kwargs,
        )
        self.children.append(child)
        return child

    def update(self, reward: float):
        """Update node statistics with a new reward (backpropagation).

        V(s) = (V(s) * (N-1) + reward) / N
        """
        self.N += 1
        self.V = (self.V * (self.N - 1) + reward) / self.N

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        return self.parent is None

    def get_trajectory(self) -> list[dict]:
        """Get the trajectory from root to this node."""
        return self.history

    def __repr__(self) -> str:
        return (
            f"MCTSNode(action={self.action}, V={self.V:.3f}, N={self.N}, "
            f"depth={self.depth}, children={len(self.children)})"
        )


class MCTSTree:
    """Monte Carlo Tree Search implementation for LLM agent trajectory collection.

    Implements the four-stage MCTS process:
    1. Selection: Navigate from root to leaf using UCT
    2. Expansion: Sample n actions from LLM agent at leaf
    3. Evaluation: Rollout from expanded node to get reward
    4. Backpropagation: Update values along the path

    Args:
        exploration_weight: η in UCT formula (default: 1.0)
        num_actions: Number of candidate actions per expansion (default: 5)
        max_depth: Maximum tree depth (default: 10)
    """

    def __init__(
        self,
        exploration_weight: float = 1.0,
        num_actions: int = 5,
        max_depth: int = 10,
    ):
        self.exploration_weight = exploration_weight
        self.num_actions = num_actions
        self.max_depth = max_depth
        self.root: Optional[MCTSNode] = None

    def initialize(self, instruction: str, observation: str):
        """Initialize the tree with a root node."""
        self.root = MCTSNode(
            state_key="root",
            depth=0,
            observation=observation,
            history=[],
        )

    def select(self) -> MCTSNode:
        """Select a leaf node using UCT.

        Traverses from root to a leaf, always picking the child
        with the highest UCT value at each level.

        Returns:
            Selected leaf node for expansion.
        """
        node = self.root
        while not node.is_leaf:
            node = node.best_child(self.exploration_weight)
        return node

    def backpropagate(self, node: MCTSNode, reward: float):
        """Backpropagate reward from a node up to the root.

        Updates V(s) and N(s) for all ancestors.

        Args:
            node: The node from which to start backpropagation.
            reward: The reward value to propagate.
        """
        current = node
        while current is not None:
            current.update(reward)
            current = current.parent

    def get_best_trajectory(self) -> list[dict]:
        """Get the trajectory with the highest terminal reward.

        Returns:
            List of {"action": str, "observation": str} dicts.
        """
        if self.root is None:
            return []

        # Find terminal node with highest reward
        best_node = None
        best_reward = -1

        def dfs(node):
            nonlocal best_node, best_reward
            if node.is_terminal and node.reward > best_reward:
                best_reward = node.reward
                best_node = node
            for child in node.children:
                dfs(child)

        dfs(self.root)

        if best_node is None:
            return []

        return best_node.get_trajectory()

    def get_all_trajectories(self) -> list[dict]:
        """Get all terminal trajectories with their rewards.

        Returns:
            List of dicts with 'trajectory' and 'reward' keys.
        """
        trajectories = []

        def dfs(node):
            if node.is_terminal:
                trajectories.append({
                    "trajectory": node.get_trajectory(),
                    "reward": node.reward,
                })
            for child in node.children:
                dfs(child)

        if self.root:
            dfs(self.root)

        return trajectories

    def __repr__(self) -> str:
        if self.root is None:
            return "MCTSTree(empty)"

        # Count nodes
        count = 0

        def dfs(node):
            nonlocal count
            count += 1
            for child in node.children:
                dfs(child)

        dfs(self.root)
        return f"MCTSTree(nodes={count}, root={self.root})"
