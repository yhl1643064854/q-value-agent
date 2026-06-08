"""Base environment interface for LLM agent tasks.

This module defines the abstract interface that all environments must implement.
Following the POMDP formulation from the paper:
- State space S, Action space A, Observation space O
- Transition T: S x A -> S
- Reward function r(u, tau) -> [0, 1]
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StepResult:
    """Result of an environment step."""
    observation: str
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


@dataclass
class TrajectoryStep:
    """A single step in a trajectory: (action, observation, reward)."""
    action: str
    observation: str
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    """A complete trajectory: instruction + sequence of steps."""
    instruction: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    final_reward: float = 0.0

    @property
    def actions(self) -> list[str]:
        return [s.action for s in self.steps]

    @property
    def observations(self) -> list[str]:
        return [s.observation for s in self.steps]

    @property
    def length(self) -> int:
        return len(self.steps)

    def get_history(self, up_to_step: int = -1) -> list[dict]:
        """Return interaction history as list of dicts up to a given step."""
        steps = self.steps[:up_to_step] if up_to_step >= 0 else self.steps
        history = []
        for s in steps:
            history.append({"action": s.action, "observation": s.observation})
        return history


class BaseEnvironment(ABC):
    """Abstract base class for all environments.

    Environments provide:
    - reset(): Initialize a new episode, return initial observation
    - step(action): Execute an action, return (observation, reward, done)
    - get_action_space(): Return available actions for current state
    """

    @abstractmethod
    def reset(self, instruction: str = None) -> str:
        """Reset environment and return initial observation.

        Args:
            instruction: Task instruction. If None, sample a random one.

        Returns:
            Initial observation string.
        """
        pass

    @abstractmethod
    def step(self, action: str) -> StepResult:
        """Execute action in environment.

        Args:
            action: Action string (e.g., "search[query]", "click[entity]").

        Returns:
            StepResult with observation, reward, done flag.
        """
        pass

    @abstractmethod
    def get_action_space(self) -> list[str]:
        """Return available actions in current state.

        Returns:
            List of valid action strings.
        """
        pass

    @abstractmethod
    def get_reward(self) -> float:
        """Compute final reward for current episode.

        Returns:
            Reward in [0, 1].
        """
        pass

    def clone(self) -> "BaseEnvironment":
        """Create a deep copy of the environment for MCTS branching.

        Default implementation raises NotImplementedError.
        Subclasses should override this for MCTS support.
        """
        raise NotImplementedError(
            "clone() not implemented. Override this method for MCTS support."
        )

    def render(self) -> str:
        """Return a string representation of the current state."""
        return f"Environment(step={getattr(self, '_step_count', 0)})"
