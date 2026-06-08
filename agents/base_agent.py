"""Base agent interface for LLM agents."""

from abc import ABC, abstractmethod
from typing import Optional


class BaseAgent(ABC):
    """Abstract base class for LLM agents.

    Agents take an instruction and interaction history, and produce an action.
    They interact with environments through a generate -> parse -> execute cycle.
    """

    @abstractmethod
    def generate_action(
        self,
        instruction: str,
        history: list[dict],
        temperature: float = 0.8,
    ) -> str:
        """Generate a single action given instruction and history.

        Args:
            instruction: Task instruction (e.g., a question).
            history: List of {"action": str, "observation": str} dicts.
            temperature: Sampling temperature.

        Returns:
            Action string (e.g., "search[query]", "click[title]", "finish[answer]").
        """
        pass

    def generate_candidates(
        self,
        instruction: str,
        history: list[dict],
        n: int = 5,
        temperature: float = 0.8,
    ) -> list[str]:
        """Generate multiple candidate actions (for Best-of-N or MCTS expansion).

        Default implementation calls generate_action n times.
        Subclasses can override for more efficient batch generation.

        Args:
            instruction: Task instruction.
            history: Interaction history.
            n: Number of candidates.
            temperature: Sampling temperature.

        Returns:
            List of n action strings.
        """
        candidates = []
        for _ in range(n):
            action = self.generate_action(instruction, history, temperature)
            candidates.append(action)
        return candidates

    @abstractmethod
    def reset(self):
        """Reset agent state for a new episode."""
        pass
