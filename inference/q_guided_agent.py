"""Q-Value Guided Agent for inference.

At inference time, the agent:
1. Samples n candidate actions from the LLM agent
2. Scores each action using the Q-value model
3. Selects the action with the highest Q-value
4. Executes the selected action in the environment

This implements Equation 10 from the paper:
a_t = arg max_{a ∈ {a1, ..., an}} Q(u, τ_t, a)
"""

import torch
import numpy as np
from typing import Optional

from agents.base_agent import BaseAgent


class QGuidedAgent(BaseAgent):
    """Agent that uses a Q-value model to guide action selection.

    Wraps a base LLM agent and enhances it with Q-value scoring.
    Compatible with both API-based and local LLM agents.

    Args:
        base_agent: The underlying LLM agent
        q_model: Trained Q-value model (from StepDPOTrainer)
        q_tokenizer: Tokenizer for the Q-value model
        num_candidates: Number of candidate actions to sample (n)
        temperature: Sampling temperature for candidate generation
    """

    def __init__(
        self,
        base_agent: BaseAgent,
        q_model,
        q_tokenizer,
        num_candidates: int = 5,
        temperature: float = 0.8,
    ):
        self.base_agent = base_agent
        self.q_model = q_model
        self.q_tokenizer = q_tokenizer
        self.num_candidates = num_candidates
        self.temperature = temperature

        # Ensure Q-value model is in eval mode
        self.q_model.eval()

    def score_action(self, prompt: str, action: str) -> float:
        """Score a single action using the Q-value model.

        Q(u, τ_t, a) = β log π_θ(a|u,τ_t) - β log π_ref(a|u,τ_t)

        Args:
            prompt: Instruction + context history.
            action: Candidate action to score.

        Returns:
            Q-value score (higher is better).
        """
        full_text = prompt + " " + action
        inputs = self.q_tokenizer(
            full_text, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.q_model.device)
        prompt_inputs = self.q_tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        )

        prompt_len = prompt_inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.q_model(**inputs)
            logits = outputs.logits

            # Compute log probability of action tokens
            action_logits = logits[0, prompt_len-1:-1]
            action_ids = inputs["input_ids"][0, prompt_len:]

            if action_ids.numel() == 0:
                return 0.0

            log_probs = torch.log_softmax(action_logits, dim=-1)
            action_log_probs = log_probs.gather(1, action_ids.unsqueeze(1)).sum().item()

        return action_log_probs

    def generate_action(
        self,
        instruction: str,
        history: list[dict],
        temperature: float = None,
    ) -> str:
        """Generate an action guided by Q-value model.

        Steps:
        1. Sample n candidate actions from base agent
        2. Score each candidate with Q-value model
        3. Return the highest-scoring action

        Args:
            instruction: Task instruction.
            history: Interaction history.
            temperature: Override sampling temperature.

        Returns:
            Best action according to Q-value model.
        """
        temp = temperature or self.temperature

        # Build prompt for scoring
        prompt = self._build_scoring_prompt(instruction, history)

        # Sample n candidate actions
        candidates = self.base_agent.generate_candidates(
            instruction, history, n=self.num_candidates, temperature=temp
        )

        # Score each candidate
        scores = []
        for action in candidates:
            score = self.score_action(prompt, action)
            scores.append(score)

        # Select action with highest Q-value
        best_idx = np.argmax(scores)
        return candidates[best_idx]

    def generate_action_with_scores(
        self,
        instruction: str,
        history: list[dict],
        temperature: float = None,
    ) -> tuple[str, list[tuple[str, float]]]:
        """Generate action and return all candidate scores.

        Useful for analysis and visualization.

        Returns:
            Tuple of (best_action, [(action, score), ...])
        """
        temp = temperature or self.temperature
        prompt = self._build_scoring_prompt(instruction, history)

        candidates = self.base_agent.generate_candidates(
            instruction, history, n=self.num_candidates, temperature=temp
        )

        scored = []
        for action in candidates:
            score = self.score_action(prompt, action)
            scored.append((action, score))

        best = max(scored, key=lambda x: x[1])
        return best[0], scored

    def _build_scoring_prompt(self, instruction: str, history: list[dict]) -> str:
        """Build the prompt string for Q-value scoring."""
        prompt = f"Question: {instruction}\n"
        for i, step in enumerate(history, 1):
            prompt += f"Action {i}: {step['action']}\n"
            prompt += f"Observation {i}: {step['observation']}\n"
        return prompt

    def reset(self):
        """Reset agent state."""
        self.base_agent.reset()

    def __repr__(self) -> str:
        return (
            f"QGuidedAgent(base={self.base_agent}, "
            f"n={self.num_candidates})"
        )
