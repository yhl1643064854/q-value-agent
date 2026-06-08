"""Build step-level preference datasets for DPO training.

Converts raw MCTS collection output into properly formatted
preference pairs for the step-level DPO objective (Equation 8).
"""

import json
from pathlib import Path
from typing import Optional

from datasets import Dataset


class PreferenceBuilder:
    """Build and process step-level preference data from MCTS output.

    The preference data format follows Equation 8 in the paper:
    Each sample contains (u, τ_t, a_w_t, a_l_t) where:
    - u: task instruction
    - τ_t: shared context (history up to step t)
    - a_w_t: preferred (winning) action
    - a_l_t: dispreferred (losing) action

    Args:
        preference_path: Path to raw preference data JSONL file
    """

    def __init__(self, preference_path: str = None):
        self.preference_path = preference_path
        self.raw_data = []
        if preference_path:
            self.load(preference_path)

    def load(self, path: str):
        """Load preference data from JSONL file."""
        self.raw_data = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    self.raw_data.append(json.loads(line))
        print(f"Loaded {len(self.raw_data)} preference pairs from {path}")

    def add_from_collector(self, collector_results: list[dict]):
        """Add preference data from MCTSCollector results.

        Args:
            collector_results: List of result dicts from MCTSCollector.collect_batch()
        """
        for result in collector_results:
            self.raw_data.extend(result.get("preference_data", []))
        print(f"Total preference pairs: {len(self.raw_data)}")

    def build_dataset(
        self,
        format_type: str = "dpo",
    ) -> Dataset:
        """Build a HuggingFace Dataset for DPO training.

        Args:
            format_type: "dpo" for DPO format with chosen/rejected columns.

        Returns:
            HuggingFace Dataset object.
        """
        if format_type == "dpo":
            return self._build_dpo_dataset()
        else:
            raise ValueError(f"Unknown format type: {format_type}")

    def _build_dpo_dataset(self) -> Dataset:
        """Build dataset in DPO format.

        DPO expects columns:
        - prompt: The input/context
        - chosen: The preferred output
        - rejected: The dispreferred output
        """
        prompts = []
        chosen_list = []
        rejected_list = []

        for item in self.raw_data:
            # Build the prompt: instruction + context history
            prompt = self._format_prompt(item["instruction"], item.get("context", []))

            # Format chosen and rejected actions
            chosen = self._format_action(item["preferred_action"], item.get("step", 0))
            rejected = self._format_action(item["dispreferred_action"], item.get("step", 0))

            prompts.append(prompt)
            chosen_list.append(chosen)
            rejected_list.append(rejected)

        dataset = Dataset.from_dict({
            "prompt": prompts,
            "chosen": chosen_list,
            "rejected": rejected_list,
        })

        print(f"Built DPO dataset with {len(dataset)} samples")
        return dataset

    def _format_prompt(self, instruction: str, context: list[dict]) -> str:
        """Format instruction and context into a prompt string.

        Args:
            instruction: Task instruction.
            context: List of {"action": str, "observation": str} dicts.

        Returns:
            Formatted prompt string.
        """
        prompt = f"Question: {instruction}\n"

        for i, step in enumerate(context, 1):
            prompt += f"Action {i}: {step['action']}\n"
            prompt += f"Observation {i}: {step['observation']}\n"

        prompt += "What action should I take next?"
        return prompt

    def _format_action(self, action: str, step: int) -> str:
        """Format an action for the DPO dataset."""
        return f"Action: {action}"

    def save(self, path: str):
        """Save raw preference data to JSONL file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for item in self.raw_data:
                f.write(json.dumps(item) + "\n")
        print(f"Saved {len(self.raw_data)} preference pairs to {path}")

    def stats(self) -> dict:
        """Return statistics about the preference data."""
        if not self.raw_data:
            return {"count": 0}

        q_diffs = [
            item["preferred_q"] - item["dispreferred_q"]
            for item in self.raw_data
            if "preferred_q" in item and "dispreferred_q" in item
        ]

        return {
            "count": len(self.raw_data),
            "avg_q_diff": sum(q_diffs) / len(q_diffs) if q_diffs else 0,
            "steps": [item.get("step", 0) for item in self.raw_data],
        }

    def __len__(self) -> int:
        return len(self.raw_data)
