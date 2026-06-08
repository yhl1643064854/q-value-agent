"""HotPotQA environment for multi-hop question answering.

Implements the HotPotQA task as a multi-step decision-making environment.
The agent interacts through:
  - search[query]: Search for relevant Wikipedia articles
  - click[title]: Read the content of a specific article
  - finish[answer]: Submit the final answer

The environment uses the HotPotQA dataset from HuggingFace and provides
a simple TF-IDF based search over the supporting paragraphs.
"""

import copy
import re
import string
from collections import Counter
from typing import Optional

import numpy as np
from datasets import load_dataset

from .base_env import BaseEnvironment, StepResult


def normalize_answer(s: str) -> str:
    """Lower text, remove punctuation, articles, and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between prediction and ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Check if normalized prediction exactly matches ground truth."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


class HotPotQAEnvironment(BaseEnvironment):
    """HotPotQA multi-hop QA environment.

    The environment wraps the HotPotQA dataset and provides a search interface
    over Wikipedia paragraphs. The agent must find the answer through multi-hop
    reasoning by searching and reading relevant articles.

    Args:
        split: Dataset split ("train", "validation", "test")
        max_steps: Maximum number of decision steps per episode
        reward_type: "f1" for soft F1 score, "exact_match" for binary
        seed: Random seed for reproducibility
        search_top_k: Number of results returned by search
    """

    def __init__(
        self,
        split: str = "train",
        max_steps: int = 7,
        reward_type: str = "f1",
        seed: int = 42,
        search_top_k: int = 3,
    ):
        self.split = split
        self.max_steps = max_steps
        self.reward_type = reward_type
        self.seed = seed
        self.search_top_k = search_top_k
        self.rng = np.random.RandomState(seed)

        # Load dataset
        print(f"Loading HotPotQA {split} split...")
        self.dataset = load_dataset("hotpot_qa", "distractor", split=split)
        self.dataset_size = len(self.dataset)
        print(f"Loaded {self.dataset_size} examples.")

        # Build search index: map from title to paragraph text
        self._build_index()

        # Episode state
        self._current_idx = 0
        self._instruction = ""
        self._ground_truth = ""
        self._supporting_titles = set()
        self._step_count = 0
        self._visited_titles = set()
        self._current_page = ""
        self._done = False
        self._last_reward = 0.0

    def _build_index(self):
        """Build a title -> paragraph index from the dataset."""
        self.title_to_text = {}
        for example in self.dataset:
            titles = example["context"]["title"]
            sentences_list = example["context"]["sentences"]
            for title, sentences in zip(titles, sentences_list):
                if title not in self.title_to_text:
                    self.title_to_text[title] = " ".join(sentences)
        print(f"Built search index with {len(self.title_to_text)} articles.")

    def _simple_search(self, query: str, top_k: int = 3) -> list[dict]:
        """Simple keyword-based search over the article index.

        Uses term frequency matching to find relevant articles.
        Returns a list of dicts with 'title' and 'snippet' keys.
        """
        query_terms = set(normalize_answer(query).split())
        if not query_terms:
            # Fallback: return random articles
            titles = list(self.title_to_text.keys())
            indices = self.rng.choice(len(titles), size=min(top_k, len(titles)), replace=False)
            return [{"title": titles[i], "snippet": self.title_to_text[titles[i]][:300] + "..."} for i in indices]

        scores = []
        for title, text in self.title_to_text.items():
            # Score based on title and text overlap with query
            title_terms = set(normalize_answer(title).split())
            text_terms = set(normalize_answer(text).split())
            # Weight title matches higher
            title_overlap = len(query_terms & title_terms) * 3
            text_overlap = len(query_terms & text_terms)
            scores.append((title_overlap + text_overlap, title))

        # Sort by score descending
        scores.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, title in scores[:top_k]:
            text = self.title_to_text[title]
            snippet = text[:300] + "..." if len(text) > 300 else text
            results.append({"title": title, "snippet": snippet, "score": score})

        # If no good matches, add some random results for diversity
        if results and results[0]["score"] == 0:
            titles = list(self.title_to_text.keys())
            indices = self.rng.choice(len(titles), size=min(top_k, len(titles)), replace=False)
            results = [{"title": titles[i], "snippet": self.title_to_text[titles[i]][:300] + "...", "score": 0} for i in indices]

        return results

    def reset(self, instruction: str = None) -> str:
        """Reset environment for a new episode.

        Args:
            instruction: Specific question to use. If None, use the next example.

        Returns:
            Initial observation with the question and available actions.
        """
        if instruction is not None:
            # Find the instruction in the dataset
            found = False
            for i, example in enumerate(self.dataset):
                if example["question"] == instruction:
                    self._current_idx = i
                    found = True
                    break
            if not found:
                # Use a random example
                self._current_idx = self.rng.randint(0, self.dataset_size)
        else:
            self._current_idx = self.rng.randint(0, self.dataset_size)

        example = self.dataset[self._current_idx]
        self._instruction = example["question"]
        self._ground_truth = example["answer"]
        self._supporting_titles = set(example["supporting_facts"]["title"])
        self._step_count = 0
        self._visited_titles = set()
        self._current_page = ""
        self._done = False
        self._last_reward = 0.0

        # Build context from all paragraphs (for reference, not exposed to agent)
        self._all_contexts = {}
        titles = example["context"]["title"]
        sentences_list = example["context"]["sentences"]
        for title, sentences in zip(titles, sentences_list):
            self._all_contexts[title] = " ".join(sentences)

        observation = (
            f"Question: {self._instruction}\n\n"
            f"You can take the following actions:\n"
            f"  search[query] - Search for Wikipedia articles\n"
            f"  click[title]  - Read a specific article\n"
            f"  finish[answer] - Submit your answer\n\n"
            f"What would you like to do?"
        )
        return observation

    def step(self, action: str) -> StepResult:
        """Execute an action in the environment.

        Args:
            action: One of:
                - search[query]: Search for articles
                - click[title]: Read an article
                - finish[answer]: Submit answer

        Returns:
            StepResult with observation, reward, done.
        """
        self._step_count += 1

        # Parse action
        action = action.strip()
        observation = ""
        reward = 0.0
        done = False

        if action.startswith("search[") and action.endswith("]"):
            query = action[7:-1].strip()
            results = self._simple_search(query, self.search_top_k)
            if results:
                observation = "Search results:\n"
                for i, r in enumerate(results, 1):
                    observation += f"  {i}. {r['title']}\n     {r['snippet']}\n"
            else:
                observation = "No results found. Try a different search query."

        elif action.startswith("click[") and action.endswith("]"):
            title = action[6:-1].strip()
            self._visited_titles.add(title)
            if title in self.title_to_text:
                self._current_page = title
                text = self.title_to_text[title]
                observation = f"[{title}]\n{text}"
            else:
                observation = f"Article '{title}' not found. Available articles can be found through search."

        elif action.startswith("finish[") and action.endswith("]"):
            answer = action[7:-1].strip()
            reward = self._compute_reward(answer)
            done = True
            self._done = True
            self._last_reward = reward
            observation = f"Answer submitted: {answer}\nReward: {reward:.2f}"

        else:
            observation = (
                f"Invalid action: '{action}'\n"
                f"Valid actions: search[query], click[title], finish[answer]"
            )

        # Check if max steps reached
        if self._step_count >= self.max_steps and not done:
            done = True
            self._done = True
            observation += "\n\nMaximum steps reached. Episode terminated."

        return StepResult(
            observation=observation,
            reward=reward,
            done=done,
            info={
                "step_count": self._step_count,
                "visited_titles": list(self._visited_titles),
                "supporting_titles": list(self._supporting_titles),
            },
        )

    def _compute_reward(self, answer: str) -> float:
        """Compute reward based on answer quality."""
        if self.reward_type == "f1":
            return f1_score(answer, self._ground_truth)
        elif self.reward_type == "exact_match":
            return exact_match_score(answer, self._ground_truth)
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

    def get_action_space(self) -> list[str]:
        """Return available actions for current state.

        Returns suggested actions based on current context.
        """
        actions = []

        # Can always search
        actions.append("search[<your query>]")

        # Can click on recently found articles
        if self._visited_titles:
            for title in list(self._visited_titles)[-5:]:
                actions.append(f"click[{title}]")

        # Can always finish
        actions.append("finish[<your answer>]")

        return actions

    def get_reward(self) -> float:
        """Get the final reward (only valid after finish action)."""
        return self._last_reward if hasattr(self, "_last_reward") else 0.0

    def clone(self) -> "HotPotQAEnvironment":
        """Create a deep copy for MCTS branching."""
        new_env = HotPotQAEnvironment.__new__(HotPotQAEnvironment)
        new_env.split = self.split
        new_env.max_steps = self.max_steps
        new_env.reward_type = self.reward_type
        new_env.seed = self.seed
        new_env.search_top_k = self.search_top_k
        new_env.rng = copy.deepcopy(self.rng)
        new_env.dataset = self.dataset
        new_env.dataset_size = self.dataset_size
        new_env.title_to_text = self.title_to_text
        # Copy episode state
        new_env._current_idx = self._current_idx
        new_env._instruction = self._instruction
        new_env._ground_truth = self._ground_truth
        new_env._supporting_titles = self._supporting_titles
        new_env._step_count = self._step_count
        new_env._visited_titles = copy.deepcopy(self._visited_titles)
        new_env._current_page = self._current_page
        new_env._done = self._done
        new_env._last_reward = self._last_reward
        new_env._all_contexts = self._all_contexts
        return new_env

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def ground_truth(self) -> str:
        return self._ground_truth

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def done(self) -> bool:
        return self._done

    def __repr__(self) -> str:
        return (
            f"HotPotQAEnvironment(split={self.split}, step={self._step_count}, "
            f"done={self._done})"
        )
