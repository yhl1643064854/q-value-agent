"""ReAct-style LLM Agent implementation.

Implements the ReAct (Reasoning + Acting) prompting strategy where the agent
generates Thought -> Action -> Observation cycles.

Supports multiple LLM backends:
- OpenAI API (GPT-4o-mini, GPT-4-turbo, etc.)
- Local HuggingFace models (with optional 4-bit quantization)
- vLLM for efficient local inference
"""

import json
import os
import re
import time
from typing import Optional

from .base_agent import BaseAgent

# Few-shot examples for HotPotQA ReAct prompting
HOTPOTQA_REACT_EXAMPLES = """Answer the following questions using the available actions. You should reason step by step before taking an action.

Question: What government position was held by the woman who portrayed the character Mrs. Robinson in the 1967 film "The Graduate"?
Thought 1: I need to find who played Mrs. Robinson in "The Graduate" (1967).
Action 1: search[Mrs. Robinson The Graduate 1967]
Observation 1: Mrs. Robinson is a character in the 1967 film "The Graduate", played by Anne Bancroft.
Thought 2: Anne Bancroft played Mrs. Robinson. Now I need to find what government position she held.
Action 2: search[Anne Bancroft government position]
Observation 2: No results found for Anne Bancroft government position.
Thought 3: Let me search more broadly about Anne Bancroft.
Action 3: search[Anne Bancroft]
Observation 3: Anne Bancroft (born Anna Maria Louisa Italiano; September 17, 1931 – June 6, 2005) was an American actress.
Thought 4: Anne Bancroft was an actress, not a government official. The question might refer to the character, not the actress. Let me reconsider - perhaps the question is about a different woman associated with the film.
Action 4: finish[Anne Bancroft was an actress, not a government official]

Question: The director of the 2014 film "Interstellar" also directed which 2010 science fiction film?
Thought 1: I need to find who directed "Interstellar" (2014).
Action 1: search[Interstellar 2014 film director]
Observation 1: Interstellar is a 2014 epic science fiction film directed by Christopher Nolan.
Thought 2: Christopher Nolan directed Interstellar. Now I need to find which 2010 sci-fi film he also directed.
Action 2: search[Christopher Nolan 2010 science fiction film]
Observation 2: Inception is a 2010 science fiction action film written and directed by Christopher Nolan.
Thought 3: Christopher Nolan directed "Inception" in 2010. This is the answer.
Action 3: finish[Inception]

Question: Were the bands The Cribs and Ween both formed in the United States?
Thought 1: I need to find where The Cribs and Ween were formed.
Action 1: search[The Cribs band origin]
Observation 1: The Cribs are an English indie rock band originally from Wakefield, West Yorkshire.
Thought 2: The Cribs are from England, not the United States. Let me check Ween.
Action 2: search[Ween band origin]
Observation 2: Ween is an American rock band formed in 1984 in New Hope, Pennsylvania.
Thought 3: The Cribs were formed in England and Ween in the United States. So they were not both formed in the United States.
Action 3: finish[No]

"""

ACTION_PATTERN = re.compile(
    r"(?:Action\s*\d*\s*:\s*)?(search\[.*?\]|click\[.*?\]|finish\[.*?\])",
    re.DOTALL,
)


def parse_action(text: str) -> Optional[str]:
    """Extract the last action from LLM output text.

    Args:
        text: Raw LLM output containing Thought/Action pairs.

    Returns:
        Parsed action string, or None if no valid action found.
    """
    matches = ACTION_PATTERN.findall(text)
    if matches:
        return matches[-1].strip()
    return None


class ReActAgent(BaseAgent):
    """ReAct-style agent that uses Thought-Action-Observation cycles.

    Supports OpenAI API and local HuggingFace models.

    Args:
        backbone: Model backbone type ("gpt-4o-mini", "gpt-4-turbo",
                  "qwen2.5-7b-instruct", "phi-3-mini", etc.)
        model_path: Path or model ID for local models
        api_key: OpenAI API key (for API-based models)
        api_base: OpenAI API base URL
        max_context_length: Maximum context length
        quantize_4bit: Whether to use 4-bit quantization for local models
    """

    def __init__(
        self,
        backbone: str = "gpt-4o-mini",
        model_path: str = None,
        api_key: str = None,
        api_base: str = None,
        api_model_name: str = None,
        max_context_length: int = 4096,
        max_new_tokens: int = 2048,
        quantize_4bit: bool = True,
        api_retry_max: int = 6,
        api_retry_base_delay: float = 2.0,
        api_min_interval: float = 0.5,
    ):
        self.backbone = backbone
        self.model_path = model_path
        self.max_context_length = max_context_length
        self.max_new_tokens = max_new_tokens
        self.quantize_4bit = quantize_4bit
        self.api_retry_max = api_retry_max
        self.api_retry_base_delay = api_retry_base_delay
        self.api_min_interval = api_min_interval
        self._last_api_call_at = 0.0

        # Determine backend type
        self.is_api = any(backbone.startswith(p) for p in
                         ["gpt-", "claude-", "mimo-", "qwen-", "deepseek-"])

        if self.is_api:
            # Setup OpenAI-compatible client
            from openai import OpenAI

            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.api_base = api_base or os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
            self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
            # Use api_model_name if provided, otherwise use backbone
            self.model_name = api_model_name or backbone
            print(f"Initialized API agent: model={self.model_name}, base={self.api_base}")
        else:
            # Setup local model
            self._load_local_model(model_path or backbone)
            print(f"Initialized local agent with {model_path or backbone}")

    def _load_local_model(self, model_path: str):
        """Load a local HuggingFace model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.quantize_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
        self.model_name = model_path

    def _build_prompt(
        self,
        instruction: str,
        history: list[dict],
    ) -> str:
        """Build the full ReAct prompt with few-shot examples and history."""
        prompt = HOTPOTQA_REACT_EXAMPLES
        prompt += f"Question: {instruction}\n"

        for i, step in enumerate(history, 1):
            if "thought" in step:
                prompt += f"Thought {i}: {step['thought']}\n"
            prompt += f"Action {i}: {step['action']}\n"
            prompt += f"Observation {i}: {step['observation']}\n"

        # Prompt for next thought and action
        step_num = len(history) + 1
        prompt += f"Thought {step_num}:"
        return prompt

    def generate_action(
        self,
        instruction: str,
        history: list[dict],
        temperature: float = 0.8,
    ) -> str:
        """Generate an action using ReAct prompting.

        Args:
            instruction: The question/task instruction.
            history: List of {"action": str, "observation": str} dicts.
            temperature: Sampling temperature for diversity.

        Returns:
            Parsed action string (e.g., "search[query]").
        """
        prompt = self._build_prompt(instruction, history)

        if self.is_api:
            raw_output = self._generate_api(prompt, temperature)
        else:
            raw_output = self._generate_local(prompt, temperature)

        # Parse action from output
        action = parse_action(raw_output)
        if action is None:
            # If no valid action found, try to extract any bracket content
            bracket_match = re.search(r"(search|click|finish)\[([^\]]*)\]", raw_output)
            if bracket_match:
                action = f"{bracket_match.group(1)}[{bracket_match.group(2)}]"
            else:
                # Fallback: default to a generic search
                action = f"search[{instruction[:50]}]"

        return action

    def generate_candidates(
        self,
        instruction: str,
        history: list[dict],
        n: int = 5,
        temperature: float = 0.8,
    ) -> list[str]:
        """Generate n candidate actions.

        For API models, makes n separate calls.
        For local models, uses batch generation for efficiency.

        Args:
            instruction: Task instruction.
            history: Interaction history.
            n: Number of candidates.
            temperature: Sampling temperature.

        Returns:
            List of n parsed action strings.
        """
        prompt = self._build_prompt(instruction, history)

        if self.is_api:
            # API: make n calls (can be parallelized later)
            candidates = []
            for _ in range(n):
                raw_output = self._generate_api(prompt, temperature)
                action = parse_action(raw_output)
                if action is None:
                    action = f"search[{instruction[:50]}]"
                candidates.append(action)
            return candidates
        else:
            # Local: batch generation
            return self._generate_batch_local(prompt, n, temperature)

    def _generate_api(self, prompt: str, temperature: float) -> str:
        """Generate text using OpenAI-compatible API with retry on rate limits."""
        from openai import APIStatusError, RateLimitError

        # Enforce minimum interval between requests to reduce 429 bursts.
        if self.api_min_interval > 0:
            elapsed = time.time() - self._last_api_call_at
            if elapsed < self.api_min_interval:
                time.sleep(self.api_min_interval - elapsed)

        last_error = None
        for attempt in range(self.api_retry_max + 1):
            try:
                self._last_api_call_at = time.time()
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=self.max_new_tokens,
                )
                raw = response.choices[0].message.content or ""
                return self._strip_thinking(raw)
            except (RateLimitError, APIStatusError) as e:
                last_error = e
                status = getattr(e, "status_code", None)
                if status not in (429, 503) and not isinstance(e, RateLimitError):
                    raise
                if attempt >= self.api_retry_max:
                    raise
                delay = self.api_retry_base_delay * (2 ** attempt)
                print(f"  [API retry {attempt + 1}/{self.api_retry_max}] "
                      f"429 rate limit, waiting {delay:.1f}s...")
                time.sleep(delay)

        raise last_error

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Remove reasoning-model thinking blocks from model output."""
        # MiMo: <think>...</think>
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        # DeepSeek / others
        think_tag = "think"
        open_tag, close_tag = f"<{think_tag}>", f"</{think_tag}>"
        text = re.sub(
            re.escape(open_tag) + r".*?" + re.escape(close_tag),
            "",
            text,
            flags=re.DOTALL,
        )
        return text.strip()

    def _generate_local(self, prompt: str, temperature: float) -> str:
        """Generate text using local model (optimized for 4060 8GB VRAM)."""
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.max_context_length - 512).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                top_p=0.95,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _generate_batch_local(
        self, prompt: str, n: int, temperature: float
    ) -> list[str]:
        """Generate n outputs in a single batch (efficient on 24GB+ GPUs).

        For 8GB GPUs, falls back to sequential generation.
        """
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.max_context_length - 512).to(self.model.device)

        # Check available VRAM to decide batch vs sequential
        free_mem = torch.cuda.mem_get_info()[0] / 1024**3 if torch.cuda.is_available() else 0

        if free_mem >= 12:
            # Enough VRAM: true batch generation (24GB+ GPU)
            input_ids = inputs["input_ids"].repeat(n, 1)
            attention_mask = inputs["attention_mask"].repeat(n, 1)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=512,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            results = []
            for i in range(n):
                new_tokens = outputs[i][inputs["input_ids"].shape[1]:]
                text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                action = parse_action(text)
                if action is None:
                    action = "search[query]"
                results.append(action)
            return results
        else:
            # Low VRAM: sequential generation (8GB GPU)
            results = []
            for _ in range(n):
                text = self._generate_local(prompt, temperature)
                action = parse_action(text)
                if action is None:
                    action = "search[query]"
                results.append(action)
            return results

    def reset(self):
        """Reset agent state (no persistent state for ReAct agent)."""
        pass

    def __repr__(self) -> str:
        return f"ReActAgent(backbone={self.backbone}, is_api={self.is_api})"
