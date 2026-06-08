"""Step-Level DPO Training for Q-Value Model.

Implements the step-level Direct Policy Optimization (DPO) from the paper.
Trains a Q-value model (π_θ) using step-level preference data from MCTS.

The training objective (Equation 8):
L_step(π_θ; π_ref) = -E log σ(β log π_θ(a_w|u,τ_t)/π_ref(a_w|u,τ_t)
                             - β log π_θ(a_l|u,τ_t)/π_ref(a_l|u,τ_t))

The trained model serves as a Q-value model:
Q(u, τ_t, a) = β log π_θ(a|u,τ_t) - β log π_ref(a|u,τ_t)
"""

from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig


class StepDPOTrainer:
    """Step-Level DPO Trainer for Q-Value Model.

    Wraps HuggingFace TRL's DPOTrainer with step-level preference data
    and optional LoRA for memory-efficient training on 24G GPUs.

    Args:
        model_path: Path to the base model (e.g., "Qwen/Qwen2.5-1.5B-Instruct")
        beta: DPO KL regularization coefficient (default: 0.1)
        learning_rate: Learning rate (default: 5e-7)
        batch_size: Per-device batch size (default: 8)
        gradient_accumulation_steps: Gradient accumulation steps (default: 4)
        num_epochs: Number of training epochs (default: 2)
        use_lora: Whether to use LoRA for efficient training (default: True)
        lora_r: LoRA rank (default: 16)
        lora_alpha: LoRA alpha (default: 32)
        lora_dropout: LoRA dropout (default: 0.05)
        output_dir: Directory to save checkpoints
        quantize_4bit: Whether to use 4-bit quantization (default: True)
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        beta: float = 0.1,
        learning_rate: float = 5e-7,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 4,
        num_epochs: int = 2,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        output_dir: str = "./checkpoints",
        quantize_4bit: bool = True,
    ):
        self.model_path = model_path
        self.beta = beta
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_epochs = num_epochs
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.output_dir = output_dir
        self.quantize_4bit = quantize_4bit

        # Load tokenizer and model
        self._load_model()

    def _load_model(self):
        """Load the model and tokenizer."""
        print(f"Loading model: {self.model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization config for memory efficiency
        bnb_config = None
        if self.quantize_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not self.quantize_4bit else None,
        )

        # Apply LoRA if specified
        if self.use_lora:
            print(f"Applying LoRA (r={self.lora_r}, alpha={self.lora_alpha})")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"],
                bias="none",
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

        # Load reference model (frozen copy for DPO)
        print("Loading reference model...")
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not self.quantize_4bit else None,
        )

    def train(self, dataset: Dataset, eval_dataset: Dataset = None):
        """Train the Q-value model using step-level DPO.

        Args:
            dataset: Training dataset with 'prompt', 'chosen', 'rejected' columns.
            eval_dataset: Optional evaluation dataset.

        Returns:
            TrainingOutput from DPOTrainer.
        """
        print(f"Starting Step-Level DPO training...")
        print(f"  Training samples: {len(dataset)}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Beta: {self.beta}")

        # DPO training configuration
        training_args = DPOConfig(
            output_dir=self.output_dir,
            per_device_train_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            num_train_epochs=self.num_epochs,
            learning_rate=self.learning_rate,
            beta=self.beta,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            logging_steps=10,
            save_steps=100,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=50 if eval_dataset else None,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            remove_unused_columns=False,
            report_to="none",  # Set to "wandb" for logging
            seed=42,
            max_length=2048,
        )

        # Initialize DPO Trainer
        trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model if not self.use_lora else None,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
        )

        # Train
        result = trainer.train()

        # Save the final model
        save_path = Path(self.output_dir) / "final_q_model"
        save_path.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(save_path))
        self.tokenizer.save_pretrained(str(save_path))

        print(f"Model saved to {save_path}")
        return result

    def compute_q_value(self, prompt: str, action: str) -> float:
        """Compute Q-value for a given prompt-action pair.

        Q(u, τ_t, a) = β log π_θ(a|u,τ_t) - β log π_ref(a|u,τ_t)

        Args:
            prompt: The instruction + context.
            action: The candidate action.

        Returns:
            Q-value score.
        """
        full_text = prompt + action
        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.model.device)
        prompt_inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            # Get logits from trained model
            outputs = self.model(**inputs)
            logits = outputs.logits

            # Get logits from reference model
            ref_outputs = self.ref_model(**inputs)
            ref_logits = ref_outputs.logits

            # Compute log probabilities for the action tokens
            prompt_len = prompt_inputs["input_ids"].shape[1]
            action_logits = logits[0, prompt_len-1:-1]
            action_ref_logits = ref_logits[0, prompt_len-1:-1]
            action_ids = inputs["input_ids"][0, prompt_len:]

            log_probs = torch.log_softmax(action_logits, dim=-1)
            ref_log_probs = torch.log_softmax(action_ref_logits, dim=-1)

            # Gather log probs for actual tokens
            action_log_probs = log_probs.gather(1, action_ids.unsqueeze(1)).sum()
            action_ref_log_probs = ref_log_probs.gather(1, action_ids.unsqueeze(1)).sum()

            # Q-value
            q_value = self.beta * (action_log_probs - action_ref_log_probs).item()

        return q_value
