from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from experiments.bank import ANSWER_TEXT
from experiments.checkpoint import checkpoint_dir
from experiments.common import load_run_config
from experiments.costs import METER
from experiments.infogain import LN2, binary_entropy
from experiments.paths import resolve

HEADS = ("yes_prob", "regression")


def explicit_prompt(country: str, question: str) -> str:
    """Write the prompt asking the explicit model whether this country answers yes to the question."""
    return f"Country: {country}\nQuestion: {question}\nAnswer:"


def implicit_prompt(history_text: list[tuple[str, int]], question: str) -> str:
    """Write the prompt asking the implicit model about a candidate question, after the answers so far."""
    lines = ["Guess the hidden country. Answers so far:"]
    lines += [f"Q: {asked}\nA: {ANSWER_TEXT[answer]}" for asked, answer in history_text] or ["(none)"]
    lines.append(f"Next question: {question}\nAnswer:")
    return "\n".join(lines)


def load_tokenizer(base: str) -> PreTrainedTokenizerBase:
    """Load the base model's tokenizer, padding on the left so the last position is always the prompt's end."""
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side, tokenizer.truncation_side = "left", "left"
    return tokenizer


def load_llm(backbone: DictConfig, dtype: torch.dtype, adapter: str | None, trainable: bool) -> PreTrainedModel:
    """Load the causal LM with a saved LoRA adapter, a fresh one (when training), or none."""
    # Load the base model from Hugging Face
    llm = AutoModelForCausalLM.from_pretrained(backbone.base, torch_dtype=dtype)

    # Attach the adapter
    if adapter is not None:
        llm = PeftModel.from_pretrained(llm, adapter, is_trainable=trainable)
    elif trainable and backbone.lora is not None:
        llm = get_peft_model(llm, LoraConfig(**OmegaConf.to_container(backbone.lora)))

    # Trade compute for memory on large models
    if trainable and backbone.gradient_checkpointing:
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        llm.enable_input_require_grads()

    # Keep trained weights in float32 while the frozen base stays in dtype
    for param in llm.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return llm


class QAModel(nn.Module):
    """A causal LM (with LoRA) and a head, mapping each prompt to one logit.

    Heads:
      yes_prob    logit(" Yes") - logit(" No") at the last token, no new weights. Its sigmoid is P(yes); for the
                  implicit model, IG = H_b(P(yes)), exact for 0/1 answers (Eq. 8).
      regression  a linear layer on the last hidden state; IG = ln2 * sigmoid(logit), trained with MSE (Eq. 9).
    """

    def __init__(self, backbone: DictConfig, head: str, device="cpu", adapter: str | None = None, trainable=False):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head!r}; choose from {HEADS}")
        self.head, self.device, self.max_length = head, device, backbone.max_length

        # Use mixed precision on GPU only
        self.amp_dtype = getattr(torch, backbone.dtype) if str(device).startswith("cuda") else None

        # Load the tokenizer and the LM, and find the decoder (LoRA layers are injected into it in place)
        self.tokenizer = load_tokenizer(backbone.base)
        self.llm = load_llm(backbone, self.amp_dtype or torch.float32, adapter, trainable)
        causal_lm = self.llm.get_base_model() if isinstance(self.llm, PeftModel) else self.llm
        self.decoder = getattr(causal_lm, causal_lm.base_model_prefix)

        self._build_head(causal_lm)
        self.to(device)

    def _build_head(self, causal_lm: PreTrainedModel) -> None:
        """Keep the output layer's Yes / No rows (yes_prob), or add a linear layer (regression)."""
        answer_ids = [self.tokenizer(f" {a}", add_special_tokens=False).input_ids[0] for a in ("Yes", "No")]
        yes_no_rows = causal_lm.get_output_embeddings().weight[answer_ids].detach().float().clone()
        self.register_buffer("yes_no_rows", yes_no_rows, persistent=False)
        self.regression = nn.Linear(causal_lm.config.hidden_size, 1) if self.head == "regression" else None

    def forward(self, prompts: list[str]) -> torch.Tensor:
        """Compute one logit per prompt."""
        # Encode the prompts and run the decoder
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_length)
        METER.add_batch(len(prompts), encoded.input_ids.numel(), int(encoded.attention_mask.sum()))
        encoded = encoded.to(self.device)
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            last_hidden = self.decoder(**encoded).last_hidden_state[:, -1].float()

        # Apply the head to the last token
        if self.head == "yes_prob":
            yes_logit, no_logit = (last_hidden @ self.yes_no_rows.T).unbind(-1)
            return yes_logit - no_logit
        return self.regression(last_hidden).squeeze(-1)

    def info_gain_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert the head's logits to estimated information gain in nats."""
        if self.head == "yes_prob":
            return binary_entropy(torch.sigmoid(logits))
        return LN2 * torch.sigmoid(logits)

    @torch.no_grad()
    def predict(self, prompts: list[str], batch_size=64) -> torch.Tensor:
        """Compute logits for many prompts in batches, without gradients, returning them on the CPU."""
        self.eval()
        batches = [prompts[start:start + batch_size] for start in range(0, len(prompts), batch_size)]
        return torch.cat([self(batch).cpu() for batch in batches])

    def save(self, path: Path) -> None:
        """Save what training changes: the LoRA adapter and the regression head."""
        path.mkdir(parents=True, exist_ok=True)
        if isinstance(self.llm, PeftModel):
            self.llm.save_pretrained(path)
        if self.regression is not None:
            torch.save(self.regression.state_dict(), path / "head.pt")

    def load_head(self, path: Path) -> None:
        """Load the regression head saved by save(), if this model has one."""
        if self.regression is not None:
            self.regression.load_state_dict(torch.load(path / "head.pt", map_location=self.device))


@dataclass
class TrainedModel:
    model: QAModel
    run_cfg: DictConfig   # the training run's config


def load_trained(run_dir: str | Path, checkpoint="best", device="cpu", trainable=False) -> TrainedModel:
    """Rebuild a training run's model from its config and load a checkpoint: best, last, or none (no adapter)."""
    run_cfg = load_run_config(resolve(run_dir))
    path = None if checkpoint == "none" else checkpoint_dir(run_dir, checkpoint)
    model = QAModel(run_cfg.backbone, run_cfg.task.head, device, adapter=path and str(path), trainable=trainable)
    if path is not None:
        model.load_head(path)
    return TrainedModel(model, run_cfg)
