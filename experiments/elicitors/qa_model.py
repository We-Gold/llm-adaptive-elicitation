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
from experiments.infogain import binary_entropy
from experiments.paths import resolve


def explicit_prompt(country: str, question: str) -> str:
    """Write the prompt asking the explicit model whether this country answers yes to the question."""
    return f"Country: {country}\nQuestion: {question}\nAnswer:"


SEQUENCE_HEADER = "Guess the hidden country. Answers so far:"


def sequence_prompt(history_text: list[tuple[str, int]], question: str) -> str:
    """Write the prompt asking the implicit or sequence model about a question, after the answers so far: the
    question is one more "Q:" line and the answer follows "A:", so the prompt is the start of a training transcript
    (sequence_transcript) up to that answer, in either format."""
    return sequence_transcript(history_text + [(question, None)])[0]


def sequence_transcript(pairs_text: list[tuple[str, int | None]]) -> tuple[str, list[int]]:
    """Write questions and answers as one transcript, and return it with the character offset where each answer is
    predicted (just after its "A:"). A None answer ends the transcript there, as a prompt."""

    text, answer_ends = SEQUENCE_HEADER, []

    # Write each question in turn, up to the first one without an answer
    for question, answer in pairs_text:
        # Add the question and mark where its answer is predicted
        text += f"\nQ: {question}\nA:"
        answer_ends.append(len(text))

        # Stop at the open answer, or write the known one
        if answer is None:
            break

        text += f" {ANSWER_TEXT[answer]}"

    return text, answer_ends


def encode_transcripts(tokenizer: PreTrainedTokenizerBase, texts: list[str], answer_ends: list[list[int]],
                       max_length: int) -> tuple[list[list[int]], list[list[int]], list[list[bool]]]:
    """Tokenize transcripts, truncate each to its first max_length tokens, and find the token at which each answer
    is predicted (the one ending at its offset). Return the token ids, the positions of the answers kept, and which
    answers were kept (those inside the first max_length tokens)."""

    encoded = tokenizer(texts, return_offsets_mapping=True)
    all_ids, all_positions, all_kept = [], [], []

    # Locate and truncate the answers of each transcript
    for ids, offsets, ends in zip(encoded.input_ids, encoded.offset_mapping, answer_ends):
        # Find the token that ends at each answer offset
        position_of = {end: i for i, (start, end) in enumerate(offsets) if end > start}
        missing = [end for end in ends if end not in position_of]

        # Reject transcripts whose answer offsets fall inside a token
        if missing:
            raise ValueError(f"no token ends at answer offset {missing[0]}: the tokenizer merged across \"A:\"")

        # Keep the answers that fall inside the first max_length tokens
        positions = [position_of[end] for end in ends]
        kept = [position < max_length for position in positions]

        # Record the truncated ids and the kept answer positions
        all_ids.append(ids[:max_length])
        all_positions.append([position for position, keep in zip(positions, kept) if keep])
        all_kept.append(kept)

    return all_ids, all_positions, all_kept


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
    """A causal LM (with LoRA) that maps each prompt to one logit: logit(" Yes") - logit(" No") at the last token,
    with no new weights. Its sigmoid is P(yes); for the implicit model, IG = H_b(P(yes)), exact for 0/1 answers
    (Eq. 8)."""

    def __init__(self, backbone: DictConfig, device="cpu", adapter: str | None = None, trainable=False):
        super().__init__()
        self.device, self.max_length = device, backbone.max_length

        # Use mixed precision on GPU only
        self.amp_dtype = getattr(torch, backbone.dtype) if str(device).startswith("cuda") else None

        # Load the tokenizer and the LM, and find the decoder (LoRA layers are injected into it in place)
        self.tokenizer = load_tokenizer(backbone.base)
        self.llm = load_llm(backbone, self.amp_dtype or torch.float32, adapter, trainable)
        causal_lm = self.llm.get_base_model() if isinstance(self.llm, PeftModel) else self.llm
        self.decoder = getattr(causal_lm, causal_lm.base_model_prefix)

        # Keep the output layer's Yes / No rows
        answer_ids = [self.tokenizer(f" {a}", add_special_tokens=False).input_ids[0] for a in ("Yes", "No")]
        yes_no_rows = causal_lm.get_output_embeddings().weight[answer_ids].detach().float().clone()
        self.register_buffer("yes_no_rows", yes_no_rows, persistent=False)

        self.to(device)

    def forward(self, prompts: list[str]) -> torch.Tensor:
        """Compute one logit per prompt, from the hidden state at its last token."""

        # Encode the prompts and count their tokens
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_length)
        METER.add_batch(len(prompts), encoded.input_ids.numel(), int(encoded.attention_mask.sum()))
        encoded = encoded.to(self.device)

        # Run the decoder and score the last token
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            last_hidden = self.decoder(**encoded).last_hidden_state[:, -1].float()

        return self._apply_head(last_hidden)

    def forward_positions(self, token_ids: list[list[int]], positions: list[list[int]]) -> torch.Tensor:
        """Compute a logit at every listed position of every tokenized sequence (as encode_transcripts gives them),
        flattened in order, so one pass scores every answer of a transcript."""

        # Pad on the right, so positions count from each sequence's start
        length = max(len(ids) for ids in token_ids)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([ids + [pad] * (length - len(ids)) for ids in token_ids])
        attention_mask = torch.tensor([[1] * len(ids) + [0] * (length - len(ids)) for ids in token_ids])
        METER.add_batch(len(token_ids), input_ids.numel(), int(attention_mask.sum()))

        # Run the decoder over the whole sequences
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            hidden = self.decoder(input_ids=input_ids.to(self.device),
                                  attention_mask=attention_mask.to(self.device)).last_hidden_state

        # Apply the head at each answer position
        rows = torch.tensor([row for row, row_positions in enumerate(positions) for _ in row_positions])
        columns = torch.tensor([position for row_positions in positions for position in row_positions])
        answer_hidden = hidden[rows.to(self.device), columns.to(self.device)].float()

        return self._apply_head(answer_hidden)

    def _apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map hidden states to logits by subtracting the No logit from the Yes logit."""

        yes_logit, no_logit = (hidden @ self.yes_no_rows.T).unbind(-1)

        return yes_logit - no_logit

    def info_gain_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to estimated information gain in nats."""
        return binary_entropy(torch.sigmoid(logits))

    @torch.no_grad()
    def predict(self, prompts: list[str], batch_size=64) -> torch.Tensor:
        """Compute logits for many prompts in batches, without gradients, and return them on the CPU."""

        self.eval()
        batches = [prompts[start:start + batch_size] for start in range(0, len(prompts), batch_size)]

        return torch.cat([self(batch).cpu() for batch in batches])

    def save(self, path: Path) -> None:
        """Save what training changes, the LoRA adapter, to path."""

        path.mkdir(parents=True, exist_ok=True)

        # Save the adapter only when there is one
        if isinstance(self.llm, PeftModel):
            self.llm.save_pretrained(path)


@dataclass
class TrainedModel:
    """A model rebuilt from a training run, with that run's config."""

    model: QAModel
    run_cfg: DictConfig   # the training run's config


def load_trained(run_dir: str | Path, checkpoint="best", device="cpu", trainable=False) -> TrainedModel:
    """Rebuild a training run's model from its config and load a checkpoint: best, last, or none (no adapter)."""

    run_cfg = load_run_config(resolve(run_dir))
    path = None if checkpoint == "none" else checkpoint_dir(run_dir, checkpoint)
    model = QAModel(run_cfg.backbone, device, adapter=path and str(path), trainable=trainable)

    return TrainedModel(model, run_cfg)
