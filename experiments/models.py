import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.paths import resolve

SPECIAL_TOKENS = ["<EOS>", "<EOP>", "[PAD]", "<Answer>"]


def pick_device(device):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(cfg, device):
    """Base model plus optional LoRA adapter, set up the way the authors' training saw it."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.base)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    # fp16 matmuls are slow or unsupported on CPU
    dtype = torch.float32 if device == "cpu" else getattr(torch, cfg.dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.base, torch_dtype=dtype)
    model.resize_token_embeddings(len(tokenizer))
    if cfg.adapter:
        model = PeftModel.from_pretrained(model, resolve(cfg.adapter))
    model.eval()
    return tokenizer, model.to(device)


def answer_tokens(tokenizer, answers):
    # the token right after <Answer>, as in active_qa.py
    return torch.tensor([tokenizer(f"<Answer>{a}")["input_ids"][-1] for a in answers])
