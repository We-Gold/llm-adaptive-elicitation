"""The paper's models: a causal LM, optionally with a LoRA adapter, scored the way the authors score it."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from eval.info_gain import calc_info_gain
from eval.utils import get_target_condition_probs
from experiments.models.base import ElicitationModel, make_tokenizer
from experiments.paths import resolve


class PaperModel(ElicitationModel):
    """gpt2, base, metatrained and ict in conf/model/. adapter is a repo-relative folder or a HF Hub id."""

    def __init__(self, name, base, adapter=None, dtype="float16", device="cpu"):
        self.name = name
        self.tokenizer = make_tokenizer(base)
        # fp16 matmuls are slow or unsupported on CPU
        torch_dtype = torch.float32 if device == "cpu" else getattr(torch, dtype)
        llm = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype)
        llm.resize_token_embeddings(len(self.tokenizer))
        if adapter:
            llm = PeftModel.from_pretrained(llm, resolve(adapter))
        self.llm = llm.eval().to(device)

    def predict(self, t):
        probs, _ = get_target_condition_probs(self.llm, t.context.repeat(t.targets.shape[0], 1), t.targets,
                                              t.answer_token, t.answer_tokens)
        return probs

    def eig(self, t):
        return calc_info_gain(self.llm, t.context, t.designs, t.targets, t.answer_token, t.answer_tokens)
