import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from eval.info_gain import calc_info_gain
from eval.utils import get_target_condition_probs
from experiments.paper.models.base import ElicitationModel, make_tokenizer
from experiments.paths import resolve


class PaperModel(ElicitationModel):
    """A baseline model (gpt2, base, metatrained, ict in conf/paper/model/): a causal LM, optionally with a LoRA
    adapter (a repo-relative folder or a Hugging Face Hub id), scored by its next-token probabilities."""

    def __init__(self, name, base, adapter=None, dtype="float16", device="cpu"):
        self.name = name
        self.tokenizer = make_tokenizer(base)

        # Load the base model from Hugging Face, in float32 on CPU where fp16 is slow or unsupported
        torch_dtype = torch.float32 if device == "cpu" else getattr(torch, dtype)
        llm = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype)
        llm.resize_token_embeddings(len(self.tokenizer))

        # Attach the trained adapter
        if adapter:
            llm = PeftModel.from_pretrained(llm, resolve(adapter))

        self.llm = llm.eval().to(device)

    def predict(self, trial):
        """Return the probability of each answer option for every target, given the Q/A pairs in the context."""

        context = trial.context.repeat(trial.targets.shape[0], 1)
        probs, _ = get_target_condition_probs(self.llm, context, trial.targets, trial.answer_token,
                                              trial.answer_tokens)

        return probs

    def eig(self, trial):
        """Estimate each candidate's expected information gain about the targets by simulating its answers."""

        return calc_info_gain(self.llm, trial.context, trial.designs, trial.targets, trial.answer_token,
                              trial.answer_tokens)
