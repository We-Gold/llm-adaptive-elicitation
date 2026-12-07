from experiments.paper.models.base import ElicitationModel, make_tokenizer


class OurModel(ElicitationModel):
    """Placeholder for running our models in the trial-based eval; they run in the countries game
    (experiments/play.py) instead. Fill in predict() and eig() to compare them with the baseline models."""

    def __init__(self, name, tokenizer="gpt2", device="cpu"):
        self.name = name
        self.device = device
        # Build the environment's token tensors with gpt2's tokenizer until our model brings its own
        self.tokenizer = make_tokenizer(tokenizer)

    def predict(self, trial):
        """Return [len(trial.target_qids), len(trial.answers)] probabilities, given the Q/A pairs in trial.asked."""
        raise NotImplementedError("OurModel.predict is not implemented (experiments/paper/models/ours.py)")

    def eig(self, trial):
        """Return the [len(trial.candidates)] expected information gain of asking each candidate next."""
        raise NotImplementedError("OurModel.eig is not implemented (experiments/paper/models/ours.py)")
