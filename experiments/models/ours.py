"""Our model. Not implemented yet: fill in predict() and eig(), then run `make run MODEL=ours`."""
from experiments.models.base import ElicitationModel, make_tokenizer


class OurModel(ElicitationModel):
    def __init__(self, name, tokenizer="gpt2", device="cpu"):
        self.name = name
        self.device = device
        # only used to build the environment's tensors; swap for our model's tokenizer if it has one
        self.tokenizer = make_tokenizer(tokenizer)

    def predict(self, t):
        """Return [len(t.target_qids), len(t.answers)] probabilities, given the Q/A pairs in t.asked.

        On countries, t.asked is [(qid, "Yes"/"No"), ...] and t.target_qids are question ids into
        data/processed_data/countries/questions.csv.
        """
        raise NotImplementedError("OurModel.predict is not implemented yet (experiments/models/ours.py)")

    def eig(self, t):
        """Return [len(t.candidates)] expected information gain of asking each candidate question next."""
        raise NotImplementedError("OurModel.eig is not implemented yet (experiments/models/ours.py)")
