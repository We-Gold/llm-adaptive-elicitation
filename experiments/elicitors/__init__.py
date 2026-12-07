from experiments.elicitors.base import Elicitor, MatrixElicitor, OracleElicitor, TargetOracleElicitor

RULES = ("country_ig", "target_ig")


def build_elicitor(approach: str, rule: str, model_run: str | None = None, checkpoint="best", batch_size=64,
                   device="cpu") -> Elicitor:
    """The elicitor for an approach under a selection rule: country_ig asks what most narrows down the country,
    target_ig what most informs the target answers. exact needs no model; the others load model_run."""
    from experiments.elicitors.explicit import ExplicitElicitor, ExplicitTargetElicitor
    from experiments.elicitors.implicit import ImplicitElicitor
    from experiments.elicitors.sequence import SequenceElicitor

    classes = {("exact", "country_ig"): OracleElicitor, ("exact", "target_ig"): TargetOracleElicitor,
               ("explicit", "country_ig"): ExplicitElicitor, ("explicit", "target_ig"): ExplicitTargetElicitor,
               ("implicit", "country_ig"): ImplicitElicitor, ("implicit", "target_ig"): SequenceElicitor,
               ("sequence", "country_ig"): ImplicitElicitor, ("sequence", "target_ig"): SequenceElicitor}
    if (approach, rule) not in classes:
        raise ValueError(f"no elicitor for approach {approach!r} and rule {rule!r}; rules are {RULES}")
    if approach == "exact":
        return classes[(approach, rule)]()
    return classes[(approach, rule)](model_run, checkpoint, batch_size, device)
