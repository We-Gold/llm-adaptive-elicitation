"""The evaluation settings of split unit "both", with no dependencies, so results.py can use them too.

Each maps a part of the split (val or test) to the (countries part, questions part) a model is scored on:
  A  new questions about known countries (our premise: a fixed entity set seen in training)
  B  new countries asked known questions (Wang et al.'s premise: new entities)
  C  new countries and new questions
"""
SETTINGS = {"A": ("train", "{part}"), "B": ("{part}", "train"), "C": ("{part}", "{part}")}


def setting_parts(name: str, part: str) -> tuple[str, str]:
    """The (countries part, questions part) of a setting, for val or test."""
    countries, questions = SETTINGS[name]
    return countries.format(part=part), questions.format(part=part)
