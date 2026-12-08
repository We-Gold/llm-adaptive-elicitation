"""The settings a model is scored in, by which part of the countries and of the questions it is asked about.

"held_out" stands for the part an evaluation uses (val or test), so one setting describes both.
"""
SETTINGS = {"new_questions": ("train", "held_out"),    # known countries, held-out questions (our premise)
            "new_countries": ("held_out", "train"),    # held-out countries, known questions (Wang et al.'s)
            "new_both": ("held_out", "held_out")}

# The split units that hold out countries, and those that hold out questions
HOLDS_OUT_COUNTRIES = ("country", "countries_and_questions")
HOLDS_OUT_QUESTIONS = ("group", "question", "countries_and_questions")


def setting_parts(name: str, part: str) -> tuple[str, str]:
    """The (countries part, questions part) of a setting, for part val or test."""
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name!r}; choose from {list(SETTINGS)}")
    countries, questions = SETTINGS[name]
    return tuple(part if side == "held_out" else side for side in (countries, questions))


def check_setting(name: str, unit: str) -> None:
    """Fail unless a split with this unit holds out what the setting needs."""
    countries, questions = SETTINGS[name]
    if countries == "held_out" and unit not in HOLDS_OUT_COUNTRIES:
        raise ValueError(f"setting {name} needs a split that holds out countries, not unit {unit!r}")
    if questions == "held_out" and unit not in HOLDS_OUT_QUESTIONS:
        raise ValueError(f"setting {name} needs a split that holds out questions, not unit {unit!r}")
