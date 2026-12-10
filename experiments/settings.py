SETTINGS = {"new_questions": ("train", "held_out"),    # known countries, held-out questions (our premise)
            "new_countries": ("held_out", "train"),    # held-out countries, known questions (Wang et al.'s)
            "new_both": ("held_out", "held_out")}

# The split units that hold out countries, and those that hold out questions
HOLDS_OUT_COUNTRIES = ("country", "countries_and_questions")
HOLDS_OUT_QUESTIONS = ("group", "question", "countries_and_questions")


def setting_parts(name: str, part: str) -> tuple[str, str]:
    """Return the (countries part, questions part) a setting evaluates on, for part val or test."""

    # Reject unknown setting names
    if name not in SETTINGS:
        raise ValueError(f"unknown setting {name!r}; choose from {list(SETTINGS)}")

    countries, questions = SETTINGS[name]

    return tuple(part if side == "held_out" else side for side in (countries, questions))


def check_setting(name: str, unit: str) -> None:
    """Raise a ValueError unless a split with this unit holds out what the setting needs."""

    countries, questions = SETTINGS[name]

    # Require a split that holds out countries when the setting tests on new countries
    if countries == "held_out" and unit not in HOLDS_OUT_COUNTRIES:
        raise ValueError(f"setting {name} needs a split that holds out countries, not unit {unit!r}")

    # Require a split that holds out questions when the setting tests on new questions
    if questions == "held_out" and unit not in HOLDS_OUT_QUESTIONS:
        raise ValueError(f"setting {name} needs a split that holds out questions, not unit {unit!r}")
