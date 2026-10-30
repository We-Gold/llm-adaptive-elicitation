"""Flag colour and design questions."""

from qbank.bank import slug
from qbank.families import Keyword, Single, known

from .columns import FACTBOOK, WIKIDATA, mapped
from .parsing import flag_description

# Wikidata flag colour labels grouped into the colours a person would name.
FLAG_COLORS = {
    "red": {"red", "crimson", "vermilion", "dark red", "carmine", "maroon", "Old Glory Red"},
    "white": {"white"},
    "blue": {"blue", "light blue", "sky blue", "cobalt blue", "ultramarine", "royal blue", "Israel blue",
             "cerulean", "dark blue", "turquoise blue", "Old Glory Blue"},
    "green": {"green", "Saudi green", "light green"},
    "yellow or gold": {"yellow", "gold"},
    "black": {"black"},
    "orange": {"orange"},
}

# Colour counts for "only two colors?" and "four or more colors?".
FEW_COLORS = 2
MANY_COLORS = 4
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}

# Design elements: id -> (wording, regex over the Factbook flag description).
# "Southern Cross" is a constellation, not a cross; the Union Jack is described
# as "the UK flag" but does contain crosses.
FLAG_FEATURES = {
    "star": ("a star", r"\bstars?\b"),
    "crescent": ("a crescent moon", r"\bcrescent"),
    "sun": ("a sun", r"\bsun\b|\bsunburst|\brising sun"),
    "cross": ("a cross (including the Union Jack)",
              r"\bcross(es)?\b(?<!Southern Cross)|\bsaltire|\bUK flag|flag of the UK|Union Jack"),
    "triangle": ("a triangle", r"\btriang"),
    "emblem": ("a coat of arms, seal or emblem", r"coat of arms|\bemblem|\bseal\b"),
    "bird": ("a bird", r"\b(bird|eagle|condor|parrot|falcon|dove|quetzal|hawk|phoenix)s?\b"),
    "horizontal_triband": ("three horizontal stripes", r"three (equal )?horizontal bands"),
    "vertical_triband": ("three vertical stripes", r"three (equal )?vertical bands"),
}


def has_shade(shades):
    return lambda bank: known(bank.sets("wd_flag_colors"), lambda s: bool(s & shades))


def color_count_is(test):
    """Answers from the number of colour groups on the flag."""
    def answers(bank):
        n_colors = known(bank.sets("wd_flag_colors"),
                         lambda s: sum(bool(s & shades) for shades in FLAG_COLORS.values()))
        return known(n_colors, test)
    return answers


# Colours, from Wikidata.
COLORS = [
    Single(f"flag_{slug(name)}", f"Does its flag contain {name}?", "flag_color", WIKIDATA,
           f"wd_flag_colors contains any of {sorted(shades)}", has_shade(shades))
    for name, shades in FLAG_COLORS.items()
] + [
    Single("flag_two_colors", f"Does its flag have only {NUMBER_WORDS[FEW_COLORS]} colors?", "flag_color", WIKIDATA,
           f"number of wd_flag_colors color groups == {FEW_COLORS}", color_count_is(lambda n: n == FEW_COLORS)),
    Single("flag_four_plus_colors", f"Does its flag have {NUMBER_WORDS[MANY_COLORS]} or more colors?", "flag_color",
           WIKIDATA, f"number of wd_flag_colors color groups >= {MANY_COLORS}",
           color_count_is(lambda n: n >= MANY_COLORS)),
]

# Design elements, from the Factbook description.
DESIGN = [
    Keyword(f"flag_{id}", f"Does its flag have {wording}?", "flag_design", FACTBOOK,
            mapped("fb_flag", flag_description), pattern, column_name="fb_flag description")
    for id, (wording, pattern) in FLAG_FEATURES.items()
]

FAMILIES = COLORS + DESIGN
