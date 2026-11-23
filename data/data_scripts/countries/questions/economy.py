"""Exports, natural resources, farm products and trade partner questions, from Factbook lists.

The lists are long-tailed, so each family asks only about a hand-picked set of
recognisable items (crude oil, coffee, diamonds, ...) rather than every value.
"""

from qbank.families import Categories, SetMembership

from .columns import FACTBOOK, mapped
from .parsing import fb_list, top_partner

# Top 5 exports by value (Factbook, from OEC trade data).
EXPORTS = {
    "crude petroleum": "crude oil", "refined petroleum": "refined petroleum (fuel)", "natural gas": "natural gas",
    "gold": "gold", "diamonds": "diamonds", "garments": "clothing", "cars": "cars", "fish": "fish",
    "packaged medicine": "medicine", "ships": "ships", "integrated circuits": "computer chips",
    "copper ore": "copper ore", "coal": "coal", "iron ore": "iron ore", "wood": "wood", "coffee": "coffee",
    "cocoa beans": "cocoa beans", "palm oil": "palm oil", "raw sugar": "sugar", "tobacco": "tobacco",
    "cotton": "cotton", "bananas": "bananas", "tea": "tea", "aircraft": "aircraft", "electricity": "electricity",
}

# Natural resources (unranked lists). "oil" and "petroleum" are the same thing.
RESOURCES = {
    "petroleum": "oil (petroleum)", "oil": "oil (petroleum)", "natural gas": "natural gas", "coal": "coal",
    "gold": "gold", "diamonds": "diamonds", "uranium": "uranium", "copper": "copper", "iron ore": "iron ore",
    "bauxite": "bauxite", "silver": "silver", "nickel": "nickel", "phosphates": "phosphates",
    "rare earth elements": "rare earth elements", "lithium": "lithium", "cobalt": "cobalt", "platinum": "platinum",
    "potash": "potash", "hydropower": "hydropower", "timber": "timber",
}

# Top 10 farm products by tonnage.
FARM_PRODUCTS = {
    "rice": "rice", "wheat": "wheat", "maize": "maize (corn)", "potatoes": "potatoes", "sugarcane": "sugarcane",
    "sugar beets": "sugar beets", "bananas": "bananas", "cassava": "cassava", "coffee": "coffee",
    "cocoa beans": "cocoa beans", "grapes": "grapes", "olives": "olives", "dates": "dates",
    "oil palm fruit": "oil palm fruit", "coconuts": "coconuts", "soybeans": "soybeans", "apples": "apples",
    "cotton": "cotton", "pork": "pork", "rubber": "rubber",
}

# Factbook partner names -> wording inside a sentence.
PARTNERS = {"USA": "the United States", "UAE": "the United Arab Emirates", "UK": "the United Kingdom",
            "Netherlands": "the Netherlands"}

FAMILIES = [
    SetMembership("export", "fb_exports_commodities", FACTBOOK, "Is {v} one of its top 5 exports?",
                  normalize=EXPORTS.get, split=fb_list, min_count=3, rule_note="top 5 exports by value"),
    SetMembership("natural_resource", "fb_natural_resources", FACTBOOK,
                  "Does the CIA Factbook list {v} among its natural resources?",
                  normalize=RESOURCES.get, split=fb_list, min_count=3),
    SetMembership("farm_product", "fb_agricultural_products", FACTBOOK,
                  "Is {v} one of its top 10 farm products (by weight)?",
                  normalize=FARM_PRODUCTS.get, split=fb_list, min_count=3),
    Categories("top_export_partner", mapped("fb_exports_partners", top_partner), FACTBOOK,
               "Is {v} its biggest export market?", PARTNERS, column_name="fb_exports_partners (first listed)"),
    Categories("top_import_partner", mapped("fb_imports_partners", top_partner), FACTBOOK,
               "Is {v} its biggest source of imports?", PARTNERS, column_name="fb_imports_partners (first listed)"),
]
