"""International organisation membership questions."""

from dataclasses import dataclass

from qbank.bank import QuestionBank
from qbank.families import QuestionFamily, Single, contains

from .columns import FACTBOOK, WIKIDATA
from .parsing import fb_memberships

# Factbook qualifiers that still mean full membership.
FB_MEMBER_QUALIFIERS = {None, "suspended", "temporarily suspended", "permanent", "temporary"}

# Permanent Security Council seats are listed as "UN Security Council (permanent)".
UN_SECURITY_COUNCIL = "UN Security Council"
PERMANENT = "permanent"

# (id, name in the question, Wikidata label or None, Factbook abbreviation).
# Only well-known organisations, so the questions stay answerable by people.
ORGANIZATIONS = [
    ("eu", "the European Union", "European Union", "EU"),
    ("nato", "NATO", "NATO", "NATO"),
    ("commonwealth", "the Commonwealth of Nations", "Commonwealth of Nations", "C"),
    ("african_union", "the African Union", "African Union", "AU"),
    ("arab_league", "the Arab League", "Arab League", "LAS"),
    ("opec", "OPEC", "Organization of the Petroleum Exporting Countries", "OPEC"),
    ("asean", "ASEAN", "ASEAN", "ASEAN"),
    ("g20", "the G20", "G20", "G-20"),
    ("g7", "the G7", "G7", "G-7"),
    ("brics", "BRICS", "BRICS", "BRICS"),
    ("oecd", "the OECD", "Organization for Economic Cooperation and Development", "OECD"),
    ("schengen", "the Schengen Area", "Schengen Area", "Schengen Convention"),
    ("oic", "the Organisation of Islamic Cooperation", "Organisation of Islamic Cooperation", "OIC"),
    ("oas", "the Organization of American States", "Organization of American States", "OAS"),
    ("cis", "the Commonwealth of Independent States (CIS)", "Commonwealth of Independent States", "CIS"),
    ("francophonie", "La Francophonie", "Organisation internationale de la Francophonie", "OIF"),
    ("caricom", "CARICOM (the Caribbean Community)", "Caribbean Community", "Caricom"),
    ("ecowas", "ECOWAS (the Economic Community of West African States)",
     "Economic Community of West African States", "ECOWAS"),
    ("sadc", "the Southern African Development Community", "Southern African Development Community", "SADC"),
    ("sco", "the Shanghai Cooperation Organisation", "Shanghai Cooperation Organisation", "SCO"),
    ("cplp", "the Community of Portuguese Language Countries", "Community of Portuguese Language Countries",
     "CPLP"),
    ("council_of_europe", "the Council of Europe", "Council of Europe", "CE"),
    ("apec", "APEC (Asia-Pacific Economic Cooperation)", "Asia-Pacific Economic Cooperation", "APEC"),
    ("arctic_council", "the Arctic Council", "Arctic Council", "Arctic Council"),
    ("efta", "the European Free Trade Association", "European Free Trade Association", "EFTA"),
    ("osce", "the OSCE", "Organization for Security and Co-operation in Europe", "OSCE"),
    ("wto", "the World Trade Organization", "World Trade Organization", "WTO"),
    # Wikidata's member lists for these are mostly empty: Factbook only.
    ("pacific_islands_forum", "the Pacific Islands Forum", None, "PIF"),
    ("gcc", "the Gulf Cooperation Council", None, "GCC"),
    ("mercosur", "Mercosur", None, "Mercosur"),
    ("eaeu", "the Eurasian Economic Union", None, "EAEU"),
    ("saarc", "SAARC (the South Asian Association for Regional Cooperation)", None, "SAARC"),
    ("eac", "the East African Community", None, "EAC"),
    ("non_aligned", "the Non-Aligned Movement", None, "NAM"),
]


def fb_participation(bank: QuestionBank):
    """Each country's Factbook organisations, as {abbreviation: qualifier}."""
    return bank.table["fb_international_organization_participation"].map(fb_memberships)


@dataclass
class Membership(QuestionFamily):
    """ "Is it a member of X?", from Wikidata and the Factbook where both list X."""

    org: str
    display: str
    wd_label: str | None
    fb_abbr: str

    def add_to(self, bank: QuestionBank) -> None:
        # Factbook answer: listed as a full member (not observer, partner, ...).
        id = f"member_{self.org}"
        fb_answer = fb_participation(bank).map(
            lambda m: None if m is None else self.fb_abbr in m and m[self.fb_abbr] in FB_MEMBER_QUALIFIERS)
        fb_rule = f"{self.fb_abbr!r} in fb participation (full member)"

        # Both sources have gaps and stale entries, so use both where we can.
        if self.wd_label is None:
            answers, source, rule = fb_answer, FACTBOOK, fb_rule
        else:
            wd_answer = contains(bank.sets("wd_member_of"), self.wd_label)
            answers = bank.merge(id, {"wikidata": wd_answer, "factbook": fb_answer})
            source = f"{WIKIDATA} + {FACTBOOK} (agreeing)"
            rule = f"{self.wd_label!r} in wd_member_of and {fb_rule}"
        bank.add(id, f"Is it a member of {self.display}?", "membership", source, rule, answers)


FAMILIES = [Membership(*org) for org in ORGANIZATIONS] + [
    # Permanent Security Council seats, from the Factbook's qualifier.
    Single("unsc_permanent", "Is it a permanent member of the UN Security Council?", "membership", FACTBOOK,
           f"fb participation lists '{UN_SECURITY_COUNCIL} ({PERMANENT})'",
           lambda bank: fb_participation(bank).map(
               lambda m: None if m is None else m.get(UN_SECURITY_COUNCIL) == PERMANENT)),
]
