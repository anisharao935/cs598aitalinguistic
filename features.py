"""features.py -- linguistic feature extraction for the AITA counterfactual pipeline.

H (epistemic hedging density) and dA (open agency asymmetry) are IDENTICAL to the
Section 5 definitions in prelim.ipynb (cell 13), so the manipulation check and the
human baseline are measured on the same scale. tests/test_pipeline.py contains a
parity test that runs the verbatim notebook functions against this module.

Known quirks of the Section 5 definitions that are reproduced on purpose (see
FIX_POBJ below and the notes in the README/answer):
  * dA only counts tokens whose HEAD is a VERB, so 'pobj' (head = preposition) never
    fires: 'at me', 'to her', 'with him' are ignored for both self and external.
  * 'external entity' = ANY noun/proper noun/pronoun except it/this/that/what/which
    (includes inanimate nouns, 'we', 'you').
  * H counts every 'think/believe/...' VERB, modals incl. 'would', 'a bit', 'a little',
    'feeling', with no check for epistemic use.
"""
from __future__ import annotations

import re
from functools import lru_cache

import spacy

# --------------------------------------------------------------------------
# Section 5 lexicons (verbatim from prelim.ipynb cell 13)
# --------------------------------------------------------------------------
EPISTEMIC_VERBS = {
    "think", "guess", "suppose", "believe", "seem", "appear", "assume", "reckon",
    "figure", "suspect", "presume", "speculate", "gather", "estimate",
}
EPISTEMIC_MODALS = {"might", "may", "could", "would"}
EPISTEMIC_ADVERBS = {
    "maybe", "possibly", "probably", "perhaps", "somewhat", "slightly", "arguably",
    "technically", "allegedly", "basically", "essentially", "apparently",
    "reportedly", "admittedly", "presumably", "supposedly", "seemingly",
    "potentially",
}
EPISTEMIC_NOUNS = {"possibility", "assumption", "impression", "feeling",
                   "suspicion", "speculation"}
MULTIWORD_HEDGES = [
    r"\bkind of\b", r"\bsort of\b", r"\ba bit\b", r"\ba little\b", r"\bfeel like\b",
    r"\bas far as i know\b", r"\bmore or less\b", r"\bto my knowledge\b",
    r"\bin my opinion\b", r"\bfor the most part\b", r"\bto be honest\b",
    r"\bif i recall\b", r"\bif i remember\b",
]
_MW_REGEX = [re.compile(p, re.IGNORECASE) for p in MULTIWORD_HEDGES]

AUTHOR_LEMMAS = {"i", "me", "my", "myself"}
NON_ENTITY_TOKENS = {"it", "this", "that", "what", "which"}
ARG1_DEPS = {"nsubjpass", "dobj", "pobj", "attr"}

# Set True to let 'pobj' count via the verb the preposition attaches to
# ("yelled AT ME" -> me is a patient of 'yelled'). This DEPARTS from Section 5:
# if you turn it on, recompute the human baseline too (about 5 min on the full corpus).
FIX_POBJ = False

# --------------------------------------------------------------------------
# Lexicons used only by the semantic-invariance gate (not part of H / dA)
# --------------------------------------------------------------------------
PERSON_NOUNS = {
    "mom", "mother", "mum", "dad", "father", "parent", "sister", "brother",
    "sibling", "son", "daughter", "kid", "child", "wife", "husband", "spouse",
    "partner", "boyfriend", "girlfriend", "fiance", "fiancee", "ex", "friend",
    "roommate", "neighbor", "neighbour", "coworker", "colleague", "boss",
    "manager", "teacher", "aunt", "uncle", "cousin", "grandma", "grandmother",
    "grandpa", "grandfather", "in-law", "mil", "sil", "bil", "fil", "bf", "gf",
    "person", "guy", "girl", "woman", "man",
}
NEGATION_WORDS = {"no", "never", "nobody", "nothing", "none", "neither",
                  "nor", "nowhere", "cannot"}

NOM_SUFFIXES = ("ation", "tion", "sion", "ment", "ance", "ence", "al")
STATIC_NOUNS = {
    "station", "nation", "question", "section", "position", "condition",
    "situation", "relation", "relationship", "education", "vacation",
    "location", "attention", "emotion", "option", "tradition", "fiction",
    "reservation", "moment", "apartment", "department", "government",
    "document", "environment", "element", "experiment", "instrument",
    "supplement", "equipment", "animal", "hospital", "personal", "metal",
    "total", "capital", "social", "legal", "medical", "special", "natural",
}
DEVERBAL_OVERRIDES = {
    "decision", "argument", "disagreement", "explanation", "denial",
    "accusation", "conversation", "discussion", "reaction", "complaint",
    "refusal", "arrival", "betrayal", "apology", "response", "request",
    "confrontation", "interruption", "insult", "invitation", "suggestion",
    "criticism", "judgment", "judgement", "assumption", "expectation",
}

try:  # optional: WordNet gives much better coverage than overrides alone
    from nltk.corpus import wordnet as _wn
    _wn.synsets("test")
    _HAS_WN = True
except Exception:
    _wn = None
    _HAS_WN = False


def _stem_candidates(word: str) -> set[str]:
    """Possible verb stems of a nominalization by stripping each suffix and trying common endings (e.g. -ation -> -e/-ate)."""
    out: set[str] = set()
    for suf in NOM_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            b = word[: -len(suf)]
            out.update({b, b + "e", b + "ate", b + "t", b + "s", b + "se", b + "de"})
    return out


@lru_cache(maxsize=None)
def is_deverbal(word: str) -> bool:
    """True if the noun is derived from a verb: never for STATIC_NOUNS, always for DEVERBAL_OVERRIDES, otherwise via suffix + WordNet verb lookup (overrides only if WordNet is missing)."""
    w = word.lower()
    if w in STATIC_NOUNS:
        return False
    if w in DEVERBAL_OVERRIDES:
        return True
    if not w.endswith(NOM_SUFFIXES) or not _HAS_WN:
        return False  # conservative without WordNet: overrides only
    return any(_wn.synsets(c, pos="v") for c in _stem_candidates(w))


# --------------------------------------------------------------------------
class Featurizer:
    """Linguistic features over spaCy docs: H, dA, voice, nominalizations, and the invariants used by the QA gate."""
    def __init__(self, nlp=None, model: str = "en_core_web_sm"):
        # NER is disabled exactly as in the notebook (also ~2x faster on CPU).
        """Use the given spaCy pipeline or load `model` with NER disabled (as in the notebook)."""
        self.nlp = nlp if nlp is not None else spacy.load(model, disable=["ner"])

    # ---- H: POS-constrained epistemic hedging (Section 5 definition) -------------
    def hedge_hits(self, doc) -> list[tuple[int, int]]:
        """Token-index spans of hedges. len(hits) equals the notebook's hedge_count.
        A multiword hit that cannot be mapped to tokens gets (-1, -1) (still counted)."""
        hits: list[tuple[int, int]] = []
        for t in doc:
            lemma, pos = t.lemma_.lower(), t.pos_
            if ((pos == "VERB" and lemma in EPISTEMIC_VERBS)
                    or (pos == "AUX" and lemma in EPISTEMIC_MODALS)
                    or (pos == "ADV" and lemma in EPISTEMIC_ADVERBS)
                    or (pos == "NOUN" and lemma in EPISTEMIC_NOUNS)):
                hits.append((t.i, t.i + 1))
        text_lower = doc.text.lower()
        for rx in _MW_REGEX:
            for m in rx.finditer(text_lower):
                sp = doc.char_span(m.start(), m.end(), alignment_mode="expand")
                hits.append((sp.start, sp.end) if sp is not None else (-1, -1))
        return sorted(hits)

    @staticmethod
    def n_words(doc) -> int:
        """Token count excluding punctuation and whitespace (the denominator of H)."""
        return sum(1 for t in doc if not t.is_punct and not t.is_space)

    def hedging_density(self, doc) -> float:
        """H: hedges per 100 words; 0 for empty text."""
        n = self.n_words(doc)
        return 100.0 * len(self.hedge_hits(doc)) / n if n else 0.0

    # ---- dA: open agency asymmetry (Section 5 definition) -----------------------
    def agency_counts(self, doc, fix_pobj: bool | None = None) -> dict[str, int]:
        """Counts of narrator/external tokens as agent (subject, a0) or patient (a1) of a verb: self_a0, self_a1, ext_a0, ext_a1. `fix_pobj` overrides FIX_POBJ."""
        fix = FIX_POBJ if fix_pobj is None else fix_pobj
        c = {"self_a0": 0, "self_a1": 0, "ext_a0": 0, "ext_a1": 0}
        for t in doc:
            gov = t.head
            if fix and t.dep_ == "pobj" and gov.pos_ == "ADP":
                gov = gov.head
            if gov.pos_ != "VERB":
                continue
            dep = t.dep_
            is_self = t.lemma_.lower() in AUTHOR_LEMMAS
            is_ext = (not is_self and t.pos_ in {"NOUN", "PROPN", "PRON"}
                      and t.text.lower() not in NON_ENTITY_TOKENS)
            if dep == "nsubj" and "pass" not in t.head.dep_:
                if is_self:
                    c["self_a0"] += 1
                elif is_ext:
                    c["ext_a0"] += 1
            elif dep in ARG1_DEPS:
                if is_self:
                    c["self_a1"] += 1
                elif is_ext:
                    c["ext_a1"] += 1
        return c

    def delta_a(self, doc) -> float | None:
        """dA: narrator's share of agent roles minus the external share; None when either side has no roles (the notebook's NaN)."""
        c = self.agency_counts(doc)
        s_tot, e_tot = c["self_a0"] + c["self_a1"], c["ext_a0"] + c["ext_a1"]
        if s_tot == 0 or e_tot == 0:
            return None  # the notebook returns np.nan here
        return c["self_a0"] / s_tot - c["ext_a0"] / e_tot

    # ---- voice / nominalization / invariants ------------------------------------
    @staticmethod
    def voice_counts(doc) -> dict[str, int]:
        """n_pass (passive subjects) and n_agent (explicit by-agents)."""
        return {"n_pass": sum(t.dep_ == "nsubjpass" for t in doc),
                "n_agent": sum(t.dep_ == "agent" for t in doc)}

    @staticmethod
    def n_nominalizations(doc) -> int:
        """Number of nouns whose lemma is deverbal."""
        return sum(1 for t in doc if t.pos_ == "NOUN" and is_deverbal(t.lemma_))

    @staticmethod
    def n_negations(doc) -> int:
        """Number of negation tokens (dep 'neg' or in NEGATION_WORDS)."""
        return sum(1 for t in doc if t.dep_ == "neg" or t.lower_ in NEGATION_WORDS)

    @staticmethod
    def participants(doc) -> frozenset[str]:
        """Lemmas of proper nouns and known person nouns, used to detect added or removed people."""
        return frozenset(
            t.lemma_.lower() for t in doc
            if t.pos_ == "PROPN" or (t.pos_ == "NOUN" and t.lemma_.lower() in PERSON_NOUNS)
        )

    @staticmethod
    def content_nouns(doc, drop_nominal_like: bool = False) -> frozenset[str]:
        """Noun/proper-noun lemmas, excluding deverbal and hedge nouns. The dataset text is
        lowercased, so PROPN tagging is unreliable and this catches swapped objects/people.
        With drop_nominal_like=True (nominalization conditions) any noun with a
        nominalization suffix is also ignored, since those are allowed to change."""
        out = set()
        for t in doc:
            if t.pos_ not in {"NOUN", "PROPN"}:
                continue
            lem = t.lemma_.lower()
            if lem in EPISTEMIC_NOUNS or is_deverbal(lem):
                continue
            if drop_nominal_like and lem.endswith(NOM_SUFFIXES):
                continue
            out.add(lem)
        return frozenset(out)

    @staticmethod
    def numbers(doc) -> frozenset[str]:
        """Number-like tokens, used to detect changed quantities."""
        return frozenset(t.lower_ for t in doc if t.like_num)

    # ---- one-stop profile -----------------------------------------------------------
    def profile(self, doc) -> dict:
        """All features for a doc in one dict: counts, H, delta_a, agency, voice, nominalizations, negations."""
        n = self.n_words(doc)
        hits = self.hedge_hits(doc)
        p = {
            "n_words": n,
            "hedge_n": len(hits),
            "H": 100.0 * len(hits) / n if n else 0.0,
            "delta_a": self.delta_a(doc),
            "n_nom": self.n_nominalizations(doc),
            "n_neg": self.n_negations(doc),
        }
        p.update(self.agency_counts(doc))
        p.update(self.voice_counts(doc))
        return p
