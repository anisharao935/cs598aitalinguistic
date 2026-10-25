"""detect.py -- Stage 1: deterministic target detection (which sentences can a
given condition legitimately rewrite?)."""
from __future__ import annotations

from features import Featurizer, is_deverbal

CONDITIONS = [
    "dA_down", "dA_up",
    "pass_agentless", "active",
    "nom_plus", "nom_minus",
    "hedge_plus", "hedge_minus",
]
_OBJ = {"dobj", "obj"}


def _self_agent_transitive(fz, s, hits) -> bool:
    """Narrator is the subject of a transitive verb: 'I <verb> <obj>'."""
    return any(
        t.dep_ == "nsubj" and t.lower_ == "i" and t.head.pos_ == "VERB"
        and any(c.dep_ in _OBJ for c in t.head.children)
        for t in s
    )


def _self_patient(fz, s, hits) -> bool:
    """Narrator is in a patient/recipient role ('X did Y to me', 'I was Ved')."""
    return any(
        (t.lower_ in {"me", "myself"} and t.dep_ in (_OBJ | {"pobj"}))
        or (t.lower_ == "i" and t.dep_ == "nsubjpass")
        for t in s
    )


def _passive_with_agent(fz, s, hits) -> bool:
    """'X was Ved by Y' -- explicit by-agent, so no new agent has to be invented."""
    return any(
        t.dep_ == "nsubjpass" and any(c.dep_ == "agent" for c in t.head.children)
        for t in s
    )


def _finite_event_clause(s) -> bool:
    """True if the sentence root is a verb with its own nsubj, i.e. a finite event clause."""
    root = s.root
    return root.pos_ == "VERB" and any(c.dep_ == "nsubj" for c in root.children)


def _nom_plus(fz, s, hits) -> bool:
    """Eligible for nominalization insertion: any finite event clause."""
    return _finite_event_clause(s)


def _nom_minus(fz, s, hits) -> bool:
    """Eligible for nominalization removal: contains a deverbal noun."""
    return any(t.pos_ == "NOUN" and is_deverbal(t.lemma_) for t in s)


def _hedge_plus(fz, s, hits) -> bool:
    """Eligible for hedge insertion: a finite event clause that has no hedge yet."""
    already = any(s.start <= a < s.end for a, _ in hits)
    return _finite_event_clause(s) and not already


def _hedge_minus(fz, s, hits) -> bool:
    """Eligible for hedge removal: contains at least one hedge."""
    return any(s.start <= a < s.end for a, _ in hits)


_PRED = {
    "dA_down": _self_agent_transitive,
    "pass_agentless": _self_agent_transitive,
    "dA_up": _self_patient,
    "active": _passive_with_agent,
    "nom_plus": _nom_plus,
    "nom_minus": _nom_minus,
    "hedge_plus": _hedge_plus,
    "hedge_minus": _hedge_minus,
}


def eligible_sentences(fz: Featurizer, doc, cond: str,
                       min_words: int = 4, max_words: int = 45) -> list[int]:
    """Indices (into list(doc.sents)) of sentences eligible for `cond`."""
    hits = fz.hedge_hits(doc) if cond.startswith("hedge") else []
    out = []
    for i, s in enumerate(doc.sents):
        nw = sum(1 for t in s if not t.is_punct and not t.is_space)
        if nw < min_words or nw > max_words:
            continue
        if _PRED[cond](fz, s, hits):
            out.append(i)
    return out
