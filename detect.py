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
_NON_ACTORS = {"i", "me", "my", "myself", "it", "this", "that", "what", "which", "who"}
_NON_TARGET_MODALS = {"would", "could"}
_DET_BEFORE_KIND = {"a", "an", "the", "some", "any", "this", "that", "what", "which", "every", "no", "same", "other", "one", "each"}


def _self_agent_transitive(fz, s, hits) -> bool:
    """Narrator is the subject of a transitive verb: 'I <verb> <obj>'."""
    return any(
        t.dep_ == "nsubj" and t.lower_ == "i" and t.head.pos_ == "VERB"
        and any(c.dep_ in _OBJ for c in t.head.children)
        for t in s
    )


def _self_patient(fz, s, hits) -> bool:
    """Narrator is a patient of an event with an explicit outside actor, in a role the
    Section 5 dA actually counts (self_a1: direct object or passive subject of a verb).
    Prepositional objects ("to me", "for myself"), indirect objects and reflexives are
    excluded: dA ignores them, so no rewrite of them can be measured as a shift."""
    for t in s:
        if t.head.pos_ != "VERB":
            continue
        if t.lower_ == "me" and t.dep_ in _OBJ:
            subj = [c for c in t.head.children if c.dep_ == "nsubj"]
            if subj and subj[0].lower_ not in _NON_ACTORS:
                return True
        elif t.lower_ == "i" and t.dep_ == "nsubjpass":
            if any(c.dep_ == "agent" for c in t.head.children):
                return True
    return False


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


def _removable_hedge(doc, a: int, b: int) -> bool:
    """Is the hedge span [a, b) a real, narrator-scoped epistemic hedge that can be deleted
    without changing the content? The Section 5 lexicon over-fires on non-epistemic uses
    ("figure out", "some sort of debt", "a little more money", "we would talk often", "people
    who think i'm a bloke"); the rewriter rightly leaves those, so a sentence whose only
    hits are such uses can never pass. They still count in H, they just aren't targets."""
    if a < 0:
        return False
    if b - a > 1:
        text = doc[a:b].text.lower()
        nxt = doc[b] if b < len(doc) else None
        if text in {"kind of", "sort of"}:
            return not a or doc[a - 1].lower_ not in _DET_BEFORE_KIND
        if text in {"a little", "a bit"}:
            return (nxt is not None and nxt.pos_ in {"ADJ", "ADV"}
                    and nxt.lower_ not in {"more", "less", "bit", "over"})
        return True
    t = doc[a]
    if t.pos_ == "AUX":
        return t.lemma_.lower() not in _NON_TARGET_MODALS
    if t.pos_ == "VERB":
        if any(c.dep_ == "prt" or (c.dep_ == "prep" and c.lower_ in {"about", "of", "over", "on"})
               for c in t.children):
            return False
        subj = [c for c in t.children if c.dep_ == "nsubj"]
        return not subj or subj[0].lower_ in {"i", "we"}
    return True


def _hedge_minus(fz, s, hits) -> bool:
    """Eligible for hedge removal: contains at least one removable (epistemic) hedge."""
    return any(s.start <= a < s.end and _removable_hedge(s.doc, a, b) for a, b in hits)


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
