"""qa.py -- Stage 3: quality assurance for counterfactual rewrites.

Gate 1 (syntactic): the targeted feature moved in the intended direction (and for
        the null control, did not move at all). Off-target features must not move.
Gate 2 (semantic):  participants, numbers, negation counts unchanged; length ratio
        in range; optional NLI entailment in the *direction that is valid for the
        condition* (see NLI_DIRECTION).
Checks run per rewritten sentence on an isolated parse of the before/after pair,
then are aggregated to a post-level decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from features import Featurizer

# Which entailment directions must hold between ORIGINAL and REWRITE.
#   both: orig => new and new => orig       (pure paraphrase of the same content)
#   fwd : orig => new only                  (rewrite is allowed to be weaker)
#   bwd : new  => orig only                 (rewrite is allowed to be stronger)
# Bidirectional entailment is WRONG for conditions that deliberately remove or
# add information: agentless passives drop the agent, hedge insertion weakens
# the claim, hedge removal strengthens it.
NLI_DIRECTION = {
    "dA_down": "both", "dA_up": "both", "active": "both",
    "nom_plus": "both", "nom_minus": "both",
    "pass_agentless": "fwd", "hedge_plus": "fwd", "hedge_minus": "bwd",
}

_FEATS_VOICE_AGENCY_NOM = ("n_pass", "n_agent", "self_a0", "self_a1", "n_nom")


@dataclass
class QAConfig:
    """Thresholds for the QA gates (sentence pass fraction, length ratios, NLI cutoff and on/off)."""
    min_sentence_pass_frac: float = 0.8      # syntactic gate: share of sentences that must shift
    sent_len_ratio: tuple[float, float] = (0.5, 2.0)
    post_len_ratio: tuple[float, float] = (0.8, 1.25)
    nli_tau: float = 0.7
    use_nli: bool = True


@dataclass
class QAResult:
    """Post-level QA outcome: `ok`, a joined failure `reason` (fed back to the rewriter), and per-sentence `details`."""
    ok: bool
    reason: str = ""
    details: dict = field(default_factory=dict)


class NLIChecker:
    """Entailment probability from an MNLI model (lazy import; GPU if available)."""

    def __init__(self, model_name: str = "microsoft/deberta-large-mnli", device: str | None = None):
        """Load the MNLI model and tokenizer (GPU if available) and find the entailment label index."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.ent_idx = next(i for i, l in self.model.config.id2label.items()
                            if l.lower().startswith("entail"))

    def entail(self, premise: str, hypothesis: str) -> float:
        """Probability that `premise` entails `hypothesis`."""
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True).to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0]
        return float(probs[self.ent_idx])


# --------------------------------------------------------------------------
def _moved(cond: str, b: dict, a: dict) -> bool:
    """True if the condition's target feature changed in the required direction between profiles `b` (before) and `a` (after)."""
    if cond == "dA_down":
        return a["self_a0"] < b["self_a0"]
    if cond == "dA_up":
        return a["self_a0"] > b["self_a0"]
    if cond == "pass_agentless":
        return a["n_pass"] > b["n_pass"] and a["n_agent"] == 0
    if cond == "active":
        return a["n_pass"] < b["n_pass"] and a["n_agent"] < b["n_agent"]
    if cond == "nom_plus":
        return a["n_nom"] > b["n_nom"]
    if cond == "nom_minus":
        return a["n_nom"] < b["n_nom"]
    if cond == "hedge_plus":
        return a["hedge_n"] > b["hedge_n"]
    if cond == "hedge_minus":
        return a["hedge_n"] < b["hedge_n"]
    raise ValueError(cond)


def _off_target_ok(cond: str, b: dict, a: dict) -> bool:
    """Hedging conditions must not touch voice/agency/nominalization, and the
    voice/agency/nominalization conditions must not touch hedging. (Voice, agency
    and nominalization are inherently coupled to each other -- report the realized
    feature deltas rather than trying to force them apart.)"""
    if cond.startswith("hedge"):
        # Only voice and nominalization must stay put. Agency counts are NOT checked:
        # under the Section 5 dA definition, 'I think ...' adds the narrator as a subject,
        # so first-person hedges inevitably move self_a0 (the prompts steer away from
        # them, and realized_delta records any residual change).
        return all(a[k] == b[k] for k in ("n_pass", "n_agent", "n_nom"))
    return a["hedge_n"] == b["hedge_n"]


def _null_ok(b: dict, a: dict) -> bool:
    """True if a null rewrite left voice, agency, nominalization and hedge counts unchanged."""
    return all(a[k] == b[k] for k in _FEATS_VOICE_AGENCY_NOM + ("hedge_n",))


def check_sentence(fz: Featurizer, cond: str, kind: str, orig: str, new: str,
                   cfg: QAConfig, nli: NLIChecker | None) -> dict:
    """Returns {'syntactic': bool, 'semantic': bool, 'reasons': [...], 'before':..., 'after':...}."""
    d0, d1 = fz.nlp(orig), fz.nlp(new)
    b, a = fz.profile(d0), fz.profile(d1)
    reasons: list[str] = []

    # --- syntactic gate
    if kind == "null":
        syn = _null_ok(b, a)
        if not syn:
            reasons.append("rephrase changed syntax/hedging; it must keep voice, subjects, "
                           "nominalizations and hedges identical")
    else:
        syn = _moved(cond, b, a) and _off_target_ok(cond, b, a)
        if not _moved(cond, b, a):
            reasons.append(f"target feature for '{cond}' did not shift in the required direction")
        elif not _off_target_ok(cond, b, a):
            reasons.append("an unrelated grammatical feature also changed")

    # --- semantic gate
    sem = True
    if fz.participants(d0) != fz.participants(d1):
        sem = False; reasons.append("people/names/relations changed")
    drop_nom = cond.startswith("nom") and kind != "null"
    n0, n1 = fz.content_nouns(d0, drop_nom), fz.content_nouns(d1, drop_nom)
    if n0 != n1:
        sem = False
        reasons.append(f"nouns changed (added {sorted(n1 - n0)}, removed {sorted(n0 - n1)}); "
                       "keep every noun from the original")
    if fz.numbers(d0) != fz.numbers(d1):
        sem = False; reasons.append("numbers changed")
    if b["n_neg"] != a["n_neg"]:
        sem = False; reasons.append("negation changed")
    ratio = (a["n_words"] / b["n_words"]) if b["n_words"] else 0.0
    if not (cfg.sent_len_ratio[0] <= ratio <= cfg.sent_len_ratio[1]):
        sem = False; reasons.append(f"length ratio {ratio:.2f} out of range")

    nli_scores = {}
    if cfg.use_nli and nli is not None and sem:
        direction = "both" if kind == "null" else NLI_DIRECTION[cond]
        if direction in ("both", "fwd"):
            nli_scores["fwd"] = nli.entail(orig, new)
        if direction in ("both", "bwd"):
            nli_scores["bwd"] = nli.entail(new, orig)
        if any(v < cfg.nli_tau for v in nli_scores.values()):
            sem = False; reasons.append(f"entailment too low {nli_scores}")

    return {"syntactic": syn, "semantic": sem, "reasons": reasons,
            "before": b, "after": a, "nli": nli_scores, "len_ratio": ratio}


def qa_post(fz: Featurizer, cond: str, kind: str, orig_text: str, new_text: str,
            pairs: dict[int, tuple[str, str]], cfg: QAConfig,
            nli: NLIChecker | None) -> QAResult:
    """`pairs` maps sentence idx -> (original_sentence, rewritten_sentence)."""
    per = {i: check_sentence(fz, cond, kind, o, n, cfg, nli) for i, (o, n) in pairs.items()}
    n = len(per)
    syn_frac = sum(r["syntactic"] for r in per.values()) / n if n else 0.0

    reasons = []
    for i, r in per.items():
        if not r["semantic"]:
            reasons.append(f"sentence {i}: " + "; ".join(r["reasons"]))
    sem_ok = not reasons
    syn_ok = syn_frac >= (1.0 if kind == "null" else cfg.min_sentence_pass_frac)
    if not syn_ok:
        bad = [f"sentence {i}: " + "; ".join(r["reasons"]) for i, r in per.items() if not r["syntactic"]]
        reasons.extend(bad)

    # post-level length ratio
    lw0, lw1 = len(orig_text.split()), len(new_text.split())
    plr = lw1 / lw0 if lw0 else 0.0
    len_ok = cfg.post_len_ratio[0] <= plr <= cfg.post_len_ratio[1]
    if not len_ok:
        reasons.append(f"whole-post length ratio {plr:.2f} out of range")

    # realized post-level feature shift (for dose-response / mediation analysis)
    p0, p1 = fz.profile(fz.nlp(orig_text)), fz.profile(fz.nlp(new_text))
    realized = {k: (p1[k] - p0[k]) if (p0[k] is not None and p1[k] is not None) else None
                for k in ("H", "delta_a", "n_pass", "n_nom", "self_a0", "ext_a0")}

    return QAResult(
        ok=syn_ok and sem_ok and len_ok,
        reason=" | ".join(reasons),
        details={"syn_frac": syn_frac, "post_len_ratio": plr, "realized_delta": realized,
                 "per_sentence": {str(i): r for i, r in per.items()}},
    )
