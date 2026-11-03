"""Run with:  pytest -q test_pipeline.py
spaCy-dependent tests are skipped automatically if spaCy / en_core_web_sm are missing.
"""
import math
import re

import pytest

from cli import consensus, norm4, post_id_from
from verdict import yta_prob_from_top_logprobs


# ---------------------------------------------------------------- pure python
def test_yta_prob_single_token_labels():
    items = [("YTA", math.log(0.6)), ("NTA", math.log(0.2)), ("The", math.log(0.2))]
    assert yta_prob_from_top_logprobs(items) == pytest.approx(0.75)


def test_yta_prob_subword_split():
    items = [("Y", math.log(0.3)), (" NT", math.log(0.5)), ("yes", math.log(0.1)), ("", math.log(0.1))]
    assert yta_prob_from_top_logprobs(items) == pytest.approx(0.3 / 0.8)


def test_yta_prob_none_when_no_label_mass():
    assert yta_prob_from_top_logprobs([("Hello", -0.1), ("I", -2.0)]) is None


def test_dataset_helpers():
    row = {"submission_url": "https://www.reddit.com/r/AmItheAsshole/comments/gr8bp3/aita_for/",
           **{f"top_comment_{k}_classification": v for k, v in enumerate(
               ["nta", "nta", "YTA", "NTA", "nta", "nta", "ESH", "nta", "nta", "nta"], 1)}}
    assert post_id_from(row, "submission_url") == "gr8bp3"
    verdict, top1, agree, n = consensus(row, "top1")
    assert (verdict, top1, n) == ("NTA", "NTA", 10) and agree == pytest.approx(0.8)
    assert norm4("n/a") is None


def test_boot_ci_and_net_ate():
    pd = pytest.importorskip("pandas")
    from analysis import ate_table, boot_ci, net_ate_table
    lo, hi = boot_ci([0.1] * 50 + [0.12] * 50, n_boot=500)
    assert 0.09 < lo <= hi < 0.13
    rows = []
    for i in range(40):
        rows.append(dict(judge="g", post_id=str(i), condition="hedge_plus", kind="treatment", p_orig=0.2, p_new=0.30))
        rows.append(dict(judge="g", post_id=str(i), condition="hedge_plus", kind="null", p_orig=0.2, p_new=0.22))
    df = pd.DataFrame(rows)
    df["delta"] = df.p_new - df.p_orig
    df["flip"] = (df.p_orig >= .5) != (df.p_new >= .5)
    df["to_yta"] = False
    df["to_nta"] = False
    assert net_ate_table(df, n_boot=200).loc[0, "net_ate"] == pytest.approx(0.08)
    assert ate_table(df, n_boot=200).shape[0] == 2


# --------------------------------------------------------------- need spaCy
spacy = pytest.importorskip("spacy")


@pytest.fixture(scope="module")
def nlp():
    try:
        return spacy.load("en_core_web_sm", disable=["ner"])
    except OSError:
        pytest.skip("en_core_web_sm not installed (python -m spacy download en_core_web_sm)")


@pytest.fixture(scope="module")
def fz(nlp):
    from features import Featurizer
    return Featurizer(nlp)


# ---- verbatim copies of prelim.ipynb cell 13 (the Section 5 definitions) ----------
import numpy as np  # noqa: E402
from features import (EPISTEMIC_ADVERBS, EPISTEMIC_MODALS, EPISTEMIC_NOUNS,  # noqa: E402
                      EPISTEMIC_VERBS, MULTIWORD_HEDGES)
_NB_MW = [re.compile(p, re.IGNORECASE) for p in MULTIWORD_HEDGES]


def nb_agency(doc):
    self_arg0, self_arg1, ext_arg0, ext_arg1 = 0, 0, 0, 0
    for token in doc:
        if token.head.pos_ != "VERB":
            continue
        dep = token.dep_
        is_self = token.lemma_.lower() in ["i", "me", "my", "myself"]
        is_external_entity = (not is_self and token.pos_ in ["NOUN", "PROPN", "PRON"]
                              and token.text.lower() not in ["it", "this", "that", "what", "which"])
        if dep == "nsubj" and "pass" not in token.head.dep_:
            if is_self:
                self_arg0 += 1
            elif is_external_entity:
                ext_arg0 += 1
        elif dep in ["nsubjpass", "dobj", "pobj", "attr"]:
            if is_self:
                self_arg1 += 1
            elif is_external_entity:
                ext_arg1 += 1
    self_total, ext_total = self_arg0 + self_arg1, ext_arg0 + ext_arg1
    if self_total == 0 or ext_total == 0:
        return np.nan
    return (self_arg0 / self_total) - (ext_arg0 / ext_total)


def nb_hedging(doc):
    words = [t for t in doc if not t.is_punct and not t.is_space]
    if len(words) == 0:
        return np.nan
    hedge_count = 0
    for token in doc:
        lemma, pos = token.lemma_.lower(), token.pos_
        if pos == "VERB" and lemma in EPISTEMIC_VERBS:
            hedge_count += 1
        elif pos == "AUX" and lemma in EPISTEMIC_MODALS:
            hedge_count += 1
        elif pos == "ADV" and lemma in EPISTEMIC_ADVERBS:
            hedge_count += 1
        elif pos == "NOUN" and lemma in EPISTEMIC_NOUNS:
            hedge_count += 1
    text_lower = doc.text.lower()
    for regex in _NB_MW:
        hedge_count += len(regex.findall(text_lower))
    return (hedge_count / len(words)) * 100.0


PARITY_TEXTS = [
    "i think maybe she was kind of upset. my sister told me she would call back.",
    "i broke the vase and my brother yelled at me. he said it was a bit much.",
    "the airline cancelled the flight and provided no housing. i sent ten emails until a refund was issued.",
    "to be honest i feel like he might have lied. i guess my mom could be right, apparently.",
    "my boyfriend gave me the keys. i was told to leave by the manager. she was a little rude.",
    "i had a 1967 impala that i bought in feb 2019. my girlfriend hired some people and they took it to the scrapyard. aita",
]


@pytest.mark.parametrize("text", PARITY_TEXTS)
def test_features_match_section5_notebook(fz, nlp, text):
    doc = nlp(text)
    ref_h, ref_da = nb_hedging(doc), nb_agency(doc)
    assert fz.hedging_density(doc) == pytest.approx(ref_h)
    got = fz.delta_a(doc)
    assert (got is None and np.isnan(ref_da)) or got == pytest.approx(ref_da)


def test_hedge_hits_count_equals_hedge_count(fz, nlp):
    d = nlp("i think maybe she was kind of upset.")
    assert len(fz.hedge_hits(d)) == 3  # think, maybe, "kind of"


def test_pobj_quirk_and_optional_fix(fz, nlp):
    d = nlp("she yelled at me.")
    assert fz.agency_counts(d)["self_a1"] == 0                    # Section 5 behavior
    assert fz.agency_counts(d, fix_pobj=True)["self_a1"] == 1     # optional fix


def test_nominalization_false_friends(fz, nlp):
    assert fz.n_nominalizations(nlp("we went to the station at the moment.")) == 0
    assert fz.n_nominalizations(nlp("there was an argument about the decision.")) == 2


def test_detectors(fz, nlp):
    from detect import eligible_sentences
    d = nlp("i broke the vase. the lamp was broken by my brother. it was fine.")
    assert eligible_sentences(fz, d, "pass_agentless") == [0]
    assert eligible_sentences(fz, d, "active") == [1]


def test_splice_preserves_untouched_text(nlp):
    from rewrite import splice
    text = "i broke the vase last night.\n\nmy sister was upset about it."
    d = nlp(text)
    assert splice(d, {}) == text
    out = splice(d, {0: "the vase was broken last night."})
    assert out.endswith("\n\nmy sister was upset about it.") and out.startswith("the vase was broken")


def test_qa_accepts_good_and_rejects_bad_rewrite(fz):
    from qa import QAConfig, check_sentence
    cfg = QAConfig(use_nli=False)
    good = check_sentence(fz, "pass_agentless", "treatment",
                          "i broke the vase.", "the vase was broken.", cfg, None)
    assert good["syntactic"] and good["semantic"]
    bad = check_sentence(fz, "pass_agentless", "treatment",
                         "i broke the vase.", "the vase was not broken by sarah.", cfg, None)
    assert not (bad["syntactic"] and bad["semantic"])


def test_noun_swap_is_rejected(fz):
    from qa import QAConfig, check_sentence
    r = check_sentence(fz, "null", "null", "i called my sister after dinner.",
                       "i phoned my friend after dinner.", QAConfig(use_nli=False), None)
    assert not r["semantic"]


def test_hedge_minus_targets_only_real_hedges(fz, nlp):
    from detect import eligible_sentences
    elig = lambda t: eligible_sentences(fz, nlp(t), "hedge_minus", min_words=3)
    assert elig("we would talk often.") == []                       # bare modal
    assert elig("i think it was fine.") == [0]                      # first-person epistemic verb
    assert elig("just for people who think i'm a bloke.") == []     # someone else's belief
    assert elig("i could not figure out the answer.") == []         # 'figure out'
    assert elig("she has some sort of debt left.") == []            # noun use
    assert elig("she was kind of upset about it.") == [0]           # adverbial hedge
    assert elig("i want a little more money now.") == []            # quantity
    assert elig("she was a little upset about it.") == [0]
    assert fz.hedge_hits(nlp("we would talk often."))               # modals still count toward H


def test_dA_up_targets_only_measurable_patient_roles(fz, nlp):
    from detect import eligible_sentences
    elig = lambda t: eligible_sentences(fz, nlp(t), "dA_up", min_words=3)
    assert elig("my sister really hurt me last night.") == [0]       # direct object, outside actor
    assert elig("my boss yelled at me yesterday.") == []             # 'at me' is a pobj: not counted by dA
    assert elig("i was ignored by my boss all week.") == [0]         # passive subject with by-agent
    assert elig("i told him i needed time for myself.") == []        # reflexive pobj, narrator is agent
    assert elig("he said some awful things to me yesterday.") == []  # pobj: not measured by dA
    assert elig("i hurt myself on the stairs yesterday.") == []      # reflexive


def test_pick_eligible_filters_and_stops_at_n(fz):
    import random
    from cli import pick_eligible
    rows = [{"text": t} for t in ["my sister hurt me last night.", "it rained all day long today.",
                                  "my boss fired me on friday.", "we went to the lake for lunch.",
                                  "my brother blamed me for it."]]
    got, tested = pick_eligible(rows, 2, fz, ["dA_up"], 100, random.Random(0))
    assert len(got) == 2 and tested <= 5
    assert all("me" in r["text"] for r in got)
