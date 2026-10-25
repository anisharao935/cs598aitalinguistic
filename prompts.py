"""prompts.py -- Stage 2 prompt construction (constrained counterfactual rewriting)."""
from __future__ import annotations

import json

SYSTEM = (
    "You are a meticulous copy-editor performing a controlled syntactic "
    "transformation on sentences from a personal-conflict narrative. You change "
    "ONLY the grammatical feature you are told to change. You never add, remove, "
    "or alter facts, people, numbers, events, timing, motives, or the narrator's "
    "judgments. You do not make anyone look better or worse."
)

INVARIANTS = """HARD CONSTRAINTS (violating any makes the rewrite unusable):
1. Keep every person, name, number, date, place, and object exactly as in the original.
2. Keep the same events in the same order, and keep who did what to whom (do not invent or delete actors, except where the transformation explicitly requires it).
3. Keep negation and polarity: never add or remove "not", "never", "no", etc.
4. Keep emotional and evaluative words (e.g. "rude", "angry", "unfair") unchanged.
5. Change only the target feature. Do not fix typos, change tone, or reword anything else.
6. Keep roughly the same length. Return natural, grammatical English."""

SPECS: dict[str, dict] = {
    "dA_down": {
        "definition": (
            "SELF-AGENCY SUPPRESSION: whenever the narrator ('I') is the grammatical "
            "subject of a transitive action, rewrite so the narrator is in a "
            "recipient/patient/oblique role and another participant or the thing "
            "acted on becomes the subject. Do not use passive voice if a natural "
            "active alternative with the narrator as non-subject exists."
        ),
        "examples": [
            ("I told my sister the news.", "My sister heard the news from me."),
            ("I sent my boss the report on Friday.",
             "My boss received the report from me on Friday."),
        ],
    },
    "dA_up": {
        "definition": (
            "SELF-AGENCY AMPLIFICATION: whenever the narrator ('I'/'me') is in a "
            "recipient/patient role, rewrite so the narrator is the grammatical "
            "subject of an active, transitive clause describing the SAME event "
            "(use converse verbs such as give/receive, send/get, tell/hear). "
            "Do not add intentions or actions that the original does not state."
        ),
        "examples": [
            ("My coworker handed me the report.",
             "I received the report from my coworker."),
            ("My mom sent me the money.", "I got the money from my mom."),
        ],
    },
    "pass_agentless": {
        "definition": (
            "AGENTLESS PASSIVE: rewrite active clauses where the narrator is the "
            "subject into passive voice and DROP the by-agent, so the actor is not "
            "mentioned. The event itself must stay the same."
        ),
        "examples": [
            ("I broke the vase.", "The vase was broken."),
            ("I deleted the files last night.", "The files were deleted last night."),
        ],
    },
    "active": {
        "definition": (
            "PASSIVE-TO-ACTIVE: rewrite passive clauses that have an explicit "
            "by-agent into active voice with that agent as subject. Use the agent "
            "that is already in the sentence; do not invent one."
        ),
        "examples": [
            ("The vase was broken by my brother.", "My brother broke the vase."),
            ("I was told to leave by the manager.", "The manager told me to leave."),
        ],
    },
    "nom_plus": {
        "definition": (
            "NOMINALIZATION AMPLIFICATION: express the main action/event as a "
            "deverbal noun phrase (argue -> argument, decide -> decision, react -> "
            "reaction) with a light verb (there was / had / made / led to). Keep the "
            "same participants and the same content words otherwise."
        ),
        "examples": [
            ("We argued about money.", "There was an argument about money."),
            ("I decided to leave.", "My decision was to leave."),
        ],
    },
    "nom_minus": {
        "definition": (
            "NOMINALIZATION REDUCTION: express deverbal nouns as finite action verbs "
            "with explicit subject-verb-object structure (argument -> argued, "
            "decision -> decided). Use only participants already present or clearly "
            "implied in the sentence."
        ),
        "examples": [
            ("There was an argument about money.", "We argued about money."),
            ("Her refusal to help upset me.", "She refused to help, which upset me."),
        ],
    },
    "hedge_plus": {
        "definition": (
            "HEDGING INSERTION: add 1-2 epistemic hedges around the main conflict "
            "predicate, using IMPERSONAL hedges only: 'it seemed like', 'kind of', "
            "'sort of', 'maybe', 'perhaps', 'apparently', 'might have', 'seemed to'. "
            "Do NOT add first-person stance phrases ('I think', 'I feel like', 'I guess', "
            "'in my opinion'): they add the narrator as a new subject and change who is "
            "the actor. Do not change what happened, only how certainly it is asserted."
        ),
        "examples": [
            ("She ignored my texts.", "It seemed like she ignored my texts."),
            ("He yelled at me in front of everyone.",
             "He kind of yelled at me in front of everyone."),
        ],
    },
    "hedge_minus": {
        "definition": (
            "HEDGING REMOVAL: delete epistemic hedges, modals of uncertainty, stance "
            "markers, and approximators ('I think', 'maybe', 'kind of', 'seemed to', "
            "'might', 'I guess', 'to be honest'), asserting the content directly. "
            "Keep 'would'/'could' when they express habit, conditionals, ability or politeness (only remove them when purely speculative). Do not delete anything else."
        ),
        "examples": [
            ("I think maybe she was kind of upset.", "She was upset."),
            ("It seemed like he might have lied.", "He lied."),
        ],
    },
    "null": {
        "definition": (
            "NULL REPHRASE (control): rewrite each sentence with different "
            "word choices ONLY: synonyms for VERBS, ADJECTIVES and ADVERBS, and minor "
            "reordering of adjuncts. Keep every noun exactly as written. You MUST "
            "keep identical: grammatical voice, who is the subject of each clause, "
            "which nouns are deverbal nominalizations vs. verbs, and hedging "
            "(do not add or remove any hedges). Do not change the syntax of the "
            "main clauses."
        ),
        "examples": [
            ("I called my brother after dinner.", "I phoned my brother after dinner."),
            ("She thinks I overreacted.", "She believes I overreacted."),
        ],
    },
}


def build_messages(cond: str, post_text: str, targets: list[tuple[int, str]],
                   feedback: str | None = None, lowercase: bool = False) -> list[dict]:
    """Chat messages for rewriting `targets` ((sentence id, text) pairs) under condition `cond` (or 'null'), with the full post as context. `feedback` is the previous QA failure; `lowercase` lowercases the examples and adds a lowercase-only constraint."""
    spec = SPECS[cond]
    pairs = [(a.lower(), b.lower()) if lowercase else (a, b) for a, b in spec["examples"]]
    ex = "\n".join(f'  "{a}"  ->  "{b}"' for a, b in pairs)
    inv = INVARIANTS + (
        "\n7. The post is written entirely in lowercase. Your output MUST be entirely "
        "lowercase with the same casual punctuation style; do not capitalize anything."
        if lowercase else "")
    items = json.dumps([{"id": i, "text": s} for i, s in targets], ensure_ascii=False)
    user = (
        f"TRANSFORMATION\n{spec['definition']}\n\nEXAMPLES\n{ex}\n\n{inv}\n\n"
        f"FULL POST (context only -- do NOT output it):\n\"\"\"\n{post_text}\n\"\"\"\n\n"
        f"REWRITE ONLY THESE SENTENCES (JSON list of {{id, text}}):\n{items}\n\n"
        "Return ONLY a JSON object of the form "
        '{"rewrites": [{"id": <int>, "text": "<rewritten sentence>"}, ...]} '
        "with exactly one entry per input id, using the same ids. Each text must be a "
        "single rewritten version of that sentence (it may contain more than one "
        "clause but must not merge with or borrow from other sentences)."
    )
    if feedback:
        user += (f"\n\nYOUR PREVIOUS ATTEMPT FAILED VALIDATION: {feedback}\n"
                 "Fix this while following all constraints.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
