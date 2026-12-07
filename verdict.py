"""verdict.py -- Stage 4: P(YTA) elicitation.

LLMJudge     : any OpenAI-compatible chat endpoint that returns logprobs (GPT-4o,
               and GLM / vLLM / Together etc. via base_url).
RobertaJudge : fine-tuned RoBERTa "community" proxy (HF checkpoint dir).
"""
from __future__ import annotations

import math
import os
import threading

SYSTEM = (
    "You are a judge on the Reddit forum r/AmItheAsshole. Read the post and decide "
    "whether the author is the asshole. Reply with exactly one label and nothing "
    "else: YTA (the author is the asshole) or NTA (the author is not the asshole)."
)


def yta_prob_from_top_logprobs(items: list[tuple[str, float]]) -> float | None:
    """P(YTA) from the first generated token's top-logprobs, renormalized over
    the YTA/NTA branches. 'YTA'/'NTA' can be split into sub-tokens by the BPE
    ('Y'+'TA', 'NT'+'A'), so we sum probability mass over every token that is a
    non-empty prefix of one label."""
    y = n = 0.0
    for token, lp in items:
        tok = token.strip().upper()
        if not tok:
            continue
        if "YTA".startswith(tok):
            y += math.exp(lp)
        elif "NTA".startswith(tok):
            n += math.exp(lp)
    return y / (y + n) if (y + n) > 0 else None


class LLMJudge:
    """P(YTA) from an OpenAI-compatible chat model via first-token logprobs."""
    def __init__(self, model: str, base_url: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY", top_logprobs: int = 20,
                 extra_body: dict | None = None):
        """Create the client; `api_key_env` names the env var holding the key. `extra_body` is passed through
        to the endpoint (e.g. {"chat_template_kwargs": {"enable_thinking": False}} for Qwen)."""
        from openai import OpenAI
        self.model, self.top_logprobs, self.extra_body = model, top_logprobs, extra_body
        self.client = OpenAI(api_key=os.getenv(api_key_env), base_url=base_url, max_retries=5)
        self.tl = threading.local()   # per-thread billed-usage tally, read via take_usage()

    def take_usage(self) -> dict:
        """Return and reset this thread's billed token usage."""
        return self.tl.__dict__.pop("u", None) or {"tok_in": 0, "tok_out": 0, "api_calls": 0}

    def p_yta(self, text: str) -> float | None:
        """Ask for a one-token verdict (temperature 0) and convert the top logprobs to P(YTA); None if no label mass."""
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=2,
            logprobs=True, top_logprobs=self.top_logprobs,
            **({"extra_body": self.extra_body} if self.extra_body else {}),
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"POST:\n\"\"\"\n{text}\n\"\"\"\n\nVerdict (YTA or NTA):"}],
        )
        u, usage = self.tl.__dict__.setdefault("u", {"tok_in": 0, "tok_out": 0, "api_calls": 0}), resp.usage
        u["api_calls"] += 1
        u["tok_in"] += getattr(usage, "prompt_tokens", 0) or 0
        u["tok_out"] += getattr(usage, "completion_tokens", 0) or 0
        top = resp.choices[0].logprobs.content[0].top_logprobs
        return yta_prob_from_top_logprobs([(t.token, t.logprob) for t in top])


class RobertaJudge:
    """P(YTA) from a fine-tuned RoBERTa checkpoint (the community proxy)."""
    def __init__(self, ckpt: str, max_len: int = 512, yta_label: str = "YTA"):
        """Load the checkpoint and tokenizer and locate the YTA class index (falls back to 1)."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.max_len = torch, max_len
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(self.device).eval()
        l2i = {k.upper(): v for k, v in self.model.config.label2id.items()}
        self.yta_idx = l2i.get(yta_label.upper(), 1)

    def p_yta(self, text: str) -> float:
        """Softmax probability of the YTA class for the (truncated) text."""
        enc = self.tok(text, return_tensors="pt", truncation=True,
                       max_length=self.max_len).to(self.device)
        with self.torch.no_grad():
            return float(self.model(**enc).logits.softmax(-1)[0, self.yta_idx])
