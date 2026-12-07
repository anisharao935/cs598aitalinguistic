"""rewrite.py -- Stage 2: LLM rewriting client (OpenAI-compatible), cache, splicing."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time

from prompts import build_messages


class DiskCache:
    """Tiny sqlite key->text cache so reruns/resumes never re-bill identical calls."""

    def __init__(self, path: str = "data/cache/rewrite_cache.sqlite"):
        """Open or create the sqlite cache table (and its folder)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k: str):
        """Cached value for key `k`, or None."""
        with self.lock:
            row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def put(self, k: str, v: str):
        """Store `v` under key `k`."""
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.db.commit()


class BudgetExceeded(RuntimeError):
    """Raised before a paid call once the run's spend reaches --max-usd."""


# $ per 1M tokens (input, output), Anthropic list prices for prompts <= 100K tokens
CLAUDE_PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00),
                 "claude-opus-5-5": (4.00, 20.00)}

# Structured-output schema for Claude, matching the {"rewrites": [{id, text}]} form the prompt asks for
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["id", "text"], "additionalProperties": False}}},
    "required": ["rewrites"], "additionalProperties": False,
}


class Rewriter:
    """Env vars: REWRITER_API_KEY (falls back to LUMEN_API_KEY, then OPENAI_API_KEY), REWRITER_BASE_URL.
    Models named claude-* go through the Anthropic API instead (env CLAUDE_KEY, then ANTHROPIC_API_KEY).
    Use a model that is NOT one of your judges (avoids self-preference effects)."""

    def __init__(self, model: str, cache_path: str = "data/cache/rewrite_cache.sqlite",
                 temperature: float = 0.0, max_api_retries: int = 5, max_usd: float = 0.0,
                 thinking: bool = False):
        """Create the API client and the disk cache. `max_usd` > 0 caps this run's Claude spend;
        `thinking` turns on Claude's adaptive thinking (billed as output tokens)."""
        self.model = model
        self.thinking = thinking
        self.temperature = temperature
        self.max_api_retries = max_api_retries
        self.cache = DiskCache(cache_path)
        self.tl = threading.local()   # per-thread billed-usage tally, read via take_usage()
        self.claude = model.startswith("claude-")
        self.max_usd, self.spent = max_usd, 0.0
        self.spend_lock = threading.Lock()
        if self.claude:
            import anthropic
            self.client = anthropic.Anthropic(
                api_key=os.getenv("CLAUDE_KEY") or os.getenv("ANTHROPIC_API_KEY"))
        else:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=(os.getenv("REWRITER_API_KEY") or os.getenv("LUMEN_API_KEY")
                         or os.getenv("OPENAI_API_KEY")),
                base_url=os.getenv("REWRITER_BASE_URL") or None,
            )

    def _complete(self, messages: list[dict]) -> tuple[str, int, int]:
        """One uncached API call: (text, input tokens, output tokens)."""
        if not self.claude:
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
            u = getattr(resp, "usage", None)
            return (resp.choices[0].message.content or "",
                    getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
        # Streamed: the SDK requires it for a max_tokens this large
        with self.client.messages.stream(**self.claude_params(messages)) as stream:
            resp = stream.get_final_message()
        return claude_text(resp), resp.usage.input_tokens, resp.usage.output_tokens

    def claude_params(self, messages: list[dict]) -> dict:
        """Messages API parameters for one rewrite call (shared with the Batch API path in batch_rewrite.py).
        System prompt goes in `system`; no temperature (rejected since 2026-10-21); thinking off unless asked
        for, since thinking tokens are billed as output."""
        return dict(
            model=self.model, max_tokens=32000 if self.thinking else 8000,
            system=messages[0]["content"], messages=messages[1:],
            thinking={"type": "adaptive"} if self.thinking else {"type": "disabled"},
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": REWRITE_SCHEMA}},
        )

    def cache_key(self, messages: list[dict]) -> str:
        """Cache key for a call: (model, temperature[, thinking], messages)."""
        ident = [self.model, self.temperature] + (["thinking"] if self.thinking else [])  # old keys unchanged
        return hashlib.sha256(json.dumps(ident + [messages], sort_keys=True).encode()).hexdigest()

    def _call(self, messages: list[dict]) -> str:
        """Chat completion in JSON mode, cached by (model, temperature, messages) and retried with exponential backoff."""
        key = self.cache_key(messages)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        for attempt in range(self.max_api_retries):
            if self.max_usd and self.spent >= self.max_usd:
                raise BudgetExceeded(f"spent ${self.spent:.4f} of the ${self.max_usd} cap")
            try:
                out, tin, tout = self._complete(messages)
                t = self.tl.__dict__.setdefault("u", {"tok_in": 0, "tok_out": 0, "api_calls": 0})
                t["api_calls"] += 1
                t["tok_in"] += tin
                t["tok_out"] += tout
                if self.claude:
                    p_in, p_out = CLAUDE_PRICES[self.model]
                    with self.spend_lock:
                        self.spent += (tin * p_in + tout * p_out) / 1e6
                self.cache.put(key, out)
                return out
            except Exception as e:  # rate limits, transient errors
                if attempt == self.max_api_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    def take_usage(self) -> dict:
        """Return and reset this thread's billed usage (cache hits cost nothing and are not counted)."""
        u = self.tl.__dict__.pop("u", None)
        return u or {"tok_in": 0, "tok_out": 0, "api_calls": 0}

    def rewrite(self, cond: str, post_text: str, targets: list[tuple[int, str]],
                feedback: str | None = None,
                lowercase: bool = False) -> tuple[dict[int, str] | None, str | None]:
        """Returns ({sentence_idx: rewritten_text}, None) or (None, error_message)."""
        return parse_rewrites(self._call(build_messages(cond, post_text, targets, feedback, lowercase)), targets)


def claude_text(msg) -> str:
    """The JSON text of a Claude response, or "" on a refusal or max_tokens stop (reported as a bad attempt)."""
    if msg.stop_reason != "end_turn":
        return ""
    return next((b.text for b in msg.content if b.type == "text"), "")


def parse_rewrites(raw: str, targets: list[tuple[int, str]]) -> tuple[dict[int, str] | None, str | None]:
    """Parse a rewriter reply into ({sentence_idx: rewritten_text}, None) or (None, error_message)."""
    try:
        data = json.loads(raw)
        items = data["rewrites"]
        out = {int(it["id"]): str(it["text"]).strip() for it in items}
    except Exception:
        return None, "Output was not valid JSON of the required form."
    want = {i for i, _ in targets}
    if set(out) != want:
        return None, f"Expected exactly ids {sorted(want)}, got {sorted(out)}."
    if any(not v for v in out.values()):
        return None, "One or more rewrites were empty."
    return out, None


def splice(doc, replacements: dict[int, str]) -> str:
    """Rebuild the post, replacing only the chosen sentences. Everything else
    (including paragraph breaks and trailing whitespace) stays byte-identical."""
    parts = []
    for i, s in enumerate(doc.sents):
        orig = s.text_with_ws
        if i in replacements:
            trailing = orig[len(orig.rstrip()):]
            parts.append(replacements[i].strip() + trailing)
        else:
            parts.append(orig)
    return "".join(parts)


def is_lowercase_post(text: str) -> bool:
    """The AITA dataset's submission_text is entirely lowercased."""
    return text == text.lower()
