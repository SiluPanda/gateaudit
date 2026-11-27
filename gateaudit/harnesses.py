"""
Frozen context-engineering harnesses (C0-C3), Qwen3-8B-faithful chat templating, terminal
step/context enforcement, idempotent billed compaction events, step-aligned divergence tracking,
and P1 proxy separation diagnostics.

Four explicitly distinct harnesses sharing identical protected system/task prompts & decoding:
  - C0 (full_history):           Appends all turns verbatim; terminates cleanly on context overflow.
  - C1 (sliding_window):         Retains protected prefix + last K_w complete (assistant, tool) turns.
  - C2 (observation_masking):    Retains full assistant actions/thoughts; masks all tool outputs older
                                 than K_o turns with exact UTF-8 byte-count and line-count placeholders.
  - C3 (working_memory_compact): Triggers pinned LLM summarizer (receiving protected task context +
                                 bounded older turns) when prompt exceeds tau_c tokens, caching the step
                                 prompt & compaction_event_id idempotently and billing strict token/ms usage.
"""
from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
from dataclasses import asdict, dataclass, fields, replace
import functools
import hashlib
import itertools
import json
import math
import operator
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from gateaudit.certifier import _materialize_binary_matrix, exact_winner


class _TurnDispatchCancelled(Exception):
    """Internal control-flow signal raised when a turn deadline/gate closes right before summarizer dispatch."""


PINNED_QWEN3_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

PINNED_SYSTEM_PROMPT = (
    "You are an autonomous Python tool-use agent operating in an isolated AppWorld environment. "
    "Solve the task completely using available APIs without modifying unrelated user records."
)

PINNED_SUMMARIZER_PROMPT = (
    "Summarize the completed tool steps, discovered IDs, key state mutations, and open subgoals "
    "concisely and factually. Do not invent unobserved values."
)


def _validate_token_ids(raw_ids: Sequence[Any], context: str = "token_ids") -> Tuple[int, ...]:
    """
    Validate strict nonnegative integer token IDs (rejects bool, float, str, negative ints, None,
    dicts, and non-sequences).
    When given an exact `list`, atomically freezes via C-level `tuple(raw_ids)` FIRST so a
    concurrent slice replacement (`raw[:] = ...`) can never yield a torn hybrid tuple!
    """
    if isinstance(raw_ids, (str, bytes, bytearray)) or not isinstance(raw_ids, (list, tuple, _AbcSequence)):
        raise ValueError(f"{context} must be a sequence of nonnegative ints, got {type(raw_ids).__name__}.")
    seq = tuple(raw_ids) if type(raw_ids) is list else raw_ids
    out: List[int] = []
    for idx, x in enumerate(seq):
        if type(x) is not int or x < 0:
            raise ValueError(f"{context}[{idx}] must be nonnegative strict int, got {x!r} ({type(x).__name__}).")
        out.append(x)
    return tuple(out)


class ChatTemplateTokenizer(Protocol):
    tokenizer_id: str
    template_sha256: str
    is_mock: bool
    vocab_size: int

    def render_and_tokenize(
        self, messages: Sequence[Tuple[str, str]], enable_thinking: bool
    ) -> Tuple[str, Tuple[int, ...]]:
        ...

    def encode_text(self, text: str) -> Tuple[int, ...]:
        ...


import re


def _strip_historical_think(content: str) -> str:
    """Strip historical <think>...</think> reasoning block matching Qwen3 b968826 Jinja template."""
    return re.sub(r"^<think>.*?</think>\s*", "", content, count=1, flags=re.DOTALL)


def render_qwen3_chat_messages(messages: Sequence[Tuple[str, str]], enable_thinking: bool) -> str:
    """
    TEST-ONLY approximation of the Qwen3-8B (revision b968826) chat template:
      - Strips historical `<think>...</think>` blocks prior to `last_query_idx`, groups consecutive
        `"tool"` responses inside a `user` `<tool_response>` block, and emits TWO trailing newlines
        after `</think>` when `enable_thinking=False`.
      - Note: Production scored runs MUST use `HuggingFaceChatTokenizerAdapter` backed by the pinned
        model tokenizer's authoritative `apply_chat_template(...)` (which handles every reasoning and
        whitespace normalization corner case verbatim).
    """
    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be strict bool.")
    # Find last query (non-tool user) index matching Qwen3's last_query_index logic
    last_query_idx = -1
    for i, (role, _) in enumerate(messages):
        if role == "user":
            last_query_idx = i
    parts: List[str] = []
    idx = 0
    n = len(messages)
    while idx < n:
        role, content = messages[idx]
        if type(role) is not str or type(content) is not str:
            raise ValueError("Each message must be a (str role, str content) tuple.")
        if role == "tool":
            tool_blocks: List[str] = []
            while idx < n and messages[idx][0] == "tool":
                tool_blocks.append(f"<tool_response>\n{messages[idx][1]}\n</tool_response>")
                idx += 1
            parts.append("<|im_start|>user\n" + "\n".join(tool_blocks) + "<|im_end|>\n")
        elif role == "assistant":
            clean_c = _strip_historical_think(content) if idx < last_query_idx else content
            parts.append(f"<|im_start|>assistant\n{clean_c}<|im_end|>\n")
            idx += 1
        elif role in ("system", "user"):
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            idx += 1
        else:
            raise ValueError(f"Unsupported chat role {role!r}.")

    if enable_thinking:
        parts.append("<|im_start|>assistant\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


class MockTestTokenizer:
    """
    Explicit TEST-ONLY deterministic byte-exact tokenizer (preserves exact newlines & framing,
    unlike whitespace-splitting mocks). Never valid for production GPU token accounting.
    """

    def __init__(self, tokenizer_id: str = "mock_byte_qwen3_test_only") -> None:
        self.tokenizer_id = tokenizer_id
        self.template_sha256 = hashlib.sha256(b"qwen3_b968826_faithful_v1").hexdigest()
        self.is_mock = True
        self.vocab_size = 256

    def encode_text(self, text: str) -> Tuple[int, ...]:
        if type(text) is not str:
            raise ValueError(f"Expected str to tokenize, got {type(text).__name__}.")
        return tuple(int(b) for b in text.encode("utf-8"))

    def render_and_tokenize(
        self, messages: Sequence[Tuple[str, str]], enable_thinking: bool
    ) -> Tuple[str, Tuple[int, ...]]:
        rendered = render_qwen3_chat_messages(messages, enable_thinking)
        return rendered, self.encode_text(rendered)


class HuggingFaceChatTokenizerAdapter:
    """
    Production authoritative adapter wrapping a pinned HuggingFace tokenizer's
    `apply_chat_template(..., tokenize=True, add_generation_prompt=True, enable_thinking=...)`.
    Requires a pinned 40-hex git commit SHA revision by default (rejecting floating branches
    like 'main') and verifies a non-empty chat template exists on the tokenizer object.
    """

    def __init__(
        self,
        hf_tokenizer: Any,
        model_id: str,
        revision: str,
        *,
        allow_unpinned_revision: bool = False,
        vocab_size: Optional[int] = None,
    ) -> None:
        if type(model_id) is not str or not model_id or type(revision) is not str or not revision:
            raise ValueError("model_id and revision must be non-empty strict str.")
        if type(allow_unpinned_revision) is not bool:
            raise ValueError("allow_unpinned_revision must be strict bool.")
        if not allow_unpinned_revision:
            if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
                raise ValueError(
                    f"HuggingFaceChatTokenizerAdapter requires a pinned 40-hex commit SHA revision "
                    f"(got {revision!r}); floating refs like 'main' are rejected for scored runs."
                )
        tpl = getattr(hf_tokenizer, "chat_template", None)
        if not isinstance(tpl, str) or not tpl.strip():
            raise ValueError("hf_tokenizer must expose a non-empty string `chat_template`.")
        if vocab_size is not None:
            if type(vocab_size) is not int or vocab_size < 1:
                raise ValueError(f"vocab_size must be positive strict int, got {vocab_size!r}.")
            eff_vocab = vocab_size
        else:
            cand_sizes = []
            try:
                cand_sizes.append(int(len(hf_tokenizer)))
            except Exception:
                pass
            raw_vs = getattr(hf_tokenizer, "vocab_size", None)
            if type(raw_vs) is int and raw_vs > 0:
                cand_sizes.append(raw_vs)
            eff_vocab = max(cand_sizes) if cand_sizes else 0
            if eff_vocab < 1:
                raise ValueError("hf_tokenizer must expose a positive integer vocabulary size (len or vocab_size).")
        self._tok = hf_tokenizer
        self._frozen_template = tpl
        self.model_id = model_id
        self.revision = revision
        self.tokenizer_id = f"{model_id}@{revision}"
        self.template_sha256 = hashlib.sha256(tpl.encode("utf-8")).hexdigest()
        self.is_mock = False
        self.vocab_size = eff_vocab

    def _verify_chat_template_unmutated(self) -> None:
        cur_tpl = getattr(self._tok, "chat_template", None)
        if not isinstance(cur_tpl, str) or hashlib.sha256(cur_tpl.encode("utf-8")).hexdigest() != self.template_sha256:
            raise RuntimeError(
                "hf_tokenizer.chat_template was mutated after HuggingFaceChatTokenizerAdapter initialization."
            )

    def encode_text(self, text: str) -> Tuple[int, ...]:
        if type(text) is not str:
            raise ValueError(f"Expected str to tokenize, got {type(text).__name__}.")
        ids = self._tok.encode(text, add_special_tokens=False)
        return _validate_token_ids(ids, "hf_encode")

    def render_and_tokenize(
        self, messages: Sequence[Tuple[str, str]], enable_thinking: bool
    ) -> Tuple[str, Tuple[int, ...]]:
        if type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be strict bool.")
        self._verify_chat_template_unmutated()
        hf_msgs = [{"role": r, "content": c} for r, c in messages]
        rendered = self._tok.apply_chat_template(
            hf_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            chat_template=self._frozen_template,
        )
        # Re-verify template integrity BETWEEN the text and token-ID renders!
        self._verify_chat_template_unmutated()
        raw_ids = self._tok.apply_chat_template(
            hf_msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_dict=False,
            chat_template=self._frozen_template,
        )
        # Re-verify template integrity AFTER both renders!
        self._verify_chat_template_unmutated()
        if type(rendered) is not str:
            raise ValueError(f"HF apply_chat_template(tokenize=False) must return str, got {type(rendered).__name__}.")
        if isinstance(raw_ids, Mapping) and "input_ids" in raw_ids:
            raw_ids = raw_ids["input_ids"]
        return rendered, _validate_token_ids(raw_ids, "hf_chat_template")


@dataclass(frozen=True)
class TurnRecord:
    step_index: int
    assistant_text: str
    tool_output: str


@dataclass(frozen=True)
class SummarizerOutput:
    summary_text: str
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float
    is_mock: bool = False
    completion_token_ids: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        # Canonicalize and validate completion_token_ids FIRST, accepting ONLY exact tuple/list
        # (never arbitrary custom iterables whose `__iter__` could mutate fields mid-validation!).
        raw_cids = self.completion_token_ids
        if raw_cids is not None:
            t_raw = type(raw_cids)
            if t_raw is not tuple and t_raw is not list:
                raise ValueError(
                    f"completion_token_ids must be exact tuple, list, or None, got {type.__getattribute__(t_raw, '__name__')}."
                )
            c_ids = _validate_token_ids(raw_cids, "completion_token_ids")
            object.__setattr__(self, "completion_token_ids", c_ids)
        else:
            c_ids = None
        if type(self.summary_text) is not str:
            raise ValueError("summary_text must be strict str.")
        if type(self.prompt_tokens) is not int or self.prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be nonnegative strict int, got {self.prompt_tokens!r}.")
        if type(self.completion_tokens) is not int or self.completion_tokens < 0:
            raise ValueError(f"completion_tokens must be nonnegative strict int, got {self.completion_tokens!r}.")
        t_wms = type(self.wall_ms)
        if (
            (t_wms is not int and t_wms is not float)
            or not math.isfinite(float(self.wall_ms))
            or float(self.wall_ms) < 0.0
        ):
            raise ValueError(f"wall_ms must be finite nonnegative strict int/float, got {self.wall_ms!r}.")
        object.__setattr__(self, "wall_ms", float(self.wall_ms))
        if type(self.is_mock) is not bool:
            raise ValueError(f"is_mock must be strict bool, got {self.is_mock!r}.")
        if c_ids is not None and len(c_ids) != self.completion_tokens:
            raise ValueError(
                f"len(completion_token_ids)={len(c_ids)} != completion_tokens={self.completion_tokens}."
            )


# Summarizer receives (summarizer_system_prompt, protected_task_instruction, turns_to_compact)
SummarizerFn = Callable[[str, str, Tuple[TurnRecord, ...]], SummarizerOutput]


@dataclass(frozen=True)
class HarnessConfig:
    name: str
    strategy: str  # "full_history" | "sliding_window" | "observation_masking" | "working_memory"
    max_steps: int = 40
    max_context_tokens: int = 32768
    max_generation_tokens: int = 1024
    window_turns: int = 10  # K_w for C1
    mask_keep_recent: int = 4  # K_o for C2
    compaction_trigger_tokens: int = 8192  # tau_c for C3
    compaction_keep_recent: int = 4  # K_keep for C3
    max_summarizer_input_tokens: int = 16384
    enable_thinking: bool = True
    temperature: float = 0.0
    top_p: float = 1.0
    decode_seed: int = 42
    system_prompt: str = PINNED_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise ValueError("Harness name must be non-empty strict str.")
        if self.strategy not in ("full_history", "sliding_window", "observation_masking", "working_memory"):
            raise ValueError(f"Unknown strategy {self.strategy!r}.")
        for fname in (
            "max_steps",
            "max_context_tokens",
            "max_generation_tokens",
            "window_turns",
            "mask_keep_recent",
            "compaction_trigger_tokens",
            "compaction_keep_recent",
            "max_summarizer_input_tokens",
            "decode_seed",
        ):
            val = getattr(self, fname)
            if type(val) is not int or val < 1:
                raise ValueError(f"{fname} must be positive strict int, got {val!r}.")
        if self.max_generation_tokens >= self.max_context_tokens:
            raise ValueError("max_generation_tokens must be strictly less than max_context_tokens.")
        if type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking must be strict bool.")
        if type(self.system_prompt) is not str or not self.system_prompt:
            raise ValueError("system_prompt must be non-empty strict str.")
        if (
            type(self.temperature) is bool
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0.0
        ):
            raise ValueError("temperature must be finite nonnegative number.")
        if (
            type(self.top_p) is bool
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not (0.0 < self.top_p <= 1.0)
        ):
            raise ValueError("top_p must lie in (0, 1].")
        if self.strategy == "working_memory" and self.compaction_trigger_tokens >= self.admissible_prompt_tokens:
            raise ValueError(
                f"compaction_trigger_tokens ({self.compaction_trigger_tokens}) must be < "
                f"admissible_prompt_tokens ({self.admissible_prompt_tokens})."
            )

    @property
    def admissible_prompt_tokens(self) -> int:
        return self.max_context_tokens - self.max_generation_tokens


def make_default_full_harnesses(max_steps: int = 40) -> Tuple[HarnessConfig, ...]:
    """Return the 4 frozen full-mode harnesses (C0-C3) with identical protected prompt & decoding."""
    return (
        HarnessConfig(name="C0_full_history", strategy="full_history", max_steps=max_steps, enable_thinking=True),
        HarnessConfig(name="C1_sliding_window", strategy="sliding_window", max_steps=max_steps, window_turns=10, enable_thinking=True),
        HarnessConfig(name="C2_observation_masking", strategy="observation_masking", max_steps=max_steps, mask_keep_recent=4, enable_thinking=True),
        HarnessConfig(name="C3_working_memory", strategy="working_memory", max_steps=max_steps, compaction_trigger_tokens=8192, compaction_keep_recent=4, enable_thinking=True),
    )


def make_default_p1_harnesses(max_steps: int = 12) -> Tuple[HarnessConfig, ...]:
    """Return P1 fast non-thinking dry-run harnesses on the same Qwen3-8B model weights."""
    return tuple(
        HarnessConfig(
            name=h.name,
            strategy=h.strategy,
            max_steps=max_steps,
            max_context_tokens=h.max_context_tokens,
            max_generation_tokens=h.max_generation_tokens,
            window_turns=h.window_turns,
            mask_keep_recent=h.mask_keep_recent,
            compaction_trigger_tokens=h.compaction_trigger_tokens,
            compaction_keep_recent=h.compaction_keep_recent,
            max_summarizer_input_tokens=h.max_summarizer_input_tokens,
            enable_thinking=False,
            temperature=0.0,
            top_p=1.0,
            decode_seed=h.decode_seed,
            system_prompt=h.system_prompt,
        )
        for h in make_default_full_harnesses(max_steps=max_steps)
    )


def compute_harness_roster_sha256(harnesses: Sequence[HarnessConfig]) -> str:
    """Compute a deterministic 64-hex SHA-256 commitment over an ordered roster of frozen HarnessConfigs."""
    snap = tuple(harnesses)
    if len(snap) < 2 or any(type(h) is not HarnessConfig for h in snap):
        raise ValueError("harnesses must be a sequence of >= 2 exact HarnessConfig instances.")
    payload = json.dumps([asdict(h) for h in snap], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProxyPolicyConfig:
    primary_model: str = "Qwen/Qwen3-8B"
    primary_enable_thinking: bool = False
    primary_max_steps: int = 12
    fallback_model: str = "Qwen/Qwen3-4B"
    fallback_enable_thinking: bool = True
    fallback_max_steps: int = 20
    max_all_agree_frac: float = 0.85
    max_disagreement_error_rate: float = 0.50
    require_unique_full_winner: bool = False

    def __post_init__(self) -> None:
        for sname in ("primary_model", "fallback_model"):
            v = getattr(self, sname)
            if type(v) is not str or not v:
                raise ValueError(f"{sname} must be non-empty strict str.")
        for bname in ("primary_enable_thinking", "fallback_enable_thinking", "require_unique_full_winner"):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f"{bname} must be strict bool.")
        for iname in ("primary_max_steps", "fallback_max_steps"):
            v = getattr(self, iname)
            if type(v) is not int or v < 1:
                raise ValueError(f"{iname} must be positive strict int, got {v!r}.")
        for fname in ("max_all_agree_frac", "max_disagreement_error_rate"):
            v = getattr(self, fname)
            if type(v) is bool or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"{fname} must be finite number in [0, 1], got {v!r}.")


@dataclass(frozen=True)
class CompactionEvent:
    event_id: str
    step_index: int
    compacted_turn_indices: Tuple[int, ...]
    prompt_tokens: int
    completion_tokens: int
    wall_ms: float
    is_mock: bool
    observed_wall_ms: float = 0.0
    reported_wall_ms: float = 0.0
    completion_token_hash: Optional[str] = None


@dataclass(frozen=True)
class RenderedPrompt:
    step_index: int
    tokenizer_id: str
    template_sha256: str
    is_mock_tokenizer: bool
    messages: Tuple[Tuple[str, str], ...]
    rendered_text: str
    token_ids: Tuple[int, ...]
    token_count: int
    admissible_prompt_tokens: int
    is_terminal: bool
    terminal_reason: Optional[str]  # None | "step_limit_reached" | "context_overflow" | "compaction_overflow"
    intervention_active: bool
    compaction_event: Optional[CompactionEvent]
    summarizer_overflow_input_tokens: Optional[int] = None

    @property
    def context_overflow(self) -> bool:
        return self.terminal_reason in ("context_overflow", "compaction_overflow")


def _mask_observation(step_index: int, output: str) -> str:
    raw = output.encode("utf-8")
    n_bytes = len(raw)
    lines = output.count("\n") + (1 if output else 0)
    sha8 = hashlib.sha256(raw).hexdigest()[:8]
    return f"[OBSERVATION_MASKED step={step_index} bytes={n_bytes} lines={lines} sha8={sha8}]"


def format_summarizer_messages(
    sys_prompt: str, task_instruction: str, turns: Sequence[TurnRecord]
) -> Tuple[Tuple[str, str], ...]:
    """Canonical chat message framing for C3 working-memory summarizer requests."""
    msgs: List[Tuple[str, str]] = [
        ("system", sys_prompt),
        ("user", f"Task instruction:\n{task_instruction}"),
    ]
    for tr in turns:
        msgs.append(("assistant", tr.assistant_text))
        msgs.append(("tool", tr.tool_output))
    msgs.append(("user", "Produce a concise factual working-memory summary of the steps above."))
    return tuple(msgs)


def make_mock_test_summarizer(tokenizer: ChatTemplateTokenizer) -> SummarizerFn:
    """Explicit TEST-ONLY deterministic mock summarizer billing the EXACT rendered chat request tokens."""

    def _summarize(sys_prompt: str, task_instruction: str, turns: Tuple[TurnRecord, ...]) -> SummarizerOutput:
        t0 = time.perf_counter()
        summ_msgs = format_summarizer_messages(sys_prompt, task_instruction, turns)
        rendered_txt, raw_rendered_ids = tokenizer.render_and_tokenize(summ_msgs, enable_thinking=False)
        if type(rendered_txt) is not str:
            raise ValueError("Tokenizer render_and_tokenize must return str rendered text.")
        rendered_ids = _validate_token_ids(raw_rendered_ids, "summarizer_rendered_token_ids")
        if getattr(tokenizer, "is_mock", True) is not False:
            expected_rendered = render_qwen3_chat_messages(summ_msgs, enable_thinking=False)
            if rendered_txt != expected_rendered:
                raise ValueError(
                    "Mock summarizer received rendered chat text that drifted from canonical Qwen3 chat framing."
                )
            expected_ids = _validate_token_ids(
                tokenizer.encode_text(expected_rendered), "summarizer_expected_token_ids"
            )
            if rendered_ids != expected_ids:
                raise ValueError(
                    "Mock summarizer received rendered token_ids that drifted from canonical encoded chat prompt."
                )
        parts = [f"s{t.step_index}:{t.assistant_text[:32]}->{t.tool_output[:32]}" for t in turns]
        summary = "[WORKING_MEMORY_SUMMARY]\n" + "\n".join(parts)
        p_toks = len(rendered_ids)
        c_ids = tokenizer.encode_text(summary)
        return SummarizerOutput(
            summary_text=summary,
            prompt_tokens=p_toks,
            completion_tokens=len(c_ids),
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            is_mock=True,
            completion_token_ids=c_ids,
        )

    return _summarize


class HarnessContextBuilder:
    """
    Stateful per-episode prompt builder enforcing terminal contracts, idempotent step caching,
    compression-preserving C2 masking, and strictly bounded/validated C3 compaction billing.
    """

    def __init__(
        self,
        config: HarnessConfig,
        task_id: str,
        task_instruction: str,
        tokenizer: ChatTemplateTokenizer,
        summarizer: Optional[SummarizerFn] = None,
    ) -> None:
        if not isinstance(config, HarnessConfig):
            raise ValueError("config must be HarnessConfig.")
        if type(task_id) is not str or not task_id:
            raise ValueError("task_id must be non-empty strict str.")
        if type(task_instruction) is not str or not task_instruction:
            raise ValueError("task_instruction must be non-empty strict str.")
        self.config = config
        self.task_id = task_id
        self.task_instruction = task_instruction
        self.tokenizer = tokenizer
        if config.strategy == "working_memory" and (summarizer is None or not callable(summarizer)):
            raise ValueError(
                "working_memory strategy requires an explicit callable summarizer "
                "(use make_mock_test_summarizer in tests)."
            )
        if summarizer is not None and not callable(summarizer):
            raise ValueError(f"summarizer must be None or callable, got {type(summarizer).__name__}.")
        self.summarizer = summarizer

        self._turns: List[TurnRecord] = []
        self._compacted_count: int = 0
        self._summary_text: Optional[str] = None
        self._terminated: bool = False
        self._terminal_reason: Optional[str] = None
        # Idempotent cache for the currently prepared step (prevents repeated-read ledger drift!)
        self._cached_step_prompt: Optional[RenderedPrompt] = None

        self.first_intervention_step: Optional[int] = None
        self.compaction_events: List[CompactionEvent] = []
        self._summ_lock = threading.Lock()
        self.total_summarizer_calls: int = 0
        self.total_summarizer_calls_issued: int = 0
        self.total_summarizer_calls_completed: int = 0
        self.total_summarizer_calls_failed: int = 0
        self.has_unknown_summarizer_usage: bool = False
        self.total_summarizer_min_sent_prompt_tokens: int = 0
        self.total_summarizer_prompt_tokens: Optional[int] = 0
        self.total_summarizer_completion_tokens: Optional[int] = 0
        self.completed_summarizer_prompt_tokens: int = 0
        self.completed_summarizer_completion_tokens: int = 0
        self.total_summarizer_wall_ms: float = 0.0
        self.total_summarizer_observed_wall_ms: float = 0.0
        self.total_summarizer_reported_wall_ms: float = 0.0
        self._active_summarizer_started_ts: Optional[float] = None
        self._in_flight_sum_entries: List[Tuple[int, List[float]]] = []
        self._dispatch_gate: Optional[Tuple[Any, ...]] = None

    def summarizer_usage_snapshot(self, *, include_compaction_events: bool = False) -> Dict[str, Any]:
        """Thread-safe single-cutoff snapshot of summarizer call accounting and compaction events."""
        with self._summ_lock:
            pending = list(self._in_flight_sum_entries)
            pending_cnt = len(pending)
            pending_min_sent = sum(ent[0] for ent in pending)
            now_ts = time.perf_counter()
            pending_ms = sum((now_ts - ent[1][0]) * 1000.0 for ent in pending if ent[1])
            issued = self.total_summarizer_calls_issued + pending_cnt
            completed = self.total_summarizer_calls_completed
            failed = self.total_summarizer_calls_failed
            outstanding = max(0, issued - completed - failed)
            in_flight_ms = pending_ms + (
                (now_ts - self._active_summarizer_started_ts) * 1000.0
                if self._active_summarizer_started_ts is not None
                else 0.0
            )
            unknown = self.has_unknown_summarizer_usage or (outstanding > 0)
            out: Dict[str, Any] = {
                "calls": issued,
                "issued": issued,
                "completed": completed,
                "failed": failed,
                "outstanding": outstanding,
                "has_unknown_usage": unknown,
                "min_sent_prompt_tokens": self.total_summarizer_min_sent_prompt_tokens + pending_min_sent,
                "prompt_tokens": None if unknown else self.total_summarizer_prompt_tokens,
                "completion_tokens": None if unknown else self.total_summarizer_completion_tokens,
                "completed_prompt_tokens": self.completed_summarizer_prompt_tokens,
                "completed_completion_tokens": self.completed_summarizer_completion_tokens,
                "wall_ms": self.total_summarizer_wall_ms + in_flight_ms,
                "observed_wall_ms": self.total_summarizer_observed_wall_ms + in_flight_ms,
                "reported_wall_ms": self.total_summarizer_reported_wall_ms,
                "compaction_events_count": len(self.compaction_events),
            }
            if include_compaction_events:
                out["compaction_events"] = tuple(self.compaction_events)
            return out

    def record_turn(self, step_index: int, assistant_text: str, tool_output: str) -> None:
        if self._terminated:
            raise RuntimeError(
                f"Cannot record turn {step_index} on terminated episode (reason={self._terminal_reason!r})."
            )
        if step_index > self.config.max_steps:
            raise RuntimeError(f"step_index={step_index} exceeds max_steps={self.config.max_steps}.")
        if type(step_index) is not int or step_index != len(self._turns) + 1:
            raise ValueError(f"Expected sequential step_index={len(self._turns) + 1}, got {step_index!r}.")
        if type(assistant_text) is not str or type(tool_output) is not str:
            raise ValueError("assistant_text and tool_output must be strict str.")
        # Require that the current step was admissible (not overflow) if already prepared
        if self._cached_step_prompt is not None and self._cached_step_prompt.step_index == step_index:
            if self._cached_step_prompt.is_terminal:
                raise RuntimeError(
                    f"Cannot record turn {step_index}: prepared prompt is terminal ({self._cached_step_prompt.terminal_reason})."
                )
        self._turns.append(TurnRecord(step_index=step_index, assistant_text=assistant_text, tool_output=tool_output))
        self._cached_step_prompt = None

    def _protected_prefix(self) -> List[Tuple[str, str]]:
        return [
            ("system", self.config.system_prompt),
            ("user", self.task_instruction),
        ]

    def _build_raw_messages(self, turns: Sequence[TurnRecord], summary_text: Optional[str] = None) -> List[Tuple[str, str]]:
        msgs = self._protected_prefix()
        if summary_text is not None:
            msgs.append(("user", summary_text))
        for t in turns:
            msgs.append(("assistant", t.assistant_text))
            msgs.append(("tool", t.tool_output))
        return msgs

    def _render_strict(self, msgs: Sequence[Tuple[str, str]]) -> Tuple[str, Tuple[int, ...]]:
        rendered, raw_ids = self.tokenizer.render_and_tokenize(msgs, self.config.enable_thinking)
        if type(rendered) is not str:
            raise ValueError("Tokenizer render_and_tokenize must return str rendered text.")
        return rendered, _validate_token_ids(raw_ids, "rendered_token_ids")

    def build_next_prompt(self) -> RenderedPrompt:
        """
        Prepare (idempotently) the exact prompt for step `len(turns) + 1`.
        Repeated calls at the same step return the exact cached RenderedPrompt and CompactionEvent!
        """
        step_index = len(self._turns) + 1
        if self._cached_step_prompt is not None and self._cached_step_prompt.step_index == step_index:
            return self._cached_step_prompt

        admissible = self.config.admissible_prompt_tokens
        if step_index > self.config.max_steps:
            self._terminated = True
            self._terminal_reason = "step_limit_reached"
            rp = RenderedPrompt(
                step_index=step_index,
                tokenizer_id=self.tokenizer.tokenizer_id,
                template_sha256=self.tokenizer.template_sha256,
                is_mock_tokenizer=bool(self.tokenizer.is_mock),
                messages=(),
                rendered_text="",
                token_ids=(),
                token_count=0,
                admissible_prompt_tokens=admissible,
                is_terminal=True,
                terminal_reason="step_limit_reached",
                intervention_active=self.first_intervention_step is not None,
                compaction_event=None,
            )
            self._cached_step_prompt = rp
            return rp

        strat = self.config.strategy
        intervention_active = False
        comp_event: Optional[CompactionEvent] = None

        if strat == "full_history":
            msgs = self._build_raw_messages(self._turns)
        elif strat == "sliding_window":
            if len(self._turns) > self.config.window_turns:
                kept = self._turns[-self.config.window_turns :]
                intervention_active = True
            else:
                kept = self._turns
            msgs = self._build_raw_messages(kept)
        elif strat == "observation_masking":
            msgs = self._build_raw_messages(self._turns)
            cutoff = len(self._turns) - self.config.mask_keep_recent
            if cutoff > 0:
                # Frozen C2 spec (docs/paper_spec_decaudit.md §4.2): unconditionally mask all
                # tool outputs older than K_o recent turns with exact UTF-8 byte/line-count placeholders.
                prefix_offset = len(self._protected_prefix())
                for idx in range(cutoff):
                    t = self._turns[idx]
                    tool_msg_pos = prefix_offset + 2 * idx + 1
                    msgs[tool_msg_pos] = ("tool", _mask_observation(t.step_index, t.tool_output))
                intervention_active = True
        elif strat == "working_memory":
            assert self.summarizer is not None
            active_turns = self._turns[self._compacted_count :]
            msgs = self._build_raw_messages(active_turns, summary_text=self._summary_text)
            intervention_active = self._summary_text is not None
            _, cand_toks = self._render_strict(msgs)
            if (
                len(cand_toks) > self.config.compaction_trigger_tokens
                and len(active_turns) > self.config.compaction_keep_recent
            ):
                to_compact = tuple(active_turns[: len(active_turns) - self.config.compaction_keep_recent])
                base_sum_turns = (
                    (TurnRecord(0, "[PRIOR_SUMMARY]", self._summary_text),) + to_compact
                    if self._summary_text is not None
                    else to_compact
                )
                # Enforce max_summarizer_input_tokens on the ACTUAL rendered chat-templated request!
                bounded_turns: List[TurnRecord] = []
                rendered_req_tokens = 0
                overflow_sum_req_tokens: Optional[int] = None
                for tr in base_sum_turns:
                    cand_turns = bounded_turns + [tr]
                    cand_msgs = format_summarizer_messages(PINNED_SUMMARIZER_PROMPT, self.task_instruction, cand_turns)
                    cand_rendered, raw_cand_req_ids = self.tokenizer.render_and_tokenize(cand_msgs, enable_thinking=False)
                    if type(cand_rendered) is not str:
                        raise ValueError(
                            "Tokenizer render_and_tokenize must return str rendered text for C3 compaction preview."
                        )
                    cand_req_ids = _validate_token_ids(raw_cand_req_ids, "summarizer_preview_token_ids")
                    if getattr(self.tokenizer, "is_mock", False) is True:
                        expected_cand_rendered = render_qwen3_chat_messages(cand_msgs, enable_thinking=False)
                        if cand_rendered != expected_cand_rendered:
                            raise ValueError(
                                "C3 compaction preview rendered chat text drifted from canonical Qwen3 chat framing."
                            )
                        expected_cand_ids = _validate_token_ids(
                            self.tokenizer.encode_text(expected_cand_rendered),
                            "summarizer_preview_expected_token_ids",
                        )
                        if cand_req_ids != expected_cand_ids:
                            raise ValueError(
                                "C3 compaction preview token_ids drifted from canonical encoded chat prompt."
                            )
                    if len(cand_req_ids) > self.config.max_summarizer_input_tokens:
                        overflow_sum_req_tokens = len(cand_req_ids)
                        break
                    bounded_turns = cand_turns
                    rendered_req_tokens = len(cand_req_ids)

                actual_compacted = tuple(t for t in bounded_turns if t.step_index > 0)
                if not actual_compacted:
                    self._terminated = True
                    self._terminal_reason = "compaction_overflow"
                    if self.first_intervention_step is None:
                        self.first_intervention_step = step_index
                    rendered, tok_ids = self._render_strict(msgs)
                    rp = RenderedPrompt(
                        step_index=step_index,
                        tokenizer_id=self.tokenizer.tokenizer_id,
                        template_sha256=self.tokenizer.template_sha256,
                        is_mock_tokenizer=bool(self.tokenizer.is_mock),
                        messages=tuple(msgs),
                        rendered_text=rendered,
                        token_ids=tok_ids,
                        token_count=len(tok_ids),
                        admissible_prompt_tokens=admissible,
                        is_terminal=True,
                        terminal_reason="compaction_overflow",
                        intervention_active=True,
                        compaction_event=None,
                        summarizer_overflow_input_tokens=overflow_sum_req_tokens,
                    )
                    self._cached_step_prompt = rp
                    return rp

                # Account for the summarizer call BEFORE dispatch so exceptions/timeouts NEVER hide
                # an issued request or silently record zero usage! When an interactive turn gate is
                # attached, check cancellation + shared monotonic/perf_counter deadlines atomically
                # right before accounting & invoking `self.summarizer(...)` so late summarizer calls
                # cannot fire after turn timeout / gate closure!
                gate = self._dispatch_gate
                if gate is not None:
                    cb_cancelled_box, turn_deadline_box, clock_fn_box, perf_deadline_box, sum_slots = gate
                    cur_deadline = turn_deadline_box[0]
                    cur_clock = clock_fn_box[0]
                    cur_perf_deadline = perf_deadline_box[0]
                    if (
                        cb_cancelled_box[0]
                        or cur_clock() >= cur_deadline
                        or time.perf_counter() >= cur_perf_deadline
                    ):
                        raise _TurnDispatchCancelled()
                    in_flight_ts: List[float] = []
                    in_flight_entry: Tuple[int, List[float]] = (rendered_req_tokens, in_flight_ts)
                    # 100% pure-C dispatch pack (ZERO Python bytecode between the 4-way gate check
                    # and entering `self.summarizer`): records start timestamp and publishes in-flight
                    # entry via C builtins `list.extend`/`list.append` immediately before entering
                    # `self.summarizer`, eliminating any pre-dispatch pause window!
                    sum_pack = (
                        functools.partial(in_flight_ts.extend, map(operator.call, (time.perf_counter,))),
                        functools.partial(self._in_flight_sum_entries.append, in_flight_entry),
                        functools.partial(
                            self.summarizer,
                            PINNED_SUMMARIZER_PROMPT,
                            self.task_instruction,
                            tuple(bounded_turns),
                        ),
                    )
                    sum_slots[:] = [sum_pack]
                    if (
                        cb_cancelled_box[0]
                        or cur_clock() >= cur_deadline
                        or time.perf_counter() >= cur_perf_deadline
                    ):
                        sum_slots.clear()
                        raise _TurnDispatchCancelled()
                    try:
                        sum_stream = itertools.chain.from_iterable(
                            map(
                                operator.itemgetter(3),
                                zip(
                                    sum_slots,
                                    itertools.takewhile(
                                        functools.partial(operator.gt, cur_deadline),
                                        map(operator.call, (cur_clock,)),
                                    ),
                                    itertools.takewhile(
                                        functools.partial(operator.gt, cur_perf_deadline),
                                        map(operator.call, (time.perf_counter,)),
                                    ),
                                    sum_slots,
                                ),
                            )
                        )
                        sum_res = tuple(map(operator.call, sum_stream))
                        sum_slots.clear()
                    except BaseException:
                        sum_slots.clear()
                        if in_flight_ts:
                            elapsed_sum_ms = (time.perf_counter() - in_flight_ts[0]) * 1000.0
                            with self._summ_lock:
                                if in_flight_entry in self._in_flight_sum_entries:
                                    self._in_flight_sum_entries.remove(in_flight_entry)
                                self.total_summarizer_calls += 1
                                self.total_summarizer_calls_issued += 1
                                self.total_summarizer_calls_failed += 1
                                self.total_summarizer_min_sent_prompt_tokens += rendered_req_tokens
                                self.total_summarizer_wall_ms += elapsed_sum_ms
                                self.total_summarizer_observed_wall_ms += elapsed_sum_ms
                                self._active_summarizer_started_ts = None
                                self.has_unknown_summarizer_usage = True
                                self.total_summarizer_prompt_tokens = None
                                self.total_summarizer_completion_tokens = None
                        raise
                    if not sum_res:
                        raise _TurnDispatchCancelled()
                    assert in_flight_ts
                    t_sum0 = in_flight_ts[0]
                    with self._summ_lock:
                        if in_flight_entry in self._in_flight_sum_entries:
                            self._in_flight_sum_entries.remove(in_flight_entry)
                        self.total_summarizer_calls += 1
                        self.total_summarizer_calls_issued += 1
                        self.total_summarizer_min_sent_prompt_tokens += rendered_req_tokens
                        self._active_summarizer_started_ts = t_sum0
                    s_out = sum_res[2]
                else:
                    t_sum0 = time.perf_counter()
                    with self._summ_lock:
                        self.total_summarizer_calls += 1
                        self.total_summarizer_calls_issued += 1
                        self.total_summarizer_min_sent_prompt_tokens += rendered_req_tokens
                        self._active_summarizer_started_ts = t_sum0
                    try:
                        s_out = self.summarizer(PINNED_SUMMARIZER_PROMPT, self.task_instruction, tuple(bounded_turns))
                    except BaseException:
                        elapsed_sum_ms = (time.perf_counter() - t_sum0) * 1000.0
                        with self._summ_lock:
                            self.total_summarizer_calls_failed += 1
                            self.total_summarizer_wall_ms += elapsed_sum_ms
                            self.total_summarizer_observed_wall_ms += elapsed_sum_ms
                            self._active_summarizer_started_ts = None
                            self.has_unknown_summarizer_usage = True
                            self.total_summarizer_prompt_tokens = None
                            self.total_summarizer_completion_tokens = None
                        raise

                elapsed_sum_ms = (time.perf_counter() - t_sum0) * 1000.0
                if type(s_out) is not SummarizerOutput:
                    with self._summ_lock:
                        self.total_summarizer_calls_failed += 1
                        self.total_summarizer_wall_ms += elapsed_sum_ms
                        self.total_summarizer_observed_wall_ms += elapsed_sum_ms
                        self._active_summarizer_started_ts = None
                        self.has_unknown_summarizer_usage = True
                        self.total_summarizer_prompt_tokens = None
                        self.total_summarizer_completion_tokens = None
                    raise ValueError(f"Summarizer must return exact SummarizerOutput, got {type(s_out).__name__}.")
                try:
                    # Take a SINGLE atomic C-level `dict.copy(so_dict)` snapshot of `s_out.__dict__`
                    # so a concurrent writer performing `vars(s_out).update(...)` can NEVER cause a
                    # torn read across fields (each read sees a single consistent receipt state)!
                    so_dict = object.__getattribute__(s_out, "__dict__")
                    if type(so_dict) is not dict:
                        raise ValueError("SummarizerOutput __dict__ must be exact dict with exact str keys.")
                    so_copy = dict.copy(so_dict)
                    if not all(type(k) is str for k in dict.keys(so_copy)):
                        raise ValueError("SummarizerOutput __dict__ must be exact dict with exact str keys.")
                    missing_so = [
                        f.name for f in fields(SummarizerOutput) if f.name not in so_copy
                    ]
                    if missing_so:
                        raise ValueError(f"SummarizerOutput missing required field(s): {missing_so}")
                    # Authentic `SummarizerOutput.__post_init__` ALWAYS freezes list -> immutable tuple;
                    # rejecting a post-init injected mutable `list` ensures `dict.copy(so_dict)` captures a
                    # 100% immutable, linearizable receipt snapshot immune to detached-list edits!
                    raw_so_cids = so_copy["completion_token_ids"]
                    if raw_so_cids is not None and type(raw_so_cids) is not tuple:
                        raise ValueError(
                            f"SummarizerOutput.completion_token_ids must be None or exact tuple at consumer boundary, "
                            f"got {type(raw_so_cids).__name__}."
                        )
                    s_snap = SummarizerOutput(
                        summary_text=so_copy["summary_text"],
                        prompt_tokens=so_copy["prompt_tokens"],
                        completion_tokens=so_copy["completion_tokens"],
                        wall_ms=so_copy["wall_ms"],
                        is_mock=so_copy["is_mock"],
                        completion_token_ids=raw_so_cids,
                    )
                except BaseException as exc:
                    with self._summ_lock:
                        self.total_summarizer_calls_failed += 1
                        self.total_summarizer_wall_ms += elapsed_sum_ms
                        self.total_summarizer_observed_wall_ms += elapsed_sum_ms
                        self._active_summarizer_started_ts = None
                        self.has_unknown_summarizer_usage = True
                        self.total_summarizer_prompt_tokens = None
                        self.total_summarizer_completion_tokens = None
                    raise ValueError(f"Summarizer returned malformed SummarizerOutput: {exc}") from exc

                def _add_failed_wall_safe(b_ms: float, e_ms: float, r_ms: float, mark_unknown_tokens: bool) -> None:
                    # Never poison exported wall totals with `inf` when adding huge finite latencies!
                    nw = self.total_summarizer_wall_ms + b_ms
                    no = self.total_summarizer_observed_wall_ms + e_ms
                    nr = self.total_summarizer_reported_wall_ms + r_ms
                    overflowed = not (math.isfinite(nw) and math.isfinite(no) and math.isfinite(nr))
                    if math.isfinite(nw):
                        self.total_summarizer_wall_ms = nw
                    elif math.isfinite(self.total_summarizer_wall_ms + e_ms):
                        self.total_summarizer_wall_ms += e_ms
                    if math.isfinite(no):
                        self.total_summarizer_observed_wall_ms = no
                    if math.isfinite(nr):
                        self.total_summarizer_reported_wall_ms = nr
                    self._active_summarizer_started_ts = None
                    if mark_unknown_tokens or overflowed:
                        self.has_unknown_summarizer_usage = True
                        self.total_summarizer_prompt_tokens = None
                        self.total_summarizer_completion_tokens = None

                s_text = s_snap.summary_text
                s_pt = s_snap.prompt_tokens
                s_ct = s_snap.completion_tokens
                s_mock = s_snap.is_mock
                s_cids = s_snap.completion_token_ids
                rep_wall_ms = float(s_snap.wall_ms)
                billed_wall_ms = max(rep_wall_ms, elapsed_sum_ms)
                try:
                    rendered_summary_tokens = len(self.tokenizer.encode_text(s_text)) if s_text else 0
                except BaseException:
                    with self._summ_lock:
                        self.total_summarizer_calls_failed += 1
                        _add_failed_wall_safe(billed_wall_ms, elapsed_sum_ms, rep_wall_ms, mark_unknown_tokens=True)
                    raise
                if (
                    not s_text.strip()
                    or rendered_summary_tokens < 1
                    or s_ct < 1
                    or s_pt < rendered_req_tokens
                    or s_ct < rendered_summary_tokens
                ):
                    with self._summ_lock:
                        self.total_summarizer_calls_failed += 1
                        _add_failed_wall_safe(billed_wall_ms, elapsed_sum_ms, rep_wall_ms, mark_unknown_tokens=True)
                    raise ValueError(
                        f"Summarizer returned empty summary or underbilled usage: "
                        f"prompt_tokens={s_pt} (rendered={rendered_req_tokens}), "
                        f"completion_tokens={s_ct} (encoded={rendered_summary_tokens})."
                    )

                if s_pt > self.config.max_summarizer_input_tokens:
                    with self._summ_lock:
                        self.total_summarizer_calls_failed += 1
                        if self.total_summarizer_prompt_tokens is not None:
                            self.total_summarizer_prompt_tokens += s_pt
                        if self.total_summarizer_completion_tokens is not None:
                            self.total_summarizer_completion_tokens += s_ct
                        _add_failed_wall_safe(billed_wall_ms, elapsed_sum_ms, rep_wall_ms, mark_unknown_tokens=False)
                    raise ValueError(
                        f"Summarizer billed {s_pt} prompt tokens exceeding cap "
                        f"{self.config.max_summarizer_input_tokens}."
                    )

                comp_tok_hash: Optional[str] = None
                if s_cids is not None:
                    h_ct = hashlib.sha256()
                    h_ct.update(len(s_cids).to_bytes(8, "little"))
                    for tok_i in s_cids:
                        hb = format(tok_i, "x").encode("ascii")
                        h_ct.update(len(hb).to_bytes(4, "little"))
                        h_ct.update(hb)
                    comp_tok_hash = h_ct.hexdigest()
                with self._summ_lock:
                    next_wall_ms = self.total_summarizer_wall_ms + billed_wall_ms
                    next_obs_ms = self.total_summarizer_observed_wall_ms + elapsed_sum_ms
                    next_rep_ms = self.total_summarizer_reported_wall_ms + rep_wall_ms
                    if not (
                        math.isfinite(next_wall_ms)
                        and math.isfinite(next_obs_ms)
                        and math.isfinite(next_rep_ms)
                    ):
                        self.total_summarizer_calls_failed += 1
                        if math.isfinite(self.total_summarizer_wall_ms + elapsed_sum_ms):
                            self.total_summarizer_wall_ms += elapsed_sum_ms
                        if math.isfinite(next_obs_ms):
                            self.total_summarizer_observed_wall_ms = next_obs_ms
                        self._active_summarizer_started_ts = None
                        self.has_unknown_summarizer_usage = True
                        self.total_summarizer_prompt_tokens = None
                        self.total_summarizer_completion_tokens = None
                        raise ValueError(
                            "Aggregate summarizer wall_ms overflowed finite float64 range."
                        )
                    ev_id = f"{self.task_id}:{self.config.name}:step_{step_index}:compact_{len(self.compaction_events) + 1}"
                    comp_event = CompactionEvent(
                        event_id=ev_id,
                        step_index=step_index,
                        compacted_turn_indices=tuple(t.step_index for t in actual_compacted),
                        prompt_tokens=s_pt,
                        completion_tokens=s_ct,
                        wall_ms=billed_wall_ms,
                        is_mock=s_mock,
                        observed_wall_ms=elapsed_sum_ms,
                        reported_wall_ms=rep_wall_ms,
                        completion_token_hash=comp_tok_hash,
                    )
                    self.total_summarizer_calls_completed += 1
                    self.completed_summarizer_prompt_tokens += s_pt
                    self.completed_summarizer_completion_tokens += s_ct
                    if self.total_summarizer_prompt_tokens is not None:
                        self.total_summarizer_prompt_tokens += s_pt
                    if self.total_summarizer_completion_tokens is not None:
                        self.total_summarizer_completion_tokens += s_ct
                    self.total_summarizer_wall_ms = next_wall_ms
                    self.total_summarizer_observed_wall_ms = next_obs_ms
                    self.total_summarizer_reported_wall_ms = next_rep_ms
                    self._active_summarizer_started_ts = None
                    # Publish compaction_event atomically WITH completion counters inside `_summ_lock`
                    # so synchronized exit snapshots NEVER mix cutoffs (fixes S2-R28 Dim 3 / P1 #2)!
                    self.compaction_events.append(comp_event)
                # Advance _compacted_count ONLY by turns actually summarized (unsummarized turns are retained!)
                self._summary_text = s_text
                self._compacted_count += len(actual_compacted)
                intervention_active = True
                remaining_after_compact = self._turns[self._compacted_count :]
                msgs = self._build_raw_messages(remaining_after_compact, summary_text=self._summary_text)
        else:  # pragma: no cover
            raise ValueError(f"Unknown strategy {strat!r}.")

        rendered, tok_ids = self._render_strict(msgs)
        is_overflow = len(tok_ids) > admissible
        term_reason: Optional[str] = None
        if is_overflow:
            term_reason = "compaction_overflow" if (strat == "working_memory" and comp_event is not None) else "context_overflow"
            self._terminated = True
            self._terminal_reason = term_reason

        if intervention_active and self.first_intervention_step is None:
            self.first_intervention_step = step_index

        rp = RenderedPrompt(
            step_index=step_index,
            tokenizer_id=self.tokenizer.tokenizer_id,
            template_sha256=self.tokenizer.template_sha256,
            is_mock_tokenizer=bool(self.tokenizer.is_mock),
            messages=tuple(msgs),
            rendered_text=rendered,
            token_ids=tok_ids,
            token_count=len(tok_ids),
            admissible_prompt_tokens=admissible,
            is_terminal=is_overflow,
            terminal_reason=term_reason,
            intervention_active=intervention_active,
            compaction_event=comp_event,
        )
        self._cached_step_prompt = rp
        return rp


# ---------------------------------------------------------------------------
# Step-Aligned Divergence & Proxy Diagnostics
# ---------------------------------------------------------------------------

def longest_common_prefix_tokens(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    """Exact token-ID longest common prefix length with strict nonnegative int validation."""
    a = _validate_token_ids(seq_a, "seq_a")
    b = _validate_token_ids(seq_b, "seq_b")
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@dataclass(frozen=True)
class DivergenceReport:
    step: Optional[int]  # actual step_index where divergence/censoring occurred, or None
    kind: str  # "none" | "token_mismatch" | "length_censoring"
    tokenizer_id: str


def first_prompt_divergence_step(prompts_by_harness: Mapping[str, Sequence[RenderedPrompt]]) -> DivergenceReport:
    """
    Snapshot trajectories, validate identical tokenizer/template identity and sequential step_index
    alignment across all harnesses, and return a DivergenceReport separating genuine token_mismatch
    from early termination/length_censoring.
    """
    names = sorted(prompts_by_harness.keys())
    if len(names) < 2:
        raise ValueError("Need at least 2 harnesses to compute prompt divergence.")
    snaps: Dict[str, Tuple[RenderedPrompt, ...]] = {n: tuple(prompts_by_harness[n]) for n in names}

    ref_tok_id: Optional[str] = None
    ref_tpl_sha: Optional[str] = None
    for n, seq in snaps.items():
        if not seq:
            raise ValueError(f"Empty prompt trajectory for harness {n!r}.")
        for pos, rp in enumerate(seq):
            if not isinstance(rp, RenderedPrompt):
                raise ValueError(f"Expected RenderedPrompt in {n}[{pos}].")
            expected_step = pos + 1
            if rp.step_index != expected_step:
                raise ValueError(
                    f"Misaligned step_index in harness {n!r} at position {pos}: "
                    f"expected {expected_step}, got {rp.step_index}."
                )
            if ref_tok_id is None:
                ref_tok_id = rp.tokenizer_id
                ref_tpl_sha = rp.template_sha256
            elif rp.tokenizer_id != ref_tok_id or rp.template_sha256 != ref_tpl_sha:
                raise ValueError(
                    f"Tokenizer/template mismatch across harnesses: {rp.tokenizer_id} != {ref_tok_id}."
                )
    assert ref_tok_id is not None

    min_len = min(len(seq) for seq in snaps.values())
    max_len = max(len(seq) for seq in snaps.values())

    for pos in range(min_len):
        step_rps = [snaps[n][pos] for n in names]
        actual_step = step_rps[0].step_index
        # Check terminal flags BEFORE comparing token_ids so a terminal sentinel vs. live prompt
        # is classified as terminal_censoring (not token_mismatch)!
        terms = [rp.is_terminal for rp in step_rps]
        if any(terms) and not all(terms):
            return DivergenceReport(step=actual_step, kind="terminal_censoring", tokenizer_id=ref_tok_id)
        if all(terms):
            # All terminated on this step; check if terminal_reason differs
            if len({rp.terminal_reason for rp in step_rps}) > 1:
                return DivergenceReport(step=actual_step, kind="terminal_censoring", tokenizer_id=ref_tok_id)
            continue
        ref_ids = step_rps[0].token_ids
        if any(rp.token_ids != ref_ids for rp in step_rps[1:]):
            return DivergenceReport(step=actual_step, kind="token_mismatch", tokenizer_id=ref_tok_id)

    if min_len < max_len:
        return DivergenceReport(step=min_len + 1, kind="length_censoring", tokenizer_id=ref_tok_id)
    return DivergenceReport(step=None, kind="none", tokenizer_id=ref_tok_id)


class ProxyFallbackTracker:
    """
    Experiment-level persistent guard enforcing at most ONE fallback model attempt AND
    making terminal `stop_proxy_collapsed` permanently absorbing!
    """

    def __init__(self, policy: ProxyPolicyConfig = ProxyPolicyConfig()) -> None:
        if not isinstance(policy, ProxyPolicyConfig):
            raise ValueError("policy must be ProxyPolicyConfig.")
        self.policy = policy
        self._fallback_used = False
        self._stopped = False

    @property
    def fallback_used(self) -> bool:
        return self._fallback_used

    @property
    def stopped(self) -> bool:
        return self._stopped

    def evaluate_and_record(
        self,
        cheap_matrix: Sequence[Sequence[int]],
        full_matrix: Sequence[Sequence[int]],
        tie_ranks: Sequence[int],
    ) -> "ProxyDiagnosticReport":
        rep = diagnose_proxy_separation(
            cheap_matrix=cheap_matrix,
            full_matrix=full_matrix,
            tie_ranks=tie_ranks,
            policy=self.policy,
            already_used_fallback=self._fallback_used,
        )
        if self._stopped:
            # Terminal stop is absorbing: once both primary and fallback collapsed, never re-open!
            return replace(rep, decision="stop_proxy_collapsed")
        if rep.decision == "invoke_single_fallback":
            self._fallback_used = True
        elif rep.decision == "stop_proxy_collapsed":
            self._stopped = True
        return rep


@dataclass(frozen=True)
class ProxyDiagnosticReport:
    n_tasks: int
    n_candidates: int
    all_candidates_agree_frac: float
    pairwise_full_disagreements: Dict[Tuple[int, int], int]
    total_disagreement_pairs: int
    proxy_margin_error_rate_on_disagreements: Optional[float]
    proxy_margin_error_rate_on_full_tie_rows: Optional[float]
    full_totals: Tuple[int, ...]
    cheap_totals: Tuple[int, ...]
    top_two_margin: int
    cheap_winner_matches_full_winner: bool
    decision: str  # "ok" | "invoke_single_fallback" | "stop_no_full_disagreement" | "stop_tied_full_leaders" | "stop_proxy_collapsed"


def diagnose_proxy_separation(
    cheap_matrix: Sequence[Sequence[int]],
    full_matrix: Sequence[Sequence[int]],
    tie_ranks: Sequence[int],
    policy: ProxyPolicyConfig = ProxyPolicyConfig(),
    already_used_fallback: bool = False,
) -> ProxyDiagnosticReport:
    """
    Evaluate P1 proxy usefulness STRICTLY on full-run pairwise disagreements AND report full-tie
    row errors separately, cleanly distinguishing no_full_disagreement, tied_full_leaders, and
    proxy collapse.
    """
    if not isinstance(policy, ProxyPolicyConfig):
        raise ValueError("policy must be ProxyPolicyConfig.")
    if type(already_used_fallback) is not bool:
        raise ValueError(f"already_used_fallback must be strict bool, got {already_used_fallback!r}.")

    ch = _materialize_binary_matrix(cheap_matrix, "cheap_matrix")
    N = len(ch)
    M = len(ch[0])
    fu = _materialize_binary_matrix(full_matrix, "full_matrix", expected_N=N, expected_M=M)

    full_totals = tuple(sum(fu[i][c] for i in range(N)) for c in range(M))
    cheap_totals = tuple(sum(ch[i][c] for i in range(N)) for c in range(M))
    w_full = exact_winner(full_totals, tie_ranks)
    w_cheap = exact_winner(cheap_totals, tie_ranks)

    all_agree_rows = sum(1 for row in ch if len(set(row)) == 1)
    all_agree_frac = all_agree_rows / N

    sorted_tots = sorted(full_totals, reverse=True)
    top_two_margin = sorted_tots[0] - sorted_tots[1]

    pairwise_dis: Dict[Tuple[int, int], int] = {}
    total_dis = 0
    wrong_on_dis = 0
    total_tie_pairs = 0
    wrong_on_ties = 0
    for c1 in range(M):
        for c2 in range(c1 + 1, M):
            cnt = 0
            for i in range(N):
                d_full = fu[i][c1] - fu[i][c2]
                d_cheap = ch[i][c1] - ch[i][c2]
                if d_full != 0:
                    cnt += 1
                    total_dis += 1
                    if d_cheap != d_full:
                        wrong_on_dis += 1
                else:
                    total_tie_pairs += 1
                    if d_cheap != 0:
                        wrong_on_ties += 1
            pairwise_dis[(c1, c2)] = cnt

    err_on_dis: Optional[float] = (wrong_on_dis / total_dis) if total_dis > 0 else None
    err_on_ties: Optional[float] = (wrong_on_ties / total_tie_pairs) if total_tie_pairs > 0 else None

    if total_dis == 0:
        decision = "stop_no_full_disagreement"
    elif policy.require_unique_full_winner and top_two_margin == 0:
        decision = "stop_tied_full_leaders"
    elif all_agree_frac > policy.max_all_agree_frac or (
        err_on_dis is not None and err_on_dis > policy.max_disagreement_error_rate
    ):
        decision = "stop_proxy_collapsed" if already_used_fallback else "invoke_single_fallback"
    else:
        decision = "ok"

    return ProxyDiagnosticReport(
        n_tasks=N,
        n_candidates=M,
        all_candidates_agree_frac=all_agree_frac,
        pairwise_full_disagreements=pairwise_dis,
        total_disagreement_pairs=total_dis,
        proxy_margin_error_rate_on_disagreements=err_on_dis,
        proxy_margin_error_rate_on_full_tie_rows=err_on_ties,
        full_totals=full_totals,
        cheap_totals=cheap_totals,
        top_two_margin=top_two_margin,
        cheap_winner_matches_full_winner=(w_cheap == w_full),
        decision=decision,
    )
