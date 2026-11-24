"""
Recursive common-prefix trajectory tree forking and 3-way equivalence verification for Optimized
Full Execution (`schedule_mode = "recursive_tree_fork_sequential_replay"`).

Key systems guarantees:
  1. Immutable run plan: snapshots harnesses and summarizer mapping BEFORE validation or any callback,
     committing a deterministic `roster_sha256` fingerprint on every TaskExecutionSummary.
  2. Recursive subgroup sharing: active harnesses share lockstep world & LLM execution while their
     prepared prompts `(is_terminal, terminal_reason, token_ids)` match identically. Whenever a
     subgroup diverges, bucket 0 continues in-place (zero replay) and each sibling bucket of size
     >= 1 forks onto an isolated worker via explicit billed prefix action replay — preserving live
     `HarnessContextBuilder` state (chained summaries, compaction boundaries, cached split-step prompt,
     and deduplicated compaction events) with ZERO state loss and ZERO duplicate summarizer calls!
  3. Exact failure & replay accounting: tracks `fork_replay_issued`, `fork_replay_completed`,
     `fork_replay_verified`, finalizes `fork_replay_ms` in `finally` on every exit, and records
     structured `replay_mismatch` / `world_error` traces without discarding incurred costs.
  4. Honest 3-way `ForkEquivalenceReport.verdict` (`"equivalent" | "mismatch" | "inconclusive"`):
     validates modes (`independent` vs `forked`), committed `roster_sha256`, `status == "ok"`,
     full-state digest scope, all assistant outputs (including final answer), actions, tool outputs,
     prompt hashes, terminal reasons, collateral, step counters, recoverable errors, and compaction events.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields as dataclass_fields
import functools
import gc
import sys
import hashlib
import inspect
import itertools
import json
import math
import operator
import re
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from gateaudit.appworld_pool import (
    APPWORLD_TRANSCRIPT_DIGEST_VERSION,
    LOCAL_DB_ONLY_DIGEST_VERSION,
    LOCAL_STATE_DIGEST_VERSION,
    IsolatedAppWorldPool,
    TaskDescriptor,
    WorldEvalResult,
    WorldTimingBreakdown,
)
from gateaudit.harnesses import (
    ChatTemplateTokenizer,
    CompactionEvent,
    HarnessConfig,
    HarnessContextBuilder,
    SummarizerFn,
    _TurnDispatchCancelled,
    compute_harness_roster_sha256,
)


@dataclass(frozen=True)
class LLMResponse:
    assistant_text: str
    action_code: Optional[str]  # None means agent signals episode completion
    prompt_tokens: int
    completion_tokens: int
    kv_cached_tokens: int
    simulated_or_wall_ms: float
    completion_token_ids: Optional[Tuple[int, ...]] = None

    @property
    def wall_ms(self) -> float:
        return self.simulated_or_wall_ms

    def __post_init__(self) -> None:
        if type(self.assistant_text) is not str:
            raise ValueError("assistant_text must be strict str.")
        if self.action_code is not None and type(self.action_code) is not str:
            raise ValueError("action_code must be strict str or None.")
        for fn in ("prompt_tokens", "completion_tokens", "kv_cached_tokens"):
            v = getattr(self, fn)
            if type(v) is not int or v < 0:
                raise ValueError(f"{fn} must be nonnegative strict int, got {v!r}.")
        if self.kv_cached_tokens > self.prompt_tokens:
            raise ValueError("kv_cached_tokens cannot exceed prompt_tokens.")
        if self.completion_token_ids is not None:
            if type(self.completion_token_ids) is not tuple or any(
                type(tid) is not int or tid < 0 for tid in self.completion_token_ids
            ):
                raise ValueError("completion_token_ids must be None or a tuple of nonnegative strict ints.")
            if len(self.completion_token_ids) != self.completion_tokens:
                raise ValueError(
                    f"len(completion_token_ids)={len(self.completion_token_ids)} != completion_tokens={self.completion_tokens}."
                )
        t_swms = type(self.simulated_or_wall_ms)
        if (
            (t_swms is not int and t_swms is not float)
            or not math.isfinite(float(self.simulated_or_wall_ms))
            or float(self.simulated_or_wall_ms) < 0.0
        ):
            raise ValueError(f"simulated_or_wall_ms must be finite nonnegative strict int/float, got {self.simulated_or_wall_ms!r}.")


class DeterministicLLMClient(Protocol):
    def generate_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
    ) -> LLMResponse:
        ...


class MockDeterministicLLM:
    """
    Deterministic pure-function test LLM mapping exact `token_ids` + decoding config to actions.
    Computes longest prior submitted prompt prefix (not a real GPU radix-trie) and strictly
    enforces `max_generation_tokens` on completion token counts.
    """

    def __init__(
        self,
        policy_fn: Callable[[Tuple[int, ...], str, int], Tuple[str, Optional[str]]],
        ms_per_uncached_token: float = 0.01,
        ms_per_decode_token: float = 0.05,
    ) -> None:
        self._policy_fn = policy_fn
        self._ms_uncached = float(ms_per_uncached_token)
        self._ms_decode = float(ms_per_decode_token)
        self._submitted_prompts: List[Tuple[int, ...]] = []
        self.total_calls = 0

    def reset_cache(self) -> None:
        self._submitted_prompts.clear()

    def generate_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
    ) -> LLMResponse:
        if temperature != 0.0:
            raise ValueError("MockDeterministicLLM requires temperature=0.0 for deterministic tests.")
        if type(max_generation_tokens) is not int or max_generation_tokens < 1:
            raise ValueError(f"max_generation_tokens must be positive strict int, got {max_generation_tokens!r}.")
        self.total_calls += 1
        best_hit = 0
        for prev in self._submitted_prompts:
            n = min(len(prev), len(token_ids))
            k = 0
            while k < n and prev[k] == token_ids[k]:
                k += 1
            if k > best_hit:
                best_hit = k
        self._submitted_prompts.append(token_ids)

        text, action = self._policy_fn(token_ids, rendered_text, decode_seed)
        # Strictly enforce max_generation_tokens on the actual emitted completion text (4 bytes/tok mock)!
        max_bytes = max_generation_tokens * 4
        raw_bytes = text.encode("utf-8")
        if len(raw_bytes) > max_bytes:
            text = raw_bytes[:max_bytes].decode("utf-8", errors="ignore")
            action = None  # truncated completion cannot emit an unverified full tool action
        final_bytes = text.encode("utf-8")
        if not final_bytes:
            comp_ids: Tuple[int, ...] = (0,)
        else:
            comp_ids = tuple(
                int.from_bytes(final_bytes[i : i + 4].ljust(4, b"\x00"), "big")
                for i in range(0, len(final_bytes), 4)
            )
        c_toks = len(comp_ids)
        p_toks = len(token_ids)
        uncached = p_toks - best_hit
        sim_ms = uncached * self._ms_uncached + c_toks * self._ms_decode
        return LLMResponse(
            assistant_text=text,
            action_code=action,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            kv_cached_tokens=best_hit,
            simulated_or_wall_ms=sim_ms,
            completion_token_ids=comp_ids,
        )


@dataclass(frozen=True)
class BranchExecutionTrace:
    harness_name: str
    task_id: str
    eval_result: WorldEvalResult
    prompt_token_hashes: Tuple[str, ...]
    completion_token_hashes: Tuple[str, ...]
    completion_token_counts: Tuple[int, ...]
    assistant_outputs: Tuple[str, ...]  # includes final answer when action_code is None!
    actions: Tuple[str, ...]
    tool_outputs: Tuple[str, ...]
    step_statuses: Tuple[bool, ...]
    terminal_reason: str  # "agent_done" | "step_limit_reached" | "context_overflow" | "compaction_overflow" | "replay_mismatch" | "world_error"
    llm_calls_attributed: int
    prompt_tokens_total: Optional[int]
    completion_tokens_total: Optional[int]
    kv_cached_tokens_total: Optional[int]
    llm_simulated_or_wall_ms: float
    summarizer_calls: int
    summarizer_prompt_tokens: Optional[int]
    summarizer_completion_tokens: Optional[int]
    summarizer_wall_ms: float
    compaction_events: Tuple[CompactionEvent, ...]
    fork_step: Optional[int]
    fork_replay_issued: int
    fork_replay_completed: int
    fork_replay_verified: int
    fork_replay_ms: float
    shared_failure_from: Optional[str] = None
    llm_calls_issued: int = 0
    llm_calls_completed: int = 0
    llm_calls_failed: int = 0
    llm_calls_outstanding: int = 0
    has_unknown_llm_usage: bool = False
    summarizer_calls_issued: int = 0
    summarizer_calls_completed: int = 0
    summarizer_calls_failed: int = 0
    summarizer_calls_outstanding: int = 0
    has_unknown_summarizer_usage: bool = False
    summarizer_min_sent_prompt_tokens: int = 0
    shared_worker_leader: Optional[str] = None
    prompt_token_counts: Tuple[int, ...] = ()
    terminal_prompt_token_hash: Optional[str] = None
    terminal_prompt_token_count: Optional[int] = None
    terminal_summarizer_overflow_input_tokens: Optional[int] = None
    max_generation_tokens: Optional[int] = None
    completed_prompt_tokens_total: int = 0
    completed_completion_tokens_total: int = 0
    completed_kv_cached_tokens_total: int = 0
    completed_summarizer_prompt_tokens: int = 0
    completed_summarizer_completion_tokens: int = 0

    @property
    def fork_replay_steps(self) -> int:
        return self.fork_replay_verified


@dataclass(frozen=True)
class TaskExecutionSummary:
    task_id: str
    mode: str  # "independent" | "forked"
    schedule_mode: str  # "independent_sequential" | "recursive_tree_fork_sequential_replay"
    roster_names: Tuple[str, ...]
    roster_sha256: str
    traces: Mapping[str, BranchExecutionTrace]
    total_llm_calls: int
    shared_llm_generations: int
    shared_tool_turns: int
    total_summarizer_calls: int
    total_fork_replay_ms: float
    total_wall_ms: float
    total_llm_calls_issued: int = 0
    total_llm_calls_completed: int = 0
    total_llm_calls_failed: int = 0
    total_llm_calls_outstanding: int = 0
    has_unknown_usage: bool = False
    roster_configs: Optional[Tuple[HarnessConfig, ...]] = None

    @property
    def shared_prefix_steps(self) -> int:
        return self.shared_tool_turns


def _hash_tokens(token_ids: Tuple[int, ...]) -> str:
    """Unambiguous variable-width token-ID digest supporting arbitrary nonnegative strict Python ints (rejects bool)."""
    if type(token_ids) is not tuple:
        raise ValueError(f"token_ids must be exact tuple of nonnegative strict ints, got {type(token_ids).__name__}.")
    h = hashlib.sha256(b"tok_v2:")
    h.update(f"{len(token_ids)}:".encode("ascii"))
    for idx, tid in enumerate(token_ids):
        if type(tid) is not int or tid < 0:
            raise ValueError(f"token_ids[{idx}] must be nonnegative strict int, got {tid!r} ({type(tid).__name__}).")
        s = hex(tid).encode("ascii")
        h.update(f"{len(s)}:".encode("ascii"))
        h.update(s)
        h.update(b",")
    return h.hexdigest()


def _roster_fingerprint(harnesses: Tuple[HarnessConfig, ...]) -> str:
    return compute_harness_roster_sha256(harnesses)


def _snapshot_and_validate_harnesses(harnesses: Sequence[HarnessConfig]) -> Tuple[HarnessConfig, ...]:
    snap = tuple(harnesses)
    if len(snap) < 2:
        raise ValueError("Need at least 2 harnesses.")
    for h in snap:
        if not isinstance(h, HarnessConfig):
            raise ValueError(f"Expected HarnessConfig, got {type(h).__name__}.")
    names = [h.name for h in snap]
    if len(set(names)) != len(names):
        raise ValueError("Harness names must be unique.")
    ref = snap[0]
    for h in snap[1:]:
        if (
            h.temperature != ref.temperature
            or h.top_p != ref.top_p
            or h.decode_seed != ref.decode_seed
            or h.enable_thinking != ref.enable_thinking
            or h.max_generation_tokens != ref.max_generation_tokens
        ):
            raise ValueError(
                f"Cannot safely fork across incompatible decoding configs: {h.name} vs {ref.name}."
            )
    return snap


@dataclass(frozen=True)
class ForkExecutionPartialReceipt:
    """
    Run-level partial cost & replay receipt preserved if an interactive session raises an escaping
    exception. Captures BOTH the throwing branch's work AND all run-wide incurred summarizer/LLM
    events across every live builder and every previously completed sibling branch.
    """
    harness_name: str
    task_id: str
    fork_step: Optional[int]
    replay_issued: int
    replay_completed: int
    replay_verified: int
    replay_wall_ms: float
    llm_calls_attributed: int
    llm_simulated_or_wall_ms: float
    summarizer_calls: int
    summarizer_wall_ms: float
    total_llm_calls_incurred: int = 0
    total_llm_ms_incurred: float = 0.0
    total_summarizer_calls_incurred: int = 0
    total_summarizer_wall_ms_incurred: float = 0.0
    total_replay_wall_ms_incurred: float = 0.0
    completed_branch_traces: Tuple["BranchExecutionTrace", ...] = ()
    llm_calls_issued: int = 0
    llm_calls_completed: int = 0
    llm_calls_failed: int = 0
    llm_calls_outstanding: int = 0
    has_unknown_usage: bool = False
    completed_prompt_tokens_incurred: int = 0
    completed_completion_tokens_incurred: int = 0
    completed_kv_cached_tokens_incurred: int = 0
    completed_summarizer_prompt_tokens_incurred: int = 0
    completed_summarizer_completion_tokens_incurred: int = 0
    summarizer_min_sent_prompt_tokens_incurred: int = 0


class ForkExecutionError(RuntimeError):
    """Raised when an interactive forked branch aborts via an escaping exception; preserves partial receipt."""
    def __init__(self, message: str, partial_receipt: ForkExecutionPartialReceipt) -> None:
        super().__init__(message)
        self.partial_receipt = partial_receipt


def _format_recorded_assistant_turn(assistant_text: str, action_code: Optional[str]) -> str:
    """
    Ensure every executed `action_code` is faithfully visible in subsequent prompt history,
    preserving exact `assistant_text` verbatim when the adapter already includes the exact
    action (as full text, exact line, or fenced code block) and appending a canonical code
    block otherwise (avoiding false substring matches like `'x = 1'` inside `'x = 10'`).
    """
    if action_code is None:
        return assistant_text
    if (
        assistant_text == action_code
        or f"```python\n{action_code}\n```" in assistant_text
        or f"```\n{action_code}\n```" in assistant_text
        or ("\n" not in action_code and "\r" not in action_code and action_code in assistant_text.splitlines())
    ):
        return assistant_text
    if not assistant_text:
        return f"```python\n{action_code}\n```"
    return f"{assistant_text}\n```python\n{action_code}\n```"


def _run_subgroup_tree(
    pool: IsolatedAppWorldPool,
    task: TaskDescriptor,
    subgroup: Tuple[HarnessConfig, ...],
    builders: Dict[str, HarnessContextBuilder],
    prefix_turns: Tuple[Tuple[str, str, str, bool], ...],  # (assistant_text, action_code, expected_tool_output, expected_step_ok)
    prefix_prompt_hashes: Tuple[str, ...],
    prefix_comp_hashes: Tuple[str, ...],
    prefix_comp_counts: Tuple[int, ...],
    prefix_assistant_outputs: Tuple[str, ...],
    experiment_prefix: str,
    llm: DeterministicLLMClient,
    step_timeout_s: float,
    fork_step_in: Optional[int],
    traces_out: Dict[str, BranchExecutionTrace],
    counters: Dict[str, int],
    slot_cursor: List[int],
    all_builders: Optional[Dict[str, HarnessContextBuilder]] = None,
    task_timeout_s: Optional[float] = None,
    prefix_prompt_counts: Tuple[int, ...] = (),
) -> None:
    """
    Execute a subgroup of harnesses sharing an identical prefix history & pre-advanced builders:
      1. Replays `prefix_turns` ONLY into the fresh isolated world (verifying BOTH exact tool output
         AND exact structured step_ok status without re-recording turns into pre-advanced builders!).
      2. Runs lockstep shared steps while every harness in `subgroup` produces identical
         `(is_terminal, terminal_reason, token_ids)`.
      3. Whenever the subgroup splits into >= 2 equivalence buckets, bucket 0 continues in-place on
         the active worker slot (zero replay!) and sibling buckets recurse with their live builders!
    """
    leader_h = subgroup[0]
    slot_idx = slot_cursor[0] % pool.num_workers
    slot_cursor[0] += 1
    n_prefix = len(prefix_turns)
    run_builders = all_builders if all_builders is not None else builders

    # Mutable state for the currently active group on this worker slot
    active_group: List[HarnessConfig] = list(subgroup)
    group_turns: List[Tuple[str, str, str, bool]] = list(prefix_turns)
    group_prompt_hashes: List[str] = list(prefix_prompt_hashes)
    group_prompt_counts: List[int] = list(prefix_prompt_counts)
    group_comp_hashes: List[str] = list(prefix_comp_hashes)
    group_comp_counts: List[int] = list(prefix_comp_counts)
    group_asst_outputs: List[str] = list(prefix_assistant_outputs)

    # Child subgroups scheduled to fork after this worker finishes (preserving exact live builders!)
    pending_forks: List[
        Tuple[
            Tuple[HarnessConfig, ...],
            Tuple[Tuple[str, str, str, bool], ...],
            Tuple[str, ...],
            Tuple[int, ...],
            Tuple[str, ...],
            Tuple[int, ...],
            Tuple[str, ...],
            int,
        ]
    ] = []

    # Physical LLM accounting attributed to the leader of this worker run (thread-safe across callback timeout!)
    llm_lock = threading.Lock()
    issued_start_log: List[float] = []
    run_llm_calls_completed = 0
    run_llm_calls_failed = 0
    run_prompt_toks = 0
    run_comp_toks = 0
    run_kv_toks = 0
    run_llm_ms = 0.0

    def _snapshot_llm_accounting() -> Tuple[
        int, int, int, int, float, bool, Optional[int], Optional[int], Optional[int], int, int, int
    ]:
        with llm_lock:
            issued = len(issued_start_log)
            completed = run_llm_calls_completed
            failed = run_llm_calls_failed
            outstanding = max(0, issued - completed - failed)
            in_flight_ms = (
                max(0.0, (time.perf_counter() - issued_start_log[-1]) * 1000.0)
                if outstanding > 0 and issued_start_log
                else 0.0
            )
            raw_tot_ms = run_llm_ms + in_flight_ms
            overflow_ms = not math.isfinite(raw_tot_ms)
            wall_ms_tot = raw_tot_ms if not overflow_ms else sys.float_info.max
            unknown = (outstanding > 0) or (failed > 0) or overflow_ms
            return (
                issued,
                completed,
                failed,
                outstanding,
                wall_ms_tot,
                unknown,
                None if unknown else run_prompt_toks,
                None if unknown else run_comp_toks,
                None if unknown else run_kv_toks,
                run_prompt_toks,
                run_comp_toks,
                run_kv_toks,
            )

    # Exact replay counters & mismatch provenance
    replay_issued = 0
    replay_completed = 0
    replay_verified = 0
    replay_t_start: Optional[float] = None
    replay_t_end: Optional[float] = None
    replay_mismatch_msg: Optional[str] = None
    actual_replay_outputs: List[str] = []
    actual_replay_statuses: List[bool] = []
    term_reason = "agent_done"
    term_prompt_hash: Optional[str] = None
    term_prompt_count: Optional[int] = None
    term_sum_overflow_count: Optional[int] = None
    term_meta_by_name: Dict[str, Tuple[str, str, int, Optional[int]]] = {}
    cb_cancelled = threading.Event()
    cb_cancelled_box: List[bool] = [False]
    turn_deadline_box: List[float] = [math.inf]
    perf_deadline_box: List[float] = [math.inf]
    clock_fn_box: List[Callable[[], float]] = [time.perf_counter]
    dispatch_slots: List[Tuple[Callable[[], Any], ...]] = []
    sum_dispatch_slots: List[Tuple[Callable[[], Any], ...]] = []
    sum_gate_tuple = (cb_cancelled_box, turn_deadline_box, clock_fn_box, perf_deadline_box, sum_dispatch_slots)

    def _arm_turn_deadline(
        deadline_ts: float,
        clock_fn: Callable[[], float],
        perf_deadline_ts: Optional[float] = None,
    ) -> None:
        if not cb_cancelled_box[0]:
            clock_fn_box[0] = clock_fn
            turn_deadline_box[0] = deadline_ts
            if perf_deadline_ts is not None:
                perf_deadline_box[0] = perf_deadline_ts
            elif clock_fn is time.perf_counter:
                perf_deadline_box[0] = deadline_ts
            else:
                now_p = time.perf_counter()
                now_c = clock_fn()
                perf_deadline_box[0] = now_p + max(0.0, deadline_ts - now_c)

    def _cancel_dispatch_gate() -> None:
        # Shared-deadline + Dekker/Peterson cancellation barrier paired with step_cb's pure-C dispatch loop:
        #   - Controller enforces `clock() >= turn_deadline` BEFORE entering the timeout branch AND calls
        #     _cancel_dispatch_gate() synchronously.
        #   - step_cb and HarnessContextBuilder check `dispatch_slots`, `turn_deadline > clock()`,
        #     `perf_deadline > time.perf_counter()` (pure C, unpreemptible even for Python wrapper clocks!),
        #     and post-clock `dispatch_slots` inside ONE uninterrupted C `tuple(map(operator.call, ...))`!
        cb_cancelled_box[0] = True
        turn_deadline_box[0] = -math.inf
        perf_deadline_box[0] = -math.inf
        cb_cancelled.set()
        dispatch_slots.clear()
        sum_dispatch_slots.clear()

    last_asst = [""]
    last_action = [""]
    pending_live_action: Optional[str] = None

    def step_cb(step_idx: int, last_out: str, last_step_ok: bool = True) -> Optional[str]:
        nonlocal active_group, run_llm_calls_completed, run_llm_calls_failed
        nonlocal run_prompt_toks, run_comp_toks, run_kv_toks, run_llm_ms
        nonlocal replay_issued, replay_completed, replay_verified, replay_t_start, replay_t_end
        nonlocal replay_mismatch_msg, term_reason, term_prompt_hash, term_prompt_count, term_sum_overflow_count, pending_live_action

        if cb_cancelled_box[0] or cb_cancelled.is_set():
            return None

        # 1. Process outcome of previous step (verify BOTH structured step_ok AND tool output!)
        if step_idx > 1 and (step_idx - 1) <= n_prefix:
            prev_idx = step_idx - 2
            actual_replay_outputs.append(last_out)
            actual_replay_statuses.append(bool(last_step_ok))
            if last_step_ok:
                replay_completed += 1
            _, _, exp_out, exp_ok = prefix_turns[prev_idx]
            if (last_out != exp_out) or (bool(last_step_ok) != bool(exp_ok)):
                replay_mismatch_msg = (
                    f"Replay divergence at step {step_idx - 1} for {leader_h.name}: "
                    f"got (ok={last_step_ok}, out={last_out!r}) != expected (ok={exp_ok}, out={exp_out!r})"
                )
                replay_t_end = time.perf_counter()
                term_reason = "replay_mismatch"
                return None
            replay_verified += 1
            if (step_idx - 1) == n_prefix:
                replay_t_end = time.perf_counter()
        elif step_idx > 1:
            # Record completed live turn (with structured step_ok!) into ALL harnesses sharing this worker!
            pending_live_action = None
            group_turns.append((last_asst[0], last_action[0], last_out, bool(last_step_ok)))
            if len(active_group) > 1:
                counters["shared_tool_turns"] += 1
            recorded_asst = _format_recorded_assistant_turn(last_asst[0], last_action[0])
            for h in active_group:
                builders[h.name].record_turn(step_idx - 1, recorded_asst, last_out)

        # 2. Replay prefix actions into fresh isolated world (ZERO LLM calls, ZERO duplicate record_turn!)
        if step_idx <= n_prefix:
            if step_idx == 1:
                replay_t_start = time.perf_counter()
            _, act_code, _, _ = prefix_turns[step_idx - 1]
            replay_issued += 1
            return act_code

        # 3. Live lockstep step: prepare next prompt for every harness in active_group (idempotently cached!)
        rps: Dict[str, Any] = {}
        for h in active_group:
            if cb_cancelled_box[0] or cb_cancelled.is_set():
                return None
            b_h = builders[h.name]
            b_h._dispatch_gate = sum_gate_tuple
            try:
                rps[h.name] = b_h.build_next_prompt()
            except _TurnDispatchCancelled:
                return None
            finally:
                b_h._dispatch_gate = None
        if cb_cancelled_box[0] or cb_cancelled.is_set():
            return None

        # Partition active_group into exact equivalence buckets by (is_terminal, terminal_reason, token_ids, decode_cfg)
        buckets_order: List[Tuple[Any, ...]] = []
        buckets: Dict[Tuple[Any, ...], List[HarnessConfig]] = {}
        for h in active_group:
            rp = rps[h.name]
            if rp.is_terminal:
                sig: Tuple[Any, ...] = (
                    True,
                    rp.terminal_reason,
                    rp.token_ids,
                    rp.token_count,
                    rp.summarizer_overflow_input_tokens,
                    None,
                    None,
                )
            else:
                sig = (
                    False,
                    None,
                    rp.token_ids,
                    h.max_generation_tokens,
                    h.temperature,
                    h.top_p,
                    h.decode_seed,
                )
            if sig not in buckets:
                buckets_order.append(sig)
                buckets[sig] = []
            buckets[sig].append(h)

        if len(buckets_order) > 1:
            # Divergence! Keep bucket 0 (containing active_group[0]) in-place; schedule sibling buckets!
            stay_group = buckets[buckets_order[0]]
            snap_turns = tuple(group_turns)
            snap_hashes = tuple(group_prompt_hashes)
            snap_pcounts = tuple(group_prompt_counts)
            snap_chashes = tuple(group_comp_hashes)
            snap_ccounts = tuple(group_comp_counts)
            snap_asst = tuple(group_asst_outputs)
            for sig in buckets_order[1:]:
                pending_forks.append(
                    (tuple(buckets[sig]), snap_turns, snap_hashes, snap_pcounts, snap_chashes, snap_ccounts, snap_asst, step_idx)
                )
            active_group = stay_group

        ref_rp = rps[active_group[0].name]
        if ref_rp.is_terminal:
            term_reason = ref_rp.terminal_reason or "step_limit_reached"
            term_prompt_hash = _hash_tokens(ref_rp.token_ids)
            term_prompt_count = ref_rp.token_count
            term_sum_overflow_count = ref_rp.summarizer_overflow_input_tokens
            for h_t in active_group:
                rp_t = rps[h_t.name]
                term_meta_by_name[h_t.name] = (
                    rp_t.terminal_reason or "step_limit_reached",
                    _hash_tokens(rp_t.token_ids),
                    rp_t.token_count,
                    rp_t.summarizer_overflow_input_tokens,
                )
            return None

        max_gen_cap = active_group[0].max_generation_tokens
        prompt_hash = _hash_tokens(ref_rp.token_ids)
        prompt_len = len(ref_rp.token_ids)
        gen_fn = llm.generate_from_token_ids
        gen_kwargs = {
            "token_ids": ref_rp.token_ids,
            "rendered_text": ref_rp.rendered_text,
            "max_generation_tokens": max_gen_cap,
            "temperature": active_group[0].temperature,
            "top_p": active_group[0].top_p,
            "decode_seed": active_group[0].decode_seed,
        }
        t_gen_start = time.perf_counter()
        resp_reported_ms = 0.0
        issued_before = len(issued_start_log)
        dispatch_pack: Tuple[Callable[[], Any], ...] = (
            functools.partial(issued_start_log.append, t_gen_start),
            functools.partial(group_prompt_hashes.append, prompt_hash),
            functools.partial(group_prompt_counts.append, prompt_len),
            functools.partial(gen_fn, **gen_kwargs),
        )
        # (S1) Arm dispatch slot, (S2) check cancellation & shared turn/perf deadlines, then (S3) execute
        # pure-C 4-way zip(dispatch_slots, takewhile(deadline > clock()), takewhile(perf_deadline > perf_counter()),
        # dispatch_slots) + accounting + gen_fn! Checking C `time.perf_counter()` AND `dispatch_slots` STRICTLY
        # AFTER `cur_clock()` returns closes BOTH post-close AND pre-close preemption even for Python wrapper clocks!
        cur_deadline = turn_deadline_box[0]
        cur_perf_deadline = perf_deadline_box[0]
        cur_clock = clock_fn_box[0]
        dispatch_slots[:] = [dispatch_pack]
        if cb_cancelled_box[0] or cur_clock() >= cur_deadline or time.perf_counter() >= cur_perf_deadline:
            dispatch_slots.clear()
            return None
        try:
            gate_stream = itertools.chain.from_iterable(
                map(
                    operator.itemgetter(3),
                    zip(
                        dispatch_slots,
                        itertools.takewhile(
                            functools.partial(operator.gt, cur_deadline),
                            map(operator.call, (cur_clock,)),
                        ),
                        itertools.takewhile(
                            functools.partial(operator.gt, cur_perf_deadline),
                            map(operator.call, (time.perf_counter,)),
                        ),
                        dispatch_slots,
                    ),
                )
            )
            call_results = tuple(map(operator.call, gate_stream))
            dispatch_slots.clear()
            if not call_results:
                return None
            resp_raw = call_results[3]
            if type(resp_raw) is not LLMResponse:
                raise ValueError(f"LLM client must return exact LLMResponse, got {type(resp_raw).__name__}.")
            # Take a SINGLE atomic C-level `dict.copy` snapshot and re-validate every field via
            # `LLMResponse.__post_init__` so post-init mutations (such as `completion_token_ids=(True,)`,
            # NaN/subclass timings, deleted fields, or concurrent `vars(resp).update(...)`) fail closed!
            resp_dict = object.__getattribute__(resp_raw, "__dict__")
            if type(resp_dict) is not dict:
                raise ValueError("LLMResponse __dict__ must be exact dict with exact str keys.")
            resp_copy = dict.copy(resp_dict)
            if not all(type(k) is str for k in dict.keys(resp_copy)):
                raise ValueError("LLMResponse __dict__ must be exact dict with exact str keys.")
            missing_rf = [f.name for f in dataclass_fields(LLMResponse) if f.name not in resp_copy]
            if missing_rf:
                raise ValueError(f"LLMResponse missing required field(s): {missing_rf}")
            resp = LLMResponse(
                assistant_text=resp_copy["assistant_text"],
                action_code=resp_copy["action_code"],
                prompt_tokens=resp_copy["prompt_tokens"],
                completion_tokens=resp_copy["completion_tokens"],
                kv_cached_tokens=resp_copy["kv_cached_tokens"],
                simulated_or_wall_ms=resp_copy["simulated_or_wall_ms"],
                completion_token_ids=resp_copy["completion_token_ids"],
            )
            resp_reported_ms = float(resp.simulated_or_wall_ms)
            if resp.prompt_tokens < prompt_len:
                raise ValueError(
                    f"LLM underbilled prompt tokens: reported prompt_tokens={resp.prompt_tokens} "
                    f"< rendered prompt length {prompt_len}."
                )
            if resp.completion_tokens < 1 or resp.completion_tokens > max_gen_cap:
                raise ValueError(
                    f"LLM violated frozen max_generation_tokens cap: reported completion_tokens={resp.completion_tokens} "
                    f"outside [1, {max_gen_cap}]."
                )
            if resp.completion_token_ids is not None and len(resp.completion_token_ids) > max_gen_cap:
                raise ValueError(
                    f"LLM violated frozen max_generation_tokens cap: returned {len(resp.completion_token_ids)} "
                    f"completion_token_ids > {max_gen_cap}."
                )
            if resp.kv_cached_tokens > resp.prompt_tokens:
                raise ValueError(
                    f"LLM reported kv_cached_tokens={resp.kv_cached_tokens} > prompt_tokens={resp.prompt_tokens}."
                )
            elapsed_ok_ms = max(0.0, (time.perf_counter() - t_gen_start) * 1000.0)
            step_billed_ms = max(elapsed_ok_ms, resp_reported_ms)
            if not math.isfinite(run_llm_ms + step_billed_ms):
                raise ValueError("Aggregate LLM wall_ms overflowed finite float64 range.")
        except BaseException:
            dispatch_slots.clear()
            if len(issued_start_log) > issued_before:
                elapsed_fail_ms = max(0.0, (time.perf_counter() - t_gen_start) * 1000.0)
                with llm_lock:
                    run_llm_calls_failed += 1
                    cand_fail_ms = run_llm_ms + max(elapsed_fail_ms, resp_reported_ms)
                    if math.isfinite(cand_fail_ms):
                        run_llm_ms = cand_fail_ms
            raise
        with llm_lock:
            run_llm_calls_completed += 1
            run_prompt_toks += resp.prompt_tokens
            run_comp_toks += resp.completion_tokens
            run_kv_toks += resp.kv_cached_tokens
            run_llm_ms += step_billed_ms
        if cb_cancelled_box[0]:
            return None
        if len(active_group) > 1:
            counters["shared_llm_generations"] += 1

        comp_hash = (
            _hash_tokens(resp.completion_token_ids)
            if resp.completion_token_ids is not None
            else "unprovided_tokens"
        )
        group_comp_hashes.append(comp_hash)
        group_comp_counts.append(resp.completion_tokens)
        group_asst_outputs.append(resp.assistant_text)
        last_asst[0] = resp.assistant_text
        if resp.action_code is None:
            term_reason = "agent_done"
            return None
        last_action[0] = resp.action_code
        pending_live_action = resp.action_code
        return resp.action_code

    replay_ms = 0.0
    cancel_fn = getattr(llm, "cancel_active", None)

    def _on_cb_timeout() -> None:
        _cancel_dispatch_gate()
        if callable(cancel_fn):
            cancel_fn()

    # Expose O(1) non-blocking hooks so IsolatedAppWorldPool can arm the shared turn deadline before
    # callback launch and close the dispatch gate synchronously on timeout (before spawning cancel_thr)!
    setattr(_on_cb_timeout, "arm_turn_deadline", _arm_turn_deadline)
    setattr(_on_cb_timeout, "close_gate", _cancel_dispatch_gate)

    session_kwargs: Dict[str, Any] = {
        "slot_index": slot_idx,
        "task_id": task.task_id,
        "experiment_name": f"{experiment_prefix}_{leader_h.name}",
        "step_callback": step_cb,
        "max_steps": max(h.max_steps for h in subgroup) + 1,
        "step_timeout_s": step_timeout_s,
        "receive_step_status": True,
        "task_timeout_s": task_timeout_s,
    }
    try:
        _run_sig = inspect.signature(pool.run_interactive_session)
        _accepts_timeout_hook = (
            "on_callback_timeout" in _run_sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _run_sig.parameters.values())
        )
    except (TypeError, ValueError):
        _accepts_timeout_hook = callable(cancel_fn)
    if _accepts_timeout_hook:
        session_kwargs["on_callback_timeout"] = _on_cb_timeout
    try:
        eval_res = pool.run_interactive_session(**session_kwargs)
    except Exception as exc:
        _cancel_dispatch_gate()
        if replay_t_start is not None:
            end_t = replay_t_end if replay_t_end is not None else time.perf_counter()
            replay_ms = (end_t - replay_t_start) * 1000.0
        (
            issued_snap, completed_snap, failed_snap, outstanding_snap,
            llm_ms_snap, unknown_llm, _, _, _,
            known_branch_prompt_toks, known_branch_comp_toks, known_branch_kv_toks,
        ) = _snapshot_llm_accounting()
        b_part = builders[active_group[0].name]
        b_part_sum = b_part.summarizer_usage_snapshot()
        all_sum_snaps = [b.summarizer_usage_snapshot() for b in run_builders.values()]
        completed_traces = tuple(traces_out.values())
        def _safe_finite_ms_sum(vals: Iterable[float]) -> Tuple[float, bool]:
            acc = 0.0
            overflowed = False
            for v in vals:
                fv = float(v)
                if not math.isfinite(fv):
                    return sys.float_info.max, True
                nxt = acc + fv
                if not math.isfinite(nxt):
                    return sys.float_info.max, True
                acc = nxt
            return acc, overflowed

        tot_summ_calls = sum(s["calls"] for s in all_sum_snaps)
        tot_summ_ms, ov_summ_ms = _safe_finite_ms_sum(s["wall_ms"] for s in all_sum_snaps)
        tot_summ_comp_p = sum(s["completed_prompt_tokens"] for s in all_sum_snaps)
        tot_summ_comp_c = sum(s["completed_completion_tokens"] for s in all_sum_snaps)
        tot_summ_min_sent = sum(s["min_sent_prompt_tokens"] for s in all_sum_snaps)
        tot_llm_calls = issued_snap + sum(t.llm_calls_attributed for t in completed_traces)
        tot_llm_ms, ov_llm_ms = _safe_finite_ms_sum(
            [llm_ms_snap, *(t.llm_simulated_or_wall_ms for t in completed_traces)]
        )
        tot_rep_ms, ov_rep_ms = _safe_finite_ms_sum(
            [replay_ms, *(t.fork_replay_ms for t in completed_traces)]
        )
        # Retain known completed-call tokens even on prior branches whose later call timed out/failed!
        known_tot_p = known_branch_prompt_toks + sum(
            (t.prompt_tokens_total if t.prompt_tokens_total is not None else t.completed_prompt_tokens_total)
            for t in completed_traces
        )
        known_tot_c = known_branch_comp_toks + sum(
            (t.completion_tokens_total if t.completion_tokens_total is not None else t.completed_completion_tokens_total)
            for t in completed_traces
        )
        known_tot_kv = known_branch_kv_toks + sum(
            (t.kv_cached_tokens_total if t.kv_cached_tokens_total is not None else t.completed_kv_cached_tokens_total)
            for t in completed_traces
        )
        any_unknown = (
            unknown_llm
            or ov_summ_ms
            or ov_llm_ms
            or ov_rep_ms
            or any(s["has_unknown_usage"] for s in all_sum_snaps)
            or any(t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in completed_traces)
        )
        partial = ForkExecutionPartialReceipt(
            harness_name=leader_h.name,
            task_id=task.task_id,
            fork_step=fork_step_in,
            replay_issued=replay_issued,
            replay_completed=replay_completed,
            replay_verified=replay_verified,
            replay_wall_ms=replay_ms,
            llm_calls_attributed=issued_snap,
            llm_simulated_or_wall_ms=llm_ms_snap,
            summarizer_calls=b_part_sum["calls"],
            summarizer_wall_ms=b_part_sum["wall_ms"],
            total_llm_calls_incurred=tot_llm_calls,
            total_llm_ms_incurred=tot_llm_ms,
            total_summarizer_calls_incurred=tot_summ_calls,
            total_summarizer_wall_ms_incurred=tot_summ_ms,
            total_replay_wall_ms_incurred=tot_rep_ms,
            completed_branch_traces=completed_traces,
            llm_calls_issued=issued_snap,
            llm_calls_completed=completed_snap,
            llm_calls_failed=failed_snap,
            llm_calls_outstanding=outstanding_snap,
            has_unknown_usage=any_unknown,
            completed_prompt_tokens_incurred=known_tot_p,
            completed_completion_tokens_incurred=known_tot_c,
            completed_kv_cached_tokens_incurred=known_tot_kv,
            completed_summarizer_prompt_tokens_incurred=tot_summ_comp_p,
            completed_summarizer_completion_tokens_incurred=tot_summ_comp_c,
            summarizer_min_sent_prompt_tokens_incurred=tot_summ_min_sent,
        )
        raise ForkExecutionError(
            f"Forked branch {leader_h.name} on {task.task_id} aborted: {exc}",
            partial_receipt=partial,
        ) from exc
    finally:
        _cancel_dispatch_gate()
        if replay_t_start is not None:
            end_t = replay_t_end if replay_t_end is not None else time.perf_counter()
            replay_ms = (end_t - replay_t_start) * 1000.0

    if replay_mismatch_msg is not None:
        term_reason = "replay_mismatch"
        eval_res = WorldEvalResult(
            task_id=eval_res.task_id,
            experiment_name=eval_res.experiment_name,
            status="replay_mismatch",
            tgc_pass=None,
            collateral_intact=None,
            digest="",
            digest_kind="none",
            attempted_steps=eval_res.attempted_steps,
            completed_steps=eval_res.completed_steps,
            recoverable_step_errors=eval_res.recoverable_step_errors,
            timed_out=False,
            error=replay_mismatch_msg,
            timing=eval_res.timing,
            worker_pid=eval_res.worker_pid,
        )
        actions_t = tuple(a for (_, a, _, _) in prefix_turns[:replay_issued])
        tool_outs_t = tuple(actual_replay_outputs)
        statuses_t = tuple(actual_replay_statuses)
    else:
        if eval_res.status != "ok":
            term_reason = "world_error"
        # If prefix replay aborted/timed out before completing all n_prefix steps, report ONLY
        # actually issued replay actions and actually observed replay outputs/statuses (NEVER
        # copy unexecuted expected prefix turns as observed execution!).
        if n_prefix > 0 and (replay_verified < n_prefix or replay_issued > len(actual_replay_outputs)):
            actions_t = tuple(a for (_, a, _, _) in prefix_turns[:replay_issued])
            tool_outs_t = tuple(actual_replay_outputs)
            statuses_t = tuple(actual_replay_statuses)
        else:
            # Preserve an issued live action ONLY if the pool actually attempted submitting it
            # (never record an unsubmitted action when a callback timed out with attempted_steps == len(group_turns)!).
            submitted_extra = (
                pending_live_action is not None
                and (eval_res.attempted_steps is None or eval_res.attempted_steps > len(group_turns))
            )
            if submitted_extra:
                assert pending_live_action is not None
                actions_t = tuple(a for (_, a, _, _) in group_turns) + (pending_live_action,)
            else:
                actions_t = tuple(a for (_, a, _, _) in group_turns)
            tool_outs_t = tuple(o for (_, _, o, _) in group_turns)
            statuses_t = tuple(st for (_, _, _, st) in group_turns)
    hashes_t = tuple(group_prompt_hashes)
    pcounts_t = tuple(group_prompt_counts)
    comp_hashes_t = tuple(group_comp_hashes)
    comp_counts_t = tuple(group_comp_counts)
    asst_t = tuple(group_asst_outputs)

    # Snapshot physical LLM & summarizer accounting cleanly (captures timed-out in-flight calls!)
    (
        issued_snap, completed_snap, failed_snap, outstanding_snap,
        llm_ms_snap, unknown_llm, p_toks_snap, c_toks_snap, kv_toks_snap,
        known_p_snap, known_c_snap, known_kv_snap,
    ) = _snapshot_llm_accounting()

    # Record leader's trace
    b_lead = builders[active_group[0].name]
    lead_sum = b_lead.summarizer_usage_snapshot()
    traces_out[active_group[0].name] = BranchExecutionTrace(
        harness_name=active_group[0].name,
        task_id=task.task_id,
        eval_result=eval_res,
        prompt_token_hashes=hashes_t,
        completion_token_hashes=comp_hashes_t,
        completion_token_counts=comp_counts_t,
        assistant_outputs=asst_t,
        actions=actions_t,
        tool_outputs=tool_outs_t,
        step_statuses=statuses_t,
        terminal_reason=term_reason,
        llm_calls_attributed=issued_snap,
        prompt_tokens_total=p_toks_snap,
        completion_tokens_total=c_toks_snap,
        kv_cached_tokens_total=kv_toks_snap,
        llm_simulated_or_wall_ms=llm_ms_snap,
        summarizer_calls=lead_sum["calls"],
        summarizer_prompt_tokens=lead_sum["prompt_tokens"],
        summarizer_completion_tokens=lead_sum["completion_tokens"],
        summarizer_wall_ms=lead_sum["wall_ms"],
        compaction_events=tuple(b_lead.compaction_events),
        fork_step=fork_step_in,
        fork_replay_issued=replay_issued,
        fork_replay_completed=replay_completed,
        fork_replay_verified=replay_verified,
        fork_replay_ms=replay_ms,
        shared_failure_from=None,
        llm_calls_issued=issued_snap,
        llm_calls_completed=completed_snap,
        llm_calls_failed=failed_snap,
        llm_calls_outstanding=outstanding_snap,
        has_unknown_llm_usage=unknown_llm,
        summarizer_calls_issued=lead_sum["issued"],
        summarizer_calls_completed=lead_sum["completed"],
        summarizer_calls_failed=lead_sum["failed"],
        summarizer_calls_outstanding=lead_sum["outstanding"],
        has_unknown_summarizer_usage=lead_sum["has_unknown_usage"],
        summarizer_min_sent_prompt_tokens=lead_sum["min_sent_prompt_tokens"],
        prompt_token_counts=pcounts_t,
        terminal_prompt_token_hash=term_prompt_hash,
        terminal_prompt_token_count=term_prompt_count,
        terminal_summarizer_overflow_input_tokens=term_sum_overflow_count,
        max_generation_tokens=active_group[0].max_generation_tokens,
        completed_prompt_tokens_total=known_p_snap,
        completed_completion_tokens_total=known_c_snap,
        completed_kv_cached_tokens_total=known_kv_snap,
        completed_summarizer_prompt_tokens=lead_sum["completed_prompt_tokens"],
        completed_summarizer_completion_tokens=lead_sum["completed_completion_tokens"],
    )

    # Any followers that remained 100% identical to active_group[0] through termination reuse the logical trace
    for follower in active_group[1:]:
        b_f = builders[follower.name]
        f_sum = b_f.summarizer_usage_snapshot()
        f_tm = term_meta_by_name.get(follower.name)
        f_term_reason = f_tm[0] if (f_tm is not None and eval_res.status == "ok" and replay_mismatch_msg is None) else term_reason
        f_term_hash = f_tm[1] if (f_tm is not None and eval_res.status == "ok" and replay_mismatch_msg is None) else term_prompt_hash
        f_term_count = f_tm[2] if (f_tm is not None and eval_res.status == "ok" and replay_mismatch_msg is None) else term_prompt_count
        f_term_sum_ov = f_tm[3] if (f_tm is not None and eval_res.status == "ok" and replay_mismatch_msg is None) else term_sum_overflow_count
        traces_out[follower.name] = BranchExecutionTrace(
            harness_name=follower.name,
            task_id=task.task_id,
            eval_result=eval_res,
            prompt_token_hashes=hashes_t,
            completion_token_hashes=comp_hashes_t,
            completion_token_counts=comp_counts_t,
            assistant_outputs=asst_t,
            actions=actions_t,
            tool_outputs=tool_outs_t,
            step_statuses=statuses_t,
            terminal_reason=f_term_reason,
            llm_calls_attributed=0,
            prompt_tokens_total=None if unknown_llm else 0,
            completion_tokens_total=None if unknown_llm else 0,
            kv_cached_tokens_total=None if unknown_llm else 0,
            llm_simulated_or_wall_ms=0.0,
            summarizer_calls=f_sum["calls"],
            summarizer_prompt_tokens=f_sum["prompt_tokens"],
            summarizer_completion_tokens=f_sum["completion_tokens"],
            summarizer_wall_ms=f_sum["wall_ms"],
            compaction_events=tuple(b_f.compaction_events),
            fork_step=fork_step_in,
            fork_replay_issued=0,
            fork_replay_completed=0,
            fork_replay_verified=0,
            fork_replay_ms=0.0,
            shared_failure_from=(active_group[0].name if eval_res.status != "ok" or replay_mismatch_msg else None),
            llm_calls_issued=0,
            llm_calls_completed=0,
            llm_calls_failed=0,
            llm_calls_outstanding=0,
            has_unknown_llm_usage=unknown_llm,
            summarizer_calls_issued=f_sum["issued"],
            summarizer_calls_completed=f_sum["completed"],
            summarizer_calls_failed=f_sum["failed"],
            summarizer_calls_outstanding=f_sum["outstanding"],
            has_unknown_summarizer_usage=f_sum["has_unknown_usage"],
            summarizer_min_sent_prompt_tokens=f_sum["min_sent_prompt_tokens"],
            shared_worker_leader=active_group[0].name,
            prompt_token_counts=pcounts_t,
            terminal_prompt_token_hash=f_term_hash,
            terminal_prompt_token_count=f_term_count,
            terminal_summarizer_overflow_input_tokens=f_term_sum_ov,
            max_generation_tokens=follower.max_generation_tokens,
            completed_summarizer_prompt_tokens=f_sum["completed_prompt_tokens"],
            completed_summarizer_completion_tokens=f_sum["completed_completion_tokens"],
        )

    # Recurse sequentially onto every forked sibling subgroup with their LIVE preserved builders!
    for child_group, c_turns, c_hashes, c_pcounts, c_chashes, c_ccounts, c_asst, f_step in pending_forks:
        _run_subgroup_tree(
            pool=pool,
            task=task,
            subgroup=child_group,
            builders=builders,
            prefix_turns=c_turns,
            prefix_prompt_hashes=c_hashes,
            prefix_comp_hashes=c_chashes,
            prefix_comp_counts=c_ccounts,
            prefix_assistant_outputs=c_asst,
            experiment_prefix=experiment_prefix,
            llm=llm,
            step_timeout_s=step_timeout_s,
            fork_step_in=f_step,
            traces_out=traces_out,
            counters=counters,
            slot_cursor=slot_cursor,
            all_builders=run_builders,
            task_timeout_s=task_timeout_s,
            prefix_prompt_counts=c_pcounts,
        )


def run_independent_full_task(
    pool: IsolatedAppWorldPool,
    task: TaskDescriptor,
    harnesses: Sequence[HarnessConfig],
    tokenizer: ChatTemplateTokenizer,
    llm: DeterministicLLMClient,
    summarizers: Optional[Mapping[str, SummarizerFn]] = None,
    experiment_prefix: str = "indep",
    step_timeout_s: float = 10.0,
    task_timeout_s: Optional[float] = None,
) -> TaskExecutionSummary:
    """Run all committed harnesses completely independently from step 1 (immutable run plan)."""
    harnesses_snap = _snapshot_and_validate_harnesses(harnesses)
    sum_snap = dict(summarizers or {})
    roster_sha = _roster_fingerprint(harnesses_snap)

    t0 = time.perf_counter()
    # Validate & instantiate ALL harness builders upfront BEFORE spending any LLM call!
    all_builders: Dict[str, HarnessContextBuilder] = {
        h.name: HarnessContextBuilder(h, task.task_id, task.instruction, tokenizer, summarizer=sum_snap.get(h.name))
        for h in harnesses_snap
    }
    traces: Dict[str, BranchExecutionTrace] = {}
    counters = {"shared_llm_generations": 0, "shared_tool_turns": 0}
    slot_cursor = [0]

    for h in harnesses_snap:
        b = all_builders[h.name]
        _run_subgroup_tree(
            pool=pool,
            task=task,
            subgroup=(h,),
            builders={h.name: b},
            prefix_turns=(),
            prefix_prompt_hashes=(),
            prefix_comp_hashes=(),
            prefix_comp_counts=(),
            prefix_assistant_outputs=(),
            experiment_prefix=experiment_prefix,
            llm=llm,
            step_timeout_s=step_timeout_s,
            fork_step_in=None,
            traces_out=traces,
            counters=counters,
            slot_cursor=slot_cursor,
            all_builders=all_builders,
            task_timeout_s=task_timeout_s,
        )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return TaskExecutionSummary(
        task_id=task.task_id,
        mode="independent",
        schedule_mode="independent_sequential",
        roster_names=tuple(h.name for h in harnesses_snap),
        roster_sha256=roster_sha,
        traces=traces,
        total_llm_calls=sum(t.llm_calls_attributed for t in traces.values()),
        shared_llm_generations=0,
        shared_tool_turns=0,
        total_summarizer_calls=sum(t.summarizer_calls for t in traces.values()),
        total_fork_replay_ms=0.0,
        total_wall_ms=wall_ms,
        total_llm_calls_issued=sum(t.llm_calls_issued for t in traces.values()),
        total_llm_calls_completed=sum(t.llm_calls_completed for t in traces.values()),
        total_llm_calls_failed=sum(t.llm_calls_failed for t in traces.values()),
        total_llm_calls_outstanding=sum(t.llm_calls_outstanding for t in traces.values()),
        has_unknown_usage=any(t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in traces.values()),
        roster_configs=harnesses_snap,
    )


def run_forked_full_task(
    pool: IsolatedAppWorldPool,
    task: TaskDescriptor,
    harnesses: Sequence[HarnessConfig],
    tokenizer: ChatTemplateTokenizer,
    llm: DeterministicLLMClient,
    summarizers: Optional[Mapping[str, SummarizerFn]] = None,
    experiment_prefix: str = "forked",
    step_timeout_s: float = 10.0,
    task_timeout_s: Optional[float] = None,
) -> TaskExecutionSummary:
    """
    Optimized Full Execution via recursive subgroup common-prefix tree forking (immutable plan):
      - Preserves every harness's live HarnessContextBuilder across splits (zero lost summary state,
        zero duplicate summarizer invocations).
      - Continues sharing within diverged subgroups of size >= 2 until they diverge further.
    """
    harnesses_snap = _snapshot_and_validate_harnesses(harnesses)
    sum_snap = dict(summarizers or {})
    roster_sha = _roster_fingerprint(harnesses_snap)

    t0 = time.perf_counter()
    builders = {
        h.name: HarnessContextBuilder(h, task.task_id, task.instruction, tokenizer, summarizer=sum_snap.get(h.name))
        for h in harnesses_snap
    }
    traces: Dict[str, BranchExecutionTrace] = {}
    counters = {"shared_llm_generations": 0, "shared_tool_turns": 0}
    slot_cursor = [0]

    _run_subgroup_tree(
        pool=pool,
        task=task,
        subgroup=harnesses_snap,
        builders=builders,
        prefix_turns=(),
        prefix_prompt_hashes=(),
        prefix_comp_hashes=(),
        prefix_comp_counts=(),
        prefix_assistant_outputs=(),
        experiment_prefix=experiment_prefix,
        llm=llm,
        step_timeout_s=step_timeout_s,
        fork_step_in=None,
        traces_out=traces,
        counters=counters,
        slot_cursor=slot_cursor,
        all_builders=builders,
        task_timeout_s=task_timeout_s,
    )

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return TaskExecutionSummary(
        task_id=task.task_id,
        mode="forked",
        schedule_mode="recursive_tree_fork_sequential_replay",
        roster_names=tuple(h.name for h in harnesses_snap),
        roster_sha256=roster_sha,
        traces=traces,
        total_llm_calls=sum(t.llm_calls_attributed for t in traces.values()),
        shared_llm_generations=counters["shared_llm_generations"],
        shared_tool_turns=counters["shared_tool_turns"],
        total_summarizer_calls=sum(t.summarizer_calls for t in traces.values()),
        total_fork_replay_ms=sum(t.fork_replay_ms for t in traces.values()),
        total_wall_ms=wall_ms,
        total_llm_calls_issued=sum(t.llm_calls_issued for t in traces.values()),
        total_llm_calls_completed=sum(t.llm_calls_completed for t in traces.values()),
        total_llm_calls_failed=sum(t.llm_calls_failed for t in traces.values()),
        total_llm_calls_outstanding=sum(t.llm_calls_outstanding for t in traces.values()),
        has_unknown_usage=any(t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in traces.values()),
        roster_configs=harnesses_snap,
    )


@dataclass(frozen=True)
class ForkEquivalenceReport:
    task_id: str
    verdict: str  # "equivalent" | "mismatch" | "inconclusive"
    mismatches: Tuple[str, ...]
    inconclusive_reasons: Tuple[str, ...]
    independent_llm_calls: int
    forked_llm_calls: int
    llm_calls_saved: int
    shared_llm_generations: int
    shared_tool_turns: int
    total_fork_replay_ms: float
    equivalence_scope: str = "unverified"  # "canonical_python_db_state" | "db_only_opt_out" | "transcript_only_opt_out" | "unverified"

    @property
    def equivalent(self) -> bool:
        return self.verdict == "equivalent"

    @property
    def full_state_equivalent(self) -> bool:
        return self.verdict == "equivalent" and self.equivalence_scope == "canonical_python_db_state"


def _logical_compaction_signature(
    events: Tuple[CompactionEvent, ...],
) -> Tuple[Tuple[int, Tuple[int, ...], int, int], ...]:
    return tuple(
        (e.step_index, e.compacted_turn_indices, e.prompt_tokens, e.completion_tokens)
        for e in events
    )


def _reconstruct_expected_fork_tree(
    roster_names: Tuple[str, ...],
    traces: Mapping[str, BranchExecutionTrace],
) -> Tuple[Dict[str, Optional[int]], Dict[str, Optional[str]], int, int, List[str]]:
    """
    Deterministically reconstruct the exact recursive subgroup fork tree
    (`expected_fork_step`, `expected_shared_worker_leader`, `expected_shared_llm_generations`,
    `expected_shared_tool_turns`, `shared_inconsistencies`) directly from recorded per-step
    `prompt_token_hashes`, completions, `actions`, and `terminal_reason` across `roster_names`.
    Verifies that every subgroup sharing a physical LLM generation or tool turn records identical
    completion/action/tool/status evidence (and identical terminal verdict if sharing to completion).
    """
    exp_fork_step: Dict[str, Optional[int]] = {}
    exp_leader: Dict[str, Optional[str]] = {}
    shared_llm = 0
    shared_tool_turns = 0
    shared_inconsistencies: List[str] = []

    def _sim(group: List[str], start_step: int, fork_step_in: Optional[int]) -> None:
        nonlocal shared_llm, shared_tool_turns
        active = list(group)
        step = start_step
        pending: List[Tuple[List[str], int]] = []

        def _safe_hash_key(val: Any, ctx_lbl: str) -> Any:
            if val is None or type(val) is str:
                return val
            shared_inconsistencies.append(f"malformed/unhashable token hash on {ctx_lbl}")
            return ("__invalid_hash__", id(val))

        def _safe_int_key(val: Any, ctx_lbl: str) -> Any:
            if val is None or type(val) is int:
                return val
            shared_inconsistencies.append(f"malformed/unhashable integer field on {ctx_lbl}")
            return ("__invalid_int__", id(val))

        while True:
            idx = step - 1
            buckets_order: List[Tuple[bool, Any, Any, Any, Any]] = []
            buckets: Dict[Tuple[bool, Any, Any, Any, Any], List[str]] = {}
            for nm in active:
                tr = traces[nm]
                p_hashes = getattr(tr, "prompt_token_hashes", None)
                if type(p_hashes) is not tuple:
                    shared_inconsistencies.append(f"{nm}: missing or non-tuple prompt_token_hashes")
                    p_hashes = ()
                if idx < len(p_hashes):
                    sig: Tuple[bool, Any, Any, Any, Any] = (
                        False,
                        None,
                        _safe_hash_key(p_hashes[idx], f"{nm}.prompt_token_hashes[{idx}]"),
                        _safe_int_key(getattr(tr, "max_generation_tokens", None), f"{nm}.max_generation_tokens"),
                        None,
                    )
                else:
                    # Match runtime partition key EXACTLY: terminal buckets partition by terminal reason,
                    # terminal prompt token hash/count, AND terminal_summarizer_overflow_input_tokens!
                    t_hash = getattr(tr, "terminal_prompt_token_hash", None)
                    sig = (
                        True,
                        _safe_hash_key(getattr(tr, "terminal_reason", None), f"{nm}.terminal_reason"),
                        _safe_hash_key(t_hash, f"{nm}.terminal_prompt_token_hash"),
                        _safe_int_key(getattr(tr, "terminal_prompt_token_count", None), f"{nm}.terminal_prompt_token_count"),
                        _safe_int_key(getattr(tr, "terminal_summarizer_overflow_input_tokens", None), f"{nm}.terminal_summarizer_overflow_input_tokens"),
                    )
                if sig not in buckets:
                    buckets_order.append(sig)
                    buckets[sig] = []
                buckets[sig].append(nm)

            if len(buckets_order) > 1:
                active = buckets[buckets_order[0]]
                for sig in buckets_order[1:]:
                    pending.append((buckets[sig], step))

            ref_nm = active[0]
            ref = traces[ref_nm]
            ref_p_hashes = getattr(ref, "prompt_token_hashes", None)
            if type(ref_p_hashes) is not tuple or idx >= len(ref_p_hashes):
                break
            ref_acts = getattr(ref, "actions", None)
            ref_aouts = getattr(ref, "assistant_outputs", None)
            ref_touts = getattr(ref, "tool_outputs", None)
            ref_sstat = getattr(ref, "step_statuses", None)
            ref_ccnts = getattr(ref, "completion_token_counts", None)
            def _exact_prim_eq(a: Any, b: Any, allowed: Tuple[type, ...]) -> bool:
                ta = type(a)
                if ta is not type(b) or not any(ta is t for t in allowed):
                    return False
                return bool(a == b)

            if len(active) > 1:
                shared_llm += 1
                ref_c_hashes = getattr(ref, "completion_token_hashes", None)
                for fol_nm in active[1:]:
                    ftr = traces[fol_nm]
                    ftr_c_hashes = getattr(ftr, "completion_token_hashes", None)
                    ftr_acts = getattr(ftr, "actions", None)
                    ftr_aouts = getattr(ftr, "assistant_outputs", None)
                    ftr_touts = getattr(ftr, "tool_outputs", None)
                    ftr_sstat = getattr(ftr, "step_statuses", None)
                    ftr_ccnts = getattr(ftr, "completion_token_counts", None)
                    if (
                        type(ftr_c_hashes) is not tuple
                        or type(ref_c_hashes) is not tuple
                        or type(ftr_aouts) is not tuple
                        or type(ref_aouts) is not tuple
                        or type(ftr_acts) is not tuple
                        or type(ref_acts) is not tuple
                        or type(ftr_ccnts) is not tuple
                        or type(ref_ccnts) is not tuple
                        or idx >= len(ftr_aouts)
                        or idx >= len(ref_aouts)
                        or idx >= len(ftr_c_hashes)
                        or idx >= len(ref_c_hashes)
                        or idx >= len(ftr_ccnts)
                        or idx >= len(ref_ccnts)
                        or not _exact_prim_eq(ftr_aouts[idx], ref_aouts[idx], (str,))
                        or not _exact_prim_eq(ftr_c_hashes[idx], ref_c_hashes[idx], (str,))
                        or not _exact_prim_eq(ftr_ccnts[idx], ref_ccnts[idx], (int,))
                        or (idx < len(ftr_acts)) != (idx < len(ref_acts))
                    ):
                        shared_inconsistencies.append(
                            f"shared LLM generation at step {step} between {ref_nm} and {fol_nm} "
                            f"has inconsistent completion/action evidence"
                        )
                    elif idx < len(ref_acts) and (
                        type(ftr_touts) is not tuple
                        or type(ref_touts) is not tuple
                        or type(ftr_sstat) is not tuple
                        or type(ref_sstat) is not tuple
                        or idx >= len(ftr_touts)
                        or idx >= len(ref_touts)
                        or idx >= len(ftr_sstat)
                        or idx >= len(ref_sstat)
                        or not _exact_prim_eq(ftr_acts[idx], ref_acts[idx], (str,))
                        or not _exact_prim_eq(ftr_touts[idx], ref_touts[idx], (str,))
                        or not _exact_prim_eq(ftr_sstat[idx], ref_sstat[idx], (bool,))
                    ):
                        shared_inconsistencies.append(
                            f"shared tool turn at step {step} between {ref_nm} and {fol_nm} "
                            f"has inconsistent action/tool/status evidence"
                        )
            if type(ref_acts) is tuple and idx < len(ref_acts):
                if len(active) > 1:
                    shared_tool_turns += 1
                step += 1
            else:
                break

        leader = active[0]
        ref_end = traces[leader]
        exp_fork_step[leader] = fork_step_in
        exp_leader[leader] = None
        _M_END = object()

        def _exact_end_eq(a: Any, b: Any, allowed: Tuple[type, ...]) -> bool:
            ta = type(a)
            if ta is not type(b) or not any(ta is t for t in allowed):
                return False
            return bool(a == b)

        for follower in active[1:]:
            exp_fork_step[follower] = fork_step_in
            exp_leader[follower] = leader
            ftr_end = traces[follower]
            if (
                not _exact_end_eq(getattr(ftr_end, "terminal_reason", _M_END), getattr(ref_end, "terminal_reason", _M_END), (str,))
                or not _exact_end_eq(getattr(ftr_end, "terminal_prompt_token_hash", _M_END), getattr(ref_end, "terminal_prompt_token_hash", _M_END), (str, type(None)))
                or not _exact_end_eq(getattr(ftr_end, "terminal_prompt_token_count", _M_END), getattr(ref_end, "terminal_prompt_token_count", _M_END), (int, type(None)))
                or not _exact_end_eq(getattr(ftr_end, "terminal_summarizer_overflow_input_tokens", _M_END), getattr(ref_end, "terminal_summarizer_overflow_input_tokens", _M_END), (int, type(None)))
                or not _exact_end_eq(getattr(ftr_end.eval_result, "tgc_pass", _M_END), getattr(ref_end.eval_result, "tgc_pass", _M_END), (int, type(None)))
                or not _exact_end_eq(getattr(ftr_end.eval_result, "collateral_intact", _M_END), getattr(ref_end.eval_result, "collateral_intact", _M_END), (bool, type(None)))
                or not _exact_end_eq(getattr(ftr_end.eval_result, "digest", _M_END), getattr(ref_end.eval_result, "digest", _M_END), (str,))
                or not _exact_end_eq(getattr(ftr_end.eval_result, "digest_kind", _M_END), getattr(ref_end.eval_result, "digest_kind", _M_END), (str,))
            ):
                shared_inconsistencies.append(
                    f"shared follower {follower} disagrees with leader {leader} on terminal outcome/digest"
                )

        for child_group, f_step in pending:
            _sim(child_group, f_step, f_step)

    _sim(list(roster_names), 1, None)
    return exp_fork_step, exp_leader, shared_llm, shared_tool_turns, shared_inconsistencies


def _is_valid_nonneg_ms(val: Any) -> bool:
    t_val = type(val)
    if t_val is not int and t_val is not float:
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    return math.isfinite(fv) and fv >= 0.0


def _safe_val_repr(val: Any, _depth: int = 0, _seen: Optional[set] = None) -> str:
    """Safe repr for arbitrary/corrupted fields without ever invoking user `__repr__`, huge-int str, or cycles."""
    t_v = type(val)
    if t_v is int:
        return f"<int {val.bit_length()}b>" if val.bit_length() > 1024 else int.__repr__(val)
    if t_v is str:
        s = str.__repr__(val)
        return s if len(s) <= 160 else s[:157] + "..."
    if t_v is float:
        return float.__repr__(val)
    if t_v is bool:
        return "True" if val else "False"
    if val is None:
        return "None"
    if t_v is tuple or t_v is list:
        oid = id(val)
        if _seen is not None and oid in _seen:
            return "(...)" if t_v is tuple else "[...]"
        if _depth >= 3 or len(val) > 8:
            return f"<{t_v.__name__} len={len(val)}>"
        seen_set = set() if _seen is None else _seen
        seen_set.add(oid)
        try:
            inner = ", ".join(_safe_val_repr(x, _depth + 1, seen_set) for x in val)
        finally:
            seen_set.discard(oid)
        if t_v is tuple:
            return f"({inner},)" if len(val) == 1 else f"({inner})"
        return f"[{inner}]"
    try:
        tname = type.__getattribute__(t_v, "__name__")
        return f"<{tname}>" if type(tname) is str else "<unreadable>"
    except BaseException:
        return "<unreadable>"


def _missing_dataclass_fields(obj: Any) -> Tuple[str, ...]:
    """
    Detect dataclass fields deleted via `object.__delattr__` (or corrupted non-exact `__dict__`
    stores / non-plain-`str` field keys) without ever dispatching user code on custom `dict`
    or `str` subclasses!
    """
    cls = type(obj)
    try:
        d = object.__getattribute__(obj, "__dict__")
    except Exception:
        return ("__corrupt_dict__",)
    if type(d) is not dict or not all(type(k) is str for k in dict.keys(d)):
        return ("__corrupt_dict__",)
    return tuple(f.name for f in dataclass_fields(cls) if not dict.__contains__(d, f.name))


def verify_fork_equivalence(
    indep: TaskExecutionSummary,
    forked: TaskExecutionSummary,
    require_full_state_digest: bool = True,
    expected_roster: Optional[Sequence[HarnessConfig]] = None,
) -> ForkEquivalenceReport:
    """
    3-way equivalence verifier (`"equivalent" | "mismatch" | "inconclusive"`):
      - Raises `ValueError` for explicit call/header preconditions (`require_full_state_digest` not bool,
        mismatched/missing/malformed summary headers `task_id`, `mode`, `roster_names`, `roster_sha256`,
        or `expected_roster` mismatch).
      - Returns `"inconclusive"` (never throws) for non-exact summary subclasses, corrupted trace/payload
        fields (including cyclic containers or unreadable mappings), contradictory timeout/status flags,
        negative/non-finite timings, over-cap completions, and downgraded digest scopes when
        `require_full_state_digest=True`.
    """
    if type(require_full_state_digest) is not bool:
        raise ValueError(
            f"require_full_state_digest must be strict bool (pass False explicitly to opt into weaker digest scope), "
            f"got {_safe_val_repr(require_full_state_digest)}."
        )
    _MISSING_HDR = object()

    def _has_subclass_dict_descriptor(obj: Any) -> bool:
        cls_o = type(obj)
        if cls_o is TaskExecutionSummary:
            return False
        for base_c in type.__getattribute__(cls_o, "__mro__"):
            if base_c is object or base_c is TaskExecutionSummary:
                continue
            if "__dict__" in type.__getattribute__(base_c, "__dict__"):
                return True
        return False

    def _safe_hdr_get(obj: Any, attr: str) -> Any:
        if _has_subclass_dict_descriptor(obj):
            return _MISSING_HDR
        try:
            d = object.__getattribute__(obj, "__dict__")
            if type(d) is dict and all(type(k) is str for k in dict.keys(d)) and dict.__contains__(d, attr):
                return dict.__getitem__(d, attr)
        except Exception:
            pass
        return _MISSING_HDR

    def _safe_nonneg_int(obj: Any, attr: str) -> int:
        v = _safe_hdr_get(obj, attr)
        return v if (type(v) is int and v >= 0) else 0

    def _safe_nonneg_ms_out(obj: Any, attr: str) -> float:
        v = _safe_hdr_get(obj, attr)
        return float(v) if _is_valid_nonneg_ms(v) else 0.0

    def _has_exact_dict(obj: Any) -> bool:
        if _has_subclass_dict_descriptor(obj):
            return False
        try:
            d = object.__getattribute__(obj, "__dict__")
            return type(d) is dict and all(type(k) is str for k in dict.keys(d))
        except Exception:
            return False

    if (
        type(indep) is not TaskExecutionSummary
        or type(forked) is not TaskExecutionSummary
        or not _has_exact_dict(indep)
        or not _has_exact_dict(forked)
    ):
        # Fail closed to `inconclusive` for non-exact `TaskExecutionSummary` subclasses or corrupted
        # non-exact `__dict__` stores with ZERO dispatch on subclass `__getattribute__`, `@property def __dict__`,
        # or dict subclass methods!
        sub_reasons: List[str] = []
        if type(indep) is not TaskExecutionSummary:
            sub_reasons.append(
                f"independent summary must be exact TaskExecutionSummary, got {type.__getattribute__(type(indep), '__name__')}"
            )
        elif not _has_exact_dict(indep):
            sub_reasons.append("independent summary has corrupted non-exact __dict__ store")
        if type(forked) is not TaskExecutionSummary:
            sub_reasons.append(
                f"forked summary must be exact TaskExecutionSummary, got {type.__getattribute__(type(forked), '__name__')}"
            )
        elif not _has_exact_dict(forked):
            sub_reasons.append("forked summary has corrupted non-exact __dict__ store")
        ind_tid = _safe_hdr_get(indep, "task_id")
        frk_tid = _safe_hdr_get(forked, "task_id")
        safe_tid = (
            ind_tid
            if (type(ind_tid) is str and ind_tid)
            else (frk_tid if (type(frk_tid) is str and frk_tid) else "<unreadable>")
        )
        ind_l = _safe_nonneg_int(indep, "total_llm_calls")
        frk_l = _safe_nonneg_int(forked, "total_llm_calls")
        return ForkEquivalenceReport(
            task_id=safe_tid,
            verdict="inconclusive",
            mismatches=(),
            inconclusive_reasons=tuple(sub_reasons),
            independent_llm_calls=ind_l,
            forked_llm_calls=frk_l,
            llm_calls_saved=ind_l - frk_l,
            shared_llm_generations=_safe_nonneg_int(forked, "shared_llm_generations"),
            shared_tool_turns=_safe_nonneg_int(forked, "shared_tool_turns"),
            total_fork_replay_ms=_safe_nonneg_ms_out(forked, "total_fork_replay_ms"),
            equivalence_scope="unverified",
        )
    ind_tid = _safe_hdr_get(indep, "task_id")
    frk_tid = _safe_hdr_get(forked, "task_id")
    if type(ind_tid) is not str or type(frk_tid) is not str or ind_tid != frk_tid or not ind_tid:
        raise ValueError(
            f"Mismatched or empty task_id: {_safe_val_repr(ind_tid)} vs {_safe_val_repr(frk_tid)}."
        )
    ind_mode = _safe_hdr_get(indep, "mode")
    frk_mode = _safe_hdr_get(forked, "mode")
    if type(ind_mode) is not str or type(frk_mode) is not str or ind_mode != "independent" or frk_mode != "forked":
        raise ValueError(
            f"Expected (independent, forked) modes, got ({_safe_val_repr(ind_mode)}, {_safe_val_repr(frk_mode)})."
        )
    ind_rnames = _safe_hdr_get(indep, "roster_names")
    frk_rnames = _safe_hdr_get(forked, "roster_names")
    if (
        type(ind_rnames) is not tuple
        or type(frk_rnames) is not tuple
        or len(ind_rnames) < 2
        or len(frk_rnames) < 2
        or any(type(rn) is not str or not rn for rn in ind_rnames)
        or any(type(rn) is not str or not rn for rn in frk_rnames)
        or len(set(ind_rnames)) != len(ind_rnames)
        or len(set(frk_rnames)) != len(frk_rnames)
    ):
        raise ValueError("verify_fork_equivalence requires a committed roster of >= 2 distinct harnesses.")
    _sha256_pat = re.compile(r"\A[0-9a-f]{64}\Z")
    ind_rsha = _safe_hdr_get(indep, "roster_sha256")
    frk_rsha = _safe_hdr_get(forked, "roster_sha256")
    if (
        type(ind_rsha) is not str
        or type(frk_rsha) is not str
        or not _sha256_pat.match(ind_rsha)
        or ind_rsha != frk_rsha
        or ind_rnames != frk_rnames
    ):
        raise ValueError("Committed 64-hex harness rosters differ or are malformed between independent and forked summaries.")

    # Verify cryptographic roster commitment: roster_configs MUST be present, intact (no deleted fields!),
    # match across both runs, match roster_names, and hash EXACTLY to roster_sha256!
    ind_rcfgs = _safe_hdr_get(indep, "roster_configs")
    frk_rcfgs = _safe_hdr_get(forked, "roster_configs")
    if (
        type(ind_rcfgs) is not tuple
        or type(frk_rcfgs) is not tuple
        or len(ind_rcfgs) != len(ind_rnames)
        or len(frk_rcfgs) != len(frk_rnames)
        or any(type(h) is not HarnessConfig or bool(_missing_dataclass_fields(h)) for h in ind_rcfgs)
        or any(type(h) is not HarnessConfig or bool(_missing_dataclass_fields(h)) for h in frk_rcfgs)
    ):
        raise ValueError("TaskExecutionSummary.roster_configs missing, malformed, or incomplete across summaries.")
    _hcfg_fnames = tuple(f.name for f in dataclass_fields(HarnessConfig))
    for h_cfg in (*ind_rcfgs, *frk_rcfgs):
        try:
            hc_d = object.__getattribute__(h_cfg, "__dict__")
            if (
                type(hc_d) is not dict
                or not all(type(k) is str for k in dict.keys(hc_d))
                or len(hc_d) != len(_hcfg_fnames)
                or any(not dict.__contains__(hc_d, fn) for fn in _hcfg_fnames)
            ):
                raise ValueError("corrupt HarnessConfig field store")
            HarnessConfig.__post_init__(h_cfg)
        except Exception as exc:
            raise ValueError(
                f"TaskExecutionSummary.roster_configs contains invalid HarnessConfig ({type(exc).__name__})."
            ) from None
    if (
        ind_rcfgs != frk_rcfgs
        or tuple(h.name for h in ind_rcfgs) != ind_rnames
        or tuple(h.name for h in frk_rcfgs) != frk_rnames
    ):
        raise ValueError("TaskExecutionSummary.roster_configs missing, malformed, or mismatched across summaries.")
    try:
        computed_indep_sha = _roster_fingerprint(ind_rcfgs)
        computed_forked_sha = _roster_fingerprint(frk_rcfgs)
    except Exception as exc:
        raise ValueError(
            f"TaskExecutionSummary.roster_configs cannot be hashed ({type(exc).__name__})."
        ) from None
    if computed_indep_sha != ind_rsha or computed_forked_sha != frk_rsha:
        raise ValueError(
            f"roster_sha256 ({ind_rsha}) does not match committed roster_configs "
            f"(indep={computed_indep_sha}, forked={computed_forked_sha})."
        )
    if expected_roster is not None:
        exp_snap = _snapshot_and_validate_harnesses(expected_roster)
        exp_sha = _roster_fingerprint(exp_snap)
        if ind_rcfgs != exp_snap or ind_rsha != exp_sha:
            raise ValueError(
                f"Summary roster ({ind_rsha}) does not match externally frozen expected_roster ({exp_sha})."
            )
    roster_by_name: Dict[str, HarnessConfig] = {h.name: h for h in ind_rcfgs}

    mismatches: List[str] = []
    inconclusive: List[str] = []
    valid_digest_kinds = (
        LOCAL_STATE_DIGEST_VERSION,
        LOCAL_DB_ONLY_DIGEST_VERSION,
        APPWORLD_TRANSCRIPT_DIGEST_VERSION,
    )
    indep_missing_fields = _missing_dataclass_fields(indep)
    forked_missing_fields = _missing_dataclass_fields(forked)
    if indep_missing_fields:
        inconclusive.append(
            f"independent summary is missing required dataclass field(s): {indep_missing_fields}"
        )
    if forked_missing_fields:
        inconclusive.append(
            f"forked summary is missing required dataclass field(s): {forked_missing_fields}"
        )
    _MISSING_TOP = object()

    def _safe_exact_summary_field(obj: Any, attr: str) -> Any:
        try:
            d = object.__getattribute__(obj, "__dict__")
        except Exception:
            return _MISSING_TOP
        if type(d) is not dict or not all(type(k) is str for k in dict.keys(d)) or not dict.__contains__(d, attr):
            return _MISSING_TOP
        return dict.__getitem__(d, attr)

    indep_sched = _safe_exact_summary_field(indep, "schedule_mode")
    forked_sched = _safe_exact_summary_field(forked, "schedule_mode")
    if type(indep_sched) is not str or indep_sched != "independent_sequential":
        inconclusive.append(
            f"independent summary has unexpected schedule_mode={_safe_val_repr(indep_sched)} "
            f"(expected 'independent_sequential')"
        )
    if type(forked_sched) is not str or forked_sched != "recursive_tree_fork_sequential_replay":
        inconclusive.append(
            f"forked summary has unexpected schedule_mode={_safe_val_repr(forked_sched)} "
            f"(expected 'recursive_tree_fork_sequential_replay')"
        )

    def _safe_snapshot_traces_map(m: Any) -> Optional[Dict[str, Any]]:
        tm = type(m)
        if tm is dict:
            snap_t = dict.copy(m)
        elif tm is MappingProxyType:
            refs_t = gc.get_referents(m)
            if len(refs_t) != 1 or type(refs_t[0]) is not dict:
                return None
            snap_t = dict.copy(refs_t[0])
        else:
            return None
        if not all(type(k) is str for k in dict.keys(snap_t)):
            return None
        return snap_t

    expected_names = set(ind_rnames)
    indep_traces_raw = _safe_exact_summary_field(indep, "traces") if "traces" not in indep_missing_fields else _MISSING_TOP
    forked_traces_raw = _safe_exact_summary_field(forked, "traces") if "traces" not in forked_missing_fields else _MISSING_TOP
    indep_traces = _safe_snapshot_traces_map(indep_traces_raw)
    forked_traces = _safe_snapshot_traces_map(forked_traces_raw)
    if indep_traces is None or forked_traces is None:
        inconclusive.append("Missing, non-mapping, or unreadable traces container.")
    elif set(indep_traces.keys()) != expected_names or set(forked_traces.keys()) != expected_names:
        inconclusive.append("Missing or incomplete trace(s) relative to committed roster_names.")
    elif any(
        type(indep_traces[nm]) is not BranchExecutionTrace
        or type(forked_traces[nm]) is not BranchExecutionTrace
        or bool(_missing_dataclass_fields(indep_traces[nm]))
        or bool(_missing_dataclass_fields(forked_traces[nm]))
        or type(getattr(indep_traces[nm], "eval_result", None)) is not WorldEvalResult
        or type(getattr(forked_traces[nm], "eval_result", None)) is not WorldEvalResult
        or bool(_missing_dataclass_fields(indep_traces[nm].eval_result))
        or bool(_missing_dataclass_fields(forked_traces[nm].eval_result))
        for nm in indep.roster_names
    ):
        inconclusive.append(
            "Malformed or incomplete BranchExecutionTrace / WorldEvalResult entry (exact class & fields required) in traces container."
        )
    else:
        all_ok_traces = all(
            type(getattr(indep_traces[nm].eval_result, "status", None)) is str
            and getattr(indep_traces[nm].eval_result, "status", None) == "ok"
            and type(getattr(forked_traces[nm].eval_result, "status", None)) is str
            and getattr(forked_traces[nm].eval_result, "status", None) == "ok"
            for nm in indep.roster_names
        )
        exp_fork_step: Dict[str, Optional[int]] = {}
        exp_leader: Dict[str, Optional[str]] = {}
        exp_shared_llm = 0
        exp_shared_tool_turns = 0
        if all_ok_traces:
            exp_fork_step, exp_leader, exp_shared_llm, exp_shared_tool_turns, shared_inconsistencies = _reconstruct_expected_fork_tree(
                indep.roster_names, forked_traces
            )
            inconclusive.extend(shared_inconsistencies)

        def _expected_trace_lengths(tr_x: BranchExecutionTrace) -> Tuple[Optional[int], Optional[int]]:
            att_x = getattr(tr_x.eval_result, "attempted_steps", _MISSING_TOP)
            tr_r = getattr(tr_x, "terminal_reason", _MISSING_TOP)
            if type(att_x) is not int or att_x < 0 or type(tr_r) is not str:
                return None, None
            if tr_r == "agent_done":
                return att_x, att_x + 1
            if tr_r in ("step_limit_reached", "context_overflow", "compaction_overflow"):
                return att_x, att_x
            return att_x, None

        def _terminal_counts_valid(tr_x: BranchExecutionTrace, cfg_x: HarnessConfig) -> bool:
            tr_r = getattr(tr_x, "terminal_reason", _MISSING_TOP)
            if type(tr_r) is not str:
                return False
            tc = getattr(tr_x, "terminal_prompt_token_count", _MISSING_TOP)
            tso = getattr(tr_x, "terminal_summarizer_overflow_input_tokens", _MISSING_TOP)
            if tr_r == "agent_done":
                return tc is None and tso is None
            if tr_r == "step_limit_reached":
                return type(tc) is int and tc == 0 and tso is None
            if tr_r == "context_overflow":
                att_co = getattr(tr_x.eval_result, "attempted_steps", _MISSING_TOP)
                cevs_co = getattr(tr_x, "compaction_events", _MISSING_TOP)
                if type(cevs_co) is not tuple or type(att_co) is not int:
                    return False
                last_si_co = getattr(cevs_co[-1], "step_index", None) if (len(cevs_co) >= 1 and type(cevs_co[-1]) is CompactionEvent) else None
                has_term_cev_co = type(last_si_co) is int and last_si_co == att_co + 1
                if has_term_cev_co:
                    return False
                if (
                    cfg_x.strategy == "working_memory"
                    and type(tc) is int
                    and tc > cfg_x.compaction_trigger_tokens
                ):
                    last_ct = 0
                    if cevs_co and type(cevs_co[-1]) is CompactionEvent:
                        ctis = getattr(cevs_co[-1], "compacted_turn_indices", None)
                        if type(ctis) is tuple and ctis and type(ctis[-1]) is int:
                            last_ct = ctis[-1]
                    if att_co - last_ct > cfg_x.compaction_keep_recent:
                        return False
                return type(tc) is int and tc > cfg_x.admissible_prompt_tokens and tso is None
            if tr_r == "compaction_overflow":
                att_x = getattr(tr_x.eval_result, "attempted_steps", _MISSING_TOP)
                cevs_x = getattr(tr_x, "compaction_events", _MISSING_TOP)
                has_turns_to_compact = (
                    cfg_x.strategy == "working_memory"
                    and type(att_x) is int
                    and att_x > cfg_x.compaction_keep_recent
                )
                last_si_x = (
                    getattr(cevs_x[-1], "step_index", None)
                    if (type(cevs_x) is tuple and len(cevs_x) >= 1 and type(cevs_x[-1]) is CompactionEvent)
                    else None
                )
                has_terminal_comp_ev = type(last_si_x) is int and type(att_x) is int and last_si_x == att_x + 1
                main_ov = (
                    has_turns_to_compact
                    and has_terminal_comp_ev
                    and type(tc) is int
                    and tc > cfg_x.admissible_prompt_tokens
                    and tso is None
                )
                sum_ov = (
                    has_turns_to_compact
                    and not has_terminal_comp_ev
                    and type(tso) is int
                    and tso > cfg_x.max_summarizer_input_tokens
                    and type(tc) is int
                    and tc > cfg_x.compaction_trigger_tokens
                )
                return main_ov or sum_ov
            return False

        def _same_eval_provenance(e1: Any, e2: Any) -> bool:
            for attr_e in (
                "task_id",
                "experiment_name",
                "status",
                "tgc_pass",
                "collateral_intact",
                "digest",
                "digest_kind",
                "attempted_steps",
                "completed_steps",
                "timed_out",
                "error",
                "worker_pid",
                "callback_still_running",
            ):
                v1 = getattr(e1, attr_e, _MISSING_TOP)
                v2 = getattr(e2, attr_e, _MISSING_TOP)
                tv1_e = type(v1)
                if tv1_e is not type(v2) or (
                    tv1_e is not int and tv1_e is not float and tv1_e is not str and tv1_e is not bool and tv1_e is not type(None)
                ):
                    return False
                if v1 != v2:
                    return False
            rse1 = getattr(e1, "recoverable_step_errors", _MISSING_TOP)
            rse2 = getattr(e2, "recoverable_step_errors", _MISSING_TOP)
            if (
                type(rse1) is not tuple
                or type(rse2) is not tuple
                or any(type(x) is not str for x in rse1)
                or any(type(x) is not str for x in rse2)
                or rse1 != rse2
            ):
                return False
            t1 = getattr(e1, "timing", _MISSING_TOP)
            t2 = getattr(e2, "timing", _MISSING_TOP)
            if type(t1) is not type(t2):
                return False
            if t1 is not None:
                if type(t1) is not WorldTimingBreakdown or bool(_missing_dataclass_fields(t1)) or bool(_missing_dataclass_fields(t2)):
                    return False
                for tf_f in dataclass_fields(WorldTimingBreakdown):
                    tv1 = getattr(t1, tf_f.name, _MISSING_TOP)
                    tv2 = getattr(t2, tf_f.name, _MISSING_TOP)
                    ttv1 = type(tv1)
                    if ttv1 is not type(tv2) or (
                        ttv1 is not int and ttv1 is not float and ttv1 is not str and ttv1 is not bool and ttv1 is not type(None)
                    ):
                        return False
                    if tv1 != tv2:
                        return False
            return True

        for name in indep.roster_names:
            ti = indep_traces[name]
            tf = forked_traces[name]

            if any(
                type(x) is not str
                for x in (
                    ti.harness_name,
                    tf.harness_name,
                    ti.task_id,
                    tf.task_id,
                    ti.eval_result.task_id,
                    tf.eval_result.task_id,
                )
            ):
                inconclusive.append(f"{name}: missing or non-string trace identity field(s)")
                continue
            if (
                ti.harness_name != name
                or tf.harness_name != name
                or ti.task_id != indep.task_id
                or tf.task_id != indep.task_id
                or ti.eval_result.task_id != indep.task_id
                or tf.eval_result.task_id != indep.task_id
            ):
                mismatches.append(
                    f"{name}: foreign trace identity (indep=({ti.harness_name},{ti.task_id},{ti.eval_result.task_id}), "
                    f"forked=({tf.harness_name},{tf.task_id},{tf.eval_result.task_id}))"
                )
                continue

            if (
                type(ti.eval_result.status) is not str
                or type(tf.eval_result.status) is not str
                or ti.eval_result.status != "ok"
                or tf.eval_result.status != "ok"
            ):
                if type(tf.terminal_reason) is str and tf.terminal_reason == "replay_mismatch":
                    mismatches.append(f"{name}: forked replay_mismatch")
                else:
                    inconclusive.append(
                        f"{name}: non-ok status (indep={_safe_val_repr(ti.eval_result.status)}, forked={_safe_val_repr(tf.eval_result.status)})"
                    )
                continue
            if (
                ti.eval_result.timed_out is not False
                or tf.eval_result.timed_out is not False
                or ti.eval_result.error is not None
                or tf.eval_result.error is not None
                or ti.eval_result.callback_still_running is not False
                or tf.eval_result.callback_still_running is not False
                or ti.shared_failure_from is not None
                or tf.shared_failure_from is not None
                or type(ti.eval_result.experiment_name) is not str
                or not ti.eval_result.experiment_name
                or type(tf.eval_result.experiment_name) is not str
                or not tf.eval_result.experiment_name
                or type(ti.eval_result.worker_pid) is not int
                or ti.eval_result.worker_pid < 1
                or type(tf.eval_result.worker_pid) is not int
                or tf.eval_result.worker_pid < 1
            ):
                inconclusive.append(
                    f"{name}: contradictory ok status or malformed eval/shared-failure metadata "
                    f"(indep=({_safe_val_repr(ti.eval_result.timed_out)}, {_safe_val_repr(ti.eval_result.error)}, {_safe_val_repr(ti.eval_result.callback_still_running)}, {_safe_val_repr(ti.shared_failure_from)}, {_safe_val_repr(ti.eval_result.worker_pid)}), "
                    f"forked=({_safe_val_repr(tf.eval_result.timed_out)}, {_safe_val_repr(tf.eval_result.error)}, {_safe_val_repr(tf.eval_result.callback_still_running)}, {_safe_val_repr(tf.shared_failure_from)}, {_safe_val_repr(tf.eval_result.worker_pid)}))"
                )
                continue

            _MISSING_EV = object()
            i_dig = getattr(ti.eval_result, "digest", _MISSING_EV)
            f_dig = getattr(tf.eval_result, "digest", _MISSING_EV)
            i_kind = getattr(ti.eval_result, "digest_kind", _MISSING_EV)
            f_kind = getattr(tf.eval_result, "digest_kind", _MISSING_EV)
            if require_full_state_digest and (
                type(i_kind) is not str
                or type(f_kind) is not str
                or i_kind != LOCAL_STATE_DIGEST_VERSION
                or f_kind != LOCAL_STATE_DIGEST_VERSION
            ):
                inconclusive.append(
                    f"{name}: digest scope ({_safe_val_repr(i_kind)} vs {_safe_val_repr(f_kind)}) "
                    f"does not establish canonical Python+DB state equivalence ({LOCAL_STATE_DIGEST_VERSION})"
                )

            i_dig_ok = type(i_dig) is str and bool(_sha256_pat.match(i_dig))
            f_dig_ok = type(f_dig) is str and bool(_sha256_pat.match(f_dig))
            i_kind_ok = type(i_kind) is str and i_kind in valid_digest_kinds
            f_kind_ok = type(f_kind) is str and f_kind in valid_digest_kinds
            if not (i_dig_ok and f_dig_ok and i_kind_ok and f_kind_ok):
                inconclusive.append(
                    f"{name}: missing or malformed state digest evidence "
                    f"(indep=({_safe_val_repr(i_kind)}, {_safe_val_repr(i_dig)}), forked=({_safe_val_repr(f_kind)}, {_safe_val_repr(f_dig)}))"
                )

            if (
                type(ti.has_unknown_llm_usage) is not bool
                or type(tf.has_unknown_llm_usage) is not bool
                or type(ti.has_unknown_summarizer_usage) is not bool
                or type(tf.has_unknown_summarizer_usage) is not bool
                or type(ti.llm_calls_outstanding) is not int
                or type(tf.llm_calls_outstanding) is not int
                or ti.llm_calls_outstanding > 0
                or tf.llm_calls_outstanding > 0
                or ti.has_unknown_llm_usage is True
                or tf.has_unknown_llm_usage is True
                or ti.has_unknown_summarizer_usage is True
                or tf.has_unknown_summarizer_usage is True
            ):
                inconclusive.append(f"{name}: incomplete/unknown or malformed LLM/summarizer usage flags prevent certifying equivalence")

            # Verify replay counters AND reconstructed recursive fork-tree provenance!
            i_ri, i_rc, i_rv = ti.fork_replay_issued, ti.fork_replay_completed, ti.fork_replay_verified
            if (
                any(type(x) is not int or x < 0 for x in (i_ri, i_rc, i_rv))
                or (ti.fork_step is not None and type(ti.fork_step) is not int)
                or (ti.shared_worker_leader is not None and type(ti.shared_worker_leader) is not str)
            ):
                inconclusive.append(
                    f"{name}: missing or malformed independent fork/replay provenance "
                    f"(fork_step={_safe_val_repr(ti.fork_step)}, leader={_safe_val_repr(ti.shared_worker_leader)}, "
                    f"replay=({_safe_val_repr(i_ri)},{_safe_val_repr(i_rc)},{_safe_val_repr(i_rv)}))"
                )
            elif (
                ti.fork_step is not None
                or ti.shared_worker_leader is not None
                or (i_ri, i_rc, i_rv) != (0, 0, 0)
            ):
                mismatches.append(
                    f"{name}: independent trace carries unexpected fork/replay provenance "
                    f"(fork_step={_safe_val_repr(ti.fork_step)}, leader={_safe_val_repr(ti.shared_worker_leader)}, "
                    f"replay=({_safe_val_repr(i_ri)},{_safe_val_repr(i_rc)},{_safe_val_repr(i_rv)}))"
                )
            ri, rc, rv = tf.fork_replay_issued, tf.fork_replay_completed, tf.fork_replay_verified
            if any(type(x) is not int or x < 0 for x in (ri, rc, rv)):
                inconclusive.append(
                    f"{name}: missing or malformed forked replay counters "
                    f"(issued={_safe_val_repr(ri)}, completed={_safe_val_repr(rc)}, verified={_safe_val_repr(rv)})"
                )
            elif rc > ri or rv > ri:
                mismatches.append(
                    f"{name}: impossible forked replay counters "
                    f"(issued={_safe_val_repr(ri)}, completed={_safe_val_repr(rc)}, verified={_safe_val_repr(rv)})"
                )
            else:
                if all_ok_traces:
                    if (
                        (tf.fork_step is not None and type(tf.fork_step) is not int)
                        or tf.fork_step != exp_fork_step[name]
                    ):
                        inconclusive.append(
                            f"{name}: declared fork_step={_safe_val_repr(tf.fork_step)} contradicts reconstructed "
                            f"prompt-divergence fork_step={_safe_val_repr(exp_fork_step[name])}"
                        )
                    if (
                        (tf.shared_worker_leader is not None and type(tf.shared_worker_leader) is not str)
                        or tf.shared_worker_leader != exp_leader[name]
                    ):
                        inconclusive.append(
                            f"{name}: declared shared_worker_leader={_safe_val_repr(tf.shared_worker_leader)} contradicts "
                            f"reconstructed subgroup leader={_safe_val_repr(exp_leader[name])}"
                        )
                if tf.fork_step is None:
                    if (ri, rc, rv) != (0, 0, 0):
                        mismatches.append(
                            f"{name}: non-forked branch carries nonzero replay counters "
                            f"({_safe_val_repr(ri)}, {_safe_val_repr(rc)}, {_safe_val_repr(rv)})"
                        )
                    root_name = indep.roster_names[0]
                    root_tf = forked_traces[root_name]
                    if name == root_name:
                        if tf.shared_worker_leader is not None:
                            if type(tf.shared_worker_leader) is str:
                                mismatches.append(f"{name}: root branch cannot delegate shared_worker_leader={_safe_val_repr(tf.shared_worker_leader)}")
                            else:
                                inconclusive.append(f"{name}: malformed shared_worker_leader={_safe_val_repr(tf.shared_worker_leader)}")
                    else:
                        tf_ph = getattr(tf, "prompt_token_hashes", None)
                        root_ph = getattr(root_tf, "prompt_token_hashes", None)
                        tf_acts_r = getattr(tf, "actions", _MISSING_EV)
                        root_acts_r = getattr(root_tf, "actions", _MISSING_EV)
                        if (
                            type(tf.shared_worker_leader) is not str
                            or tf.shared_worker_leader != root_name
                            or type(tf_ph) is not tuple
                            or type(root_ph) is not tuple
                            or any(type(x) is not str for x in tf_ph)
                            or any(type(x) is not str for x in root_ph)
                            or type(tf_acts_r) is not tuple
                            or type(root_acts_r) is not tuple
                            or any(type(x) is not str for x in tf_acts_r)
                            or any(type(x) is not str for x in root_acts_r)
                            or type(tf.terminal_reason) is not str
                            or type(root_tf.terminal_reason) is not str
                            or tf_ph != root_ph
                            or tf.terminal_reason != root_tf.terminal_reason
                            or tf_acts_r != root_acts_r
                        ):
                            inconclusive.append(
                                f"{name}: missing fork/replay provenance (fork_step=None) on branch that "
                                f"diverged from or did not share root worker {root_name!r}"
                            )
                        elif not _same_eval_provenance(tf.eval_result, root_tf.eval_result):
                            inconclusive.append(
                                f"{name}: contradictory shared-worker eval_result provenance vs root leader {root_name!r} "
                                f"(pid={_safe_val_repr(tf.eval_result.worker_pid)} vs {_safe_val_repr(root_tf.eval_result.worker_pid)}, "
                                f"experiment={_safe_val_repr(tf.eval_result.experiment_name)} vs {_safe_val_repr(root_tf.eval_result.experiment_name)})"
                            )
                else:
                    if type(tf.fork_step) is not int:
                        inconclusive.append(f"{name}: malformed non-int fork_step={_safe_val_repr(tf.fork_step)}")
                    elif tf.fork_step < 1:
                        mismatches.append(f"{name}: invalid fork_step={_safe_val_repr(tf.fork_step)}")
                    else:
                        req_prefix = tf.fork_step - 1
                        tf_acts_f = getattr(tf, "actions", _MISSING_EV)
                        tf_sstat_f = getattr(tf, "step_statuses", _MISSING_EV)
                        f_exp_act_chk, _ = _expected_trace_lengths(tf)
                        if (
                            type(tf_acts_f) is not tuple
                            or type(tf_sstat_f) is not tuple
                            or any(type(x) is not str for x in tf_acts_f)
                            or any(type(x) is not bool for x in tf_sstat_f)
                            or (f_exp_act_chk is not None and (len(tf_acts_f) != f_exp_act_chk or len(tf_sstat_f) != f_exp_act_chk))
                        ):
                            inconclusive.append(
                                f"{name}: missing, malformed, or incomplete forked actions/step_statuses for fork_step={_safe_val_repr(tf.fork_step)}"
                            )
                        elif req_prefix > len(tf_acts_f) or req_prefix > len(tf_sstat_f):
                            mismatches.append(
                                f"{name}: fork_step={_safe_val_repr(tf.fork_step)} exceeds recorded trajectory length "
                                f"(actions={len(tf_acts_f)}, statuses={len(tf_sstat_f)})"
                            )
                        elif tf.shared_worker_leader is not None:
                            ldr_name = tf.shared_worker_leader
                            if type(ldr_name) is not str:
                                inconclusive.append(
                                    f"{name}: malformed non-str shared_worker_leader={_safe_val_repr(ldr_name)}"
                                )
                            else:
                                ldr = forked_traces.get(ldr_name)
                                ldr_acts_f = getattr(ldr, "actions", _MISSING_EV) if ldr is not None else _MISSING_EV
                                if ldr is not None and (type(ldr_acts_f) is not tuple or any(type(x) is not str for x in ldr_acts_f)):
                                    inconclusive.append(
                                        f"{name}: missing or malformed actions on shared_worker_leader={_safe_val_repr(ldr_name)}"
                                    )
                                elif (
                                    ldr is None
                                    or ldr_name == name
                                    or ldr.shared_worker_leader is not None
                                    or type(ldr.fork_step) is not int
                                    or ldr.fork_step != tf.fork_step
                                    or ldr_acts_f != tf_acts_f
                                    or (ri, rc, rv) != (0, 0, 0)
                                ):
                                    mismatches.append(
                                        f"{name}: invalid shared_worker_leader={_safe_val_repr(ldr_name)} replay delegation"
                                    )
                                else:
                                    ldr_ph = getattr(ldr, "prompt_token_hashes", None)
                                    tf_ph_l = getattr(tf, "prompt_token_hashes", None)
                                    if type(ldr_ph) is not tuple or type(tf_ph_l) is not tuple:
                                        inconclusive.append(
                                            f"{name}: missing/malformed prompt_token_hashes on shared_worker_leader delegation"
                                        )
                                    elif any(
                                        type(a) is str and _sha256_pat.match(a) and type(b) is str and _sha256_pat.match(b) and a != b
                                        for a, b in zip(ldr_ph, tf_ph_l)
                                    ):
                                        mismatches.append(
                                            f"{name}: invalid shared_worker_leader={_safe_val_repr(ldr_name)} replay delegation"
                                        )
                                    elif (
                                        any(type(x) is not str for x in ldr_ph)
                                        or any(type(x) is not str for x in tf_ph_l)
                                        or ldr_ph != tf_ph_l
                                    ):
                                        inconclusive.append(
                                            f"{name}: incomplete/malformed prompt_token_hashes on shared_worker_leader delegation"
                                        )
                                    elif not _same_eval_provenance(tf.eval_result, ldr.eval_result):
                                        inconclusive.append(
                                            f"{name}: contradictory shared-worker eval_result provenance vs leader {_safe_val_repr(ldr_name)} "
                                            f"(pid={_safe_val_repr(tf.eval_result.worker_pid)} vs {_safe_val_repr(ldr.eval_result.worker_pid)}, "
                                            f"experiment={_safe_val_repr(tf.eval_result.experiment_name)} vs {_safe_val_repr(ldr.eval_result.experiment_name)})"
                                        )
                        else:
                            exp_comp = sum(1 for ok in tf_sstat_f[:req_prefix] if ok)
                            if ri != req_prefix or rv != req_prefix or rc != exp_comp:
                                inconclusive.append(
                                    f"{name}: incomplete/unverified fork replay for fork_step={_safe_val_repr(tf.fork_step)} "
                                    f"(got issued={_safe_val_repr(ri)}, completed={_safe_val_repr(rc)}, verified={_safe_val_repr(rv)}; "
                                    f"expected issued={_safe_val_repr(req_prefix)}, completed={exp_comp}, verified={_safe_val_repr(req_prefix)})"
                                )

            cfg_cmp = roster_by_name[name]
            i_tgc = getattr(ti.eval_result, "tgc_pass", _MISSING_EV)
            f_tgc = getattr(tf.eval_result, "tgc_pass", _MISSING_EV)
            i_coll = getattr(ti.eval_result, "collateral_intact", _MISSING_EV)
            f_coll = getattr(tf.eval_result, "collateral_intact", _MISSING_EV)
            i_tgc_coll_contradict = (i_coll is False and type(i_tgc) is int and i_tgc == 1)
            f_tgc_coll_contradict = (f_coll is False and type(f_tgc) is int and f_tgc == 1)
            if (
                type(i_tgc) is not int
                or i_tgc not in (0, 1)
                or type(f_tgc) is not int
                or f_tgc not in (0, 1)
                or i_tgc_coll_contradict
                or f_tgc_coll_contradict
            ):
                inconclusive.append(
                    f"{name}: missing, contradictory, or non-binary tgc_pass verdict (indep={_safe_val_repr(i_tgc)}, forked={_safe_val_repr(f_tgc)})"
                )
            elif i_tgc != f_tgc:
                mismatches.append(f"{name}: tgc_pass {i_tgc} != {f_tgc}")

            local_digest_present = (
                (type(i_kind) is str and i_kind in (LOCAL_STATE_DIGEST_VERSION, LOCAL_DB_ONLY_DIGEST_VERSION))
                or (type(f_kind) is str and f_kind in (LOCAL_STATE_DIGEST_VERSION, LOCAL_DB_ONLY_DIGEST_VERSION))
            )
            if type(i_coll) is bool and type(f_coll) is bool and not (i_tgc_coll_contradict or f_tgc_coll_contradict):
                if i_coll != f_coll:
                    mismatches.append(f"{name}: collateral_intact {i_coll} != {f_coll}")
            elif i_coll is None and f_coll is None and not (require_full_state_digest or local_digest_present):
                pass
            else:
                inconclusive.append(
                    f"{name}: missing, contradictory, or non-boolean collateral_intact verdict "
                    f"(require_full_state_digest={require_full_state_digest}, "
                    f"digest_kind=({_safe_val_repr(i_kind)}, {_safe_val_repr(f_kind)}), indep={_safe_val_repr(i_coll)}, forked={_safe_val_repr(f_coll)})"
                )

            if i_dig_ok and f_dig_ok and i_kind_ok and f_kind_ok:
                if i_kind != f_kind:
                    inconclusive.append(f"{name}: incomparable state digest scopes ({_safe_val_repr(i_kind)} vs {_safe_val_repr(f_kind)})")
                elif i_dig != f_dig:
                    mismatches.append(f"{name}: digest mismatch")

            i_att = getattr(ti.eval_result, "attempted_steps", _MISSING_EV)
            f_att = getattr(tf.eval_result, "attempted_steps", _MISSING_EV)
            i_cmp = getattr(ti.eval_result, "completed_steps", _MISSING_EV)
            f_cmp = getattr(tf.eval_result, "completed_steps", _MISSING_EV)
            if (
                any(type(x) is not int or x < 0 or x > cfg_cmp.max_steps for x in (i_att, f_att, i_cmp, f_cmp))
                or i_cmp > i_att
                or f_cmp > f_att
            ):
                inconclusive.append(
                    f"{name}: missing, out-of-range, or non-int step counts ({_safe_val_repr(i_att)}/{_safe_val_repr(i_cmp)} vs {_safe_val_repr(f_att)}/{_safe_val_repr(f_cmp)})"
                )
            elif i_att != f_att or i_cmp != f_cmp:
                mismatches.append(f"{name}: step counts ({_safe_val_repr(i_att)}/{_safe_val_repr(i_cmp)} vs {_safe_val_repr(f_att)}/{_safe_val_repr(f_cmp)})")

            i_rerr = getattr(ti.eval_result, "recoverable_step_errors", _MISSING_EV)
            f_rerr = getattr(tf.eval_result, "recoverable_step_errors", _MISSING_EV)
            if (
                type(i_rerr) is not tuple
                or type(f_rerr) is not tuple
                or len(i_rerr) > cfg_cmp.max_steps
                or len(f_rerr) > cfg_cmp.max_steps
                or any(type(x) is not str for x in i_rerr)
                or any(type(x) is not str for x in f_rerr)
            ):
                inconclusive.append(f"{name}: missing or malformed recoverable_step_errors")
            elif i_rerr != f_rerr:
                mismatches.append(f"{name}: recoverable_step_errors differ")

            i_exp_act, i_exp_gen = _expected_trace_lengths(ti)
            f_exp_act, f_exp_gen = _expected_trace_lengths(tf)

            i_aout = getattr(ti, "assistant_outputs", _MISSING_EV)
            f_aout = getattr(tf, "assistant_outputs", _MISSING_EV)
            aout_valid = (
                type(i_aout) is tuple
                and type(f_aout) is tuple
                and len(i_aout) <= cfg_cmp.max_steps
                and len(f_aout) <= cfg_cmp.max_steps
                and all(type(x) is str for x in i_aout)
                and all(type(x) is str for x in f_aout)
                and (i_exp_gen is None or len(i_aout) == i_exp_gen)
                and (f_exp_gen is None or len(f_aout) == f_exp_gen)
            )
            if not aout_valid:
                inconclusive.append(f"{name}: missing, malformed, or incomplete assistant_outputs (must be tuple[str, ...])")
            elif i_aout != f_aout:
                mismatches.append(f"{name}: assistant_outputs (incl. final answer) differ")

            i_ccnt = getattr(ti, "completion_token_counts", _MISSING_EV)
            f_ccnt = getattr(tf, "completion_token_counts", _MISSING_EV)
            ccnt_valid = (
                type(i_ccnt) is tuple
                and type(f_ccnt) is tuple
                and len(i_ccnt) <= cfg_cmp.max_steps
                and len(f_ccnt) <= cfg_cmp.max_steps
                and all(type(c) is int and 1 <= c <= cfg_cmp.max_generation_tokens for c in i_ccnt)
                and all(type(c) is int and 1 <= c <= cfg_cmp.max_generation_tokens for c in f_ccnt)
                and (i_exp_gen is None or len(i_ccnt) == i_exp_gen)
                and (f_exp_gen is None or len(f_ccnt) == f_exp_gen)
            )
            if not ccnt_valid:
                inconclusive.append(f"{name}: missing, malformed, over-cap, or incomplete completion_token_counts")
            elif i_ccnt != f_ccnt:
                mismatches.append(
                    f"{name}: per-step completion_token_counts differ ({_safe_val_repr(i_ccnt)} vs {_safe_val_repr(f_ccnt)})"
                )
            def _is_valid_sha256_tok(tok_h: Any) -> bool:
                return type(tok_h) is str and bool(_sha256_pat.match(tok_h))

            _MISSING_HASH_ATTR = object()
            ti_ch = getattr(ti, "completion_token_hashes", _MISSING_HASH_ATTR)
            tf_ch = getattr(tf, "completion_token_hashes", _MISSING_HASH_ATTR)
            if type(ti_ch) is not tuple or type(tf_ch) is not tuple:
                inconclusive.append(f"{name}: missing or non-tuple completion_token_hashes")
            elif (not aout_valid) or len(ti_ch) != len(i_aout) or len(tf_ch) != len(f_aout):
                # Do NOT compare position-shifted hash vectors when either side is missing entries;
                # incomplete evidence is strictly inconclusive, never a spurious token mismatch.
                inconclusive.append(
                    f"{name}: incomplete generated completion_token_hashes length "
                    f"(indep={len(ti_ch)}/{len(i_aout) if type(i_aout) is tuple else 'invalid'}, "
                    f"forked={len(tf_ch)}/{len(f_aout) if type(f_aout) is tuple else 'invalid'})"
                )
            else:
                has_unprovided_tok = False
                has_conflicting_tok = False
                for h_i, h_f in zip(ti_ch, tf_ch):
                    if _is_valid_sha256_tok(h_i) and _is_valid_sha256_tok(h_f):
                        if h_i != h_f:
                            has_conflicting_tok = True
                    else:
                        has_unprovided_tok = True
                if has_conflicting_tok:
                    mismatches.append(f"{name}: generated completion_token_hashes differ")
                if has_unprovided_tok:
                    inconclusive.append(f"{name}: LLM client did not provide valid generated completion_token_ids")

            i_acts = getattr(ti, "actions", _MISSING_EV)
            f_acts = getattr(tf, "actions", _MISSING_EV)
            acts_valid = (
                type(i_acts) is tuple
                and type(f_acts) is tuple
                and len(i_acts) <= cfg_cmp.max_steps
                and len(f_acts) <= cfg_cmp.max_steps
                and all(type(x) is str for x in i_acts)
                and all(type(x) is str for x in f_acts)
                and (i_exp_act is None or len(i_acts) == i_exp_act)
                and (f_exp_act is None or len(f_acts) == f_exp_act)
            )
            if not acts_valid:
                inconclusive.append(f"{name}: missing, malformed, or incomplete actions (must be tuple[str, ...])")
            elif i_acts != f_acts:
                mismatches.append(f"{name}: actions differ")

            i_tout = getattr(ti, "tool_outputs", _MISSING_EV)
            f_tout = getattr(tf, "tool_outputs", _MISSING_EV)
            tout_valid = (
                type(i_tout) is tuple
                and type(f_tout) is tuple
                and len(i_tout) <= cfg_cmp.max_steps
                and len(f_tout) <= cfg_cmp.max_steps
                and all(type(x) is str for x in i_tout)
                and all(type(x) is str for x in f_tout)
                and (i_exp_act is None or len(i_tout) == i_exp_act)
                and (f_exp_act is None or len(f_tout) == f_exp_act)
            )
            if not tout_valid:
                inconclusive.append(f"{name}: missing, malformed, or incomplete tool_outputs (must be tuple[str, ...])")
            elif i_tout != f_tout:
                mismatches.append(f"{name}: tool_outputs differ")

            i_sstat = getattr(ti, "step_statuses", _MISSING_EV)
            f_sstat = getattr(tf, "step_statuses", _MISSING_EV)
            sstat_valid = (
                type(i_sstat) is tuple
                and type(f_sstat) is tuple
                and len(i_sstat) <= cfg_cmp.max_steps
                and len(f_sstat) <= cfg_cmp.max_steps
                and all(type(x) is bool for x in i_sstat)
                and all(type(x) is bool for x in f_sstat)
                and (i_exp_act is None or len(i_sstat) == i_exp_act)
                and (f_exp_act is None or len(f_sstat) == f_exp_act)
            )
            if not sstat_valid:
                inconclusive.append(f"{name}: missing, malformed, or incomplete step_statuses (must be tuple[bool, ...])")
            elif i_sstat != f_sstat:
                mismatches.append(f"{name}: structured step_statuses differ")

            ti_ph = getattr(ti, "prompt_token_hashes", _MISSING_HASH_ATTR)
            tf_ph_v = getattr(tf, "prompt_token_hashes", _MISSING_HASH_ATTR)
            if type(ti_ph) is not tuple or type(tf_ph_v) is not tuple:
                inconclusive.append(f"{name}: missing or non-tuple prompt_token_hashes")
            elif (not aout_valid) or len(ti_ph) != len(i_aout) or len(tf_ph_v) != len(f_aout):
                # Do NOT compare position-shifted prompt hash vectors when either side is missing entries.
                inconclusive.append(
                    f"{name}: incomplete prompt_token_hashes length "
                    f"(indep={len(ti_ph)}/{len(i_aout) if type(i_aout) is tuple else 'invalid'}, "
                    f"forked={len(tf_ph_v)}/{len(f_aout) if type(f_aout) is tuple else 'invalid'})"
                )
            else:
                has_unprovided_prompt_tok = False
                has_conflicting_prompt_tok = False
                for ph_i, ph_f in zip(ti_ph, tf_ph_v):
                    if _is_valid_sha256_tok(ph_i) and _is_valid_sha256_tok(ph_f):
                        if ph_i != ph_f:
                            has_conflicting_prompt_tok = True
                    else:
                        has_unprovided_prompt_tok = True
                if has_conflicting_prompt_tok:
                    mismatches.append(f"{name}: prompt_token_hashes differ")
                if has_unprovided_prompt_tok:
                    inconclusive.append(f"{name}: missing or malformed prompt_token_hashes")

            # Require complete, valid 64-hex prompt & completion token digests AND reconcile
            # trajectory lengths against world step counts, terminal_reason, and physical LLM counters!
            term_reason_valid_by_side: Dict[str, bool] = {"indep": False, "forked": False}
            cevs_valid_by_side: Dict[str, bool] = {"indep": False, "forked": False}
            for side_lbl, tr_s in (("indep", ti), ("forked", tf)):
                s_aout = getattr(tr_s, "assistant_outputs", _MISSING_HASH_ATTR)
                s_act = getattr(tr_s, "actions", _MISSING_HASH_ATTR)
                s_tout = getattr(tr_s, "tool_outputs", _MISSING_HASH_ATTR)
                s_sstat = getattr(tr_s, "step_statuses", _MISSING_HASH_ATTR)
                s_ccnt = getattr(tr_s, "completion_token_counts", _MISSING_HASH_ATTR)
                s_rerr = getattr(tr_s.eval_result, "recoverable_step_errors", _MISSING_HASH_ATTR)
                if (
                    type(s_aout) is not tuple
                    or type(s_act) is not tuple
                    or type(s_tout) is not tuple
                    or type(s_sstat) is not tuple
                    or type(s_ccnt) is not tuple
                    or type(s_rerr) is not tuple
                ):
                    inconclusive.append(f"{name} ({side_lbl}): missing or non-tuple trajectory/status containers")
                    continue
                n_gen = len(s_aout)
                n_act = len(s_act)
                s_ch = getattr(tr_s, "completion_token_hashes", _MISSING_HASH_ATTR)
                s_ph = getattr(tr_s, "prompt_token_hashes", _MISSING_HASH_ATTR)
                if (
                    type(s_ch) is not tuple
                    or type(s_ph) is not tuple
                    or len(s_ccnt) != n_gen
                    or len(s_ch) != n_gen
                    or len(s_ph) != n_gen
                    or any(type(c) is not int or c < 1 for c in s_ccnt)
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): incomplete token-evidence lengths "
                        f"(outputs={n_gen}, counts={len(s_ccnt)}, "
                        f"comp_hashes={len(s_ch) if type(s_ch) is tuple else 'invalid'}, "
                        f"prompt_hashes={len(s_ph) if type(s_ph) is tuple else 'invalid'})"
                    )
                else:
                    if any(type(h) is not str or not _sha256_pat.match(h) for h in s_ph):
                        inconclusive.append(f"{name} ({side_lbl}): missing or malformed 64-hex prompt_token_hashes")
                    if any(type(h) is not str or not _sha256_pat.match(h) for h in s_ch):
                        inconclusive.append(f"{name} ({side_lbl}): missing or malformed 64-hex completion_token_hashes")
                if n_act > n_gen or n_act != len(s_tout) or n_act != len(s_sstat):
                    inconclusive.append(f"{name} ({side_lbl}): inconsistent action/tool/status trajectory lengths")
                if any(type(ok) is not bool for ok in s_sstat):
                    inconclusive.append(
                        f"{name} ({side_lbl}): step_statuses must contain strict bool entries, got {_safe_val_repr(s_sstat)}"
                    )
                # Anchor turn arrays against world eval_result step counters and terminal_reason!
                exp_comp_steps = sum(1 for ok in s_sstat if ok is True)
                exp_rec_errs = sum(1 for ok in s_sstat if ok is False)
                if (
                    type(tr_s.eval_result.attempted_steps) is not int
                    or type(tr_s.eval_result.completed_steps) is not int
                    or tr_s.eval_result.attempted_steps != n_act
                    or tr_s.eval_result.completed_steps != exp_comp_steps
                    or len(s_rerr) != exp_rec_errs
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): action/status evidence ({n_act}/{exp_comp_steps}/{exp_rec_errs}) "
                        f"disagrees with eval_result step counters "
                        f"({_safe_val_repr(tr_s.eval_result.attempted_steps)}/{_safe_val_repr(tr_s.eval_result.completed_steps)}/{len(tr_s.eval_result.recoverable_step_errors)})"
                    )
                cfg_h = roster_by_name[name]
                s_th = getattr(tr_s, "terminal_prompt_token_hash", _MISSING_HASH_ATTR)
                s_tr = getattr(tr_s, "terminal_reason", _MISSING_HASH_ATTR)
                _inc_before_tr1 = len(inconclusive)
                if type(s_tr) is str and s_tr == "agent_done":
                    if n_gen != n_act + 1:
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='agent_done' requires n_generations={n_act + 1}, got {n_gen}"
                        )
                    if (
                        s_th is not None
                        or tr_s.terminal_prompt_token_count is not None
                        or tr_s.terminal_summarizer_overflow_input_tokens is not None
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='agent_done' cannot carry terminal_prompt_token_hash/count"
                        )
                elif type(s_tr) is str and s_tr == "step_limit_reached":
                    if n_gen != n_act:
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='step_limit_reached' requires n_generations={n_act}, got {n_gen}"
                        )
                    if type(s_th) is not str or s_th != _hash_tokens(()):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='step_limit_reached' requires empty terminal_prompt_token_hash"
                        )
                    if (
                        type(tr_s.terminal_prompt_token_count) is not int
                        or tr_s.terminal_prompt_token_count != 0
                        or tr_s.terminal_summarizer_overflow_input_tokens is not None
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='step_limit_reached' requires terminal_prompt_token_count==0 "
                            f"and no summarizer overflow count, got ({_safe_val_repr(tr_s.terminal_prompt_token_count)}, {_safe_val_repr(tr_s.terminal_summarizer_overflow_input_tokens)})"
                        )
                elif type(s_tr) is str and s_tr == "context_overflow":
                    if n_gen != n_act:
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='context_overflow' requires n_generations={n_act}, got {n_gen}"
                        )
                    if type(s_th) is not str or not _sha256_pat.match(s_th):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='context_overflow' requires valid 64-hex terminal_prompt_token_hash"
                        )
                    cevs_co_s = getattr(tr_s, "compaction_events", _MISSING_HASH_ATTR)
                    _si_co_s = (
                        getattr(cevs_co_s[-1], "step_index", None)
                        if (type(cevs_co_s) is tuple and len(cevs_co_s) >= 1 and type(cevs_co_s[-1]) is CompactionEvent)
                        else None
                    )
                    has_term_cev_co_s = type(_si_co_s) is int and _si_co_s == n_act + 1
                    if has_term_cev_co_s:
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='context_overflow' contradicts terminal-step "
                            f"compaction event at step {n_act + 1} (producer emits 'compaction_overflow')"
                        )
                    if (
                        cfg_h.strategy == "working_memory"
                        and type(tr_s.terminal_prompt_token_count) is int
                        and tr_s.terminal_prompt_token_count > cfg_h.compaction_trigger_tokens
                        and type(cevs_co_s) is tuple
                    ):
                        last_ct_s = 0
                        if cevs_co_s and type(cevs_co_s[-1]) is CompactionEvent:
                            ctis_s = getattr(cevs_co_s[-1], "compacted_turn_indices", None)
                            if type(ctis_s) is tuple and ctis_s and type(ctis_s[-1]) is int:
                                last_ct_s = ctis_s[-1]
                        if n_act - last_ct_s > cfg_h.compaction_keep_recent:
                            inconclusive.append(
                                f"{name} ({side_lbl}): working_memory trace with {n_act - last_ct_s} active turns "
                                f"(> compaction_keep_recent={cfg_h.compaction_keep_recent}) and terminal prompt "
                                f"{tr_s.terminal_prompt_token_count} > compaction_trigger_tokens={cfg_h.compaction_trigger_tokens} "
                                f"must enter compaction (cannot emit 'context_overflow')"
                            )
                    if (
                        type(tr_s.terminal_prompt_token_count) is not int
                        or tr_s.terminal_prompt_token_count <= cfg_h.admissible_prompt_tokens
                        or tr_s.terminal_summarizer_overflow_input_tokens is not None
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='context_overflow' requires "
                            f"terminal_prompt_token_count > admissible_prompt_tokens ({cfg_h.admissible_prompt_tokens}), "
                            f"got {_safe_val_repr(tr_s.terminal_prompt_token_count)}"
                        )
                elif type(s_tr) is str and s_tr == "compaction_overflow":
                    if n_gen != n_act:
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='compaction_overflow' requires n_generations={n_act}, got {n_gen}"
                        )
                    if type(s_th) is not str or not _sha256_pat.match(s_th):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='compaction_overflow' requires valid 64-hex terminal_prompt_token_hash"
                        )
                    cevs_chk = getattr(tr_s, "compaction_events", _MISSING_HASH_ATTR)
                    has_turns_for_compact = (
                        cfg_h.strategy == "working_memory" and n_act > cfg_h.compaction_keep_recent
                    )
                    _si_chk = (
                        getattr(cevs_chk[-1], "step_index", None)
                        if (type(cevs_chk) is tuple and len(cevs_chk) >= 1 and type(cevs_chk[-1]) is CompactionEvent)
                        else None
                    )
                    has_term_compact_ev = type(_si_chk) is int and _si_chk == n_act + 1
                    main_prompt_overflow = (
                        has_turns_for_compact
                        and has_term_compact_ev
                        and type(tr_s.terminal_prompt_token_count) is int
                        and tr_s.terminal_prompt_token_count > cfg_h.admissible_prompt_tokens
                        and tr_s.terminal_summarizer_overflow_input_tokens is None
                    )
                    sum_input_overflow = (
                        has_turns_for_compact
                        and not has_term_compact_ev
                        and type(tr_s.terminal_summarizer_overflow_input_tokens) is int
                        and tr_s.terminal_summarizer_overflow_input_tokens > cfg_h.max_summarizer_input_tokens
                        and type(tr_s.terminal_prompt_token_count) is int
                        and tr_s.terminal_prompt_token_count > cfg_h.compaction_trigger_tokens
                    )
                    if not (main_prompt_overflow or sum_input_overflow):
                        inconclusive.append(
                            f"{name} ({side_lbl}): terminal_reason='compaction_overflow' requires "
                            f"actions ({n_act}) > compaction_keep_recent ({cfg_h.compaction_keep_recent}) and either "
                            f"a terminal-step compaction event with terminal_prompt_token_count > admissible_prompt_tokens "
                            f"({cfg_h.admissible_prompt_tokens}) or (without terminal compaction) "
                            f"terminal_prompt_token_count > compaction_trigger_tokens ({cfg_h.compaction_trigger_tokens}) "
                            f"and terminal_summarizer_overflow_input_tokens > max_summarizer_input_tokens "
                            f"({cfg_h.max_summarizer_input_tokens}), got "
                            f"(prompt={_safe_val_repr(tr_s.terminal_prompt_token_count)}, sum_in={_safe_val_repr(tr_s.terminal_summarizer_overflow_input_tokens)}, "
                            f"terminal_compaction_event={has_term_compact_ev})"
                        )
                else:
                    inconclusive.append(f"{name} ({side_lbl}): unexpected terminal_reason={_safe_val_repr(tr_s.terminal_reason)} for ok trace")
                _tr1_ok = len(inconclusive) == _inc_before_tr1

                s_pcnt = getattr(tr_s, "prompt_token_counts", _MISSING_HASH_ATTR)
                s_pcnt_valid = (
                    type(s_pcnt) is tuple
                    and len(s_pcnt) == n_gen
                    and all(type(c) is int and c >= 1 for c in s_pcnt)
                )
                s_ccnt_valid = (
                    type(s_ccnt) is tuple
                    and len(s_ccnt) == n_gen
                    and all(type(c) is int and c >= 1 for c in s_ccnt)
                )
                if not s_pcnt_valid:
                    inconclusive.append(
                        f"{name} ({side_lbl}): missing, non-tuple, incomplete, or invalid prompt_token_counts "
                        f"(len={len(s_pcnt) if type(s_pcnt) is tuple else 'invalid'} vs outputs={n_gen})"
                    )

                # Anchor per-branch physical LLM counters AND billed token totals against recorded live generations!
                lc_vals = (
                    tr_s.llm_calls_attributed,
                    tr_s.llm_calls_issued,
                    tr_s.llm_calls_completed,
                    tr_s.llm_calls_failed,
                    tr_s.llm_calls_outstanding,
                )
                if any(type(x) is not int or x < 0 for x in lc_vals):
                    inconclusive.append(f"{name} ({side_lbl}): invalid negative/non-int LLM call counters {_safe_val_repr(lc_vals)}")
                elif (
                    side_lbl == "forked"
                    and tr_s.shared_worker_leader is None
                    and tr_s.fork_step is not None
                    and (type(tr_s.fork_step) is not int or tr_s.fork_step < 1)
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): invalid/malformed fork_step={_safe_val_repr(tr_s.fork_step)} prevents reconciling live LLM counters"
                    )
                else:
                    if side_lbl == "indep":
                        prefix_gens = 0
                        exp_live_llm = n_gen
                    elif tr_s.shared_worker_leader is not None:
                        prefix_gens = n_gen
                        exp_live_llm = 0
                    else:
                        prefix_gens = 0 if tr_s.fork_step is None else (tr_s.fork_step - 1)
                        exp_live_llm = n_gen - prefix_gens
                    if (
                        tr_s.llm_calls_failed != 0
                        or tr_s.llm_calls_outstanding != 0
                        or tr_s.llm_calls_issued != tr_s.llm_calls_completed + tr_s.llm_calls_failed + tr_s.llm_calls_outstanding
                        or tr_s.llm_calls_attributed != tr_s.llm_calls_issued
                        or tr_s.llm_calls_completed != exp_live_llm
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): inconsistent per-branch physical LLM counters "
                            f"(attr={_safe_val_repr(tr_s.llm_calls_attributed)}, issued={_safe_val_repr(tr_s.llm_calls_issued)}, "
                            f"completed={_safe_val_repr(tr_s.llm_calls_completed)}, failed={_safe_val_repr(tr_s.llm_calls_failed)}, "
                            f"outstanding={_safe_val_repr(tr_s.llm_calls_outstanding)}; expected live={_safe_val_repr(exp_live_llm)})"
                        )
                    elif s_pcnt_valid and s_ccnt_valid:
                        min_live_p = sum(s_pcnt[prefix_gens:]) if exp_live_llm > 0 else 0
                        exp_live_c = sum(s_ccnt[prefix_gens:]) if exp_live_llm > 0 else 0
                        if (
                            type(tr_s.prompt_tokens_total) is not int
                            or type(tr_s.completion_tokens_total) is not int
                            or type(tr_s.kv_cached_tokens_total) is not int
                            or type(tr_s.completed_prompt_tokens_total) is not int
                            or type(tr_s.completed_completion_tokens_total) is not int
                            or type(tr_s.completed_kv_cached_tokens_total) is not int
                            or tr_s.prompt_tokens_total < min_live_p
                            or (exp_live_llm == 0 and tr_s.prompt_tokens_total != 0)
                            or tr_s.completion_tokens_total != exp_live_c
                            or not (0 <= tr_s.kv_cached_tokens_total <= tr_s.prompt_tokens_total)
                            or tr_s.completed_prompt_tokens_total != tr_s.prompt_tokens_total
                            or tr_s.completed_completion_tokens_total != tr_s.completion_tokens_total
                            or tr_s.completed_kv_cached_tokens_total != tr_s.kv_cached_tokens_total
                        ):
                            inconclusive.append(
                                f"{name} ({side_lbl}): invalid/underbilled or mismatched LLM token totals "
                                f"(prompt={_safe_val_repr(tr_s.prompt_tokens_total)}/{_safe_val_repr(tr_s.completed_prompt_tokens_total)} vs min={_safe_val_repr(min_live_p)}, "
                                f"comp={_safe_val_repr(tr_s.completion_tokens_total)}/{_safe_val_repr(tr_s.completed_completion_tokens_total)} vs exp={_safe_val_repr(exp_live_c)}, "
                                f"kv={_safe_val_repr(tr_s.kv_cached_tokens_total)}/{_safe_val_repr(tr_s.completed_kv_cached_tokens_total)})"
                            )
                cfg_h = roster_by_name[name]
                if s_pcnt_valid and any(pc > cfg_h.admissible_prompt_tokens for pc in s_pcnt):
                    inconclusive.append(
                        f"{name} ({side_lbl}): prompt_token_counts {_safe_val_repr(s_pcnt)} "
                        f"violates committed roster admissible_prompt_tokens={cfg_h.admissible_prompt_tokens}"
                    )
                if (
                    type(tr_s.max_generation_tokens) is not int
                    or tr_s.max_generation_tokens != cfg_h.max_generation_tokens
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): trace max_generation_tokens={_safe_val_repr(tr_s.max_generation_tokens)} "
                        f"disagrees with committed roster config cap {cfg_h.max_generation_tokens}"
                    )
                elif s_ccnt_valid and any(c > cfg_h.max_generation_tokens for c in s_ccnt):
                    inconclusive.append(
                        f"{name} ({side_lbl}): completion_token_counts {_safe_val_repr(s_ccnt)} "
                        f"violates committed roster max_generation_tokens={cfg_h.max_generation_tokens}"
                    )
                if (
                    tr_s.eval_result.collateral_intact is False
                    and type(tr_s.eval_result.tgc_pass) is int
                    and tr_s.eval_result.tgc_pass == 1
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): contradictory eval_result (tgc_pass=1 cannot coexist with collateral_intact=False)"
                    )
                if n_act > cfg_h.max_steps:
                    inconclusive.append(
                        f"{name} ({side_lbl}): actions count {n_act} exceeds committed roster max_steps={cfg_h.max_steps}"
                    )
                if n_gen > cfg_h.max_steps:
                    inconclusive.append(
                        f"{name} ({side_lbl}): assistant generations count {n_gen} exceeds committed roster max_steps={cfg_h.max_steps}"
                    )
                _inc_before_tr2 = len(inconclusive)
                if type(s_tr) is str and s_tr == "step_limit_reached" and n_act != cfg_h.max_steps:
                    inconclusive.append(
                        f"{name} ({side_lbl}): terminal_reason='step_limit_reached' requires actions==max_steps "
                        f"({cfg_h.max_steps}), got {n_act}"
                    )
                if type(s_tr) is str and s_tr == "compaction_overflow" and cfg_h.strategy != "working_memory":
                    inconclusive.append(
                        f"{name} ({side_lbl}): terminal_reason='compaction_overflow' is impossible for "
                        f"non-working_memory harness strategy={cfg_h.strategy!r}"
                    )
                if type(s_tr) is str and s_tr in ("context_overflow", "compaction_overflow") and n_act >= cfg_h.max_steps:
                    inconclusive.append(
                        f"{name} ({side_lbl}): terminal_reason={s_tr!r} cannot occur at "
                        f"actions={n_act} >= max_steps={cfg_h.max_steps} (step_limit_reached takes precedence)"
                    )
                term_reason_valid_by_side[side_lbl] = _tr1_ok and (len(inconclusive) == _inc_before_tr2)
                ev_t = getattr(tr_s.eval_result, "timing", None)
                eval_timing_ok = (
                    type(ev_t) is WorldTimingBreakdown
                    and not _missing_dataclass_fields(ev_t)
                    and _is_valid_nonneg_ms(getattr(ev_t, "controller_wall_ms", _MISSING_EV))
                    and all(
                        v is None or _is_valid_nonneg_ms(v)
                        for v in (
                            getattr(ev_t, "fixture_load_ms", _MISSING_EV),
                            getattr(ev_t, "db_clone_reset_ms", _MISSING_EV),
                            getattr(ev_t, "tool_exec_ms", _MISSING_EV),
                            getattr(ev_t, "eval_tgc_ms", _MISSING_EV),
                            getattr(ev_t, "worker_service_ms", _MISSING_EV),
                        )
                    )
                )
                if (
                    not eval_timing_ok
                    or not _is_valid_nonneg_ms(tr_s.fork_replay_ms)
                    or not _is_valid_nonneg_ms(tr_s.llm_simulated_or_wall_ms)
                    or not _is_valid_nonneg_ms(tr_s.summarizer_wall_ms)
                    or (type(tr_s.fork_replay_issued) is int and tr_s.fork_replay_issued == 0 and float(tr_s.fork_replay_ms) != 0.0)
                ):
                    cw_v = getattr(ev_t, "controller_wall_ms", None) if type(ev_t) is WorldTimingBreakdown else None
                    inconclusive.append(
                        f"{name} ({side_lbl}): invalid negative/non-finite or incomplete timing counters "
                        f"(replay_ms={_safe_val_repr(tr_s.fork_replay_ms)}, llm_ms={_safe_val_repr(tr_s.llm_simulated_or_wall_ms)}, "
                        f"sum_ms={_safe_val_repr(tr_s.summarizer_wall_ms)}, world_wall_ms={_safe_val_repr(cw_v)})"
                    )
                if tr_s.has_unknown_llm_usage is not False or tr_s.has_unknown_summarizer_usage is not False:
                    inconclusive.append(
                        f"{name} ({side_lbl}): unresolved unknown usage flags "
                        f"(llm={_safe_val_repr(tr_s.has_unknown_llm_usage)}, summarizer={_safe_val_repr(tr_s.has_unknown_summarizer_usage)})"
                    )
                s_cevs = getattr(tr_s, "compaction_events", _MISSING_HASH_ATTR)
                _inc_before_cevs = len(inconclusive)
                if (
                    type(s_cevs) is not tuple
                    or any(type(ev) is not CompactionEvent or bool(_missing_dataclass_fields(ev)) for ev in s_cevs)
                    or any(
                        type(x) is not int or x < 0
                        for x in (
                            tr_s.summarizer_calls,
                            tr_s.summarizer_calls_issued,
                            tr_s.summarizer_calls_completed,
                            tr_s.summarizer_calls_failed,
                            tr_s.summarizer_calls_outstanding,
                            tr_s.summarizer_min_sent_prompt_tokens,
                            tr_s.completed_summarizer_prompt_tokens,
                            tr_s.completed_summarizer_completion_tokens,
                            tr_s.fork_replay_issued,
                            tr_s.fork_replay_completed,
                            tr_s.fork_replay_verified,
                        )
                    )
                    or tr_s.summarizer_calls != tr_s.summarizer_calls_issued
                    or tr_s.summarizer_calls_failed != 0
                    or tr_s.summarizer_calls_outstanding != 0
                    or tr_s.summarizer_calls_completed != tr_s.summarizer_calls_issued
                    or tr_s.summarizer_calls != len(s_cevs)
                ):
                    inconclusive.append(
                        f"{name} ({side_lbl}): inconsistent, missing, or non-tuple summarizer/replay counters vs compaction_events"
                    )
                else:
                    if s_cevs and cfg_h.strategy != "working_memory":
                        inconclusive.append(
                            f"{name} ({side_lbl}): non-working_memory harness strategy={cfg_h.strategy!r} "
                            f"cannot record compaction_events"
                        )
                    seen_ev_ids: set[str] = set()
                    prev_ev_step = 0
                    max_compacted_turn = 0
                    ev_struct_bad = False
                    for ev in tr_s.compaction_events:
                        ev_cth = getattr(ev, "completion_token_hash", _MISSING_HASH_ATTR)
                        if (
                            type(ev.event_id) is not str
                            or not ev.event_id
                            or ev.event_id in seen_ev_ids
                            or type(ev.step_index) is not int
                            or ev.step_index <= prev_ev_step
                            or ev.step_index > cfg_h.max_steps
                            or ev.step_index > n_act + 1
                            or type(ev.compacted_turn_indices) is not tuple
                            or not ev.compacted_turn_indices
                            or any(type(ti_idx) is not int for ti_idx in ev.compacted_turn_indices)
                            or ev.compacted_turn_indices != tuple(
                                range(max_compacted_turn + 1, max_compacted_turn + 1 + len(ev.compacted_turn_indices))
                            )
                            or ev.compacted_turn_indices[-1] > (ev.step_index - 1) - cfg_h.compaction_keep_recent
                            or (
                                ev_cth is not None
                                and (
                                    type(ev_cth) is not str
                                    or len(ev_cth) != 64
                                    or any(ch not in "0123456789abcdef" for ch in ev_cth)
                                )
                            )
                        ):
                            ev_struct_bad = True
                            break
                        seen_ev_ids.add(ev.event_id)
                        prev_ev_step = ev.step_index
                        max_compacted_turn = ev.compacted_turn_indices[-1]
                    if ev_struct_bad:
                        inconclusive.append(
                            f"{name} ({side_lbl}): compaction_events contains invalid step_index, "
                            f"compacted_turn_indices, or duplicate/malformed event_id"
                        )
                    if any(
                        type(ev.prompt_tokens) is not int
                        or ev.prompt_tokens < 1
                        or ev.prompt_tokens > cfg_h.max_summarizer_input_tokens
                        or type(ev.completion_tokens) is not int
                        or ev.completion_tokens < 1
                        or type(ev.is_mock) is not bool
                        for ev in tr_s.compaction_events
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): compaction_events contains non-positive, non-int, or "
                            f"over-cap prompt_tokens (cap={cfg_h.max_summarizer_input_tokens})"
                        )
                    else:
                        exp_sp = sum(ev.prompt_tokens for ev in tr_s.compaction_events)
                        exp_sc_toks = sum(ev.completion_tokens for ev in tr_s.compaction_events)
                        if (
                            type(tr_s.summarizer_prompt_tokens) is not int
                            or type(tr_s.summarizer_completion_tokens) is not int
                            or tr_s.summarizer_prompt_tokens != exp_sp
                            or tr_s.summarizer_completion_tokens != exp_sc_toks
                            or tr_s.completed_summarizer_prompt_tokens != exp_sp
                            or tr_s.completed_summarizer_completion_tokens != exp_sc_toks
                            or tr_s.summarizer_prompt_tokens < tr_s.summarizer_min_sent_prompt_tokens
                        ):
                            inconclusive.append(
                                f"{name} ({side_lbl}): contradictory summarizer token billing "
                                f"(prompt={_safe_val_repr(tr_s.summarizer_prompt_tokens)} vs events={_safe_val_repr(exp_sp)} / min_sent={_safe_val_repr(tr_s.summarizer_min_sent_prompt_tokens)}, "
                                f"comp={_safe_val_repr(tr_s.summarizer_completion_tokens)} vs events={_safe_val_repr(exp_sc_toks)})"
                            )
                    if any(
                        not _is_valid_nonneg_ms(ev.wall_ms)
                        or not _is_valid_nonneg_ms(ev.observed_wall_ms)
                        or not _is_valid_nonneg_ms(ev.reported_wall_ms)
                        or float(ev.wall_ms) + 1e-6 < max(float(ev.observed_wall_ms), float(ev.reported_wall_ms))
                        for ev in tr_s.compaction_events
                    ):
                        inconclusive.append(
                            f"{name} ({side_lbl}): compaction_events contains invalid or underbilled wall_ms"
                        )
                    else:
                        exp_sw_ms = sum(float(ev.wall_ms) for ev in tr_s.compaction_events)
                        if not _is_valid_nonneg_ms(tr_s.summarizer_wall_ms) or not math.isclose(
                            float(tr_s.summarizer_wall_ms), exp_sw_ms, rel_tol=1e-6, abs_tol=1e-6
                        ):
                            inconclusive.append(
                                f"{name} ({side_lbl}): contradictory summarizer wall_ms billing "
                                f"(summarizer_wall_ms={_safe_val_repr(tr_s.summarizer_wall_ms)} vs sum(compaction_events)={exp_sw_ms})"
                            )
                cevs_valid_by_side[side_lbl] = len(inconclusive) == _inc_before_cevs

            cfg_cur = roster_by_name[name]
            if (
                type(ti.max_generation_tokens) is int
                and type(tf.max_generation_tokens) is int
                and ti.max_generation_tokens == cfg_cur.max_generation_tokens
                and tf.max_generation_tokens == cfg_cur.max_generation_tokens
                and ti.max_generation_tokens != tf.max_generation_tokens
            ):
                mismatches.append(
                    f"{name}: max_generation_tokens {_safe_val_repr(ti.max_generation_tokens)} != {_safe_val_repr(tf.max_generation_tokens)}"
                )

            _valid_ok_reasons = ("agent_done", "step_limit_reached", "context_overflow", "compaction_overflow")
            if (
                term_reason_valid_by_side["indep"]
                and term_reason_valid_by_side["forked"]
                and type(ti.terminal_reason) is str
                and type(tf.terminal_reason) is str
                and ti.terminal_reason in _valid_ok_reasons
                and tf.terminal_reason in _valid_ok_reasons
                and ti.terminal_reason != tf.terminal_reason
            ):
                mismatches.append(f"{name}: terminal_reason {ti.terminal_reason} != {tf.terminal_reason}")
            th_i = getattr(ti, "terminal_prompt_token_hash", _MISSING_HASH_ATTR)
            th_f = getattr(tf, "terminal_prompt_token_hash", _MISSING_HASH_ATTR)
            if th_i is None and th_f is None:
                pass
            elif _is_valid_sha256_tok(th_i) and _is_valid_sha256_tok(th_f):
                if term_reason_valid_by_side["indep"] and term_reason_valid_by_side["forked"] and th_i != th_f:
                    mismatches.append(f"{name}: terminal_prompt_token_hash differs")
            else:
                inconclusive.append(
                    f"{name}: missing or malformed terminal_prompt_token_hash ({_safe_val_repr(th_i)} vs {_safe_val_repr(th_f)})"
                )
            tc_i = getattr(ti, "terminal_prompt_token_count", _MISSING_HASH_ATTR)
            tc_f = getattr(tf, "terminal_prompt_token_count", _MISSING_HASH_ATTR)
            tso_i = getattr(ti, "terminal_summarizer_overflow_input_tokens", _MISSING_HASH_ATTR)
            tso_f = getattr(tf, "terminal_summarizer_overflow_input_tokens", _MISSING_HASH_ATTR)
            if (
                term_reason_valid_by_side["indep"]
                and term_reason_valid_by_side["forked"]
                and _terminal_counts_valid(ti, cfg_cur)
                and _terminal_counts_valid(tf, cfg_cur)
            ):
                if tc_i != tc_f:
                    mismatches.append(f"{name}: terminal_prompt_token_count {_safe_val_repr(tc_i)} != {_safe_val_repr(tc_f)}")
                if tso_i != tso_f:
                    mismatches.append(
                        f"{name}: terminal_summarizer_overflow_input_tokens {_safe_val_repr(tso_i)} != {_safe_val_repr(tso_f)}"
                    )
            elif not (_terminal_counts_valid(ti, cfg_cur) and _terminal_counts_valid(tf, cfg_cur)):
                inconclusive.append(
                    f"{name}: missing or malformed terminal overflow counts "
                    f"(indep=({_safe_val_repr(tc_i)}, {_safe_val_repr(tso_i)}), forked=({_safe_val_repr(tc_f)}, {_safe_val_repr(tso_f)}))"
                )
            pc_i = getattr(ti, "prompt_token_counts", _MISSING_HASH_ATTR)
            pc_f = getattr(tf, "prompt_token_counts", _MISSING_HASH_ATTR)
            pc_valid = (
                type(pc_i) is tuple
                and type(pc_f) is tuple
                and len(pc_i) <= cfg_cur.max_steps
                and len(pc_f) <= cfg_cur.max_steps
                and all(type(c) is int and 1 <= c <= cfg_cur.admissible_prompt_tokens for c in pc_i)
                and all(type(c) is int and 1 <= c <= cfg_cur.admissible_prompt_tokens for c in pc_f)
                and (i_exp_gen is None or len(pc_i) == i_exp_gen)
                and (f_exp_gen is None or len(pc_f) == f_exp_gen)
            )
            if not pc_valid:
                inconclusive.append(f"{name}: missing, non-tuple, incomplete, over-cap, or malformed prompt_token_counts")
            elif pc_i != pc_f:
                mismatches.append(f"{name}: prompt_token_counts differ")
            ti_cevs = getattr(ti, "compaction_events", _MISSING_HASH_ATTR)
            tf_cevs = getattr(tf, "compaction_events", _MISSING_HASH_ATTR)

            def _cev_sig_fields_valid(ev: Any) -> bool:
                if type(ev) is not CompactionEvent or bool(_missing_dataclass_fields(ev)):
                    return False
                si_e = getattr(ev, "step_index", _MISSING_HASH_ATTR)
                cti_e = getattr(ev, "compacted_turn_indices", _MISSING_HASH_ATTR)
                pt_e = getattr(ev, "prompt_tokens", _MISSING_HASH_ATTR)
                ct_e = getattr(ev, "completion_tokens", _MISSING_HASH_ATTR)
                return (
                    type(si_e) is int
                    and type(cti_e) is tuple
                    and all(type(x_c) is int for x_c in cti_e)
                    and type(pt_e) is int
                    and type(ct_e) is int
                )

            ti_cevs_ok = (
                cevs_valid_by_side["indep"]
                and type(ti_cevs) is tuple
                and all(_cev_sig_fields_valid(ev) for ev in ti_cevs)
                and type(ti.summarizer_calls) is int
                and len(ti_cevs) == ti.summarizer_calls
            )
            tf_cevs_ok = (
                cevs_valid_by_side["forked"]
                and type(tf_cevs) is tuple
                and all(_cev_sig_fields_valid(ev) for ev in tf_cevs)
                and type(tf.summarizer_calls) is int
                and len(tf_cevs) == tf.summarizer_calls
            )
            if not (ti_cevs_ok and tf_cevs_ok):
                inconclusive.append(
                    f"{name}: missing, non-tuple, or incomplete compaction_events "
                    f"(indep={len(ti_cevs) if type(ti_cevs) is tuple else 'invalid'}/{_safe_val_repr(ti.summarizer_calls)}, "
                    f"forked={len(tf_cevs) if type(tf_cevs) is tuple else 'invalid'}/{_safe_val_repr(tf.summarizer_calls)})"
                )
            elif _logical_compaction_signature(ti_cevs) != _logical_compaction_signature(tf_cevs):
                mismatches.append(f"{name}: logical compaction_events differ")
            else:
                has_unprovided_sum = False
                has_conflicting_sum = False
                for ev_i, ev_f in zip(ti_cevs, tf_cevs):
                    sh_i = getattr(ev_i, "completion_token_hash", _MISSING_HASH_ATTR)
                    sh_f = getattr(ev_f, "completion_token_hash", _MISSING_HASH_ATTR)
                    if _is_valid_sha256_tok(sh_i) and _is_valid_sha256_tok(sh_f):
                        if sh_i != sh_f:
                            has_conflicting_sum = True
                    else:
                        has_unprovided_sum = True
                if has_conflicting_sum:
                    mismatches.append(f"{name}: summarizer completion_token_hash differs")
                if has_unprovided_sum:
                    inconclusive.append(f"{name}: summarizer did not provide valid generated completion_token_ids")
            sum_usage_fields = (
                ti.summarizer_calls,
                tf.summarizer_calls,
                ti.summarizer_prompt_tokens,
                tf.summarizer_prompt_tokens,
                ti.summarizer_completion_tokens,
                tf.summarizer_completion_tokens,
                ti.completed_summarizer_prompt_tokens,
                tf.completed_summarizer_prompt_tokens,
                ti.completed_summarizer_completion_tokens,
                tf.completed_summarizer_completion_tokens,
            )
            if (
                cevs_valid_by_side["indep"]
                and cevs_valid_by_side["forked"]
                and all(type(x) is int and x >= 0 for x in sum_usage_fields)
                and (
                    ti.summarizer_calls != tf.summarizer_calls
                    or ti.summarizer_prompt_tokens != tf.summarizer_prompt_tokens
                    or ti.summarizer_completion_tokens != tf.summarizer_completion_tokens
                    or ti.completed_summarizer_prompt_tokens != tf.completed_summarizer_prompt_tokens
                    or ti.completed_summarizer_completion_tokens != tf.completed_summarizer_completion_tokens
                )
            ):
                mismatches.append(f"{name}: summarizer usage differs")

        # Reconcile summary-level physical totals against per-branch traces on BOTH sides!
        for s_lbl, summ, s_missing in (
            ("indep", indep, indep_missing_fields),
            ("forked", forked, forked_missing_fields),
        ):
            if s_missing:
                continue
            s_trs_map = indep_traces if s_lbl == "indep" else forked_traces
            trs = tuple(s_trs_map[nm] for nm in summ.roster_names)
            branch_counters_ok = all(
                all(
                    type(getattr(t, cf, None)) is int and getattr(t, cf) >= 0
                    for cf in (
                        "llm_calls_attributed",
                        "llm_calls_issued",
                        "llm_calls_completed",
                        "llm_calls_failed",
                        "llm_calls_outstanding",
                        "summarizer_calls",
                    )
                )
                and _is_valid_nonneg_ms(getattr(t, "fork_replay_ms", None))
                and type(getattr(t, "has_unknown_llm_usage", None)) is bool
                and type(getattr(t, "has_unknown_summarizer_usage", None)) is bool
                for t in trs
            )
            if not branch_counters_ok:
                inconclusive.append(f"{s_lbl} summary contains malformed per-branch counters/timings")
                continue
            exp_attr = sum(t.llm_calls_attributed for t in trs)
            exp_iss = sum(t.llm_calls_issued for t in trs)
            exp_comp = sum(t.llm_calls_completed for t in trs)
            exp_fail = sum(t.llm_calls_failed for t in trs)
            exp_out = sum(t.llm_calls_outstanding for t in trs)
            exp_sc = sum(t.summarizer_calls for t in trs)
            exp_rms = sum(float(t.fork_replay_ms) for t in trs)
            exp_unk = any(t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in trs)
            if (
                any(
                    type(x) is not int
                    for x in (
                        summ.total_llm_calls,
                        summ.total_llm_calls_issued,
                        summ.total_llm_calls_completed,
                        summ.total_llm_calls_failed,
                        summ.total_llm_calls_outstanding,
                        summ.total_summarizer_calls,
                        summ.shared_llm_generations,
                        summ.shared_tool_turns,
                    )
                )
                or type(summ.has_unknown_usage) is not bool
                or summ.total_llm_calls != exp_attr
                or summ.total_llm_calls_issued != exp_iss
                or summ.total_llm_calls_completed != exp_comp
                or summ.total_llm_calls_failed != exp_fail
                or summ.total_llm_calls_outstanding != exp_out
                or summ.total_summarizer_calls != exp_sc
                or summ.has_unknown_usage != exp_unk
                or not _is_valid_nonneg_ms(summ.total_fork_replay_ms)
                or not _is_valid_nonneg_ms(summ.total_wall_ms)
                or not math.isclose(float(summ.total_fork_replay_ms), float(exp_rms), rel_tol=1e-9, abs_tol=1e-9)
            ):
                inconclusive.append(
                    f"{s_lbl} summary physical counters disagree with per-branch traces "
                    f"(total_llm={_safe_val_repr(summ.total_llm_calls)} vs {_safe_val_repr(exp_attr)}, issued={_safe_val_repr(summ.total_llm_calls_issued)} vs {_safe_val_repr(exp_iss)}, "
                    f"completed={_safe_val_repr(summ.total_llm_calls_completed)} vs {_safe_val_repr(exp_comp)}, replay_ms={_safe_val_repr(summ.total_fork_replay_ms)} vs {_safe_val_repr(exp_rms)})"
                )
        if not indep_missing_fields and (
            type(indep.shared_llm_generations) is not int
            or type(indep.shared_tool_turns) is not int
            or indep.shared_llm_generations != 0
            or indep.shared_tool_turns != 0
        ):
            inconclusive.append("independent summary reports nonzero or malformed shared_llm_generations / shared_tool_turns")
        if (
            not forked_missing_fields
            and all_ok_traces
            and (
                type(forked.shared_llm_generations) is not int
                or type(forked.shared_tool_turns) is not int
                or forked.shared_llm_generations != exp_shared_llm
                or forked.shared_tool_turns != exp_shared_tool_turns
            )
        ):
            inconclusive.append(
                f"forked summary shared counts ({_safe_val_repr(forked.shared_llm_generations)}, {_safe_val_repr(forked.shared_tool_turns)}) "
                f"disagree with reconstructed fork tree ({exp_shared_llm}, {exp_shared_tool_turns})"
            )

    if mismatches:
        verdict = "mismatch"
        eq_scope = "unverified"
    elif inconclusive:
        verdict = "inconclusive"
        eq_scope = "unverified"
    else:
        verdict = "equivalent"
        assert indep_traces is not None
        observed_kinds = {indep_traces[nm].eval_result.digest_kind for nm in indep.roster_names}
        if observed_kinds == {LOCAL_STATE_DIGEST_VERSION}:
            eq_scope = "canonical_python_db_state"
        elif APPWORLD_TRANSCRIPT_DIGEST_VERSION in observed_kinds:
            eq_scope = "transcript_only_opt_out"
        else:
            eq_scope = "db_only_opt_out"

    indep_llm_out = _safe_nonneg_int(indep, "total_llm_calls")
    forked_llm_out = _safe_nonneg_int(forked, "total_llm_calls")
    return ForkEquivalenceReport(
        task_id=ind_tid,
        verdict=verdict,
        mismatches=tuple(mismatches),
        inconclusive_reasons=tuple(inconclusive),
        independent_llm_calls=indep_llm_out,
        forked_llm_calls=forked_llm_out,
        llm_calls_saved=indep_llm_out - forked_llm_out,
        shared_llm_generations=_safe_nonneg_int(forked, "shared_llm_generations"),
        shared_tool_turns=_safe_nonneg_int(forked, "shared_tool_turns"),
        total_fork_replay_ms=_safe_nonneg_ms_out(forked, "total_fork_replay_ms"),
        equivalence_scope=eq_scope,
    )
