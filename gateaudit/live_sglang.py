"""
GateAudit Step-2 Live SGLang + Real AppWorld Adapter, Work-Conserving Schedulers & Watchdog.

Hardened per S2-R1 and S2-R2 blind audits:
  1. Pure deterministic action extraction (`extract_python_action`) with complete parser hash
     covering BOTH function sources AND regex patterns/flags.
  2. Strict FAIL-CLOSED SGLang `/generate` wire validation: requires raw `output_ids`, explicit
     `meta_info.{prompt_tokens, completion_tokens, cached_tokens, finish_reason}` with exact
     `completion_tokens == len(output_ids)` and admissible `finish_reason in {"stop", "length"}`
     (rejecting `"abort"`, `"error"`, missing counters, or silent fallbacks).
  3. Strict verified cache flushing: `flush_cache(strict=True)` rejects `{flushed:false}`,
     `{success:false}`, `{ok:false}`, or `"error"` payloads; `verify_flush_with_sentinel` proves
     RadixAttention KV eviction (`cold=0 -> warm>0 -> flush -> post=0`) at every cold boundary.
  4. Equal-ceiling work-conserving parallel independent & forked cohort schedulers with:
     - Fail-closed branch-scoped C3 `working_memory` summarizer binding (via `builder.summarizer`),
     - Strict `replay_completed` counting successful replay actions (`last_ok=True`),
     - Exception-safe `in_flight` accounting, fail-fast abort & active sibling cancellation,
     - Tagged per-request intervals (`arm_tag`, `task_id`, `branch_name`, `request_kind`) and
       complete main + summarizer token accounting reconciled against request intervals.
  5. Strict protected-split sealing on `SGLangAppWorldBackend`: binds every execution method to
     the authorized `begin_cohort_run` task manifest, forbids `checkpoint_path`, and redacts
     `task_id` from error paths on protected splits.
  6. Verified OS process-group termination in `WallClockWatchdog` polling `os.killpg(pgid, 0)`
     until all descendants exit.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait as cf_wait
import contextlib
from dataclasses import dataclass, replace as dataclass_replace
import errno
import hashlib
import inspect
import json
import os
import pathlib
import queue as std_queue
import re
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from gateaudit.appworld_pool import (
    IsolatedAppWorldPool,
    PROTECTED_SPLITS,
    TaskDescriptor,
    _validate_task_descriptors,
    verify_split_counts,
)
from gateaudit.certifier import exact_winner
from gateaudit.forking import (
    BranchExecutionTrace,
    LLMResponse,
    TaskExecutionSummary,
    _hash_tokens,
    _roster_fingerprint,
    _snapshot_and_validate_harnesses,
)
from gateaudit.harnesses import (
    ChatTemplateTokenizer,
    HarnessConfig,
    HarnessContextBuilder,
    PINNED_QWEN3_REVISION,
    PINNED_SYSTEM_PROMPT,
    SummarizerFn,
    SummarizerOutput,
    _validate_token_ids,
    compute_harness_roster_sha256,
    format_summarizer_messages,
    make_default_full_harnesses,
    make_default_p1_harnesses,
)
from gateaudit.runner import (
    BackendCapabilityError,
    CacheResidencySnapshot,
    CohortExecutionBackend,
    FullExecutionReceipt,
    Phase2ReleaseAuthorization,
    ProtectedSplitComplianceError,
    _hash_binary_matrix,
    _hash_task_manifest,
    _revalidate_exact_dataclass,
)


_THINK_COMPLETE_RE = re.compile(r"\A\s*<think>.*?</think>\s*", flags=re.DOTALL)
_CODE_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_ANY_RE = re.compile(r"```\s*\n(.*?)```", flags=re.DOTALL)
ADMISSIBLE_FINISH_REASONS = frozenset({"stop", "length"})

APPWORLD_PROTOCOL_BODY_V3: str = (
    "- You operate in a persistent Python REPL where `apis` is pre-loaded. Variables persist across turns.\n"
    "- STRICT INCREMENTAL EXECUTION RULE:\n"
    "  * NEVER try to solve the whole task in one code block, and NEVER guess API method names or argument names!\n"
    "  * Turn 1 MUST ONLY discover APIs (e.g., `print(apis.api_docs.show_api_descriptions(app_name='...'))`) "
    "and/or print supervisor credentials (`print(apis.supervisor.show_account_passwords())`), then STOP the block to read the output.\n"
    "  * Turn 2 MUST ONLY call `print(apis.api_docs.show_api_doc(app_name='...', api_name='...'))` on the exact API names returned in Turn 1.\n"
    "  * ONLY call app APIs AFTER reading their exact `show_api_doc` parameter & response schema in a prior turn.\n"
    "  * NEVER put `apis.supervisor.complete_task(...)` in the same block as unverified API calls, and NEVER silence missing-API errors with `try/except: pass`.\n"
    "- Pagination: List/search APIs are paginated via `page_index=0, 1, 2, ...` — always loop `page_index` until an empty list is returned.\n"
    "- Personal context & login: Use `apis.supervisor.show_profile()` (or the Supervisor email/phone listed above) "
    "together with `apis.supervisor.show_account_passwords()` to log into apps via `apis.<app>.login(...)` "
    "(check `show_api_doc` for whether `username` expects email or phone number). Check `apis.phone` (contacts/messages), "
    "`apis.gmail`, `apis.simple_note`, or `apis.file_system` when personal details, relationships, or notes are needed.\n"
    "- CRITICAL (`complete_task` answer rule): If the task asks you to PERFORM ACTIONS (e.g. send messages, like songs, "
    "buy/delete/update items) and does NOT ask you to return a value, call `apis.supervisor.complete_task()` with "
    "NO `answer` argument (passing `answer=1` or `answer='Done'` will FAIL grading!). ONLY pass `answer=...` when the "
    "task explicitly asks a question or asks you to give/report a value.\n"
    "- Output format: Keep reasoning concise. Emit exactly ONE short ```python ... ``` block per turn. "
    "After `apis.supervisor.complete_task(...)` succeeds with no error, reply on the next turn with plain text `TASK_COMPLETE` and NO code block.\n\n"
    "1-Shot Incremental Example:\n"
    "Example Task: How many songs are in my Spotify song library?\n"
    "Turn 1 Assistant:\n"
    "```python\n"
    "print(apis.api_docs.show_api_descriptions(app_name='spotify'))\n"
    "print(apis.supervisor.show_account_passwords())\n"
    "```\n"
    "Turn 1 Output: `[{'name': 'login', ...}, {'name': 'show_song_library', ...}]` and `[{'account_name': 'spotify', 'password': '...'}]`\n"
    "Turn 2 Assistant:\n"
    "```python\n"
    "print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))\n"
    "print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_song_library'))\n"
    "```\n"
    "Turn 2 Output: `{'parameters': [{'name': 'username', ...}, {'name': 'password', ...}], ...}`\n"
    "Turn 3 Assistant:\n"
    "```python\n"
    "pw = [a['password'] for a in apis.supervisor.show_account_passwords() if a['account_name'] == 'spotify'][0]\n"
    "token = apis.spotify.login(username=apis.supervisor.show_profile()['email'], password=pw)['access_token']\n"
    "songs, page_index = [], 0\n"
    "while True:\n"
    "    page = apis.spotify.show_song_library(access_token=token, page_index=page_index)\n"
    "    if not page:\n"
    "        break\n"
    "    songs.extend(page)\n"
    "    page_index += 1\n"
    "print('Total songs:', len(songs))\n"
    "```\n"
    "Turn 3 Output: `Total songs: 14`\n"
    "Turn 4 Assistant:\n"
    "```python\n"
    "# Note: pass answer=... ONLY for question-answering tasks; for action-only tasks call apis.supervisor.complete_task() with NO argument!\n"
    "apis.supervisor.complete_task(answer=14)\n"
    "print('DONE')\n"
    "```\n"
    "Turn 4 Output: `DONE`\n"
    "Turn 5 Assistant:\n"
    "TASK_COMPLETE\n\n"
)
APPWORLD_PROTOCOL_V3_SHA256: str = hashlib.sha256(APPWORLD_PROTOCOL_BODY_V3.encode("utf-8")).hexdigest()

PATH_D_SCAFFOLD_SYSTEM_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "S0_anchor_v3",
        PINNED_SYSTEM_PROMPT,
    ),
    (
        "S1_schema_first",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (API-Schema-First Discovery):\n"
        "Before invoking any app query or mutation, systematically inspect API descriptions for every relevant app "
        "and fetch full `show_api_doc` schemas for all endpoints you intend to call. Store verified endpoint names, "
        "required parameters, pagination keys, and response field names in a persistent `SCHEMA` Python dict in the "
        "REPL, and rely on `SCHEMA` rather than guessing field names or argument signatures.",
    ),
    (
        "S2_decompose_plan",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (Explicit Decomposition & Dependency Planning):\n"
        "On Turn 1, alongside initial discovery, construct an explicit numbered subgoal plan in a persistent "
        "`PLAN` dict mapping each subgoal to its data dependencies (credentials, personal-context lookups in "
        "phone/gmail/simple_note/file_system, entity ID joins, date/time or filter constraints, pagination, and "
        "final action vs. answer deliverable). Resolve and print all read dependencies before executing mutations, "
        "updating `PLAN` status after each step.",
    ),
    (
        "S3_verify_guard",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (Pre-Action State-Check & Post-Action Verification):\n"
        "Enforce a strict read-mutate-verify loop. Before calling any state-modifying API (create, update, delete, "
        "send, pay, transfer, like, add/remove), print and check exact target entity IDs, counts, and filter "
        "conditions so unrelated records cannot be touched. Immediately after performing mutations, re-query the "
        "affected app state to verify the exact post-condition holds before calling `apis.supervisor.complete_task`.",
    ),
)
PATH_D_ROSTER_SEED_PREFIX: str = "S2R1-ROSTER:"


def strip_thinking_prefix(assistant_text: str) -> Tuple[str, bool]:
    """
    Remove leading Qwen3 `<think>...</think>` block from `assistant_text`.
    Returns `(visible_text, think_truncated)`:
      - If `<think>` appears without a closing `</think>`, returns `("", True)` so truncated
        chain-of-thought text is NEVER mistaken for executable tool code.
    """
    if type(assistant_text) is not str:
        raise ValueError(f"assistant_text must be strict str, got {type(assistant_text).__name__}.")
    m = _THINK_COMPLETE_RE.match(assistant_text)
    if m is not None:
        return assistant_text[m.end() :], False
    stripped = assistant_text.lstrip()
    if stripped.startswith("<think>"):
        return "", True
    return assistant_text, False


def extract_python_action(assistant_text: str) -> Optional[str]:
    """
    Pure deterministic parser extracting the first executable Python fenced block from visible
    (post-`</think>`) assistant output. Returns `None` if reasoning was truncated or no non-empty
    code fence was emitted (signaling `agent_done`).
    """
    visible, truncated = strip_thinking_prefix(assistant_text)
    if truncated or not visible.strip():
        return None
    m = _CODE_FENCE_PY_RE.search(visible)
    if m is None:
        m = _CODE_FENCE_ANY_RE.search(visible)
    if m is None:
        return None
    code = m.group(1).strip()
    return code if code else None


def compute_parser_sha256() -> str:
    """Cryptographic commitment covering parser regex patterns, flags, AND both function implementations."""
    payload = {
        "version": "gateaudit_parser_v2",
        "regexes": [
            ["_THINK_COMPLETE_RE", _THINK_COMPLETE_RE.pattern, int(_THINK_COMPLETE_RE.flags)],
            ["_CODE_FENCE_PY_RE", _CODE_FENCE_PY_RE.pattern, int(_CODE_FENCE_PY_RE.flags)],
            ["_CODE_FENCE_ANY_RE", _CODE_FENCE_ANY_RE.pattern, int(_CODE_FENCE_ANY_RE.flags)],
        ],
        "strip_thinking_prefix": inspect.getsource(strip_thinking_prefix),
        "extract_python_action": inspect.getsource(extract_python_action),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def compute_prompt_protocol_sha256(harnesses: Sequence[HarnessConfig]) -> str:
    """Commitment covering BOTH `APPWORLD_PROTOCOL_BODY_V3` AND every harness `(name, system_prompt)`."""
    payload = {
        "version": "gateaudit_prompt_protocol_v1",
        "appworld_protocol_body_sha256": APPWORLD_PROTOCOL_V3_SHA256,
        "harnesses": [[h.name, h.system_prompt] for h in harnesses],
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def compute_run_config_sha256(
    *,
    mode: str,
    model_id: str,
    model_revision: str,
    tokenizer_id: str,
    template_sha256: str,
    full_harnesses: Sequence[HarnessConfig],
    p1_harnesses: Sequence[HarnessConfig],
    regime: str,
    image_tag: str,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    b_cells: int,
    delta: str,
    tie_ranks: Sequence[int],
    task_ids: Sequence[str],
    extra: Optional[Mapping[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {
        "version": "gateaudit_run_config_v3",
        "mode": str(mode),
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "tokenizer_id": str(tokenizer_id),
        "template_sha256": str(template_sha256),
        "full_roster_sha256": compute_harness_roster_sha256(full_harnesses),
        "p1_roster_sha256": compute_harness_roster_sha256(p1_harnesses),
        "full_prompt_protocol_sha256": compute_prompt_protocol_sha256(full_harnesses),
        "p1_prompt_protocol_sha256": compute_prompt_protocol_sha256(p1_harnesses),
        "parser_sha256": compute_parser_sha256(),
        "regime": str(regime),
        "image_tag": str(image_tag),
        "num_workers": int(num_workers),
        "step_timeout_s": float(step_timeout_s),
        "task_timeout_s": float(task_timeout_s),
        "b_cells": int(b_cells),
        "delta": str(delta),
        "tie_ranks": [int(x) for x in tie_ranks],
        "task_ids": [str(t) for t in task_ids],
    }
    if extra is not None:
        payload["extra"] = dict(extra)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def make_v2_full_harnesses(
    max_steps: int = 40,
    max_generation_tokens: int = 4096,
) -> Tuple[HarnessConfig, ...]:
    if type(max_generation_tokens) is not int or max_generation_tokens < 1:
        raise ValueError(f"max_generation_tokens must be positive strict int, got {max_generation_tokens!r}.")
    return tuple(
        dataclass_replace(h, max_generation_tokens=max_generation_tokens)
        for h in make_default_full_harnesses(max_steps=max_steps)
    )


def make_path_d_scaffold_harnesses(
    *,
    mode: str = "full",
    max_steps: Optional[int] = None,
    max_generation_tokens: Optional[int] = None,
) -> Tuple[HarnessConfig, ...]:
    if mode not in ("full", "p1"):
        raise ValueError(f"mode must be 'full' or 'p1', got {mode!r}.")
    is_full = mode == "full"
    eff_steps = (40 if is_full else 12) if max_steps is None else max_steps
    eff_gen = (4096 if is_full else 1024) if max_generation_tokens is None else max_generation_tokens
    if type(eff_steps) is not int or eff_steps < 1:
        raise ValueError(f"max_steps must be positive strict int, got {eff_steps!r}.")
    if type(eff_gen) is not int or eff_gen < 1:
        raise ValueError(f"max_generation_tokens must be positive strict int, got {eff_gen!r}.")
    return tuple(
        HarnessConfig(
            name=name,
            strategy="full_history",
            max_steps=eff_steps,
            max_context_tokens=32768,
            max_generation_tokens=eff_gen,
            enable_thinking=is_full,
            temperature=0.0,
            top_p=1.0,
            decode_seed=42,
            system_prompt=sys_prompt,
        )
        for (name, sys_prompt) in PATH_D_SCAFFOLD_SYSTEM_PROMPTS
    )


def make_path_e_harnesses(
    *,
    mode: str = "full",
    full_max_steps: int = 40,
    p1_max_steps: int = 8,
) -> Tuple[HarnessConfig, ...]:
    """
    Return the 4 frozen Path E scaffold harnesses (`R0_anchor_v3`, `R1_schema_first`,
    `R2_decompose_plan`, `R3_verify_guard` — exact thinking counterparts of `S0–S3`) or their
    prefix-identical Step-K proxy counterparts (`mode='p1'`, replacing ONLY `max_steps=p1_max_steps`
    while preserving identical `system_prompt`, `strategy`, `enable_thinking=True`,
    `max_generation_tokens=4096`, and deterministic decoding parameters on steps `1..p1_max_steps`
    per Theorem 2(a)).
    """
    if mode not in ("full", "p1"):
        raise ValueError(f"mode must be 'full' or 'p1', got {mode!r}.")
    if type(full_max_steps) is not int or full_max_steps < 1:
        raise ValueError(f"full_max_steps must be positive strict int, got {full_max_steps!r}.")
    if type(p1_max_steps) is not int or p1_max_steps < 1 or p1_max_steps > full_max_steps:
        raise ValueError(
            f"p1_max_steps must be strict int in 1..{full_max_steps}, got {p1_max_steps!r}."
        )
    base = tuple(
        HarnessConfig(
            name=f"R{idx}_{s_name.split('_', 1)[1]}",
            strategy="full_history",
            max_steps=full_max_steps,
            max_context_tokens=32768,
            max_generation_tokens=4096,
            enable_thinking=True,
            temperature=0.0,
            top_p=1.0,
            decode_seed=42,
            system_prompt=sys_prompt,
        )
        for idx, (s_name, sys_prompt) in enumerate(PATH_D_SCAFFOLD_SYSTEM_PROMPTS)
    )
    if mode == "full":
        return base
    return tuple(dataclass_replace(h, max_steps=p1_max_steps) for h in base)


def rank_path_d_families(family_ids: Sequence[str]) -> Tuple[str, ...]:
    uniq = sorted({str(f) for f in family_ids})
    return tuple(
        sorted(uniq, key=lambda f: hashlib.sha256((PATH_D_ROSTER_SEED_PREFIX + f).encode("utf-8")).hexdigest())
    )


def verify_distinct_turn1_prompts(
    tasks: Sequence[TaskDescriptor],
    harnesses: Sequence[HarnessConfig],
    tokenizer: ChatTemplateTokenizer,
) -> Dict[str, Tuple[str, ...]]:
    per_task: Dict[str, Tuple[str, ...]] = {}
    for task in tasks:
        hashes: List[str] = []
        for h in harnesses:
            b = HarnessContextBuilder(h, task.task_id, task.instruction, tokenizer)
            rp = b.build_next_prompt()
            if rp.is_terminal:
                raise ValueError(f"Turn-1 prompt unexpectedly terminal for ({task.task_id}, {h.name}).")
            hashes.append(_hash_tokens(rp.token_ids))
        if len(set(hashes)) != len(harnesses):
            raise ValueError(
                f"Expected {len(harnesses)} distinct Turn-1 prompt hashes on {task.task_id}, got {len(set(hashes))}."
            )
        per_task[task.task_id] = tuple(hashes)
    return per_task


def format_appworld_task_instruction(
    raw_instruction: str,
    supervisor: Mapping[str, Any],
    task_datetime: str,
    allowed_apps: Sequence[str],
) -> str:
    first_name = str(supervisor.get("first_name", ""))
    last_name = str(supervisor.get("last_name", ""))
    email = str(supervisor.get("email", ""))
    phone = str(supervisor.get("phone_number", ""))
    apps_csv = ", ".join(str(a) for a in allowed_apps)
    return (
        "Environment & Interaction Protocol:\n"
        f"- Supervisor: {first_name} {last_name} (email: {email}, phone: {phone})\n"
        f"- Current Date/Time: {task_datetime}\n"
        f"- Available Apps: {apps_csv}\n"
        + APPWORLD_PROTOCOL_BODY_V3
        + f"Task Instruction:\n{raw_instruction}"
    )


def _canonicalize_tar_member_parts(raw_name: str) -> Optional[Tuple[str, ...]]:
    """
    Validate and normalize a tar member path to ONE canonical `PurePosixPath.parts` tuple
    used identically for duplicate detection, default-deny allowlisting, AND file creation
    (fixes S2-R5 P0-4: eliminates `lstrip("./")` dot-stripping and `./` / `//` / internal-`.` aliasing!).
    """
    if not raw_name or "\x00" in raw_name or raw_name.startswith("/"):
        raise RuntimeError(f"Unsafe tar member path rejected: {raw_name!r}")
    if "\\" in raw_name:
        raise RuntimeError(f"Backslash tar member path rejected: {raw_name!r}")
    raw_segs = raw_name.split("/")
    if any(seg == ".." for seg in raw_segs):
        raise RuntimeError(f"Parent-traversal tar member path rejected: {raw_name!r}")
    # PurePosixPath collapses redundant slashes and '.' segments WITHOUT stripping leading dots from filenames!
    parts = pathlib.PurePosixPath(raw_name).parts
    if not parts or parts == (".",):
        return None
    if any(p in ("", ".", "..", "/") for p in parts):
        raise RuntimeError(f"Malformed normalized tar path rejected: {raw_name!r} -> {parts!r}")
    return parts


def compute_extracted_dev_content_sha256(dest_dir: pathlib.Path) -> str:
    """
    Compute the canonical `appworld_dev_extracted_content_v1` SHA-256 over an extracted AppWorld
    dev directory (`dest_dir/data/**`), matching `extract_dev_only_appworld_tar` byte-for-byte.
    """
    dest = pathlib.Path(dest_dir).resolve()
    data_root = dest / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(f"AppWorld data/ directory not found under {dest}.")
    file_hashes: List[Tuple[Tuple[str, ...], str]] = []
    dirs: List[Tuple[str, ...]] = [("data",)]
    for p in sorted(data_root.rglob("*")):
        rel_parts = ("data",) + p.relative_to(data_root).parts
        if p.is_symlink():
            raise RuntimeError(f"Symlink rejected under extracted AppWorld directory: {p}")
        if p.is_dir():
            dirs.append(rel_parts)
        elif p.is_file():
            fh = hashlib.sha256()
            with p.open("rb") as fobj:
                while True:
                    chunk = fobj.read(1 << 20)
                    if not chunk:
                        break
                    fh.update(chunk)
            file_hashes.append((rel_parts, fh.hexdigest()))
        else:
            raise RuntimeError(f"Non-regular entry rejected under extracted AppWorld directory: {p}")
    file_hashes.sort(key=lambda item: item[0])
    dirs.sort()
    return hashlib.sha256(
        json.dumps(
            {
                "version": "appworld_dev_extracted_content_v1",
                "files": [[list(p), h] for p, h in file_hashes],
                "dirs": [list(d) for d in dirs],
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def extract_dev_only_appworld_tar(
    tar_path: pathlib.Path,
    dest_dir: pathlib.Path,
    *,
    expected_dev_task_ids_sha256: Optional[str] = None,
    expected_extracted_content_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    TRUE DEFAULT-DENY dev-only allowlisted extraction of `appworld_data.tar` (fixes S2-R3, S2-R4 & S2-R5 P0-4):
      1. Canonicalizes EVERY tar member once via `_canonicalize_tar_member_parts` into a single
         `Tuple[str, ...]` used identically for duplicate detection, allowlist matching, and writing.
      2. Rejects ANY duplicate canonical destination tuple (including `./` or `//` or internal `.` aliases),
         symlinks, hardlinks, device nodes, absolute paths, and `..` traversal.
      3. Verifies `data/datasets/dev.txt` canonical sorted task-ID SHA-256 BEFORE extracting any file.
      4. Allows ONLY explicitly required AppWorld dev runtime paths:
         - `("data",)`, `("data", "version.txt")`
         - `("data", "base_dbs", ...)`
         - `("data", "api_docs", ...)`
         - `("data", "datasets")` and `("data", "datasets", "dev.txt")`
         - `("data", "tasks")` and `("data", "tasks", <verified_dev_tid>, ...)`
      5. Writes every regular file with `os.open(..., O_CREAT | O_EXCL | O_WRONLY)` (NEVER overwrites!),
         and re-verifies `dest/data/datasets/dev.txt` content SHA-256 post-extraction.
    """
    dest = pathlib.Path(dest_dir).resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    allowed_shared_subtrees = frozenset({"base_dbs", "api_docs"})
    allowed_top_files = frozenset({"version.txt"})

    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        normalized_members: List[Tuple[Tuple[str, ...], tarfile.TarInfo]] = []
        seen_parts: set[Tuple[str, ...]] = set()
        dev_member: Optional[tarfile.TarInfo] = None

        for m in members:
            parts = _canonicalize_tar_member_parts(m.name)
            if parts is None:
                continue
            if parts in seen_parts:
                raise RuntimeError(f"Duplicate normalized tar destination rejected: {parts!r} (raw={m.name!r})")
            seen_parts.add(parts)
            normalized_members.append((parts, m))
            if parts == ("data", "datasets", "dev.txt"):
                dev_member = m

        if dev_member is None or not dev_member.isfile():
            raise RuntimeError(f"Archive {tar_path} must contain exactly one regular data/datasets/dev.txt.")
        ef = tf.extractfile(dev_member)
        if ef is None:
            raise RuntimeError(f"Unable to read data/datasets/dev.txt from {tar_path}.")
        dev_tids = sorted(ln.strip() for ln in ef.read().decode("utf-8").splitlines() if ln.strip())
        if len(dev_tids) != len(set(dev_tids)):
            raise RuntimeError("Duplicate task IDs detected in archive data/datasets/dev.txt.")
        dev_sha = hashlib.sha256(json.dumps(dev_tids, separators=(",", ":")).encode("utf-8")).hexdigest()
        if expected_dev_task_ids_sha256 is not None and dev_sha != expected_dev_task_ids_sha256:
            raise RuntimeError(
                f"Archive data/datasets/dev.txt task-ID SHA-256 mismatch BEFORE extraction: "
                f"got {dev_sha}, expected {expected_dev_task_ids_sha256}."
            )
        allow_tids = frozenset(dev_tids)

        extracted_files = 0
        skipped_denied = 0
        extracted_file_hashes: List[Tuple[Tuple[str, ...], str]] = []
        extracted_dirs: List[Tuple[str, ...]] = []
        for parts, m in normalized_members:
            # DEFAULT-DENY allowlist on the EXACT canonical `parts` tuple!
            allowed = False
            if parts == ("data",):
                allowed = True
            elif len(parts) == 2 and parts[0] == "data":
                if parts[1] in allowed_shared_subtrees or parts[1] in ("datasets", "tasks") or parts[1] in allowed_top_files:
                    allowed = True
            elif len(parts) >= 3 and parts[0] == "data":
                if parts[1] in allowed_shared_subtrees:
                    allowed = True
                elif parts == ("data", "datasets", "dev.txt"):
                    allowed = True
                elif parts[1] == "tasks" and parts[2] in allow_tids:
                    allowed = True

            if not allowed:
                skipped_denied += 1
                continue
            if not (m.isdir() or m.isfile()):
                raise RuntimeError(f"Non-regular/non-directory allowlisted tar member rejected: {m.name!r}")

            target_path = (dest / pathlib.Path(*parts)).resolve()
            if dest not in target_path.parents and target_path != dest:
                raise RuntimeError(f"Tar extraction escape rejected: {m.name!r}")
            if m.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                extracted_dirs.append(parts)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(m)
                if src_fh is None:
                    raise RuntimeError(f"Failed to read regular tar member: {m.name!r}")
                # OS-level exclusive creation: silent overwrite is impossible!
                try:
                    fd = os.open(str(target_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                except OSError as oexc:
                    if oexc.errno == errno.EEXIST:
                        raise RuntimeError(f"Refusing to overwrite existing destination: {target_path}") from oexc
                    raise
                file_hasher = hashlib.sha256()
                with os.fdopen(fd, "wb") as out_fh:
                    while True:
                        chunk = src_fh.read(1 << 20)
                        if not chunk:
                            break
                        file_hasher.update(chunk)
                        out_fh.write(chunk)
                extracted_file_hashes.append((parts, file_hasher.hexdigest()))
                extracted_files += 1

    # Post-extraction invariant: verify top-level layout, dataset manifest CONTENT hash, and exact dev task dirs!
    data_top = sorted(p.name for p in (dest / "data").iterdir())
    if not set(data_top) <= (allowed_shared_subtrees | {"datasets", "tasks"} | allowed_top_files):
        raise RuntimeError(f"Default-deny extraction violated under data/: {data_top}")
    datasets_dir = dest / "data" / "datasets"
    dataset_files = sorted(p.name for p in datasets_dir.iterdir()) if datasets_dir.is_dir() else []
    if dataset_files != ["dev.txt"]:
        raise RuntimeError(f"Dev-only extraction invariant violated in data/datasets/: {dataset_files}")
    disk_tids = sorted(
        ln.strip() for ln in (datasets_dir / "dev.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    )
    disk_sha = hashlib.sha256(json.dumps(disk_tids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if disk_sha != dev_sha:
        raise RuntimeError(f"Post-extraction data/datasets/dev.txt SHA-256 mismatch: {disk_sha} != {dev_sha}")
    tasks_dir = dest / "data" / "tasks"
    materialized_tasks = sorted(p.name for p in tasks_dir.iterdir()) if tasks_dir.is_dir() else []
    if set(materialized_tasks) != set(allow_tids):
        raise RuntimeError(
            f"Dev-only extraction invariant violated in data/tasks/: "
            f"materialized={len(materialized_tasks)}, expected={len(allow_tids)}."
        )
    extracted_content_sha256 = compute_extracted_dev_content_sha256(dest)
    if (
        expected_extracted_content_sha256 is not None
        and extracted_content_sha256 != expected_extracted_content_sha256
    ):
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(
            f"Extracted dev fixture content SHA-256 mismatch: got {extracted_content_sha256}, "
            f"expected {expected_extracted_content_sha256}."
        )
    return {
        "dev_only_allowlisted_extraction": True,
        "default_deny_policy": True,
        "dev_task_count": len(dev_tids),
        "dev_task_ids_sha256": disk_sha,
        "extracted_content_sha256": extracted_content_sha256,
        "extracted_files": extracted_files,
        "skipped_non_dev_members": skipped_denied,
        "materialized_data_top_entries": data_top,
        "materialized_dataset_files": dataset_files,
    }


def prepare_verified_dev_appworld_dir(
    aw_tar: pathlib.Path,
    local_aw: pathlib.Path,
    *,
    expected_dev_task_ids_sha256: str,
    expected_extracted_content_sha256: str,
    expected_ranked_families_sha256: str,
) -> Tuple[Dict[str, Any], str]:
    """
    Pre-SGLang default-deny dev-only extraction enforcing exact pinned task-IDs,
    full extracted fixture-byte content SHA-256, AND ranked family manifest SHA-256
    before server startup (fixes S2-R11 P0-3).
    """
    tar_extract_info = extract_dev_only_appworld_tar(
        aw_tar,
        local_aw,
        expected_dev_task_ids_sha256=expected_dev_task_ids_sha256,
        expected_extracted_content_sha256=expected_extracted_content_sha256,
    )
    dev_tids_disk = sorted(
        ln.strip()
        for ln in (local_aw / "data" / "datasets" / "dev.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    )
    fams_disk = sorted({t.rsplit("_", 1)[0] for t in dev_tids_disk})
    ranked_fams_disk = list(rank_path_d_families(fams_disk))
    ranked_sha_disk = hashlib.sha256(
        json.dumps(ranked_fams_disk, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if ranked_sha_disk != expected_ranked_families_sha256:
        shutil.rmtree(local_aw, ignore_errors=True)
        raise RuntimeError(
            f"Pre-SGLang 19-family ranked manifest mismatch: got {ranked_sha_disk}, "
            f"expected {expected_ranked_families_sha256}."
        )
    return tar_extract_info, ranked_sha_disk


def load_real_appworld_tasks(
    appworld_root: pathlib.Path,
    split: str = "dev",
    *,
    phase2_auth: Optional[Phase2ReleaseAuthorization] = None,
    family_limit: Optional[int] = None,
    selected_families: Optional[Sequence[str]] = None,
    expected_task_ids_sha256: Optional[str] = None,
    pinned_task_ids: Optional[Sequence[str]] = None,
) -> Tuple[TaskDescriptor, ...]:
    from gateaudit.appworld_pool import OFFICIAL_SPLIT_COUNTS

    if type(split) is not str or split not in OFFICIAL_SPLIT_COUNTS:
        raise ValueError(
            f"Unknown AppWorld split (value redacted); expected one of {sorted(OFFICIAL_SPLIT_COUNTS)}."
        )
    if split == "test_challenge":
        raise ProtectedSplitComplianceError("test_challenge is explicitly deferred and cannot be loaded.")
    if split in PROTECTED_SPLITS:
        try:
            if type(phase2_auth) is not Phase2ReleaseAuthorization:
                raise ProtectedSplitComplianceError("missing_auth")
            _revalidate_exact_dataclass(phase2_auth, Phase2ReleaseAuthorization)
            if phase2_auth.approved_split != split or phase2_auth.phase1_dev_gate_passed is not True:
                raise ProtectedSplitComplianceError("split_not_authorized")
        except BaseException:
            raise ProtectedSplitComplianceError(
                "Protected split authorization failed (details redacted)."
            ) from None
    is_protected = split in PROTECTED_SPLITS
    try:
        if family_limit is not None and selected_families is not None:
            raise ValueError("Specify at most one of family_limit and selected_families.")
        root = pathlib.Path(appworld_root).resolve()
        if not (root / "data").is_dir():
            raise FileNotFoundError(f"AppWorld data/ directory not found under {root}.")
        os.environ["APPWORLD_ROOT"] = str(root)
        from appworld import load_task_ids  # type: ignore
        from appworld.task import Task  # type: ignore

        task_ids = list(load_task_ids(split))
        sorted_tids = sorted(task_ids)
        # Verify exact split counts & cryptographic task-ID manifest BEFORE opening ANY task directory!
        if len(set(sorted_tids)) != len(sorted_tids):
            raise ValueError(f"Duplicate task_id detected in AppWorld split {split!r}.")
        if expected_task_ids_sha256 is not None:
            actual_tid_sha = hashlib.sha256(
                json.dumps(sorted_tids, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if actual_tid_sha != expected_task_ids_sha256:
                raise ValueError(
                    f"AppWorld split {split!r} task-ID manifest SHA-256 mismatch BEFORE loading tasks: "
                    f"got {actual_tid_sha}, expected {expected_task_ids_sha256}."
                )
        if pinned_task_ids is not None:
            if set(sorted_tids) != set(pinned_task_ids):
                raise ValueError(f"AppWorld split {split!r} task IDs do not match pinned_task_ids BEFORE loading tasks.")

        by_family: Dict[str, List[Tuple[int, str]]] = {}
        for tid in task_ids:
            if "_" not in tid:
                raise ValueError(f"Unexpected AppWorld task_id format without family separator: {tid!r}")
            fam, var_s = tid.rsplit("_", 1)
            var_idx = int(var_s)
            by_family.setdefault(fam, []).append((var_idx, tid))

        if family_limit is None and selected_families is None:
            from gateaudit.appworld_pool import OFFICIAL_SPLIT_COUNTS

            exp_t, exp_f = OFFICIAL_SPLIT_COUNTS[split]
            if len(sorted_tids) != exp_t or len(by_family) != exp_f:
                raise ValueError(
                    f"Split {split!r} pre-load counts ({len(sorted_tids)} tasks, {len(by_family)} families) "
                    f"do not match official AppWorld counts ({exp_t}, {exp_f})."
                )

        if selected_families is not None:
            fam_list = [str(f) for f in selected_families]
            if len(set(fam_list)) != len(fam_list):
                raise ValueError("selected_families must not contain duplicates.")
            missing = [f for f in fam_list if f not in by_family]
            if missing:
                raise ValueError(f"selected_families not found in split {split!r}: {missing}")
            selected_fams = fam_list
        else:
            selected_fams = sorted(by_family.keys())
            if family_limit is not None:
                if type(family_limit) is not int or family_limit < 1:
                    raise ValueError(f"family_limit must be positive strict int, got {family_limit!r}.")
                selected_fams = selected_fams[:family_limit]

        descriptors: List[TaskDescriptor] = []
        for fam in selected_fams:
            members = sorted(by_family[fam], key=lambda p: p[0])
            for var_idx, tid in members:
                t_obj = Task.load(task_id=tid, load_ground_truth=False)
                sup = dict(t_obj.supervisor) if hasattr(t_obj, "supervisor") else {}
                dt = str(getattr(t_obj, "datetime", ""))
                apps = list(getattr(t_obj, "allowed_apps", ()))
                formatted = format_appworld_task_instruction(t_obj.instruction, sup, dt, apps)
                descriptors.append(
                    TaskDescriptor(
                        task_id=tid,
                        family_id=fam,
                        split=split,
                        variant_index=var_idx,
                        instruction=formatted,
                    )
                )
        out = tuple(descriptors)
        if family_limit is None and selected_families is None:
            verify_split_counts(split, out, pinned_task_ids=(pinned_task_ids if pinned_task_ids is not None else sorted_tids))
        return out
    except BaseException:
        if is_protected:
            raise RuntimeError("Protected split task loading failed (details redacted).") from None
        raise


@dataclass(frozen=True)
class RequestTelemetryRecord:
    t_start_s: float
    t_end_s: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    finish_reason: str
    total_retractions: int
    arm_tag: str = ""
    task_id: str = ""
    branch_name: str = ""
    request_kind: str = "main"


@dataclass(frozen=True)
class SGLangTelemetrySnapshot:
    total_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    total_wall_ms: float
    truncated_thinking_calls: int
    length_truncated_calls: int
    total_retractions: int


def _extract_admissible_finish_reason(meta: Mapping[str, Any]) -> str:
    """Strictly validate SGLang finish_reason; fail closed on missing or non-admissible reasons (e.g. 'abort')."""
    if "finish_reason" not in meta or meta["finish_reason"] is None:
        raise ValueError("SGLang /generate meta_info omitted required finish_reason.")
    fr = meta["finish_reason"]
    if isinstance(fr, Mapping):
        t = fr.get("type")
        if type(t) is not str or not t:
            raise ValueError(f"SGLang /generate meta_info.finish_reason.type missing/invalid: {fr!r}")
        reason = t.lower()
    elif type(fr) is str and fr:
        reason = fr.lower()
    else:
        raise ValueError(f"SGLang /generate meta_info.finish_reason invalid: {fr!r}")
    if reason not in ADMISSIBLE_FINISH_REASONS:
        raise RuntimeError(
            f"SGLang /generate returned inadmissible finish_reason={reason!r} "
            f"(allowed: {sorted(ADMISSIBLE_FINISH_REASONS)}); refusing to treat aborted/failed output as agent_done."
        )
    return reason


def _parse_json_strict_no_duplicates(raw: str, endpoint: str) -> Any:
    """Parse JSON rejecting ANY duplicate object key at ANY nesting level (fixes S2-R8 P0-3)."""
    def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise RuntimeError(f"SGLang {endpoint} returned duplicate JSON key {k!r}.")
            obj[k] = v
        return obj

    return json.loads(raw, object_pairs_hook=_reject_dup_keys)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler rejecting all HTTP 3xx responses (fixes S2-R7 P0-5)."""

    def _reject(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> Any:
        loc = headers.get("Location") if headers is not None else None
        raise RuntimeError(
            f"SGLang POST {req.full_url} returned disallowed HTTP redirect {code} (Location={loc!r})."
        )

    http_error_301 = _reject
    http_error_302 = _reject
    http_error_303 = _reject
    http_error_307 = _reject
    http_error_308 = _reject

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise RuntimeError(
            f"SGLang POST {req.full_url} returned disallowed HTTP redirect {code} -> {newurl!r}."
        )


@dataclass
class _ArmIntervalBuffer:
    records: List[RequestTelemetryRecord]
    inflight: int = 0


class SGLangHTTPClient:
    """
    Thread-safe live HTTP client for SGLang `/generate` and `/flush_cache` implementing
    GateAudit's `DeterministicLLMClient` protocol with FAIL-CLOSED raw token-ID, metadata,
    finish-reason, and flush verification.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:30000",
        *,
        tokenizer: Optional[ChatTemplateTokenizer] = None,
        vocab_size: Optional[int] = None,
        request_timeout_s: float = 180.0,
        action_extractor: Callable[[str], Optional[str]] = extract_python_action,
        admin_api_key: Optional[str] = None,
        record_request_intervals: bool = False,
    ) -> None:
        if type(base_url) is not str or not base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must be http(s) URL, got {base_url!r}.")
        self.base_url = base_url.rstrip("/")
        self._tokenizer = tokenizer
        raw_vocab = vocab_size if vocab_size is not None else getattr(tokenizer, "vocab_size", None)
        if raw_vocab is not None:
            if type(raw_vocab) is not int or raw_vocab < 1:
                raise ValueError(f"vocab_size must be positive strict int, got {raw_vocab!r}.")
        self._vocab_size: Optional[int] = raw_vocab
        self._request_timeout_s = float(request_timeout_s)
        self._action_extractor = action_extractor
        self._admin_api_key = admin_api_key
        self._record_intervals = bool(record_request_intervals)
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._dispatched_calls = 0
        self._total_calls = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cached_tokens = 0
        self._total_wall_ms = 0.0
        self._truncated_thinking_calls = 0
        self._length_truncated_calls = 0
        self._total_retractions = 0
        self._arm_buf: _ArmIntervalBuffer = _ArmIntervalBuffer(records=[])

    def reset_telemetry(self) -> None:
        with self._lock:
            self._dispatched_calls = 0
            self._total_calls = 0
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._total_cached_tokens = 0
            self._total_wall_ms = 0.0
            self._truncated_thinking_calls = 0
            self._length_truncated_calls = 0
            self._total_retractions = 0
            self._arm_buf = _ArmIntervalBuffer(records=[])

    def set_record_request_intervals(self, enabled: bool) -> None:
        with self._lock:
            new_en = bool(enabled)
            if new_en and not self._record_intervals:
                # Starting a fresh recording session detaches any previous arm's buffer so late zombies
                # from an earlier failed arm can never pollute the new arm's interval reconciliation.
                self._arm_buf = _ArmIntervalBuffer(records=[])
            self._record_intervals = new_en

    def pop_request_intervals(self) -> Tuple[RequestTelemetryRecord, ...]:
        with self._lock:
            # Drain accumulated records while retaining the current arm's buffer reference so late-settling
            # in-flight requests from this arm are still visible on subsequent drain calls.
            out = tuple(self._arm_buf.records)
            self._arm_buf.records.clear()
            return out

    def telemetry_snapshot(self) -> SGLangTelemetrySnapshot:
        with self._lock:
            return SGLangTelemetrySnapshot(
                total_calls=self._total_calls,
                total_prompt_tokens=self._total_prompt_tokens,
                total_completion_tokens=self._total_completion_tokens,
                total_cached_tokens=self._total_cached_tokens,
                total_wall_ms=self._total_wall_ms,
                truncated_thinking_calls=self._truncated_thinking_calls,
                length_truncated_calls=self._length_truncated_calls,
                total_retractions=self._total_retractions,
            )

    def clear_cancel(self) -> None:
        with self._lock:
            self._cancelled.clear()

    def cancel_active(self) -> None:
        with self._lock:
            self._cancelled.set()

    def _post_raw(
        self,
        path: str,
        payload: Mapping[str, Any],
        timeout_s: Optional[float] = None,
        *,
        expected_status: Optional[int] = None,
        allow_redirects: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_dispatch: Optional[Callable[[], None]] = None,
        deadline_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
            raise RuntimeError(f"SGLang POST {path} cancelled before transport dispatch.")
        if deadline_check is not None and deadline_check():
            raise RuntimeError(f"SGLang POST {path} turn deadline expired before transport dispatch.")
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._admin_api_key:
            headers["Authorization"] = f"Bearer {self._admin_api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(_NoRedirectHandler()) if not allow_redirects else None
        open_fn = opener.open if opener is not None else urllib.request.urlopen
        if on_dispatch is not None:
            on_dispatch()
        else:
            with self._lock:
                if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    raise RuntimeError(f"SGLang POST {path} cancelled before transport dispatch.")
                if deadline_check is not None and deadline_check():
                    raise RuntimeError(f"SGLang POST {path} turn deadline expired before transport dispatch.")
        with open_fn(req, timeout=timeout_s or self._request_timeout_s) as resp:
            if not allow_redirects and resp.geturl() != url:
                raise RuntimeError(
                    f"SGLang POST {path} followed disallowed redirect to {resp.geturl()!r}."
                )
            if expected_status is not None:
                if resp.status != expected_status:
                    raise RuntimeError(
                        f"SGLang POST {path} returned HTTP {resp.status} (expected exact HTTP {expected_status})."
                    )
            elif not (200 <= resp.status < 300):
                raise RuntimeError(f"SGLang POST {path} returned HTTP {resp.status}.")
            return resp.read().decode("utf-8")

    def _post_json(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout_s: Optional[float] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_dispatch: Optional[Callable[[], None]] = None,
        deadline_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        raw = self._post_raw(
            path,
            payload,
            timeout_s=timeout_s,
            expected_status=200,
            allow_redirects=False,
            cancel_event=cancel_event,
            on_dispatch=on_dispatch,
            deadline_check=deadline_check,
        )
        if not raw.strip():
            raise ValueError(f"SGLang POST {path} returned empty JSON body.")
        parsed = _parse_json_strict_no_duplicates(raw, path)
        if not isinstance(parsed, dict):
            raise ValueError(f"SGLang POST {path} returned non-object JSON payload: {type(parsed).__name__}.")
        return parsed

    def health_check(self, timeout_s: float = 5.0) -> bool:
        for path in ("/health", "/health_generate", "/get_model_info"):
            try:
                req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except Exception:
                continue
        return False

    def flush_cache(self, timeout_s: float = 15.0, *, strict: bool = True) -> bool:
        """
        Flush SGLang RadixAttention KV cache via `POST /flush_cache` using an ALLOWLIST-ONLY
        response validator (fixes S2-R3 P0-7 + SGLang 0.5.10.post1 live text payload). Accepts ONLY
        SGLang's documented HTTP 200 success payloads:
          - empty body `""`
          - plain text strictly matching `cache flushed.`, `ok`, or SGLang 0.5.10.post1's exact
            two-line confirmation (`Cache flushed.\\nPlease check backend logs for more details.
            (When there are running or waiting requests, the operation will not be performed.)`),
            case-insensitive
          - JSON `true` (rejects `false`, `null`, numbers, lists, arbitrary strings)
          - JSON dict containing NO error/failure keys AND explicit positive status
            (`flushed=True`, `success=True`, `ok=True`, or `status in {"ok","success","flushed"}`),
            with ZERO contradicting negative boolean/status fields.
        """
        _ALLOWED_FLUSH_TEXT_RE = re.compile(
            r"(?i)(?:"
            r"cache\s+flushed\.?"
            r"|ok"
            r"|cache\s+flushed\.\s+please\s+check\s+backend\s+logs\s+for\s+more\s+details\.\s*"
            r"\(when\s+there\s+are\s+running\s+or\s+waiting\s+requests,\s*the\s+operation\s+will\s+not\s+be\s+performed\.\)"
            r")"
        )
        _ALLOWED_FLUSH_MSG_RE = re.compile(
            r"(?i)(?:"
            r"cache\s+flushed\.?"
            r"|ok"
            r"|success"
            r"|cache\s+flushed\.\s+please\s+check\s+backend\s+logs\s+for\s+more\s+details\.\s*"
            r"\(when\s+there\s+are\s+running\s+or\s+waiting\s+requests,\s*the\s+operation\s+will\s+not\s+be\s+performed\.\)"
            r")"
        )

        def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            obj: Dict[str, Any] = {}
            for k, v in pairs:
                if k in obj:
                    raise RuntimeError(f"SGLang /flush_cache returned duplicate JSON key {k!r}.")
                obj[k] = v
            return obj

        try:
            raw = self._post_raw("/flush_cache", {}, timeout_s=timeout_s, expected_status=200, allow_redirects=False)
            stripped = raw.strip()
            if not stripped:
                return True
            try:
                parsed = json.loads(stripped, object_pairs_hook=_reject_duplicate_json_keys)
            except json.JSONDecodeError:
                if _ALLOWED_FLUSH_TEXT_RE.fullmatch(stripped):
                    return True
                raise RuntimeError(f"SGLang /flush_cache returned unrecognized text payload: {raw!r}")

            if type(parsed) is bool:
                if parsed is True:
                    return True
                raise RuntimeError("SGLang /flush_cache returned JSON boolean false.")
            if type(parsed) is str:
                if _ALLOWED_FLUSH_TEXT_RE.fullmatch(parsed.strip()):
                    return True
                raise RuntimeError(f"SGLang /flush_cache returned unrecognized JSON string: {parsed!r}")
            if isinstance(parsed, dict):
                allowed_keys = {"flushed", "success", "ok", "status", "message"}
                extra_keys = set(parsed.keys()) - allowed_keys
                if not parsed or extra_keys:
                    raise RuntimeError(
                        f"SGLang /flush_cache returned unexpected or empty dict keys {sorted(parsed.keys())}: {parsed}"
                    )
                positive_confirmed = False
                for bool_key in ("flushed", "success", "ok"):
                    if bool_key in parsed:
                        if parsed[bool_key] is not True:
                            raise RuntimeError(
                                f"SGLang /flush_cache returned {bool_key}={parsed[bool_key]!r}: {parsed}"
                            )
                        positive_confirmed = True
                if "status" in parsed:
                    st = parsed["status"]
                    if type(st) is not str or st.strip().lower() not in ("ok", "success", "flushed"):
                        raise RuntimeError(f"SGLang /flush_cache returned non-success status={st!r}: {parsed}")
                    positive_confirmed = True
                if "message" in parsed:
                    msg = parsed["message"]
                    if type(msg) is not str or not _ALLOWED_FLUSH_MSG_RE.fullmatch(msg.strip()):
                        raise RuntimeError(f"SGLang /flush_cache returned non-success message={msg!r}: {parsed}")
                if not positive_confirmed:
                    raise RuntimeError(f"SGLang /flush_cache returned unconfirmed dict payload: {parsed}")
                return True
            raise RuntimeError(f"SGLang /flush_cache returned unsupported JSON payload type: {parsed!r}")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"SGLang /flush_cache failed: {exc}") from exc
            return False

    def verify_flush_with_sentinel(
        self, tokenizer: ChatTemplateTokenizer, *, decode_seed: int = 42
    ) -> Dict[str, Any]:
        """
        End-to-end observable verification that `/flush_cache` actually evicts RadixAttention KV:
          1. Flush cache (strict)
          2. Disjoint sentinel prompt (cold) -> assert cached_tokens == 0
          3. Identical sentinel prompt (warm) -> assert cached_tokens > 0
          4. Flush cache (strict)
          5. Identical sentinel prompt (post_flush) -> assert cached_tokens == 0
          6. Final flush cache (strict, allowlist-validated) so no sentinel KV remains before real workloads.
        Note: Temporarily disables interval recording during sentinel calls so sentinel probes
        never pollute cohort request-interval ledgers.
        """
        sentinel_msgs = [
            (
                "system",
                "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1: "
                "This prompt is exclusively for verifying KV cache eviction and shares no benchmark prefix. "
                + ("SENTINEL_PAGE_ALIGN_BLOCK_ALPHA_BRAVO_CHARLIE_DELTA_ECHO_FOXTROT_GOLF_HOTEL " * 16),
            ),
            ("user", "Reply with the single word READY and nothing else."),
        ]
        _, s_ids = tokenizer.render_and_tokenize(sentinel_msgs, enable_thinking=False)
        with self._lock:
            prev_rec = self._record_intervals
            self._record_intervals = False
        final_flush_ok = False
        try:
            self.flush_cache(strict=True)
            _, p_cold, c_cold, k_cold, _, _ = self.generate_raw_from_token_ids(
                s_ids, max_generation_tokens=4, temperature=0.0, top_p=1.0, decode_seed=decode_seed,
                request_kind="sentinel",
            )
            _, p_warm, c_warm, k_warm, _, _ = self.generate_raw_from_token_ids(
                s_ids, max_generation_tokens=4, temperature=0.0, top_p=1.0, decode_seed=decode_seed,
                request_kind="sentinel",
            )
            self.flush_cache(strict=True)
            _, p_post, c_post, k_post, _, _ = self.generate_raw_from_token_ids(
                s_ids, max_generation_tokens=4, temperature=0.0, top_p=1.0, decode_seed=decode_seed,
                request_kind="sentinel",
            )
            final_flush_ok = bool(self.flush_cache(strict=True))
            if not final_flush_ok:
                raise RuntimeError("Final post-sentinel /flush_cache did not return True.")
        finally:
            with self._lock:
                self._record_intervals = prev_rec

        ok = (k_cold == 0) and (k_warm > 0) and (k_post == 0) and final_flush_ok
        proof = {
            "sentinel_prompt_tokens": len(s_ids),
            "cold_prompt_tokens": p_cold,
            "cold_cached_tokens": k_cold,
            "cold_comp_tokens": c_cold,
            "warm_prompt_tokens": p_warm,
            "warm_cached_tokens": k_warm,
            "warm_comp_tokens": c_warm,
            "post_flush_prompt_tokens": p_post,
            "post_flush_cached_tokens": k_post,
            "post_flush_comp_tokens": c_post,
            "final_flush_ok": final_flush_ok,
            "verified_eviction": ok,
        }
        if not ok:
            raise RuntimeError(f"Verified flush sentinel FAILED: {json.dumps(proof)}")
        return proof

    def generate_raw_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        *,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
        cancel_event: Optional[threading.Event] = None,
        deadline_check: Optional[Callable[[], bool]] = None,
        arm_tag: str = "",
        task_id: str = "",
        branch_name: str = "",
        request_kind: str = "main",
    ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
        """
        FAIL-CLOSED `/generate` call returning `(text, prompt_toks, comp_toks, cached_toks, output_ids, wall_ms)`.
        Requires authoritative raw `output_ids` AND explicit `meta_info.{prompt_tokens, completion_tokens,
        cached_tokens, finish_reason}` matching exact bounds and admissible finish reasons.
        """
        if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
            raise RuntimeError("SGLangHTTPClient request cancelled before dispatch.")
        if deadline_check is not None and deadline_check():
            raise RuntimeError("SGLangHTTPClient request turn deadline expired before dispatch.")
        validated_in = _validate_token_ids(token_ids, "input_ids")
        if self._vocab_size is not None:
            for idx_in, tid_in in enumerate(validated_in):
                if tid_in >= self._vocab_size:
                    raise ValueError(
                        f"input_ids[{idx_in}]={tid_in} exceeds pinned vocabulary bound [0, {self._vocab_size})."
                    )
        if type(max_generation_tokens) is not int or max_generation_tokens < 1:
            raise ValueError(f"max_generation_tokens must be positive strict int, got {max_generation_tokens!r}.")
        sampling_params: Dict[str, Any] = {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_new_tokens": int(max_generation_tokens),
            "sampling_seed": int(decode_seed),
        }
        payload: Dict[str, Any] = {
            "input_ids": list(validated_in),
            "sampling_params": sampling_params,
            "return_logprob": False,
        }
        t0 = time.perf_counter()
        dispatched = False
        recorded = False
        abort_reason = "dispatched_error"
        target_buf: Optional[_ArmIntervalBuffer] = None

        def _mark_dispatched() -> None:
            nonlocal dispatched, t0, target_buf
            with self._lock:
                if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    raise RuntimeError("SGLang POST /generate cancelled before transport dispatch.")
                if deadline_check is not None and deadline_check():
                    raise RuntimeError("SGLang POST /generate turn deadline expired before transport dispatch.")
                t0 = time.perf_counter()
                self._dispatched_calls += 1
                if self._record_intervals:
                    target_buf = self._arm_buf
                    target_buf.inflight += 1
                dispatched = True

        try:
            if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
                raise RuntimeError("SGLangHTTPClient request cancelled before dispatch.")
            if deadline_check is not None and deadline_check():
                raise RuntimeError("SGLangHTTPClient request turn deadline expired before dispatch.")
            data = self._post_json(
                "/generate",
                payload,
                cancel_event=cancel_event,
                on_dispatch=_mark_dispatched,
                deadline_check=deadline_check,
            )
            t1 = time.perf_counter()
            wall_ms = max(0.0, (t1 - t0) * 1000.0)
            if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
                abort_reason = "cancelled_after_dispatch"
                raise RuntimeError("SGLangHTTPClient request cancelled during generation.")
            if deadline_check is not None and deadline_check():
                abort_reason = "cancelled_after_dispatch"
                raise RuntimeError("SGLangHTTPClient request turn deadline expired during generation.")

            text = data.get("text")
            if type(text) is not str:
                raise ValueError(f"SGLang /generate returned missing/non-str text: {type(text).__name__}")
            meta = data.get("meta_info")
            if not isinstance(meta, dict):
                raise ValueError("SGLang /generate meta_info must be a dict.")

            # 1. Test key PRESENCE separately from value so explicit JSON `null` at either location is strictly
            #    rejected; if BOTH keys are present, validate BOTH and require identical token sequences (fixes S2-R14 P0-5)!
            has_top_out = "output_ids" in data
            has_meta_out = "output_ids" in meta
            if not has_top_out and not has_meta_out:
                raise ValueError(
                    "SGLang /generate omitted raw output_ids; fallback re-tokenization is strictly forbidden."
                )
            if has_top_out and type(data["output_ids"]) is not list:
                raise ValueError(
                    f"SGLang /generate top-level output_ids must be a list of nonnegative ints, "
                    f"got {type(data['output_ids']).__name__}."
                )
            if has_meta_out and type(meta["output_ids"]) is not list:
                raise ValueError(
                    f"SGLang /generate meta_info.output_ids must be a list of nonnegative ints, "
                    f"got {type(meta['output_ids']).__name__}."
                )
            validated_top = _validate_token_ids(data["output_ids"], "sglang_output_ids") if has_top_out else None
            validated_meta = _validate_token_ids(meta["output_ids"], "sglang_meta_output_ids") if has_meta_out else None
            if validated_top is not None and validated_meta is not None and validated_top != validated_meta:
                raise ValueError(
                    "SGLang /generate returned contradictory top-level output_ids vs meta_info.output_ids."
                )
            out_ids = validated_top if validated_top is not None else validated_meta
            assert out_ids is not None
            if len(out_ids) < 1 or len(out_ids) > max_generation_tokens:
                raise ValueError(
                    f"SGLang raw output_ids length={len(out_ids)} outside allowed [1, {max_generation_tokens}]."
                )
            if self._vocab_size is not None:
                for idx_out, tid_out in enumerate(out_ids):
                    if tid_out >= self._vocab_size:
                        raise ValueError(
                            f"sglang_output_ids[{idx_out}]={tid_out} out of vocabulary bounds [0, {self._vocab_size})."
                        )

            # 2. Require explicit meta_info measurement fields matching EXACT submitted input_ids length!
            if "completion_tokens" not in meta:
                raise ValueError("SGLang /generate meta_info omitted required completion_tokens.")
            raw_comp = meta["completion_tokens"]
            if type(raw_comp) is not int or raw_comp != len(out_ids):
                raise ValueError(
                    f"SGLang meta_info.completion_tokens={raw_comp!r} != len(raw output_ids)={len(out_ids)}."
                )
            comp_tokens = len(out_ids)

            if "prompt_tokens" not in meta:
                raise ValueError("SGLang /generate meta_info omitted required prompt_tokens.")
            raw_prompt = meta["prompt_tokens"]
            if type(raw_prompt) is not int or raw_prompt != len(validated_in):
                raise ValueError(
                    f"SGLang meta_info.prompt_tokens={raw_prompt!r} != submitted len(input_ids)={len(validated_in)}."
                )
            prompt_tokens = raw_prompt

            if "cached_tokens" not in meta:
                raise ValueError("SGLang /generate meta_info omitted required cached_tokens.")
            raw_cached = meta["cached_tokens"]
            if type(raw_cached) is not int or raw_cached < 0 or raw_cached > prompt_tokens:
                raise ValueError(
                    f"SGLang meta_info.cached_tokens={raw_cached!r} outside valid [0, {prompt_tokens}]."
                )
            cached_tokens = raw_cached

            # 3. Require admissible finish_reason in {"stop", "length"}
            finish_reason = _extract_admissible_finish_reason(meta)
            raw_retr = meta.get("total_retractions", 0)
            if type(raw_retr) is not int or raw_retr < 0:
                raise ValueError(f"SGLang meta_info.total_retractions must be nonnegative int, got {raw_retr!r}.")
            retractions = raw_retr

            _, truncated_think = strip_thinking_prefix(text)
            is_length_trunc = finish_reason == "length"
            with self._lock:
                self._total_calls += 1
                self._total_prompt_tokens += prompt_tokens
                self._total_completion_tokens += comp_tokens
                self._total_cached_tokens += cached_tokens
                self._total_wall_ms += wall_ms
                self._total_retractions += retractions
                if truncated_think:
                    self._truncated_thinking_calls += 1
                if is_length_trunc:
                    self._length_truncated_calls += 1
                if target_buf is not None:
                    target_buf.records.append(
                        RequestTelemetryRecord(
                            t_start_s=t0,
                            t_end_s=t1,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=comp_tokens,
                            cached_tokens=cached_tokens,
                            finish_reason=finish_reason,
                            total_retractions=retractions,
                            arm_tag=arm_tag,
                            task_id=task_id,
                            branch_name=branch_name,
                            request_kind=request_kind,
                        )
                    )
                    target_buf.inflight = max(0, target_buf.inflight - 1)
            recorded = True
            return text, prompt_tokens, comp_tokens, cached_tokens, out_ids, wall_ms
        finally:
            if dispatched and not recorded:
                t_abort = time.perf_counter()
                eff_abort_reason = (
                    "cancelled_after_dispatch"
                    if (self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()))
                    else abort_reason
                )
                if target_buf is not None:
                    with self._lock:
                        target_buf.records.append(
                            RequestTelemetryRecord(
                                t_start_s=t0,
                                t_end_s=t_abort,
                                prompt_tokens=len(validated_in),
                                completion_tokens=0,
                                cached_tokens=0,
                                finish_reason=eff_abort_reason,
                                total_retractions=0,
                                arm_tag=arm_tag,
                                task_id=task_id,
                                branch_name=branch_name,
                                request_kind=request_kind,
                            )
                        )
                        target_buf.inflight = max(0, target_buf.inflight - 1)

    def generate_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
        cancel_event: Optional[threading.Event] = None,
        *,
        deadline_check: Optional[Callable[[], bool]] = None,
        arm_tag: str = "",
        task_id: str = "",
        branch_name: str = "",
        request_kind: str = "main",
    ) -> LLMResponse:
        text, p_toks, c_toks, cached_toks, out_ids, wall_ms = self.generate_raw_from_token_ids(
            token_ids,
            max_generation_tokens=max_generation_tokens,
            temperature=temperature,
            top_p=top_p,
            decode_seed=decode_seed,
            cancel_event=cancel_event,
            deadline_check=deadline_check,
            arm_tag=arm_tag,
            task_id=task_id,
            branch_name=branch_name,
            request_kind=request_kind,
        )
        action = self._action_extractor(text)
        return LLMResponse(
            assistant_text=text,
            action_code=action,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            kv_cached_tokens=cached_toks,
            simulated_or_wall_ms=wall_ms,
            completion_token_ids=out_ids,
        )

    def scoped_client(
        self,
        *,
        arm_tag: str = "",
        task_id: str = "",
        branch_name: str = "",
        request_kind: str = "main",
    ) -> "_ScopedSGLangClient":
        """Create a per-branch view whose `cancel_active()` never cancels sibling threads and carries request tags."""
        return _ScopedSGLangClient(
            self,
            arm_tag=arm_tag,
            task_id=task_id,
            branch_name=branch_name,
            request_kind=request_kind,
        )


class _ScopedSGLangClient:
    """
    Thread-isolated cancellation, synchronous turn-deadline guard, O(1) gate closer, and request-tagging
    wrapper around a shared `SGLangHTTPClient` (fixes S2-R20 Dimension 3).
    """

    def __init__(
        self,
        parent: SGLangHTTPClient,
        *,
        arm_tag: str = "",
        task_id: str = "",
        branch_name: str = "",
        request_kind: str = "main",
        cancel_event: Optional[threading.Event] = None,
        deadline_box: Optional[List[Optional[Tuple[float, Callable[[], float]]]]] = None,
        usage_lock: Optional[threading.Lock] = None,
        usage_state: Optional[Dict[str, int]] = None,
    ) -> None:
        self._parent = parent
        self._arm_tag = arm_tag
        self._task_id = task_id
        self._branch_name = branch_name
        self._request_kind = request_kind
        self._cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._deadline_box: List[Optional[Tuple[float, Callable[[], float]]]] = (
            deadline_box if deadline_box is not None else [None]
        )
        self._usage_lock: threading.Lock = usage_lock if usage_lock is not None else threading.Lock()
        self._usage_state: Dict[str, int] = (
            usage_state
            if usage_state is not None
            else {
                "calls_issued": 0,
                "calls_completed": 0,
                "calls_failed": 0,
                "completed_prompt_tokens": 0,
                "completed_completion_tokens": 0,
                "completed_kv_cached_tokens": 0,
            }
        )

    def with_kind(self, request_kind: str) -> "_ScopedSGLangClient":
        """Return a view sharing the EXACT same cancellation event, turn deadline, and per-scope usage accounting."""
        return _ScopedSGLangClient(
            self._parent,
            arm_tag=self._arm_tag,
            task_id=self._task_id,
            branch_name=self._branch_name,
            request_kind=request_kind,
            cancel_event=self._cancel_event,
            deadline_box=self._deadline_box,
            usage_lock=self._usage_lock,
            usage_state=self._usage_state,
        )

    def scoped_usage_snapshot(self) -> Dict[str, int]:
        """Thread-safe snapshot of known completed vs outstanding LLM usage on this worker scope (fixes S2-R33 P0-5)."""
        with self._usage_lock:
            issued = int(self._usage_state["calls_issued"])
            completed = int(self._usage_state["calls_completed"])
            failed = int(self._usage_state["calls_failed"])
            return {
                "calls_issued": issued,
                "calls_completed": completed,
                "calls_failed": failed,
                "calls_outstanding": max(0, issued - completed - failed),
                "completed_prompt_tokens": int(self._usage_state["completed_prompt_tokens"]),
                "completed_completion_tokens": int(self._usage_state["completed_completion_tokens"]),
                "completed_kv_cached_tokens": int(self._usage_state["completed_kv_cached_tokens"]),
            }

    def arm_turn_deadline(
        self, turn_deadline: float, clock: Callable[[], float], _perf_deadline: Optional[float] = None
    ) -> None:
        """Arm the synchronous per-turn monotonic deadline checked inside `_mark_dispatched` under `_parent._lock`."""
        self._deadline_box[0] = (float(turn_deadline), clock)

    def _is_deadline_expired(self) -> bool:
        dl = self._deadline_box[0]
        if dl is None:
            return False
        deadline_val, clock_fn = dl
        return bool(clock_fn() >= deadline_val)

    def close_gate(self) -> None:
        """Non-blocking O(1) dispatch gate closure invoked synchronously on the controller thread at exact deadline."""
        self._cancel_event.set()

    def cancel_active(self) -> None:
        with self._parent._lock:
            self._cancel_event.set()

    def make_timeout_callback(self) -> Callable[[], None]:
        """Return an `on_callback_timeout` hook exposing both `.close_gate` and `.arm_turn_deadline` to the pool."""

        def _on_timeout() -> None:
            self.cancel_active()

        _on_timeout.close_gate = self.close_gate  # type: ignore[attr-defined]
        _on_timeout.arm_turn_deadline = self.arm_turn_deadline  # type: ignore[attr-defined]
        return _on_timeout

    def generate_raw_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        *,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
        request_kind: Optional[str] = None,
    ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
        with self._usage_lock:
            self._usage_state["calls_issued"] += 1
        try:
            res = self._parent.generate_raw_from_token_ids(
                token_ids,
                max_generation_tokens=max_generation_tokens,
                temperature=temperature,
                top_p=top_p,
                decode_seed=decode_seed,
                cancel_event=self._cancel_event,
                deadline_check=self._is_deadline_expired,
                arm_tag=self._arm_tag,
                task_id=self._task_id,
                branch_name=self._branch_name,
                request_kind=request_kind or self._request_kind,
            )
        except BaseException:
            with self._usage_lock:
                self._usage_state["calls_failed"] += 1
            raise
        with self._usage_lock:
            self._usage_state["calls_completed"] += 1
            self._usage_state["completed_prompt_tokens"] += int(res[1])
            self._usage_state["completed_completion_tokens"] += int(res[2])
            self._usage_state["completed_kv_cached_tokens"] += int(res[3])
        return res

    def generate_from_token_ids(
        self,
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
    ) -> LLMResponse:
        with self._usage_lock:
            self._usage_state["calls_issued"] += 1
        try:
            resp = self._parent.generate_from_token_ids(
                token_ids,
                rendered_text,
                max_generation_tokens,
                temperature,
                top_p,
                decode_seed,
                cancel_event=self._cancel_event,
                deadline_check=self._is_deadline_expired,
                arm_tag=self._arm_tag,
                task_id=self._task_id,
                branch_name=self._branch_name,
                request_kind=self._request_kind,
            )
        except BaseException:
            with self._usage_lock:
                self._usage_state["calls_failed"] += 1
            raise
        with self._usage_lock:
            self._usage_state["calls_completed"] += 1
            self._usage_state["completed_prompt_tokens"] += int(resp.prompt_tokens)
            self._usage_state["completed_completion_tokens"] += int(resp.completion_tokens)
            self._usage_state["completed_kv_cached_tokens"] += int(resp.kv_cached_tokens)
        return resp


def _read_scoped_usage_snapshot(sc: Any) -> Dict[str, int]:
    """Read known completed vs outstanding LLM usage from a scoped (or mock) client."""
    if sc is not None and hasattr(sc, "scoped_usage_snapshot"):
        try:
            snap = sc.scoped_usage_snapshot()
            if isinstance(snap, Mapping):
                return {
                    "calls_issued": int(snap.get("calls_issued", 0)),
                    "calls_completed": int(snap.get("calls_completed", 0)),
                    "calls_failed": int(snap.get("calls_failed", 0)),
                    "calls_outstanding": int(snap.get("calls_outstanding", 0)),
                    "completed_prompt_tokens": int(snap.get("completed_prompt_tokens", 0)),
                    "completed_completion_tokens": int(snap.get("completed_completion_tokens", 0)),
                    "completed_kv_cached_tokens": int(snap.get("completed_kv_cached_tokens", 0)),
                }
        except Exception:
            pass
    disp = int(getattr(sc, "_dispatched_calls", 0) or 0) if sc is not None else 0
    return {
        "calls_issued": disp,
        "calls_completed": 0,
        "calls_failed": 0,
        "calls_outstanding": disp,
        "completed_prompt_tokens": 0,
        "completed_completion_tokens": 0,
        "completed_kv_cached_tokens": 0,
    }


def make_live_sglang_summarizer(
    client: Any,
    tokenizer: ChatTemplateTokenizer,
    *,
    max_summary_tokens: int = 512,
    decode_seed: int = 42,
) -> SummarizerFn:
    """Live billed C3 working-memory summarizer running on pinned Qwen3-8B (`enable_thinking=False`)."""
    sum_client = client.with_kind("summarizer") if isinstance(client, _ScopedSGLangClient) else client

    def _summarize(sys_prompt: str, task_instruction: str, turns: Tuple[Any, ...]) -> SummarizerOutput:
        t0 = time.perf_counter()
        summ_msgs = format_summarizer_messages(sys_prompt, task_instruction, turns)
        rendered_txt, raw_rendered_ids = tokenizer.render_and_tokenize(summ_msgs, enable_thinking=False)
        if type(rendered_txt) is not str:
            raise ValueError("Tokenizer render_and_tokenize must return str rendered text.")
        rendered_ids = _validate_token_ids(raw_rendered_ids, "live_summarizer_prompt_ids")
        text, p_toks, c_toks, _cached, out_ids, gen_ms = sum_client.generate_raw_from_token_ids(
            rendered_ids,
            max_generation_tokens=max_summary_tokens,
            temperature=0.0,
            top_p=1.0,
            decode_seed=decode_seed,
            request_kind="summarizer",
        )
        visible, _ = strip_thinking_prefix(text)
        summary_text = visible.strip() if visible.strip() else text.strip()
        wall_ms = max(gen_ms, (time.perf_counter() - t0) * 1000.0)
        return SummarizerOutput(
            summary_text=summary_text,
            prompt_tokens=max(p_toks, len(rendered_ids)),
            completion_tokens=c_toks,
            wall_ms=wall_ms,
            is_mock=False,
            completion_token_ids=out_ids,
        )

    return _summarize


def _unbound_branch_summarizer(_s: str, _i: str, _t: Tuple[Any, ...]) -> SummarizerOutput:
    """Fail-closed placeholder ensuring an unbound summarizer can NEVER execute on an unscoped client."""
    raise RuntimeError("Unbound branch summarizer invoked before per-branch scoped client binding.")


def kill_process_group_verified(
    proc: subprocess.Popen[Any],
    *,
    pgid: Optional[int] = None,
    grace_seconds: float = 5.0,
    verify_timeout_s: float = 5.0,
) -> bool:
    """
    Send `SIGTERM -> grace -> SIGKILL` to `proc`'s entire process group (using the `pgid`
    captured at launch — or `proc.pid` for `start_new_session=True` even if the leader already
    exited!) AND poll `os.killpg(target_pgid, 0)` until `ProcessLookupError` confirms ALL
    descendants in the process group have exited. Returns `True` ONLY when process-group
    absence is verified; returns `False` if any process in the group remains alive.
    """
    if pgid is not None:
        target_pgid = int(pgid)
    else:
        try:
            target_pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            # Leader may have exited while descendants still occupy session/pgid == proc.pid!
            target_pgid = int(proc.pid)

    def _group_alive() -> bool:
        try:
            os.killpg(target_pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    if not _group_alive():
        proc.poll()
        return True

    try:
        os.killpg(target_pgid, signal.SIGTERM)
    except ProcessLookupError:
        proc.poll()
        return True

    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        proc.poll()
        if not _group_alive():
            return True
        time.sleep(0.05)

    try:
        os.killpg(target_pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass

    v_deadline = time.monotonic() + max(0.5, verify_timeout_s)
    while time.monotonic() < v_deadline:
        proc.poll()
        if not _group_alive():
            return True
        time.sleep(0.05)
    proc.poll()
    return not _group_alive()


class ProcessGroupTeardownError(RuntimeError):
    """Raised when `WallClockWatchdog` cannot verify that a child's entire process group has exited."""


class WallClockWatchdog:
    """OS-level external process-group wall-clock watchdog with verified group-exit on ALL exits."""

    def __init__(self, max_wall_seconds: float, grace_seconds: float = 5.0) -> None:
        if type(max_wall_seconds) is bool or not isinstance(max_wall_seconds, (int, float)) or max_wall_seconds <= 0:
            raise ValueError(f"max_wall_seconds must be positive finite number, got {max_wall_seconds!r}.")
        if type(grace_seconds) is bool or not isinstance(grace_seconds, (int, float)) or grace_seconds < 0:
            raise ValueError(f"grace_seconds must be nonnegative finite number, got {grace_seconds!r}.")
        self.max_wall_seconds = float(max_wall_seconds)
        self.grace_seconds = float(grace_seconds)
        self.last_proc: Optional[subprocess.Popen[Any]] = None
        self.last_pgid: Optional[int] = None
        self.last_group_verified_dead: bool = False
        self.spawn_state: str = "not_attempted"  # "not_attempted" | "start_outcome_unknown" | "handle_published"

    def run_command(
        self,
        cmd: Sequence[str],
        *,
        env: Optional[Mapping[str, str]] = None,
        cwd: Optional[pathlib.Path] = None,
    ) -> Tuple[int, bool, float]:
        t0 = time.monotonic()
        timed_out = False
        rc: Optional[int] = None
        group_verified_dead = False
        pgid: Optional[int] = None
        self.last_proc = None
        self.last_pgid = None
        self.last_group_verified_dead = False
        # Mark `"start_outcome_unknown"` BEFORE invoking `subprocess.Popen` so if `Popen` raises
        # (e.g. `KeyboardInterrupt`) after native fork/exec before returning a handle, callers NEVER
        # mistake `last_proc is None` for verified non-start / verified death (fixes S2-R33 P0-2)!
        self.spawn_state = "start_outcome_unknown"
        proc = subprocess.Popen(
            list(cmd),
            env=dict(env) if env is not None else None,
            cwd=str(cwd) if cwd is not None else None,
            start_new_session=True,
        )
        try:
            # Enter cleanup scope IMMEDIATELY after Popen with start_new_session=True (initial pgid == proc.pid)
            # so interruption at os.getpgid or before wait() ALWAYS terminates & verifies the group (fixes S2-R28 P0-5)!
            pgid = int(proc.pid)
            self.last_proc = proc
            self.last_pgid = pgid
            self.spawn_state = "handle_published"
            try:
                pgid = int(os.getpgid(proc.pid))
                self.last_pgid = pgid
            except ProcessLookupError:
                pgid = int(proc.pid)
            try:
                rc = proc.wait(timeout=self.max_wall_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                group_verified_dead = kill_process_group_verified(proc, pgid=pgid, grace_seconds=self.grace_seconds)
                self.last_group_verified_dead = group_verified_dead
                try:
                    rc = proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = -9
        finally:
            # Always reap & verify process-group absence on normal exit, timeout, AND any BaseException!
            if not group_verified_dead:
                eff_pgid = pgid if pgid is not None else int(proc.pid)
                self.last_proc = proc
                self.last_pgid = eff_pgid
                group_verified_dead = kill_process_group_verified(proc, pgid=eff_pgid, grace_seconds=self.grace_seconds)
                self.last_group_verified_dead = group_verified_dead
        if not group_verified_dead:
            raise ProcessGroupTeardownError(
                f"WallClockWatchdog teardown FAILED: process group {pgid} still had live descendants after SIGKILL."
            )
        return int(rc if rc is not None else -1), timed_out, (time.monotonic() - t0)


def _trace_cell_digest(task_id: str, harness_name: str, trace: BranchExecutionTrace) -> str:
    payload = {
        "version": "live_cell_trace_v1",
        "task_id": task_id,
        "harness_name": harness_name,
        "status": trace.eval_result.status,
        "tgc_pass": trace.eval_result.tgc_pass,
        "digest": trace.eval_result.digest,
        "digest_kind": trace.eval_result.digest_kind,
        "terminal_reason": trace.terminal_reason,
        "prompt_token_hashes": list(trace.prompt_token_hashes),
        "completion_token_hashes": list(trace.completion_token_hashes),
        "actions": list(trace.actions),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _serialize_compaction_events(events: Sequence[Any]) -> List[Dict[str, Any]]:
    """Serialize frozen `CompactionEvent` records into JSON-safe dictionaries."""
    out: List[Dict[str, Any]] = []
    for ev in events:
        out.append({
            "event_id": str(ev.event_id),
            "step_index": int(ev.step_index),
            "compacted_turn_indices": [int(x) for x in ev.compacted_turn_indices],
            "prompt_tokens": int(ev.prompt_tokens),
            "completion_tokens": int(ev.completion_tokens),
            "wall_ms": float(ev.wall_ms),
            "is_mock": bool(ev.is_mock),
            "observed_wall_ms": float(ev.observed_wall_ms),
            "reported_wall_ms": float(ev.reported_wall_ms),
            "completion_token_hash": ev.completion_token_hash,
        })
    return out


def _trace_telemetry_snapshot(
    trace: BranchExecutionTrace,
    *,
    redact_task_id: bool = False,
) -> Dict[str, Any]:
    ev = trace.eval_result
    comp_ev_list = _serialize_compaction_events(trace.compaction_events)
    return {
        "harness_name": trace.harness_name,
        "task_id": ("<redacted>" if redact_task_id else trace.task_id),
        "status": ev.status,
        "tgc_pass": ev.tgc_pass,
        "timed_out": bool(ev.timed_out),
        "callback_still_running": bool(ev.callback_still_running),
        "llm_calls_issued": int(trace.llm_calls_issued),
        "llm_calls_completed": int(trace.llm_calls_completed),
        "llm_calls_failed": int(trace.llm_calls_failed),
        "llm_calls_outstanding": int(trace.llm_calls_outstanding),
        "has_unknown_llm_usage": bool(trace.has_unknown_llm_usage),
        "prompt_tokens_total": trace.prompt_tokens_total,
        "completion_tokens_total": trace.completion_tokens_total,
        "kv_cached_tokens_total": trace.kv_cached_tokens_total,
        "completed_prompt_tokens_total": int(trace.completed_prompt_tokens_total),
        "completed_completion_tokens_total": int(trace.completed_completion_tokens_total),
        "completed_kv_cached_tokens_total": int(trace.completed_kv_cached_tokens_total),
        "llm_wall_ms": float(trace.llm_simulated_or_wall_ms),
        "actions_recorded": len(trace.actions),
        "terminal_reason": trace.terminal_reason,
        "summarizer_calls_issued": int(trace.summarizer_calls_issued),
        "summarizer_calls_completed": int(trace.summarizer_calls_completed),
        "summarizer_calls_failed": int(trace.summarizer_calls_failed),
        "summarizer_calls_outstanding": int(trace.summarizer_calls_outstanding),
        "has_unknown_summarizer_usage": bool(trace.has_unknown_summarizer_usage),
        "summarizer_prompt_tokens": trace.summarizer_prompt_tokens,
        "summarizer_completion_tokens": trace.summarizer_completion_tokens,
        "completed_summarizer_prompt_tokens": int(trace.completed_summarizer_prompt_tokens),
        "completed_summarizer_completion_tokens": int(trace.completed_summarizer_completion_tokens),
        "summarizer_wall_ms": float(trace.summarizer_wall_ms),
        "compaction_events_count": len(comp_ev_list),
        "compaction_events": comp_ev_list,
    }


def _snapshot_builder_summarizer_unlocked(
    b: HarnessContextBuilder,
    now_ts: float,
) -> Dict[str, Any]:
    """Read a builder's summarizer accounting while `b._summ_lock` is already held."""
    pending = list(b._in_flight_sum_entries)
    pending_cnt = len(pending)
    pending_min_sent = sum(ent[0] for ent in pending)
    pending_ms = sum((now_ts - ent[1][0]) * 1000.0 for ent in pending if ent[1])
    issued = b.total_summarizer_calls_issued + pending_cnt
    completed = b.total_summarizer_calls_completed
    failed = b.total_summarizer_calls_failed
    outstanding = max(0, issued - completed - failed)
    in_flight_ms = pending_ms + (
        (now_ts - b._active_summarizer_started_ts) * 1000.0
        if b._active_summarizer_started_ts is not None
        else 0.0
    )
    unknown = b.has_unknown_summarizer_usage or (outstanding > 0)
    return {
        "calls": issued,
        "issued": issued,
        "completed": completed,
        "failed": failed,
        "outstanding": outstanding,
        "has_unknown_usage": unknown,
        "min_sent_prompt_tokens": b.total_summarizer_min_sent_prompt_tokens + pending_min_sent,
        "prompt_tokens": None if unknown else b.total_summarizer_prompt_tokens,
        "completion_tokens": None if unknown else b.total_summarizer_completion_tokens,
        "completed_prompt_tokens": b.completed_summarizer_prompt_tokens,
        "completed_completion_tokens": b.completed_summarizer_completion_tokens,
        "wall_ms": b.total_summarizer_wall_ms + in_flight_ms,
        "observed_wall_ms": b.total_summarizer_observed_wall_ms + in_flight_ms,
        "reported_wall_ms": b.total_summarizer_reported_wall_ms,
        "compaction_events_count": len(b.compaction_events),
    }


def _aggregate_group_summarizer_telemetry(
    group_harnesses: Sequence[HarnessConfig],
    builders_map: Mapping[str, HarnessContextBuilder],
    *,
    compaction_events_out: Optional[Dict[str, Tuple[Any, ...]]] = None,
) -> Dict[str, Any]:
    """
    Aggregate summarizer usage AND compaction events across ALL active harnesses in a forked group
    at ONE common logical cutoff (fixes S2-R24, S2-R25, & S2-R28 Dim 3): acquires all distinct
    builders' `_summ_lock`s simultaneously in deterministic sorted name order (caller holds `tel_lock`)
    so main counters, multi-builder summarizer counters, and compaction events share one point in time.
    """
    per_harness: Dict[str, Dict[str, Any]] = {}
    tot_issued = 0
    tot_completed = 0
    tot_failed = 0
    tot_outstanding = 0
    tot_comp_pt = 0
    tot_comp_ct = 0
    tot_known_pt = 0
    tot_known_ct = 0
    any_missing_pt = False
    any_missing_ct = False
    tot_wall_ms = 0.0
    any_unknown = False
    names: List[str] = [h.name for h in group_harnesses]

    present: List[Tuple[str, HarnessContextBuilder]] = []
    seen_names: set[str] = set()
    for h in group_harnesses:
        if h.name in seen_names:
            continue
        b = builders_map.get(h.name)
        if b is not None:
            seen_names.add(h.name)
            present.append((h.name, b))

    # Acquire every builder's `_summ_lock` in canonical sorted harness-name order (deduped by lock id)
    # so all builders in the group are snapshotted simultaneously at one common `now_ts`!
    lock_order = sorted(present, key=lambda item: item[0])
    with contextlib.ExitStack() as stack:
        acquired_lock_ids: set[int] = set()
        locked_builders: set[int] = set()
        for _, b in lock_order:
            s_lock = getattr(b, "_summ_lock", None)
            if s_lock is not None and hasattr(b, "total_summarizer_calls_issued"):
                lid = id(s_lock)
                if lid not in acquired_lock_ids:
                    stack.enter_context(s_lock)
                    acquired_lock_ids.add(lid)
                locked_builders.add(id(b))
        now_ts = time.perf_counter()
        for h_name, b in present:
            if id(b) in locked_builders:
                snap = _snapshot_builder_summarizer_unlocked(b, now_ts)
                if compaction_events_out is not None:
                    compaction_events_out[h_name] = tuple(b.compaction_events)
            else:
                raw_snap = dict(b.summarizer_usage_snapshot(include_compaction_events=True))
                cevs = tuple(raw_snap.pop("compaction_events", ()))
                snap = raw_snap
                if compaction_events_out is not None:
                    compaction_events_out[h_name] = cevs
            per_harness[h_name] = snap
            tot_issued += int(snap.get("issued", 0))
            tot_completed += int(snap.get("completed", 0))
            tot_failed += int(snap.get("failed", 0))
            tot_outstanding += int(snap.get("outstanding", 0))
            tot_comp_pt += int(snap.get("completed_prompt_tokens", 0))
            tot_comp_ct += int(snap.get("completed_completion_tokens", 0))
            tot_wall_ms += float(snap.get("wall_ms", 0.0))
            if bool(snap.get("has_unknown_usage", False)):
                any_unknown = True
            p_v = snap.get("prompt_tokens")
            if p_v is None:
                any_missing_pt = True
            else:
                tot_known_pt += int(p_v)
            c_v = snap.get("completion_tokens")
            if c_v is None:
                any_missing_ct = True
            else:
                tot_known_ct += int(c_v)

    return {
        "active_group_harnesses": names,
        "summarizer_calls_issued": tot_issued,
        "summarizer_calls_completed": tot_completed,
        "summarizer_calls_failed": tot_failed,
        "summarizer_calls_outstanding": tot_outstanding,
        "has_unknown_summarizer_usage": any_unknown,
        "summarizer_prompt_tokens": (None if (any_unknown or any_missing_pt) else tot_known_pt),
        "summarizer_completion_tokens": (None if (any_unknown or any_missing_ct) else tot_known_ct),
        "completed_summarizer_prompt_tokens": tot_comp_pt,
        "completed_summarizer_completion_tokens": tot_comp_ct,
        "summarizer_wall_ms": tot_wall_ms,
        "per_harness_summarizer_telemetry": per_harness,
    }


def _require_strict_ok_binary_outcome(
    trace: BranchExecutionTrace,
    *,
    expected_digest_kind: Optional[str] = None,
    redact_task_id: bool = False,
) -> int:
    """Fail closed: NEVER convert non-OK statuses or missing/non-binary TGC to 0, while preserving telemetry."""
    ev = trace.eval_result
    loc = f"(<redacted>, {trace.harness_name})" if redact_task_id else f"({trace.task_id}, {trace.harness_name})"

    def _raise_with_trace_telemetry(msg: str) -> None:
        snap = _trace_telemetry_snapshot(trace, redact_task_id=redact_task_id)
        err = RuntimeError(
            f"{msg} [telemetry: issued={snap['llm_calls_issued']}, completed={snap['llm_calls_completed']}, "
            f"failed={snap['llm_calls_failed']}, outstanding={snap['llm_calls_outstanding']}, "
            f"callback_still_running={snap['callback_still_running']}, "
            f"has_unknown_llm_usage={snap['has_unknown_llm_usage']}, "
            f"summarizer_issued={snap['summarizer_calls_issued']}, "
            f"has_unknown_summarizer_usage={snap['has_unknown_summarizer_usage']}]"
        )
        err.telemetry_snapshot = snap  # type: ignore[attr-defined]
        if not redact_task_id:
            err.trace = trace  # type: ignore[attr-defined]
        raise err

    if ev.status != "ok" or ev.timed_out or ev.error is not None:
        err_msg = "<redacted_on_protected_split>" if redact_task_id else repr(ev.error)
        _raise_with_trace_telemetry(
            f"Non-OK rollout outcome on {loc}: status={ev.status!r}, timed_out={ev.timed_out!r}, error={err_msg}"
        )
    if type(ev.tgc_pass) is not int or ev.tgc_pass not in (0, 1):
        _raise_with_trace_telemetry(f"Invalid non-binary tgc_pass={ev.tgc_pass!r} on {loc}.")
    if expected_digest_kind is not None and ev.digest_kind != expected_digest_kind:
        _raise_with_trace_telemetry(
            f"Unexpected digest_kind={ev.digest_kind!r} (expected {expected_digest_kind!r}) on {loc}."
        )
    return ev.tgc_pass


def run_single_live_cell(
    pool: IsolatedAppWorldPool,
    slot_index: int,
    task: TaskDescriptor,
    harness: HarnessConfig,
    tokenizer: ChatTemplateTokenizer,
    llm: Any,
    summarizer: Optional[SummarizerFn] = None,
    *,
    experiment_prefix: str = "cell",
    step_timeout_s: float = 120.0,
    task_timeout_s: Optional[float] = 600.0,
    first_touch_out: Optional[Dict[str, int]] = None,
    prefix_trace: Optional[BranchExecutionTrace] = None,
) -> BranchExecutionTrace:
    scoped_llm = (
        llm.scoped_client(arm_tag=experiment_prefix, task_id=task.task_id, branch_name=harness.name)
        if isinstance(llm, SGLangHTTPClient)
        else llm
    )
    builder = HarnessContextBuilder(harness, task.task_id, task.instruction, tokenizer, summarizer=summarizer)
    can_replay_prefix = (
        prefix_trace is not None
        and harness.strategy != "working_memory"
        and summarizer is None
        and len(prefix_trace.compaction_events) == 0
        and len(prefix_trace.assistant_outputs) > 0
        and len(prefix_trace.prompt_token_hashes) == len(prefix_trace.assistant_outputs)
        and len(prefix_trace.completion_token_hashes) == len(prefix_trace.assistant_outputs)
    )
    replay_diverged = [False]
    replay_verified_steps = [0]
    replay_wall_ms = [0.0]
    prompt_hashes: List[str] = []
    prompt_counts: List[int] = []
    comp_hashes: List[str] = []
    comp_counts: List[int] = []
    asst_outputs: List[str] = []
    actions: List[str] = []
    tool_outputs: List[str] = []
    step_statuses: List[bool] = []
    term_reason = "step_limit_reached"
    term_prompt_hash: Optional[str] = None
    term_prompt_count: Optional[int] = None
    term_sum_overflow: Optional[int] = None
    last_asst: List[Optional[str]] = [None]
    last_action: List[Optional[str]] = [None]
    tel_lock = threading.Lock()
    ownership_sealed = False
    llm_calls_issued = 0
    llm_calls_completed = 0
    llm_calls_failed = 0
    prompt_toks_total = 0
    comp_toks_total = 0
    kv_toks_total = 0
    llm_wall_ms = 0.0

    def _step_cb(step_idx: int, last_out: str, last_ok: bool) -> Optional[str]:
        nonlocal term_reason, term_prompt_hash, term_prompt_count, term_sum_overflow
        nonlocal llm_calls_issued, llm_calls_completed, llm_calls_failed
        nonlocal prompt_toks_total, comp_toks_total, kv_toks_total, llm_wall_ms
        with tel_lock:
            if ownership_sealed:
                return None
        if step_idx > 1 and last_action[0] is not None and last_asst[0] is not None:
            with tel_lock:
                if ownership_sealed:
                    return None
                actions.append(last_action[0])
                tool_outputs.append(last_out)
                step_statuses.append(bool(last_ok))
            builder.record_turn(step_idx - 1, last_asst[0], last_out)
        rp = builder.build_next_prompt()
        if rp.is_terminal:
            t_hash = _hash_tokens(rp.token_ids)
            with tel_lock:
                if ownership_sealed:
                    return None
                term_reason = rp.terminal_reason or "step_limit_reached"
                term_prompt_hash = t_hash
                term_prompt_count = rp.token_count
                term_sum_overflow = rp.summarizer_overflow_input_tokens
            return None
        p_hash = _hash_tokens(rp.token_ids)
        s_zero = step_idx - 1
        if (
            can_replay_prefix
            and prefix_trace is not None
            and not replay_diverged[0]
            and 0 <= s_zero < len(prefix_trace.assistant_outputs)
        ):
            if p_hash == prefix_trace.prompt_token_hashes[s_zero]:
                t_rep0 = time.perf_counter()
                rep_asst = prefix_trace.assistant_outputs[s_zero]
                rep_c_hash = prefix_trace.completion_token_hashes[s_zero]
                rep_c_cnt = (
                    int(prefix_trace.completion_token_counts[s_zero])
                    if s_zero < len(prefix_trace.completion_token_counts)
                    else 0
                )
                rep_action = extract_python_action(rep_asst)
                rep_ms = (time.perf_counter() - t_rep0) * 1000.0
                with tel_lock:
                    if ownership_sealed:
                        return None
                    prompt_hashes.append(p_hash)
                    prompt_counts.append(len(rp.token_ids))
                    comp_hashes.append(rep_c_hash)
                    comp_counts.append(rep_c_cnt)
                    asst_outputs.append(rep_asst)
                    last_asst[0] = rep_asst
                    replay_verified_steps[0] += 1
                    replay_wall_ms[0] += rep_ms
                    if rep_action is None:
                        term_reason = "agent_done"
                    else:
                        last_action[0] = rep_action
                return rep_action
            replay_diverged[0] = True
        with tel_lock:
            # Seal independent-cell admission under `tel_lock` so a callback paused in
            # `build_next_prompt()` CANNOT issue a post-snapshot call after abnormal exit
            # (fixes S2-R30 P0-2)!
            if ownership_sealed:
                return None
            prompt_hashes.append(p_hash)
            prompt_counts.append(len(rp.token_ids))
            llm_calls_issued += 1
        try:
            resp = scoped_llm.generate_from_token_ids(
                token_ids=rp.token_ids,
                rendered_text=rp.rendered_text,
                max_generation_tokens=harness.max_generation_tokens,
                temperature=harness.temperature,
                top_p=harness.top_p,
                decode_seed=harness.decode_seed,
            )
        except BaseException:
            with tel_lock:
                llm_calls_failed += 1
            raise
        if resp.completion_token_ids is None:
            with tel_lock:
                llm_calls_failed += 1
            raise RuntimeError("Live LLMResponse missing raw completion_token_ids.")
        c_hash = _hash_tokens(resp.completion_token_ids)
        with tel_lock:
            llm_calls_completed += 1
            if llm_calls_completed == 1 and first_touch_out is not None:
                first_touch_out["prompt_tokens"] = resp.prompt_tokens
                first_touch_out["cached_tokens"] = resp.kv_cached_tokens
            prompt_toks_total += resp.prompt_tokens
            comp_toks_total += resp.completion_tokens
            kv_toks_total += resp.kv_cached_tokens
            llm_wall_ms += resp.wall_ms
            comp_hashes.append(c_hash)
            comp_counts.append(resp.completion_tokens)
            asst_outputs.append(resp.assistant_text)
            last_asst[0] = resp.assistant_text
            if resp.action_code is None:
                term_reason = "agent_done"
            else:
                last_action[0] = resp.action_code
        if resp.action_code is None:
            return None
        return resp.action_code

    exp_name = f"{experiment_prefix}_{harness.name}_{task.task_id}"
    timeout_cb = (
        scoped_llm.make_timeout_callback()
        if hasattr(scoped_llm, "make_timeout_callback")
        else getattr(scoped_llm, "cancel_active", None)
    )
    try:
        eval_res = pool.run_interactive_session(
            slot_index=slot_index,
            task_id=task.task_id,
            experiment_name=exp_name,
            step_callback=_step_cb,
            max_steps=harness.max_steps + 1,
            step_timeout_s=step_timeout_s,
            receive_step_status=True,
            task_timeout_s=task_timeout_s,
            on_callback_timeout=timeout_cb,
        )
    except BaseException as exc:
        # Synchronized telemetry snapshot on exceptional exit (fixes S2-R21, S2-R25, & S2-R30 P0-2):
        # close any dispatch gate AND seal `ownership_sealed = True` under `tel_lock` + `_summ_lock`
        # at ONE common logical cutoff so a paused callback cannot issue post-snapshot calls!
        _close_g_ex = getattr(timeout_cb, "close_gate", None) if timeout_cb is not None else None
        if callable(_close_g_ex):
            try:
                _close_g_ex()
            except Exception:
                pass
        elif hasattr(scoped_llm, "close_gate") and callable(getattr(scoped_llm, "close_gate")):
            try:
                scoped_llm.close_gate()
            except Exception:
                pass
        with tel_lock:
            ownership_sealed = True
            ex_issued = llm_calls_issued
            ex_completed = llm_calls_completed
            ex_failed = llm_calls_failed
            ex_outstanding = max(0, ex_issued - ex_completed - ex_failed)
            ex_prompt_toks = prompt_toks_total
            ex_comp_toks = comp_toks_total
            ex_kv_toks = kv_toks_total
            ex_llm_wall_ms = llm_wall_ms
            ex_actions_n = len(actions)
            ex_term_reason = term_reason
            ex_sum_snap = builder.summarizer_usage_snapshot(include_compaction_events=True)
            ex_comp_events = tuple(ex_sum_snap.get("compaction_events", ()))
        ex_cb_running = bool(pool.outstanding_callback_count > 0)
        ex_has_unknown = True
        ex_comp_ev_ser = _serialize_compaction_events(ex_comp_events)
        ex_snapshot: Dict[str, Any] = {
            "harness_name": harness.name,
            "task_id": task.task_id,
            "status": "exception",
            "exception_type": type(exc).__name__,
            "timed_out": False,
            "llm_calls_issued": ex_issued,
            "llm_calls_completed": ex_completed,
            "llm_calls_failed": ex_failed,
            "llm_calls_outstanding": ex_outstanding,
            "callback_still_running": ex_cb_running,
            "has_unknown_llm_usage": ex_has_unknown,
            "prompt_tokens_total": None,
            "completion_tokens_total": None,
            "kv_cached_tokens_total": None,
            "completed_prompt_tokens_total": ex_prompt_toks,
            "completed_completion_tokens_total": ex_comp_toks,
            "completed_kv_cached_tokens_total": ex_kv_toks,
            "llm_wall_ms": ex_llm_wall_ms,
            "actions_recorded": ex_actions_n,
            "terminal_reason": ex_term_reason,
            "summarizer_calls_issued": int(ex_sum_snap["issued"]),
            "summarizer_calls_completed": int(ex_sum_snap["completed"]),
            "summarizer_calls_failed": int(ex_sum_snap["failed"]),
            "summarizer_calls_outstanding": int(ex_sum_snap["outstanding"]),
            "has_unknown_summarizer_usage": bool(ex_sum_snap["has_unknown_usage"]),
            "summarizer_prompt_tokens": ex_sum_snap["prompt_tokens"],
            "summarizer_completion_tokens": ex_sum_snap["completion_tokens"],
            "completed_summarizer_prompt_tokens": int(ex_sum_snap["completed_prompt_tokens"]),
            "completed_summarizer_completion_tokens": int(ex_sum_snap["completed_completion_tokens"]),
            "summarizer_wall_ms": float(ex_sum_snap["wall_ms"]),
            "compaction_events_count": len(ex_comp_ev_ser),
            "compaction_events": ex_comp_ev_ser,
        }
        try:
            exc.telemetry_snapshot = ex_snapshot  # type: ignore[attr-defined]
        except Exception:
            pass
        raise

    # Freeze main counters, builder summarizer counters, hashes, and outputs in ONE synchronized
    # cutoff under `tel_lock` + `builder._summ_lock` (fixes S2-R19, S2-R25, & S2-R30 P0-2)!
    with tel_lock:
        ownership_sealed = True
        if len(actions) < (eval_res.completed_steps or 0) and last_action[0] is not None:
            actions.append(last_action[0])
            tool_outputs.append("")
            step_statuses.append(eval_res.status == "ok")
        if eval_res.status != "ok":
            term_reason = "world_error"
        snap_issued = llm_calls_issued
        snap_completed = llm_calls_completed
        snap_failed = llm_calls_failed
        snap_outstanding = max(0, snap_issued - snap_completed - snap_failed)
        snap_prompt_toks = prompt_toks_total
        snap_comp_toks = comp_toks_total
        snap_kv_toks = kv_toks_total
        snap_llm_wall_ms = llm_wall_ms
        snap_prompt_hashes = tuple(prompt_hashes)
        snap_prompt_counts = tuple(prompt_counts)
        snap_comp_hashes = tuple(comp_hashes)
        snap_comp_counts = tuple(comp_counts)
        snap_asst_outputs = tuple(asst_outputs)
        snap_actions = tuple(actions)
        snap_tool_outputs = tuple(tool_outputs)
        snap_step_statuses = tuple(step_statuses)
        snap_term_reason = term_reason
        snap_term_prompt_hash = term_prompt_hash
        snap_term_prompt_count = term_prompt_count
        snap_term_sum_overflow = term_sum_overflow
        sum_snap = builder.summarizer_usage_snapshot(include_compaction_events=True)
        snap_compaction_events = tuple(sum_snap.get("compaction_events", ()))

    has_unknown_llm = (snap_failed > 0) or (snap_outstanding > 0) or bool(eval_res.callback_still_running)
    return BranchExecutionTrace(
        harness_name=harness.name,
        task_id=task.task_id,
        eval_result=eval_res,
        prompt_token_hashes=snap_prompt_hashes,
        completion_token_hashes=snap_comp_hashes,
        completion_token_counts=snap_comp_counts,
        assistant_outputs=snap_asst_outputs,
        actions=snap_actions,
        tool_outputs=snap_tool_outputs,
        step_statuses=snap_step_statuses,
        terminal_reason=snap_term_reason,
        llm_calls_attributed=snap_completed,
        prompt_tokens_total=(None if has_unknown_llm else snap_prompt_toks),
        completion_tokens_total=(None if has_unknown_llm else snap_comp_toks),
        kv_cached_tokens_total=(None if has_unknown_llm else snap_kv_toks),
        llm_simulated_or_wall_ms=snap_llm_wall_ms,
        summarizer_calls=int(sum_snap["completed"]),
        summarizer_prompt_tokens=sum_snap["prompt_tokens"],
        summarizer_completion_tokens=sum_snap["completion_tokens"],
        summarizer_wall_ms=float(sum_snap["wall_ms"]),
        compaction_events=snap_compaction_events,
        fork_step=(replay_verified_steps[0] if replay_verified_steps[0] > 0 else None),
        fork_replay_issued=replay_verified_steps[0],
        fork_replay_completed=replay_verified_steps[0],
        fork_replay_verified=replay_verified_steps[0],
        fork_replay_ms=replay_wall_ms[0],
        llm_calls_issued=snap_issued,
        llm_calls_completed=snap_completed,
        llm_calls_failed=snap_failed,
        llm_calls_outstanding=snap_outstanding,
        has_unknown_llm_usage=has_unknown_llm,
        summarizer_calls_issued=int(sum_snap["issued"]),
        summarizer_calls_completed=int(sum_snap["completed"]),
        summarizer_calls_failed=int(sum_snap["failed"]),
        summarizer_calls_outstanding=int(sum_snap["outstanding"]),
        has_unknown_summarizer_usage=bool(sum_snap["has_unknown_usage"]),
        summarizer_min_sent_prompt_tokens=int(sum_snap["min_sent_prompt_tokens"]),
        prompt_token_counts=snap_prompt_counts,
        terminal_prompt_token_hash=snap_term_prompt_hash,
        terminal_prompt_token_count=snap_term_prompt_count,
        terminal_summarizer_overflow_input_tokens=snap_term_sum_overflow,
        max_generation_tokens=harness.max_generation_tokens,
        completed_prompt_tokens_total=snap_prompt_toks,
        completed_completion_tokens_total=snap_comp_toks,
        completed_kv_cached_tokens_total=snap_kv_toks,
        completed_summarizer_prompt_tokens=int(sum_snap["completed_prompt_tokens"]),
        completed_summarizer_completion_tokens=int(sum_snap["completed_completion_tokens"]),
    )


@dataclass(frozen=True)
class CohortRunMetrics:
    mode: str  # "independent" | "forked"
    first_touch_denominator_kind: str  # "per_physical_cell" | "per_physical_turn1_root"
    makespan_ms: float
    summaries_by_task_id: Mapping[str, TaskExecutionSummary]
    first_touch_calls: int
    first_touch_prompt_tokens: int
    first_touch_cached_tokens: int
    total_prompt_tokens: int  # Main prompt tokens
    total_cached_tokens: int  # Main cached prompt tokens
    total_completion_tokens: int  # Main completion tokens
    total_summarizer_prompt_tokens: int
    total_summarizer_completion_tokens: int
    total_main_calls: int
    total_summarizer_calls: int
    total_fork_replay_ms: float
    request_intervals: Tuple[RequestTelemetryRecord, ...]
    first_touch_records: Tuple[Mapping[str, Any], ...] = ()
    makespan_ns: int = 0


def run_parallel_independent_cohort(
    *,
    pool: IsolatedAppWorldPool,
    tasks: Sequence[TaskDescriptor],
    harnesses: Sequence[HarnessConfig],
    tokenizer: ChatTemplateTokenizer,
    llm: SGLangHTTPClient,
    experiment_prefix: str = "ind_par",
    step_timeout_s: float = 120.0,
    task_timeout_s: Optional[float] = 600.0,
    expected_digest_kind: Optional[str] = None,
    redact_task_ids: bool = False,
) -> CohortRunMetrics:
    harnesses_snap = _snapshot_and_validate_harnesses(harnesses)
    roster_sha = _roster_fingerprint(harnesses_snap)
    roster_names = tuple(h.name for h in harnesses_snap)

    llm.set_record_request_intervals(False)
    llm.set_record_request_intervals(True)

    slot_q: std_queue.Queue[int] = std_queue.Queue()
    for s in range(pool.num_workers):
        slot_q.put(s)

    traces_by_tid: Dict[str, Dict[str, BranchExecutionTrace]] = {t.task_id: {} for t in tasks}
    first_touches: List[Dict[str, int]] = []
    failed_cell_telemetry: List[Dict[str, Any]] = []
    lock = threading.Lock()
    job_cond = threading.Condition()
    registered_jobs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    late_reconcile_lock = threading.Lock()
    cohort_aborted_with_active = [False]
    late_reconciled_coords: set[Tuple[int, int]] = set()
    late_reconciled_snaps: List[Dict[str, Any]] = []
    abort_event = threading.Event()
    active_clients: List[_ScopedSGLangClient] = []
    t0_ns = time.monotonic_ns()

    def _run_cell(t_idx: int, c_idx: int, job_state: Dict[str, Any]) -> None:
        with job_cond:
            if abort_event.is_set() or job_state["state"] == "aborted_queued":
                job_state["state"] = "skipped"
                job_state["done"].set()
                job_cond.notify_all()
                return
            job_state["state"] = "started"
            job_state["thread"] = threading.current_thread()
        s_idx: Optional[int] = None
        sc: Optional[_ScopedSGLangClient] = None
        cell_done_snap: Optional[Dict[str, Any]] = None
        try:
            if abort_event.is_set():
                return
            s_idx = slot_q.get()
            if abort_event.is_set():
                return
            task = tasks[t_idx]
            h = harnesses_snap[c_idx]
            sc = llm.scoped_client(
                arm_tag=experiment_prefix,
                task_id=("" if redact_task_ids else task.task_id),
                branch_name=h.name,
                request_kind="main",
            )
            job_state["sc"] = sc
            with lock:
                if abort_event.is_set():
                    return
                active_clients.append(sc)
            sum_fn = (
                make_live_sglang_summarizer(sc, tokenizer, decode_seed=h.decode_seed)
                if h.strategy == "working_memory"
                else None
            )
            ft: Dict[str, int] = {}
            tr = run_single_live_cell(
                pool=pool,
                slot_index=s_idx,
                task=task,
                harness=h,
                tokenizer=tokenizer,
                llm=sc,
                summarizer=sum_fn,
                experiment_prefix=f"{experiment_prefix}_t{t_idx}_c{c_idx}",
                step_timeout_s=step_timeout_s,
                task_timeout_s=task_timeout_s,
                first_touch_out=ft,
            )
            _require_strict_ok_binary_outcome(
                tr, expected_digest_kind=expected_digest_kind, redact_task_id=redact_task_ids
            )
            cell_done_snap = _trace_telemetry_snapshot(tr, redact_task_id=redact_task_ids)
            with lock:
                if abort_event.is_set():
                    aborted_cell_snap = dict(cell_done_snap)
                    aborted_cell_snap["aborted_by_sibling"] = True
                    failed_cell_telemetry.append(aborted_cell_snap)
                    return
                traces_by_tid[task.task_id][h.name] = tr
                if ft:
                    first_touches.append({
                        "branch_name": h.name,
                        "prompt_tokens": int(ft["prompt_tokens"]),
                        "cached_tokens": int(ft["cached_tokens"]),
                    })
        except BaseException as exc:
            with job_cond:
                abort_event.set()
            snap_exc = getattr(exc, "telemetry_snapshot", None)
            if redact_task_ids and isinstance(snap_exc, dict):
                snap_exc["task_id"] = "<redacted>"
            if isinstance(snap_exc, dict):
                cell_done_snap = dict(snap_exc)
            with lock:
                if isinstance(snap_exc, dict):
                    failed_cell_telemetry.append(dict(snap_exc))
                for ac in active_clients:
                    ac.cancel_active()
            raise
        finally:
            if sc is not None:
                with lock:
                    try:
                        active_clients.remove(sc)
                    except ValueError:
                        pass
            if s_idx is not None:
                slot_q.put(s_idx)
            with job_cond:
                job_state["state"] = "finished"
                job_state["done"].set()
                still_active_now = any(
                    j["state"] == "started" and not j["done"].is_set()
                    for j in registered_jobs.values()
                )
                job_cond.notify_all()
            with late_reconcile_lock:
                if cohort_aborted_with_active[0] and (t_idx, c_idx) not in late_reconciled_coords:
                    late_reconciled_coords.add((t_idx, c_idx))
                    u_late_i = _read_scoped_usage_snapshot(sc)
                    if cell_done_snap is not None:
                        rec_late = dict(cell_done_snap)
                    else:
                        rec_late = {
                            "task_id": ("<redacted>" if redact_task_ids else tasks[t_idx].task_id),
                            "harness_name": harnesses_snap[c_idx].name,
                            "task_index": t_idx,
                            "candidate": c_idx,
                            "status": "late_completion_reconciled",
                            "llm_calls_issued": u_late_i["calls_issued"],
                            "llm_calls_completed": u_late_i["calls_completed"],
                            "llm_calls_failed": u_late_i["calls_failed"],
                            "llm_calls_outstanding": u_late_i["calls_outstanding"],
                            "has_unknown_llm_usage": bool(u_late_i["calls_failed"] > 0 or u_late_i["calls_outstanding"] > 0),
                            "prompt_tokens_total": (
                                None
                                if (u_late_i["calls_failed"] > 0 or u_late_i["calls_outstanding"] > 0)
                                else u_late_i["completed_prompt_tokens"]
                            ),
                            "completion_tokens_total": (
                                None
                                if (u_late_i["calls_failed"] > 0 or u_late_i["calls_outstanding"] > 0)
                                else u_late_i["completed_completion_tokens"]
                            ),
                            "kv_cached_tokens_total": (
                                None
                                if (u_late_i["calls_failed"] > 0 or u_late_i["calls_outstanding"] > 0)
                                else u_late_i["completed_kv_cached_tokens"]
                            ),
                            "completed_prompt_tokens_total": u_late_i["completed_prompt_tokens"],
                            "completed_completion_tokens_total": u_late_i["completed_completion_tokens"],
                            "completed_kv_cached_tokens_total": u_late_i["completed_kv_cached_tokens"],
                        }
                    rec_late["job_id"] = f"{t_idx}:{c_idx}"
                    rec_late["late_completion_reconciled"] = True
                    rec_late["worker_still_active"] = False
                    late_reconciled_snaps.append(rec_late)
                    if not still_active_now:
                        try:
                            llm.set_record_request_intervals(False)
                        except Exception:
                            pass

    def _attach_indep_cohort_telemetry(exc_obj: BaseException) -> None:
        with lock:
            completed_cell_snaps = [
                _trace_telemetry_snapshot(tr_c, redact_task_id=redact_task_ids)
                for t_map in traces_by_tid.values()
                for tr_c in t_map.values()
            ]
            failed_snaps = list(failed_cell_telemetry)
        if failed_snaps:
            try:
                exc_obj.failed_cell_telemetry = tuple(failed_snaps)  # type: ignore[attr-defined]
                if not hasattr(exc_obj, "telemetry_snapshot"):
                    exc_obj.telemetry_snapshot = dict(failed_snaps[0])  # type: ignore[attr-defined]
            except Exception:
                pass
        if completed_cell_snaps:
            try:
                exc_obj.completed_cell_telemetry = tuple(completed_cell_snaps)  # type: ignore[attr-defined]
            except Exception:
                pass
        cohort_cell_snaps = tuple(failed_snaps) + tuple(completed_cell_snaps)
        if cohort_cell_snaps:
            try:
                exc_obj.cohort_cell_telemetry = cohort_cell_snaps  # type: ignore[attr-defined]
            except Exception:
                pass

    unaccounted_started: List[Tuple[int, int]] = []
    try:
        coords = [(ti, ci) for ti in range(len(tasks)) for ci in range(len(harnesses_snap))]
        futs: List[Any] = []
        first_exc: Optional[BaseException] = None
        abort_started_mono_i: List[Optional[float]] = [None]

        def _mark_indep_abort(exc_obj: BaseException) -> None:
            nonlocal first_exc
            if first_exc is None:
                first_exc = exc_obj
            if abort_started_mono_i[0] is None:
                abort_started_mono_i[0] = time.monotonic()
            with job_cond:
                abort_event.set()
            with lock:
                for ac in list(active_clients):
                    ac.cancel_active()
            for rem_f in futs:
                rem_f.cancel()

        # Start abort deadline at FIRST fault and NEVER block inside `ThreadPoolExecutor.__exit__(wait=True)`
        # or `as_completed(...)` before running bounded drain & persisting active-worker receipts
        # (fixes S2-R32 P0-3 & S2-R34 P0-3)!
        ex_i: Optional[ThreadPoolExecutor] = None
        try:
            ex_i = ThreadPoolExecutor(max_workers=pool.num_workers)
            try:
                for ti, ci in coords:
                    with job_cond:
                        if abort_event.is_set():
                            break
                        j_state: Dict[str, Any] = {
                            "coord": (ti, ci),
                            "state": "queued",
                            "thread": None,
                            "done": threading.Event(),
                        }
                        registered_jobs[(ti, ci)] = j_state
                    try:
                        futs.append(ex_i.submit(_run_cell, ti, ci, j_state))
                    except BaseException:
                        with job_cond:
                            abort_event.set()
                            if j_state["state"] == "queued":
                                j_state["state"] = "aborted_queued"
                                j_state["done"].set()
                                job_cond.notify_all()
                        raise
                pending_futs_i = set(futs)
                while pending_futs_i and first_exc is None:
                    done_batch_i, pending_futs_i = cf_wait(
                        pending_futs_i, timeout=0.05, return_when=FIRST_COMPLETED
                    )
                    for fut in done_batch_i:
                        try:
                            fut.result()
                        except BaseException as exc:
                            _mark_indep_abort(exc)
                            break
                    if abort_event.is_set() and first_exc is None:
                        if abort_started_mono_i[0] is None:
                            abort_started_mono_i[0] = time.monotonic()
                        break
            except BaseException as outer_exc:
                _mark_indep_abort(outer_exc)
            if first_exc is None and not abort_event.is_set():
                ex_i.__exit__(None, None, None)
            else:
                ex_i.shutdown(wait=False, cancel_futures=True)
        except BaseException as exec_exit_exc:
            _mark_indep_abort(exec_exit_exc)
            if ex_i is not None:
                try:
                    ex_i.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass

        # Drain EVERY actually-started worker (registered OR unregistered!) starting from the exact
        # first-fault timestamp BEFORE attaching telemetry or disabling interval recording!
        drain_base_i = abort_started_mono_i[0] if abort_started_mono_i[0] is not None else time.monotonic()
        drain_deadline = drain_base_i + max(5.0, min(60.0, float(step_timeout_s)))
        try:
            while True:
                with job_cond:
                    pending_started = [
                        j for j in registered_jobs.values()
                        if j["state"] == "started" and not j["done"].is_set()
                    ]
                    if not pending_started:
                        break
                    rem_drain = drain_deadline - time.monotonic()
                    if rem_drain <= 0.0:
                        break
                    job_cond.wait(timeout=min(0.05, rem_drain))
                with lock:
                    for ac in list(active_clients):
                        ac.cancel_active()
            for j in list(registered_jobs.values()):
                t_j = j.get("thread")
                if t_j is not None and t_j is not threading.current_thread() and t_j.is_alive():
                    rem_j = max(0.0, drain_deadline - time.monotonic())
                    if rem_j > 0.0:
                        t_j.join(timeout=min(5.0, rem_j))
        except BaseException as drain_exc:
            if first_exc is None:
                first_exc = drain_exc

        with job_cond:
            unaccounted_started = [
                j["coord"]
                for j in registered_jobs.values()
                if j["state"] == "started" and not j["done"].is_set()
            ]
        for fut in futs:
            if fut.done() and not fut.cancelled():
                try:
                    fut.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if unaccounted_started:
            with late_reconcile_lock:
                cohort_aborted_with_active[0] = True
            for ti_u, ci_u in unaccounted_started:
                u_snap = _read_scoped_usage_snapshot(registered_jobs[(ti_u, ci_u)].get("sc"))
                with lock:
                    failed_cell_telemetry.append({
                        "job_id": f"{ti_u}:{ci_u}",
                        "task_id": ("<redacted>" if redact_task_ids else tasks[ti_u].task_id),
                        "harness_name": harnesses_snap[ci_u].name,
                        "task_index": ti_u,
                        "candidate": ci_u,
                        "status": "worker_still_active_at_abort",
                        "worker_still_active": True,
                        "timed_out": False,
                        "llm_calls_issued": u_snap["calls_issued"],
                        "llm_calls_completed": u_snap["calls_completed"],
                        "llm_calls_failed": u_snap["calls_failed"],
                        "llm_calls_outstanding": u_snap["calls_outstanding"],
                        "has_unknown_llm_usage": True,
                        "has_unknown_summarizer_usage": bool(harnesses_snap[ci_u].strategy == "working_memory"),
                        "prompt_tokens_total": None,
                        "completion_tokens_total": None,
                        "kv_cached_tokens_total": None,
                        "completed_prompt_tokens_total": u_snap["completed_prompt_tokens"],
                        "completed_completion_tokens_total": u_snap["completed_completion_tokens"],
                        "completed_kv_cached_tokens_total": u_snap["completed_kv_cached_tokens"],
                    })
            if first_exc is None:
                first_exc = RuntimeError(
                    f"Independent cohort aborted with unaccounted active worker(s): {unaccounted_started}"
                )
        if first_exc is not None:
            if unaccounted_started:
                try:
                    first_exc.unaccounted_started_workers = tuple(unaccounted_started)  # type: ignore[attr-defined]
                    first_exc.late_reconciled_telemetry = late_reconciled_snaps  # type: ignore[attr-defined]
                except Exception:
                    pass
            _attach_indep_cohort_telemetry(first_exc)
            raise first_exc
        try:
            makespan_ns = max(0, time.monotonic_ns() - t0_ns)
            makespan_ms = makespan_ns / 1_000_000.0
            intervals = llm.pop_request_intervals()
        except BaseException as fin_exc:
            _attach_indep_cohort_telemetry(fin_exc)
            raise
    finally:
        if not unaccounted_started:
            llm.set_record_request_intervals(False)

    summaries: Dict[str, TaskExecutionSummary] = {}
    tot_p = tot_kv = tot_c = tot_calls = tot_sum = tot_sp = tot_sc = 0
    for task in tasks:
        tmap = traces_by_tid[task.task_id]
        t_calls = sum(t.llm_calls_attributed for t in tmap.values())
        t_sum_calls = sum(t.summarizer_calls for t in tmap.values())
        t_issued = sum(t.llm_calls_issued for t in tmap.values())
        t_completed = sum(t.llm_calls_completed for t in tmap.values())
        t_failed = sum(t.llm_calls_failed for t in tmap.values())
        t_outstanding = sum(t.llm_calls_outstanding for t in tmap.values())
        t_unknown = (t_failed > 0) or (t_outstanding > 0) or any(
            t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in tmap.values()
        )
        t_wall = sum(t.eval_result.timing.controller_wall_ms for t in tmap.values())
        summaries[task.task_id] = TaskExecutionSummary(
            task_id=task.task_id,
            mode="independent",
            schedule_mode="independent_work_conserving_parallel",
            roster_names=roster_names,
            roster_sha256=roster_sha,
            traces=tmap,
            total_llm_calls=t_calls,
            shared_llm_generations=0,
            shared_tool_turns=0,
            total_summarizer_calls=t_sum_calls,
            total_fork_replay_ms=0.0,
            total_wall_ms=t_wall,
            total_llm_calls_issued=t_issued,
            total_llm_calls_completed=t_completed,
            total_llm_calls_failed=t_failed,
            total_llm_calls_outstanding=t_outstanding,
            has_unknown_usage=t_unknown,
            roster_configs=harnesses_snap,
        )
        for tr in tmap.values():
            tot_p += tr.completed_prompt_tokens_total
            tot_kv += tr.completed_kv_cached_tokens_total
            tot_c += tr.completed_completion_tokens_total
            tot_calls += tr.llm_calls_completed
            tot_sum += tr.summarizer_calls
            tot_sp += tr.completed_summarizer_prompt_tokens
            tot_sc += tr.completed_summarizer_completion_tokens

    def _attach_ind_completed_and_raise(msg: str) -> None:
        comp_snaps_ind = tuple(
            _trace_telemetry_snapshot(tr_c, redact_task_id=redact_task_ids)
            for t_map in traces_by_tid.values()
            for tr_c in t_map.values()
        )
        err_ind = RuntimeError(msg)
        if comp_snaps_ind:
            try:
                err_ind.completed_cell_telemetry = comp_snaps_ind  # type: ignore[attr-defined]
                err_ind.cohort_cell_telemetry = comp_snaps_ind  # type: ignore[attr-defined]
            except Exception:
                pass
        raise err_ind

    if len(intervals) != (tot_calls + tot_sum):
        _attach_ind_completed_and_raise(
            f"Independent arm request-interval reconciliation failed: "
            f"intervals={len(intervals)} != main({tot_calls}) + summarizer({tot_sum})."
        )
    iv_p = sum(r.prompt_tokens for r in intervals)
    iv_c = sum(r.completion_tokens for r in intervals)
    if iv_p != (tot_p + tot_sp) or iv_c != (tot_c + tot_sc):
        _attach_ind_completed_and_raise(
            f"Independent arm token reconciliation failed: intervals=({iv_p}, {iv_c}) "
            f"!= main+summarizer=({tot_p + tot_sp}, {tot_c + tot_sc})."
        )

    return CohortRunMetrics(
        mode="independent",
        first_touch_denominator_kind="per_physical_cell",
        makespan_ms=makespan_ms,
        summaries_by_task_id=summaries,
        first_touch_calls=len(first_touches),
        first_touch_prompt_tokens=sum(x.get("prompt_tokens", 0) for x in first_touches),
        first_touch_cached_tokens=sum(x.get("cached_tokens", 0) for x in first_touches),
        total_prompt_tokens=tot_p,
        total_cached_tokens=tot_kv,
        total_completion_tokens=tot_c,
        total_summarizer_prompt_tokens=tot_sp,
        total_summarizer_completion_tokens=tot_sc,
        total_main_calls=tot_calls,
        total_summarizer_calls=tot_sum,
        total_fork_replay_ms=0.0,
        request_intervals=intervals,
        first_touch_records=tuple(first_touches),
        makespan_ns=makespan_ns,
    )


def run_parallel_forked_cohort(
    *,
    pool: IsolatedAppWorldPool,
    tasks: Sequence[TaskDescriptor],
    harnesses: Sequence[HarnessConfig],
    tokenizer: ChatTemplateTokenizer,
    llm: SGLangHTTPClient,
    experiment_prefix: str = "frk_par",
    step_timeout_s: float = 120.0,
    task_timeout_s: Optional[float] = 600.0,
    expected_digest_kind: Optional[str] = None,
    redact_task_ids: bool = False,
    on_late_reconcile: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> CohortRunMetrics:
    """
    Work-conserving parallel prefix-forked cohort execution on `pool` (`pool.num_workers` ceiling):
      - Binds C3 `working_memory` summarizers via `builder.summarizer` directly to each branch's
        `_ScopedSGLangClient` (sharing exact per-branch timeout cancellation!).
      - Counts `replay_completed` strictly on `last_ok=True` (matching `forking.py:2279-2285`).
      - Exception-safe `in_flight` accounting with rollback on submission error, fail-fast abort &
        sibling cancellation on first fault, and `finally` telemetry restoration.
    """
    harnesses_snap = _snapshot_and_validate_harnesses(harnesses)
    roster_sha = _roster_fingerprint(harnesses_snap)
    roster_names = tuple(h.name for h in harnesses_snap)

    llm.set_record_request_intervals(False)
    llm.set_record_request_intervals(True)

    slot_q: std_queue.Queue[int] = std_queue.Queue()
    for s in range(pool.num_workers):
        slot_q.put(s)

    task_traces: Dict[str, Dict[str, BranchExecutionTrace]] = {t.task_id: {} for t in tasks}
    task_counters: Dict[str, Dict[str, int]] = {
        t.task_id: {"shared_llm_generations": 0, "shared_tool_turns": 0} for t in tasks
    }
    task_branch_seq: Dict[str, List[int]] = {t.task_id: [0] for t in tasks}
    task_locks: Dict[str, threading.Lock] = {t.task_id: threading.Lock() for t in tasks}
    first_touches: List[Dict[str, int]] = []
    ft_lock = threading.Lock()

    cond = threading.Condition()
    in_flight = [0]
    registered_branch_jobs: List[Dict[str, Any]] = []
    late_reconcile_lock_f = threading.Lock()
    fork_aborted_with_active = [False]
    late_reconciled_branch_ids: set[int] = set()
    late_reconciled_branch_snaps: List[Dict[str, Any]] = []
    errors: List[BaseException] = []
    abort_started_mono_f: List[Optional[float]] = [None]
    abort_event = threading.Event()
    active_clients: List[_ScopedSGLangClient] = []
    t0_ns = time.monotonic_ns()

    def _trigger_abort(exc: BaseException) -> None:
        with cond:
            if abort_started_mono_f[0] is None:
                abort_started_mono_f[0] = time.monotonic()
            abort_event.set()
            errors.append(exc)
            for ac in list(active_clients):
                ac.cancel_active()
            cond.notify_all()

    def _submit_branch(
        ex: ThreadPoolExecutor,
        *args: Any,
        handoff_claim: Optional[Tuple[threading.Lock, Dict[str, Optional[str]]]] = None,
    ) -> bool:
        if abort_event.is_set():
            return False
        in_flight_accounted = [True]
        b_t_idx = int(args[0]) if args else 0
        b_sub = args[1] if len(args) > 1 else ()
        b_hname = b_sub[0].name if b_sub else ""
        branch_job: Dict[str, Any] = {
            "job_id": -1,
            "t_idx": b_t_idx,
            "harness_name": b_hname,
            "state": "queued",
            "thread": None,
            "sc": None,
            "done": threading.Event(),
        }
        with cond:
            if abort_event.is_set():
                return False
            branch_job["job_id"] = len(registered_branch_jobs)
            in_flight[0] += 1
            registered_branch_jobs.append(branch_job)
        try:
            ex.submit(_run_branch, ex, *args, handoff_claim, in_flight_accounted, branch_job)
            return True
        except BaseException as exc:
            with cond:
                if abort_started_mono_f[0] is None:
                    abort_started_mono_f[0] = time.monotonic()
                abort_event.set()
                errors.append(exc)
                for ac in list(active_clients):
                    ac.cancel_active()
                # ONLY decrement `in_flight` if the submitted worker has NOT started yet!
                # If `Thread.start()` raised AFTER spawning a rogue thread that already entered
                # `_run_branch`, leave `in_flight` accountable to the running worker (fixes S2-R32 P0-3)!
                if branch_job["state"] == "queued":
                    branch_job["state"] = "aborted_queued"
                    branch_job["done"].set()
                    if in_flight_accounted[0]:
                        in_flight_accounted[0] = False
                        in_flight[0] -= 1
                cond.notify_all()
            return False

    def _run_branch(
        ex: ThreadPoolExecutor,
        t_idx: int,
        subgroup: Tuple[HarnessConfig, ...],
        builders: Dict[str, HarnessContextBuilder],
        prefix_turns: Tuple[Tuple[str, str, str, bool], ...],
        prefix_prompt_hashes: Tuple[str, ...],
        prefix_prompt_counts: Tuple[int, ...],
        prefix_comp_hashes: Tuple[str, ...],
        prefix_comp_counts: Tuple[int, ...],
        prefix_asst_outputs: Tuple[str, ...],
        fork_step_in: Optional[int],
        handoff_claim: Optional[Tuple[threading.Lock, Dict[str, Optional[str]]]] = None,
        in_flight_accounted: Optional[List[bool]] = None,
        branch_job: Optional[Dict[str, Any]] = None,
    ) -> None:
        task = tasks[t_idx]
        t_lock = task_locks[task.task_id]
        s_idx: Optional[int] = None
        scoped_llm: Optional[_ScopedSGLangClient] = None
        branch_telemetry_published = False

        def _claim_handoff_as_child() -> bool:
            """
            Exactly-once ownership claim between parent and forked child (fixes S2-R30 P1 #1):
            if `ex.submit()` enqueued this child and then raised, parent and child arbitrate
            through this shared lock so carried-over builders are published ONCE, never twice.
            """
            if handoff_claim is None:
                return True
            h_lock, h_state = handoff_claim
            with h_lock:
                cur_owner = h_state.get("owner")
                if cur_owner is None:
                    h_state["owner"] = "child"
                    return True
                return cur_owner == "child"

        def _publish_prestart_builder_telemetry_if_any(
            *,
            status_label: str = "aborted_before_start",
            aborted_flag: bool = True,
            exc_obj: Optional[BaseException] = None,
        ) -> None:
            nonlocal branch_telemetry_published
            if branch_telemetry_published:
                return
            if not _claim_handoff_as_child():
                return
            branch_telemetry_published = True
            pre_comp_by_name: Dict[str, Tuple[Any, ...]] = {}
            pre_sum_agg = _aggregate_group_summarizer_telemetry(
                subgroup, builders, compaction_events_out=pre_comp_by_name
            )
            if int(pre_sum_agg.get("summarizer_calls_issued", 0)) > 0:
                pre_comp_by_h = {
                    hn: _serialize_compaction_events(cevs)
                    for hn, cevs in pre_comp_by_name.items()
                }
                pre_comp_flat = [
                    ev_d
                    for hn in pre_sum_agg["active_group_harnesses"]
                    for ev_d in pre_comp_by_h.get(hn, [])
                ]
                pre_snap: Dict[str, Any] = {
                    "harness_name": subgroup[0].name,
                    "task_id": ("<redacted>" if redact_task_ids else task.task_id),
                    "status": status_label,
                    "timed_out": False,
                    "aborted_by_sibling": aborted_flag,
                    "llm_calls_issued": 0,
                    "llm_calls_completed": 0,
                    "llm_calls_failed": 0,
                    "llm_calls_outstanding": 0,
                    "callback_still_running": False,
                    "has_unknown_llm_usage": False,
                    "prompt_tokens_total": 0,
                    "completion_tokens_total": 0,
                    "kv_cached_tokens_total": 0,
                    "completed_prompt_tokens_total": 0,
                    "completed_completion_tokens_total": 0,
                    "completed_kv_cached_tokens_total": 0,
                    "llm_wall_ms": 0.0,
                    "actions_recorded": len(prefix_turns),
                    "terminal_reason": ("exception" if exc_obj is not None else "aborted_by_sibling"),
                    "compaction_events_count": len(pre_comp_flat),
                    "compaction_events": pre_comp_flat,
                    "compaction_events_by_harness": pre_comp_by_h,
                    **pre_sum_agg,
                }
                if exc_obj is not None:
                    pre_snap["exception_type"] = type(exc_obj).__name__
                with t_lock:
                    task_counters[task.task_id].setdefault("failed_branch_telemetry", []).append(pre_snap)

        try:
            with cond:
                if branch_job is not None:
                    if branch_job["state"] == "aborted_queued" or abort_event.is_set():
                        branch_job["state"] = "skipped"
                        _publish_prestart_builder_telemetry_if_any()
                        return
                    branch_job["state"] = "started"
                    branch_job["thread"] = threading.current_thread()
                elif abort_event.is_set():
                    _publish_prestart_builder_telemetry_if_any()
                    return
            if not _claim_handoff_as_child():
                return
            s_idx = slot_q.get()
            if abort_event.is_set():
                _publish_prestart_builder_telemetry_if_any()
                return
            with t_lock:
                b_seq = task_branch_seq[task.task_id][0]
                task_branch_seq[task.task_id][0] += 1

            scoped_llm = llm.scoped_client(
                arm_tag=experiment_prefix,
                task_id=("" if redact_task_ids else task.task_id),
                branch_name=f"b{b_seq}_{subgroup[0].name}",
                request_kind="main",
            )
            with cond:
                if branch_job is not None:
                    branch_job["sc"] = scoped_llm
                active_clients.append(scoped_llm)
                if abort_event.is_set():
                    scoped_llm.cancel_active()
                    _publish_prestart_builder_telemetry_if_any()
                    return

            active_group: List[HarnessConfig] = list(subgroup)
            n_prefix = len(prefix_turns)
            group_turns: List[Tuple[str, str, str, bool]] = list(prefix_turns)
            group_prompt_hashes: List[str] = list(prefix_prompt_hashes)
            group_prompt_counts: List[int] = list(prefix_prompt_counts)
            group_comp_hashes: List[str] = list(prefix_comp_hashes)
            group_comp_counts: List[int] = list(prefix_comp_counts)
            group_asst_outputs: List[str] = list(prefix_asst_outputs)
            replay_issued = 0
            replay_completed = 0
            replay_verified = 0
            replay_t_start: Optional[float] = None
            replay_t_end: Optional[float] = None
            replay_mismatch_msg: Optional[str] = None
            last_asst: List[Optional[str]] = [None]
            last_action: List[Optional[str]] = [None]
            term_reason = "step_limit_reached"
            term_prompt_hash: Optional[str] = None
            term_prompt_count: Optional[int] = None
            term_sum_overflow: Optional[int] = None
            term_meta_by_name: Dict[str, Tuple[str, str, int, Optional[int]]] = {}

            tel_lock = threading.Lock()
            ownership_sealed = False
            pending_failed_handoffs: List[Tuple[set[str], Tuple[threading.Lock, Dict[str, Optional[str]]]]] = []
            llm_calls_issued = 0
            llm_calls_completed = 0
            llm_calls_failed = 0
            prompt_toks_total = 0
            comp_toks_total = 0
            kv_toks_total = 0
            llm_wall_ms = 0.0

            # Bind REAL `builder.summarizer` interface to THIS branch's scoped client!
            for h in active_group:
                if h.strategy == "working_memory":
                    builders[h.name].summarizer = make_live_sglang_summarizer(
                        scoped_llm, tokenizer, decode_seed=h.decode_seed
                    )

            def _step_cb(step_idx: int, last_out: str, last_ok: bool) -> Optional[str]:
                nonlocal active_group, replay_issued, replay_completed, replay_verified
                nonlocal replay_t_start, replay_t_end, replay_mismatch_msg
                nonlocal term_reason, term_prompt_hash, term_prompt_count, term_sum_overflow
                nonlocal llm_calls_issued, llm_calls_completed, llm_calls_failed
                nonlocal prompt_toks_total, comp_toks_total, kv_toks_total, llm_wall_ms

                if ownership_sealed or abort_event.is_set():
                    return None

                if step_idx > 1 and (step_idx - 1) <= n_prefix:
                    if bool(last_ok):
                        replay_completed += 1
                    _, _, exp_out, exp_ok = prefix_turns[step_idx - 2]
                    if last_out != exp_out or bool(last_ok) != bool(exp_ok):
                        replay_mismatch_msg = (
                            f"Fork prefix replay mismatch at step {step_idx - 1} for {active_group[0].name}: "
                            f"ok=({last_ok} vs {exp_ok})"
                        )
                        if replay_t_start is not None and replay_t_end is None:
                            replay_t_end = time.monotonic()
                        return None
                    replay_verified += 1
                    if (step_idx - 1) == n_prefix and replay_t_start is not None and replay_t_end is None:
                        replay_t_end = time.monotonic()
                elif step_idx > n_prefix + 1 and last_action[0] is not None and last_asst[0] is not None:
                    with tel_lock:
                        group_turns.append((last_asst[0], last_action[0], last_out, bool(last_ok)))
                    if len(active_group) > 1:
                        with t_lock:
                            task_counters[task.task_id]["shared_tool_turns"] += 1
                    for h in active_group:
                        builders[h.name].record_turn(step_idx - 1, last_asst[0], last_out)

                if step_idx <= n_prefix:
                    if step_idx == 1:
                        replay_t_start = time.monotonic()
                    _, act_code, _, _ = prefix_turns[step_idx - 1]
                    replay_issued += 1
                    return act_code

                rps = {h.name: builders[h.name].build_next_prompt() for h in active_group}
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
                    # Transfer child builder ownership atomically under `tel_lock` AND refuse handoff
                    # if the parent's terminal/timeout snapshot already sealed ownership (fixes S2-R26
                    # & S2-R27 Dim 3: prevents BOTH handoff-before-snapshot AND snapshot-before-handoff
                    # from ever double-counting a completed summary!).
                    with tel_lock:
                        if ownership_sealed or abort_event.is_set():
                            return None
                        snap_turns = tuple(group_turns)
                        snap_hashes = tuple(group_prompt_hashes)
                        snap_pcounts = tuple(group_prompt_counts)
                        snap_chashes = tuple(group_comp_hashes)
                        snap_ccounts = tuple(group_comp_counts)
                        snap_asst = tuple(group_asst_outputs)
                        for sig in buckets_order[1:]:
                            child_group = tuple(buckets[sig])
                            child_builders = {ch.name: builders[ch.name] for ch in child_group}
                            # Reset child summarizer to fail-closed placeholder until child binds its own scoped client!
                            for ch in child_group:
                                if ch.strategy == "working_memory":
                                    child_builders[ch.name].summarizer = _unbound_branch_summarizer
                            h_claim: Tuple[threading.Lock, Dict[str, Optional[str]]] = (
                                threading.Lock(),
                                {"owner": None},
                            )
                            submitted_child = _submit_branch(
                                ex,
                                t_idx,
                                child_group,
                                child_builders,
                                snap_turns,
                                snap_hashes,
                                snap_pcounts,
                                snap_chashes,
                                snap_ccounts,
                                snap_asst,
                                step_idx,
                                handoff_claim=h_claim,
                            )
                            child_names = {ch.name for ch in child_group}
                            if submitted_child:
                                active_group = [h for h in active_group if h.name not in child_names]
                            else:
                                # `ex.submit()` raised after possibly enqueueing the child; arbitrate
                                # exactly-once ownership on exit via `h_claim` (fixes S2-R30 P1 #1)!
                                pending_failed_handoffs.append((child_names, h_claim))

                ref_rp = rps[active_group[0].name]
                if ref_rp.is_terminal:
                    with tel_lock:
                        term_reason = ref_rp.terminal_reason or "step_limit_reached"
                        term_prompt_hash = _hash_tokens(ref_rp.token_ids)
                        term_prompt_count = ref_rp.token_count
                        term_sum_overflow = ref_rp.summarizer_overflow_input_tokens
                        for h_t in active_group:
                            rp_t = rps[h_t.name]
                            term_meta_by_name[h_t.name] = (
                                rp_t.terminal_reason or "step_limit_reached",
                                _hash_tokens(rp_t.token_ids),
                                rp_t.token_count,
                                rp_t.summarizer_overflow_input_tokens,
                            )
                    return None

                p_hash = _hash_tokens(ref_rp.token_ids)
                with tel_lock:
                    if ownership_sealed or abort_event.is_set():
                        return None
                    group_prompt_hashes.append(p_hash)
                    group_prompt_counts.append(len(ref_rp.token_ids))
                    llm_calls_issued += 1
                try:
                    assert scoped_llm is not None
                    resp = scoped_llm.generate_from_token_ids(
                        token_ids=ref_rp.token_ids,
                        rendered_text=ref_rp.rendered_text,
                        max_generation_tokens=active_group[0].max_generation_tokens,
                        temperature=active_group[0].temperature,
                        top_p=active_group[0].top_p,
                        decode_seed=active_group[0].decode_seed,
                    )
                except BaseException:
                    with tel_lock:
                        llm_calls_failed += 1
                    raise
                if resp.completion_token_ids is None:
                    with tel_lock:
                        llm_calls_failed += 1
                    raise RuntimeError("Live LLMResponse missing raw completion_token_ids.")
                c_hash = _hash_tokens(resp.completion_token_ids)
                is_first_root_call = False
                with tel_lock:
                    llm_calls_completed += 1
                    is_first_root_call = (llm_calls_completed == 1 and n_prefix == 0)
                    prompt_toks_total += resp.prompt_tokens
                    comp_toks_total += resp.completion_tokens
                    kv_toks_total += resp.kv_cached_tokens
                    llm_wall_ms += resp.wall_ms
                    group_comp_hashes.append(c_hash)
                    group_comp_counts.append(resp.completion_tokens)
                    group_asst_outputs.append(resp.assistant_text)
                    last_asst[0] = resp.assistant_text
                    if resp.action_code is None:
                        term_reason = "agent_done"
                    else:
                        last_action[0] = resp.action_code
                if is_first_root_call:
                    with ft_lock:
                        first_touches.append({
                            "branch_name": active_group[0].name,
                            "prompt_tokens": int(resp.prompt_tokens),
                            "cached_tokens": int(resp.kv_cached_tokens),
                        })
                if len(active_group) > 1:
                    with t_lock:
                        task_counters[task.task_id]["shared_llm_generations"] += 1
                if resp.action_code is None:
                    return None
                return resp.action_code

            exp_name = f"{experiment_prefix}_t{t_idx}_b{b_seq}_{active_group[0].name}"
            def _resolve_parent_owned_group_locked(raw_group: Sequence[HarnessConfig]) -> Tuple[HarnessConfig, ...]:
                """Claim any unowned failed-submit child handoffs as parent, excluding any already claimed by child."""
                excluded: set[str] = set()
                for c_names, (h_lock, h_state) in pending_failed_handoffs:
                    with h_lock:
                        cur_owner = h_state.get("owner")
                        if cur_owner is None:
                            h_state["owner"] = "parent"
                        elif cur_owner == "child":
                            excluded.update(c_names)
                return tuple(h for h in raw_group if h.name not in excluded)

            fork_timeout_cb = scoped_llm.make_timeout_callback()
            try:
                eval_res = pool.run_interactive_session(
                    slot_index=s_idx,
                    task_id=task.task_id,
                    experiment_name=exp_name,
                    step_callback=_step_cb,
                    max_steps=max(h.max_steps for h in subgroup) + 1,
                    step_timeout_s=step_timeout_s,
                    receive_step_status=True,
                    task_timeout_s=task_timeout_s,
                    on_callback_timeout=fork_timeout_cb,
                )
            except BaseException as exc:
                # Close dispatch gate BEFORE sealing ownership under `tel_lock` + all `_summ_lock`s
                # at ONE common logical cutoff (fixes S2-R21, S2-R24, S2-R25 & S2-R30 P0-2)!
                _close_fk_g = getattr(fork_timeout_cb, "close_gate", None)
                if callable(_close_fk_g):
                    try:
                        _close_fk_g()
                    except Exception:
                        pass
                with tel_lock:
                    ownership_sealed = True
                    ex_active_group = _resolve_parent_owned_group_locked(active_group)
                    ex_actions_n = len(group_turns)
                    ex_issued = llm_calls_issued
                    ex_completed = llm_calls_completed
                    ex_failed = llm_calls_failed
                    ex_outstanding = max(0, ex_issued - ex_completed - ex_failed)
                    ex_prompt_toks = prompt_toks_total
                    ex_comp_toks = comp_toks_total
                    ex_kv_toks = kv_toks_total
                    ex_llm_wall_ms = llm_wall_ms
                    ex_term_reason = term_reason
                    ex_comp_events_by_name: Dict[str, Tuple[Any, ...]] = {}
                    ex_sum_agg = _aggregate_group_summarizer_telemetry(
                        ex_active_group, builders, compaction_events_out=ex_comp_events_by_name
                    )
                ex_cb_running = bool(pool.outstanding_callback_count > 0)
                ex_comp_by_h = {
                    hn: _serialize_compaction_events(cevs)
                    for hn, cevs in ex_comp_events_by_name.items()
                }
                ex_comp_flat = [
                    ev_d
                    for hn in ex_sum_agg["active_group_harnesses"]
                    for ev_d in ex_comp_by_h.get(hn, [])
                ]
                ex_snapshot: Dict[str, Any] = {
                    "harness_name": (ex_active_group[0].name if ex_active_group else subgroup[0].name),
                    "task_id": ("<redacted>" if redact_task_ids else task.task_id),
                    "status": "exception",
                    "exception_type": type(exc).__name__,
                    "timed_out": False,
                    "llm_calls_issued": ex_issued,
                    "llm_calls_completed": ex_completed,
                    "llm_calls_failed": ex_failed,
                    "llm_calls_outstanding": ex_outstanding,
                    "callback_still_running": ex_cb_running,
                    "has_unknown_llm_usage": True,
                    "prompt_tokens_total": None,
                    "completion_tokens_total": None,
                    "kv_cached_tokens_total": None,
                    "completed_prompt_tokens_total": ex_prompt_toks,
                    "completed_completion_tokens_total": ex_comp_toks,
                    "completed_kv_cached_tokens_total": ex_kv_toks,
                    "llm_wall_ms": ex_llm_wall_ms,
                    "actions_recorded": ex_actions_n,
                    "terminal_reason": ex_term_reason,
                    "compaction_events_count": len(ex_comp_flat),
                    "compaction_events": ex_comp_flat,
                    "compaction_events_by_harness": ex_comp_by_h,
                    **ex_sum_agg,
                }
                with t_lock:
                    task_counters[task.task_id].setdefault("failed_branch_telemetry", []).append(
                        dict(ex_snapshot)
                    )
                branch_telemetry_published = True
                try:
                    exc.telemetry_snapshot = dict(ex_snapshot)  # type: ignore[attr-defined]
                except Exception:
                    pass
                raise
            # Freeze synchronized per-branch main + ALL active builders' summarizer telemetry
            # IMMEDIATELY on return at ONE common logical cutoff under `tel_lock` + all `_summ_lock`s
            # (fixes S2-R20, S2-R24 & S2-R25 Dim 3)!
            with tel_lock:
                ownership_sealed = True
                snap_active_group = _resolve_parent_owned_group_locked(active_group)
                actions_t = tuple(a for (_, a, _, _) in group_turns)
                tool_outs_t = tuple(o for (_, _, o, _) in group_turns)
                statuses_t = tuple(st for (_, _, _, st) in group_turns)
                hashes_t = tuple(group_prompt_hashes)
                pcounts_t = tuple(group_prompt_counts)
                comp_hashes_t = tuple(group_comp_hashes)
                comp_counts_t = tuple(group_comp_counts)
                asst_t = tuple(group_asst_outputs)
                snap_issued = llm_calls_issued
                snap_completed = llm_calls_completed
                snap_failed = llm_calls_failed
                snap_outstanding = max(0, snap_issued - snap_completed - snap_failed)
                snap_prompt_toks = prompt_toks_total
                snap_comp_toks = comp_toks_total
                snap_kv_toks = kv_toks_total
                snap_llm_wall_ms = llm_wall_ms
                snap_term_reason = term_reason
                snap_term_prompt_hash = term_prompt_hash
                snap_term_prompt_count = term_prompt_count
                snap_term_sum_overflow = term_sum_overflow
                snap_term_meta_by_name = dict(term_meta_by_name)
                snap_comp_events_by_name: Dict[str, Tuple[Any, ...]] = {}
                snap_sum_agg = _aggregate_group_summarizer_telemetry(
                    snap_active_group, builders, compaction_events_out=snap_comp_events_by_name
                )
            snap_has_unknown = (snap_failed > 0) or (snap_outstanding > 0) or bool(eval_res.callback_still_running)
            snap_comp_by_h = {
                hn: _serialize_compaction_events(cevs)
                for hn, cevs in snap_comp_events_by_name.items()
            }
            snap_comp_flat = [
                ev_d
                for hn in snap_sum_agg["active_group_harnesses"]
                for ev_d in snap_comp_by_h.get(hn, [])
            ]
            branch_telemetry_snapshot: Dict[str, Any] = {
                "harness_name": (snap_active_group[0].name if snap_active_group else subgroup[0].name),
                "task_id": ("<redacted>" if redact_task_ids else task.task_id),
                "status": eval_res.status,
                "tgc_pass": eval_res.tgc_pass,
                "timed_out": bool(eval_res.timed_out),
                "llm_calls_issued": snap_issued,
                "llm_calls_completed": snap_completed,
                "llm_calls_failed": snap_failed,
                "llm_calls_outstanding": snap_outstanding,
                "callback_still_running": bool(eval_res.callback_still_running),
                "has_unknown_llm_usage": snap_has_unknown,
                "prompt_tokens_total": (None if snap_has_unknown else snap_prompt_toks),
                "completion_tokens_total": (None if snap_has_unknown else snap_comp_toks),
                "kv_cached_tokens_total": (None if snap_has_unknown else snap_kv_toks),
                "completed_prompt_tokens_total": snap_prompt_toks,
                "completed_completion_tokens_total": snap_comp_toks,
                "completed_kv_cached_tokens_total": snap_kv_toks,
                "llm_wall_ms": snap_llm_wall_ms,
                "actions_recorded": len(actions_t),
                "terminal_reason": snap_term_reason,
                "compaction_events_count": len(snap_comp_flat),
                "compaction_events": snap_comp_flat,
                "compaction_events_by_harness": snap_comp_by_h,
                **snap_sum_agg,
            }

            if abort_event.is_set():
                # Publish started sibling branch's synchronized snapshot BEFORE abort-return
                # so concurrent issued/outstanding work is NEVER dropped (fixes S2-R25 P0-5)!
                aborted_snap = dict(branch_telemetry_snapshot)
                aborted_snap["aborted_by_sibling"] = True
                with t_lock:
                    task_counters[task.task_id].setdefault("failed_branch_telemetry", []).append(
                        aborted_snap
                    )
                branch_telemetry_published = True
                return
            replay_ms = 0.0
            if replay_t_start is not None:
                end_t = replay_t_end if replay_t_end is not None else time.monotonic()
                replay_ms = max(0.0, (end_t - replay_t_start) * 1000.0)

            def _raise_with_telemetry(msg: str) -> None:
                nonlocal branch_telemetry_published
                with t_lock:
                    task_counters[task.task_id].setdefault("failed_branch_telemetry", []).append(
                        dict(branch_telemetry_snapshot)
                    )
                branch_telemetry_published = True
                err = RuntimeError(
                    f"{msg} [telemetry: issued={snap_issued}, completed={snap_completed}, "
                    f"failed={snap_failed}, outstanding={snap_outstanding}, "
                    f"callback_still_running={bool(eval_res.callback_still_running)}, "
                    f"has_unknown_llm_usage={snap_has_unknown}, "
                    f"summarizer_issued={snap_sum_agg['summarizer_calls_issued']}, "
                    f"has_unknown_summarizer_usage={snap_sum_agg['has_unknown_summarizer_usage']}]"
                )
                err.telemetry_snapshot = dict(branch_telemetry_snapshot)  # type: ignore[attr-defined]
                raise err

            if replay_mismatch_msg is not None:
                _raise_with_telemetry(replay_mismatch_msg)
            if eval_res.status != "ok" or eval_res.timed_out or eval_res.error is not None:
                err_s = "<redacted>" if redact_task_ids else repr(eval_res.error)
                _raise_with_telemetry(
                    f"Forked branch ({'redacted' if redact_task_ids else task.task_id}, {snap_active_group[0].name}) failed: "
                    f"status={eval_res.status!r}, timed_out={eval_res.timed_out!r}, error={err_s}"
                )
            if expected_digest_kind is not None and eval_res.digest_kind != expected_digest_kind:
                _raise_with_telemetry(
                    f"Forked branch digest_kind={eval_res.digest_kind!r} != expected {expected_digest_kind!r}."
                )
            if type(eval_res.tgc_pass) is not int or eval_res.tgc_pass not in (0, 1):
                _raise_with_telemetry(
                    f"Invalid non-binary tgc_pass={eval_res.tgc_pass!r} on forked branch "
                    f"({'redacted' if redact_task_ids else task.task_id}, {snap_active_group[0].name})."
                )
            b_lead = builders[snap_active_group[0].name]
            lead_sum = snap_sum_agg["per_harness_summarizer_telemetry"][snap_active_group[0].name]
            lead_trace = BranchExecutionTrace(
                harness_name=snap_active_group[0].name,
                task_id=task.task_id,
                eval_result=eval_res,
                prompt_token_hashes=hashes_t,
                completion_token_hashes=comp_hashes_t,
                completion_token_counts=comp_counts_t,
                assistant_outputs=asst_t,
                actions=actions_t,
                tool_outputs=tool_outs_t,
                step_statuses=statuses_t,
                terminal_reason=snap_term_reason,
                llm_calls_attributed=snap_completed,
                prompt_tokens_total=(None if snap_has_unknown else snap_prompt_toks),
                completion_tokens_total=(None if snap_has_unknown else snap_comp_toks),
                kv_cached_tokens_total=(None if snap_has_unknown else snap_kv_toks),
                llm_simulated_or_wall_ms=snap_llm_wall_ms,
                summarizer_calls=int(lead_sum["completed"]),
                summarizer_prompt_tokens=lead_sum["prompt_tokens"],
                summarizer_completion_tokens=lead_sum["completion_tokens"],
                summarizer_wall_ms=float(lead_sum["wall_ms"]),
                compaction_events=snap_comp_events_by_name.get(snap_active_group[0].name, ()),
                fork_step=fork_step_in,
                fork_replay_issued=replay_issued,
                fork_replay_completed=replay_completed,
                fork_replay_verified=replay_verified,
                fork_replay_ms=replay_ms,
                shared_failure_from=None,
                llm_calls_issued=snap_issued,
                llm_calls_completed=snap_completed,
                llm_calls_failed=snap_failed,
                llm_calls_outstanding=snap_outstanding,
                has_unknown_llm_usage=snap_has_unknown,
                summarizer_calls_issued=int(lead_sum["issued"]),
                summarizer_calls_completed=int(lead_sum["completed"]),
                summarizer_calls_failed=int(lead_sum["failed"]),
                summarizer_calls_outstanding=int(lead_sum["outstanding"]),
                has_unknown_summarizer_usage=bool(lead_sum["has_unknown_usage"]),
                summarizer_min_sent_prompt_tokens=int(lead_sum["min_sent_prompt_tokens"]),
                shared_worker_leader=None,
                prompt_token_counts=pcounts_t,
                terminal_prompt_token_hash=snap_term_prompt_hash,
                terminal_prompt_token_count=snap_term_prompt_count,
                terminal_summarizer_overflow_input_tokens=snap_term_sum_overflow,
                max_generation_tokens=snap_active_group[0].max_generation_tokens,
                completed_prompt_tokens_total=snap_prompt_toks,
                completed_completion_tokens_total=snap_comp_toks,
                completed_kv_cached_tokens_total=snap_kv_toks,
                completed_summarizer_prompt_tokens=int(lead_sum["completed_prompt_tokens"]),
                completed_summarizer_completion_tokens=int(lead_sum["completed_completion_tokens"]),
            )
            _require_strict_ok_binary_outcome(
                lead_trace, expected_digest_kind=expected_digest_kind, redact_task_id=redact_task_ids
            )

            with t_lock:
                task_traces[task.task_id][snap_active_group[0].name] = lead_trace
                for follower in snap_active_group[1:]:
                    b_f = builders[follower.name]
                    f_sum = snap_sum_agg["per_harness_summarizer_telemetry"][follower.name]
                    f_tm = snap_term_meta_by_name.get(follower.name)
                    f_term_reason = f_tm[0] if f_tm is not None else snap_term_reason
                    f_term_hash = f_tm[1] if f_tm is not None else snap_term_prompt_hash
                    f_term_count = f_tm[2] if f_tm is not None else snap_term_prompt_count
                    f_term_sum_ov = f_tm[3] if f_tm is not None else snap_term_sum_overflow
                    task_traces[task.task_id][follower.name] = BranchExecutionTrace(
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
                        prompt_tokens_total=0,
                        completion_tokens_total=0,
                        kv_cached_tokens_total=0,
                        llm_simulated_or_wall_ms=0.0,
                        summarizer_calls=int(f_sum["completed"]),
                        summarizer_prompt_tokens=f_sum["prompt_tokens"],
                        summarizer_completion_tokens=f_sum["completion_tokens"],
                        summarizer_wall_ms=float(f_sum["wall_ms"]),
                        compaction_events=snap_comp_events_by_name.get(follower.name, ()),
                        fork_step=fork_step_in,
                        fork_replay_issued=0,
                        fork_replay_completed=0,
                        fork_replay_verified=0,
                        fork_replay_ms=0.0,
                        shared_failure_from=None,
                        llm_calls_issued=0,
                        llm_calls_completed=0,
                        llm_calls_failed=0,
                        llm_calls_outstanding=0,
                        has_unknown_llm_usage=False,
                        summarizer_calls_issued=int(f_sum["issued"]),
                        summarizer_calls_completed=int(f_sum["completed"]),
                        summarizer_calls_failed=int(f_sum["failed"]),
                        summarizer_calls_outstanding=int(f_sum["outstanding"]),
                        has_unknown_summarizer_usage=bool(f_sum["has_unknown_usage"]),
                        summarizer_min_sent_prompt_tokens=int(f_sum["min_sent_prompt_tokens"]),
                        shared_worker_leader=snap_active_group[0].name,
                        prompt_token_counts=pcounts_t,
                        terminal_prompt_token_hash=f_term_hash,
                        terminal_prompt_token_count=f_term_count,
                        terminal_summarizer_overflow_input_tokens=f_term_sum_ov,
                        max_generation_tokens=follower.max_generation_tokens,
                        completed_prompt_tokens_total=0,
                        completed_completion_tokens_total=0,
                        completed_kv_cached_tokens_total=0,
                        completed_summarizer_prompt_tokens=int(f_sum["completed_prompt_tokens"]),
                        completed_summarizer_completion_tokens=int(f_sum["completed_completion_tokens"]),
                    )
            branch_telemetry_published = True
        except BaseException as exc:
            # Ensure ANY failure after claiming builders (e.g. `scoped_client()` or `slot_q.get()`
            # failing BEFORE `run_interactive_session`) still publishes carried summarizer usage
            # exactly once (fixes S2-R31 P0-5)!
            if not branch_telemetry_published:
                _publish_prestart_builder_telemetry_if_any(
                    status_label="exception",
                    aborted_flag=False,
                    exc_obj=exc,
                )
            _trigger_abort(exc)
        finally:
            if not branch_telemetry_published:
                _publish_prestart_builder_telemetry_if_any()
            if scoped_llm is not None:
                with cond:
                    try:
                        active_clients.remove(scoped_llm)
                    except ValueError:
                        pass
            if s_idx is not None:
                slot_q.put(s_idx)
            with cond:
                if branch_job is not None:
                    if branch_job["state"] == "started":
                        branch_job["state"] = "finished"
                    branch_job["done"].set()
                if in_flight_accounted is None or in_flight_accounted[0]:
                    if in_flight_accounted is not None:
                        in_flight_accounted[0] = False
                    in_flight[0] -= 1
                still_active_f = any(
                    bj["state"] == "started" and not bj["done"].is_set()
                    for bj in registered_branch_jobs
                )
                if in_flight[0] <= 0 or errors:
                    cond.notify_all()
            if branch_job is not None:
                late_cb_payload: Optional[Dict[str, Any]] = None
                with late_reconcile_lock_f:
                    if fork_aborted_with_active[0] and branch_job["job_id"] not in late_reconciled_branch_ids:
                        late_reconciled_branch_ids.add(branch_job["job_id"])
                        u_late_f = _read_scoped_usage_snapshot(scoped_llm)
                        sum_late_f = _aggregate_group_summarizer_telemetry(subgroup, builders)
                        has_unk_f = bool(u_late_f["calls_failed"] > 0 or u_late_f["calls_outstanding"] > 0)
                        late_cb_payload = {
                            "job_id": int(branch_job["job_id"]),
                            "task_id": ("<redacted>" if redact_task_ids else task.task_id),
                            "harness_name": branch_job["harness_name"],
                            "status": "late_completion_reconciled",
                            "late_completion_reconciled": True,
                            "worker_still_active": False,
                            "timed_out": False,
                            "llm_calls_issued": u_late_f["calls_issued"],
                            "llm_calls_completed": u_late_f["calls_completed"],
                            "llm_calls_failed": u_late_f["calls_failed"],
                            "llm_calls_outstanding": u_late_f["calls_outstanding"],
                            "has_unknown_llm_usage": has_unk_f,
                            "prompt_tokens_total": (
                                None if has_unk_f else u_late_f["completed_prompt_tokens"]
                            ),
                            "completion_tokens_total": (
                                None if has_unk_f else u_late_f["completed_completion_tokens"]
                            ),
                            "kv_cached_tokens_total": (
                                None if has_unk_f else u_late_f["completed_kv_cached_tokens"]
                            ),
                            "completed_prompt_tokens_total": u_late_f["completed_prompt_tokens"],
                            "completed_completion_tokens_total": u_late_f["completed_completion_tokens"],
                            "completed_kv_cached_tokens_total": u_late_f["completed_kv_cached_tokens"],
                            **sum_late_f,
                        }
                        late_reconciled_branch_snaps.append(dict(late_cb_payload))
                        if not still_active_f:
                            try:
                                llm.set_record_request_intervals(False)
                            except Exception:
                                pass
                if late_cb_payload is not None and callable(on_late_reconcile):
                    try:
                        on_late_reconcile(dict(late_cb_payload))
                    except Exception:
                        pass

    def _attach_fork_cohort_telemetry(exc_obj: BaseException) -> None:
        all_failed_snaps: List[Dict[str, Any]] = []
        all_completed_snaps: List[Dict[str, Any]] = []
        for tid_k, tc in task_counters.items():
            with task_locks[tid_k]:
                for sn in tc.get("failed_branch_telemetry", []):  # type: ignore[union-attr]
                    all_failed_snaps.append(dict(sn))
                for tr_c in task_traces.get(tid_k, {}).values():
                    all_completed_snaps.append(
                        _trace_telemetry_snapshot(tr_c, redact_task_id=redact_task_ids)
                    )
        if all_failed_snaps:
            try:
                exc_obj.failed_branch_telemetry = tuple(all_failed_snaps)  # type: ignore[attr-defined]
                if not hasattr(exc_obj, "telemetry_snapshot"):
                    exc_obj.telemetry_snapshot = dict(all_failed_snaps[0])  # type: ignore[attr-defined]
            except Exception:
                pass
        if all_completed_snaps:
            try:
                exc_obj.completed_branch_telemetry = tuple(all_completed_snaps)  # type: ignore[attr-defined]
            except Exception:
                pass
        cohort_snaps = tuple(all_failed_snaps) + tuple(all_completed_snaps)
        if cohort_snaps:
            try:
                exc_obj.cohort_branch_telemetry = cohort_snaps  # type: ignore[attr-defined]
            except Exception:
                pass

    unaccounted_started_branches: List[int] = []
    try:
        # Start abort deadline at FIRST fault and NEVER block inside `ThreadPoolExecutor.__exit__(wait=True)`
        # before running bounded drain & persisting active-worker receipts (fixes S2-R32 P0-3 & S2-R34 P0-3)!
        ex_f: Optional[ThreadPoolExecutor] = None
        try:
            ex_f = ThreadPoolExecutor(max_workers=pool.num_workers)
            try:
                for t_idx, task in enumerate(tasks):
                    if abort_event.is_set():
                        break
                    init_builders = {
                        h.name: HarnessContextBuilder(
                            h,
                            task.task_id,
                            task.instruction,
                            tokenizer,
                            summarizer=(_unbound_branch_summarizer if h.strategy == "working_memory" else None),
                        )
                        for h in harnesses_snap
                    }
                    _submit_branch(
                        ex_f,
                        t_idx,
                        harnesses_snap,
                        init_builders,
                        (),
                        (),
                        (),
                        (),
                        (),
                        (),
                        None,
                    )
                with cond:
                    while in_flight[0] > 0 and not abort_event.is_set() and not errors:
                        cond.wait(timeout=0.05)
            except BaseException as loop_exc:
                _trigger_abort(loop_exc)
            if not errors and not abort_event.is_set():
                ex_f.__exit__(None, None, None)
            else:
                ex_f.shutdown(wait=False, cancel_futures=True)
        except BaseException as exec_exit_exc:
            _trigger_abort(exec_exit_exc)
            if ex_f is not None:
                try:
                    ex_f.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass

        # Drain EVERY actually-started branch worker (registered OR unregistered!) starting from the
        # exact first-fault timestamp BEFORE attaching telemetry or disabling interval recording!
        drain_base_f = abort_started_mono_f[0] if abort_started_mono_f[0] is not None else time.monotonic()
        drain_deadline_f = drain_base_f + max(5.0, min(60.0, float(step_timeout_s)))
        try:
            while True:
                with cond:
                    pending_b = [
                        bj for bj in registered_branch_jobs
                        if bj["state"] == "started" and not bj["done"].is_set()
                    ]
                    if not pending_b and in_flight[0] <= 0:
                        break
                    rem_df = drain_deadline_f - time.monotonic()
                    if rem_df <= 0.0:
                        break
                    for ac in list(active_clients):
                        ac.cancel_active()
                    cond.wait(timeout=min(0.05, rem_df))
            with cond:
                branch_threads = [bj.get("thread") for bj in registered_branch_jobs]
            for t_b in branch_threads:
                if t_b is not None and t_b is not threading.current_thread() and t_b.is_alive():
                    rem_jb = max(0.0, drain_deadline_f - time.monotonic())
                    if rem_jb > 0.0:
                        t_b.join(timeout=min(5.0, rem_jb))
        except BaseException as drain_f_exc:
            _trigger_abort(drain_f_exc)

        with cond:
            unaccounted_started_branches = [
                idx_b
                for idx_b, bj in enumerate(registered_branch_jobs)
                if bj["state"] == "started" and not bj["done"].is_set()
            ]
        if unaccounted_started_branches:
            with late_reconcile_lock_f:
                fork_aborted_with_active[0] = True
            for idx_b in unaccounted_started_branches:
                bj_u = registered_branch_jobs[idx_b]
                tid_u = tasks[bj_u["t_idx"]].task_id
                u_snap_b = _read_scoped_usage_snapshot(bj_u.get("sc"))
                with task_locks[tid_u]:
                    task_counters[tid_u].setdefault("failed_branch_telemetry", []).append({
                        "harness_name": bj_u["harness_name"],
                        "task_id": ("<redacted>" if redact_task_ids else tid_u),
                        "job_id": idx_b,
                        "status": "worker_still_active_at_abort",
                        "worker_still_active": True,
                        "timed_out": False,
                        "llm_calls_issued": u_snap_b["calls_issued"],
                        "llm_calls_completed": u_snap_b["calls_completed"],
                        "llm_calls_failed": u_snap_b["calls_failed"],
                        "llm_calls_outstanding": u_snap_b["calls_outstanding"],
                        "has_unknown_llm_usage": True,
                        "prompt_tokens_total": None,
                        "completion_tokens_total": None,
                        "kv_cached_tokens_total": None,
                        "completed_prompt_tokens_total": u_snap_b["completed_prompt_tokens"],
                        "completed_completion_tokens_total": u_snap_b["completed_completion_tokens"],
                        "completed_kv_cached_tokens_total": u_snap_b["completed_kv_cached_tokens"],
                    })
            if not errors:
                errors.append(
                    RuntimeError(
                        f"Forked cohort aborted with unaccounted active branch worker(s): {unaccounted_started_branches}"
                    )
                )
        if errors:
            err0 = errors[0]
            if unaccounted_started_branches:
                try:
                    err0.unaccounted_started_workers = tuple(unaccounted_started_branches)  # type: ignore[attr-defined]
                    err0.late_reconciled_telemetry = late_reconciled_branch_snaps  # type: ignore[attr-defined]
                except Exception:
                    pass
            _attach_fork_cohort_telemetry(err0)
            raise err0

        try:
            makespan_ns = max(0, time.monotonic_ns() - t0_ns)
            makespan_ms = makespan_ns / 1_000_000.0
            intervals = llm.pop_request_intervals()
        except BaseException as fin_exc:
            # Attach completed cohort snapshots on controller-finalization exceptions such as
            # interrupted `pop_request_intervals()` as well as worker/reconciliation errors
            # (fixes S2-R31 P0-5)!
            _attach_fork_cohort_telemetry(fin_exc)
            raise
    finally:
        if not unaccounted_started_branches:
            llm.set_record_request_intervals(False)

    summaries: Dict[str, TaskExecutionSummary] = {}
    tot_p = tot_kv = tot_c = tot_calls = tot_sum = tot_sp = tot_sc = 0
    tot_rep_ms = 0.0
    for task in tasks:
        tmap = task_traces[task.task_id]
        t_calls = sum(t.llm_calls_attributed for t in tmap.values())
        t_sum_calls = sum(t.summarizer_calls for t in tmap.values())
        t_issued = sum(t.llm_calls_issued for t in tmap.values())
        t_completed = sum(t.llm_calls_completed for t in tmap.values())
        t_failed = sum(t.llm_calls_failed for t in tmap.values())
        t_rep = sum(t.fork_replay_ms for t in tmap.values())
        t_wall = sum(
            t.eval_result.timing.controller_wall_ms for t in tmap.values() if t.shared_worker_leader is None
        )
        summaries[task.task_id] = TaskExecutionSummary(
            task_id=task.task_id,
            mode="forked",
            schedule_mode="recursive_tree_fork_parallel_replay",
            roster_names=roster_names,
            roster_sha256=roster_sha,
            traces=tmap,
            total_llm_calls=t_calls,
            shared_llm_generations=task_counters[task.task_id]["shared_llm_generations"],
            shared_tool_turns=task_counters[task.task_id]["shared_tool_turns"],
            total_summarizer_calls=t_sum_calls,
            total_fork_replay_ms=t_rep,
            total_wall_ms=t_wall,
            total_llm_calls_issued=t_issued,
            total_llm_calls_completed=t_completed,
            total_llm_calls_failed=t_failed,
            total_llm_calls_outstanding=sum(t.llm_calls_outstanding for t in tmap.values()),
            has_unknown_usage=(
                (t_failed > 0)
                or (sum(t.llm_calls_outstanding for t in tmap.values()) > 0)
                or any(t.has_unknown_llm_usage or t.has_unknown_summarizer_usage for t in tmap.values())
            ),
            roster_configs=harnesses_snap,
        )
        tot_rep_ms += t_rep
        for tr in tmap.values():
            tot_p += tr.completed_prompt_tokens_total
            tot_kv += tr.completed_kv_cached_tokens_total
            tot_c += tr.completed_completion_tokens_total
            tot_calls += tr.llm_calls_completed
            tot_sum += tr.summarizer_calls
            tot_sp += tr.completed_summarizer_prompt_tokens
            tot_sc += tr.completed_summarizer_completion_tokens

    def _attach_fork_completed_and_raise(msg: str) -> None:
        comp_snaps_fk = tuple(
            _trace_telemetry_snapshot(tr_c, redact_task_id=redact_task_ids)
            for t_map in task_traces.values()
            for tr_c in t_map.values()
        )
        err_fk = RuntimeError(msg)
        if comp_snaps_fk:
            try:
                err_fk.completed_branch_telemetry = comp_snaps_fk  # type: ignore[attr-defined]
                err_fk.cohort_branch_telemetry = comp_snaps_fk  # type: ignore[attr-defined]
            except Exception:
                pass
        raise err_fk

    if len(intervals) != (tot_calls + tot_sum):
        _attach_fork_completed_and_raise(
            f"Forked arm request-interval reconciliation failed: "
            f"intervals={len(intervals)} != main({tot_calls}) + summarizer({tot_sum})."
        )
    iv_p = sum(r.prompt_tokens for r in intervals)
    iv_c = sum(r.completion_tokens for r in intervals)
    if iv_p != (tot_p + tot_sp) or iv_c != (tot_c + tot_sc):
        _attach_fork_completed_and_raise(
            f"Forked arm token reconciliation failed: intervals=({iv_p}, {iv_c}) "
            f"!= main+summarizer=({tot_p + tot_sp}, {tot_c + tot_sc})."
        )

    return CohortRunMetrics(
        mode="forked",
        first_touch_denominator_kind="per_physical_turn1_root",
        makespan_ms=makespan_ms,
        summaries_by_task_id=summaries,
        first_touch_calls=len(first_touches),
        first_touch_prompt_tokens=sum(x.get("prompt_tokens", 0) for x in first_touches),
        first_touch_cached_tokens=sum(x.get("cached_tokens", 0) for x in first_touches),
        total_prompt_tokens=tot_p,
        total_cached_tokens=tot_kv,
        total_completion_tokens=tot_c,
        total_summarizer_prompt_tokens=tot_sp,
        total_summarizer_completion_tokens=tot_sc,
        total_main_calls=tot_calls,
        total_summarizer_calls=tot_sum,
        total_fork_replay_ms=tot_rep_ms,
        request_intervals=intervals,
        first_touch_records=tuple(first_touches),
        makespan_ns=makespan_ns,
    )


def _sha256_file_prefix(path: pathlib.Path, num_bytes: int) -> str:
    h = hashlib.sha256()
    remaining = max(0, int(num_bytes))
    with path.open("rb") as fh:
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    if remaining != 0:
        raise RuntimeError(
            f"File {path} shorter than expected prefix length ({num_bytes} bytes)."
        )
    return h.hexdigest()


def _validate_stage_e_reveal_commit_v2(
    commit_rec: Any,
) -> Tuple[Tuple[Tuple[int, int, int], ...], bool, int, Optional[str]]:
    """
    Strictly validate the complete `stage_e_reveal_commit_v2` schema (fixes S2-R32 P1 #2 & P0-6):
      - `schema_version == "stage_e_reveal_commit_v2"`
      - `p1_committed` is a strict Python `bool`
      - `waves` is a list of waves, each wave a list of 3-int `[task_idx, cand_idx, binary_outcome]`
        cells with `task_idx >= 0`, `cand_idx >= 0`, `binary_outcome in (0, 1)`
      - `committed_wave_count` is a strict Python `int == len(waves)`
      - `committed_checkpoint_bytes` is a strict Python `int >= 0`
      - `committed_checkpoint_sha256` is a valid 64-lowercase-hex string whenever
        `committed_checkpoint_bytes > 0` (and either `None` or valid 64-lowercase-hex when 0).
    """
    if not isinstance(commit_rec, Mapping):
        raise RuntimeError("Authoritative Stage E reveal commit record is not a JSON object.")
    if commit_rec.get("schema_version") != "stage_e_reveal_commit_v2":
        raise RuntimeError(
            f"Malformed Stage E reveal commit record: expected schema_version='stage_e_reveal_commit_v2', "
            f"got {commit_rec.get('schema_version')!r}."
        )
    p1_raw = commit_rec.get("p1_committed")
    if type(p1_raw) is not bool:
        raise RuntimeError(
            f"Malformed Stage E reveal commit record: p1_committed must be strict bool, got {p1_raw!r}."
        )
    waves_raw = commit_rec.get("waves")
    wc_raw = commit_rec.get("committed_wave_count")
    if not isinstance(waves_raw, list) or type(wc_raw) is not int or wc_raw != len(waves_raw):
        raise RuntimeError(
            f"Malformed Stage E reveal commit record: invalid waves/committed_wave_count ({wc_raw!r})."
        )
    waves_norm: List[Tuple[Tuple[int, int, int], ...]] = []
    seen_reveal_coords: set[Tuple[int, int]] = set()
    for w_idx, w_raw in enumerate(waves_raw):
        if not isinstance(w_raw, list):
            raise RuntimeError(
                f"Malformed Stage E reveal commit record: wave[{w_idx}] must be a list, got {w_raw!r}."
            )
        cells_norm: List[Tuple[int, int, int]] = []
        for c_idx, cell_raw in enumerate(w_raw):
            if (
                not isinstance(cell_raw, list)
                or len(cell_raw) != 3
                or type(cell_raw[0]) is not int
                or type(cell_raw[1]) is not int
                or type(cell_raw[2]) is not int
                or cell_raw[0] < 0
                or cell_raw[1] < 0
                or cell_raw[2] not in (0, 1)
            ):
                raise RuntimeError(
                    f"Malformed Stage E reveal commit record: wave[{w_idx}][{c_idx}] must be "
                    f"[int>=0, int>=0, 0|1], got {cell_raw!r}."
                )
            coord_k = (cell_raw[0], cell_raw[1])
            if coord_k in seen_reveal_coords:
                raise RuntimeError(
                    f"Malformed Stage E reveal commit record: duplicate reveal coordinate "
                    f"{coord_k!r} in wave[{w_idx}][{c_idx}]."
                )
            seen_reveal_coords.add(coord_k)
            cells_norm.append((cell_raw[0], cell_raw[1], cell_raw[2]))
        waves_norm.append(tuple(cells_norm))
    raw_bytes_len = commit_rec.get("committed_checkpoint_bytes")
    if type(raw_bytes_len) is not int or raw_bytes_len < 0:
        raise RuntimeError(
            f"Malformed Stage E reveal commit record: invalid committed_checkpoint_bytes={raw_bytes_len!r}."
        )
    exp_sha = commit_rec.get("committed_checkpoint_sha256")
    is_valid_sha = (
        type(exp_sha) is str
        and len(exp_sha) == 64
        and all(ch in "0123456789abcdef" for ch in exp_sha)
    )
    if raw_bytes_len > 0:
        if not is_valid_sha:
            raise RuntimeError(
                f"Malformed Stage E reveal commit record: nonempty committed_checkpoint_bytes={raw_bytes_len} "
                f"requires a valid 64-hex committed_checkpoint_sha256, got {exp_sha!r}."
            )
    elif exp_sha is not None and not is_valid_sha:
        raise RuntimeError(
            f"Malformed Stage E reveal commit record: invalid committed_checkpoint_sha256={exp_sha!r}."
        )
    return tuple(waves_norm), p1_raw, raw_bytes_len, (str(exp_sha) if exp_sha is not None else None)


def inspect_stage_e_reveal_commit_record_disk(
    reveal_ledger_path: pathlib.Path,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
    """
    Explicit 3-state inspection of the authoritative `stage_e_reveal_commit_v2` commit file
    (fixes S2-R32 P0-6):
      - `("absent", None, None)`: positively confirmed absent (`FileNotFoundError`).
      - `("valid", validated_dict, None)`: present, readable, and passes complete v2 schema validation.
      - `("indeterminate", None, error_str)`: ANY other `OSError` (including transient read/permission
        errors), invalid JSON, or invalid v2 schema.
    Callers MUST preserve both commit and checkpoint files untouched when state == `"indeterminate"`!
    """
    rev_p = pathlib.Path(reveal_ledger_path)
    try:
        raw_text = rev_p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ("absent", None, None)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return ("indeterminate", None, f"{type(exc).__name__}: {exc}")
    try:
        commit_rec = json.loads(raw_text)
        _validate_stage_e_reveal_commit_v2(commit_rec)
    except Exception as exc:
        return ("indeterminate", None, f"{type(exc).__name__}: {exc}")
    return ("valid", dict(commit_rec), None)


def compute_revealed_cell_reference_agreement_from_waves(
    waves: Sequence[Sequence[Sequence[int]]],
    reference_outcomes: Optional[Mapping[Tuple[int, int], int]],
) -> Dict[str, Any]:
    """
    Compute revealed-cell reference agreement strictly from an explicit sequence of committed
    waves (e.g. authoritative `stage_e_reveal_commit_v2` disk waves; fixes S2-R33 P0-6).
    """
    if reference_outcomes is None:
        return {
            "available": False,
            "revealed_cells_checked": 0,
            "revealed_cells_matched": 0,
            "mismatched_cells": 0,
            "all_matched": None,
        }
    committed_reveals: Dict[Tuple[int, int], int] = {}
    for wave in waves:
        for item in wave:
            if len(item) >= 3:
                k_cell = (int(item[0]), int(item[1]))
                if k_cell in committed_reveals:
                    # Repeated reveal coordinate is inadmissible (never let a later value overwrite
                    # an earlier contradiction; fixes S2-R34 P0-7)!
                    return {
                        "available": False,
                        "revealed_cells_checked": 0,
                        "revealed_cells_matched": 0,
                        "mismatched_cells": 0,
                        "all_matched": None,
                        "duplicate_reveal_coordinate": [k_cell[0], k_cell[1]],
                    }
                committed_reveals[k_cell] = int(item[2])
    checked = len(committed_reveals)
    matched = sum(1 for k, v in committed_reveals.items() if reference_outcomes.get(k) == v)
    return {
        "available": True,
        "revealed_cells_checked": checked,
        "revealed_cells_matched": matched,
        "mismatched_cells": checked - matched,
        "all_matched": (None if checked == 0 else (checked == matched)),
    }


def verify_committed_stage_e_checkpoint_prefix(
    checkpoint_path: pathlib.Path,
    commit_rec: Mapping[str, Any],
) -> Tuple[Dict[str, Any], ...]:
    """
    Verify an already-selected `stage_e_reveal_commit_v2` commit record against its committed
    byte prefix in `checkpoint_path` (strict v2 schema check + exact byte-length + 64-hex SHA-256
    + valid JSONL object lines; fixes S2-R33 P0-6).
    """
    chk_p = pathlib.Path(checkpoint_path)
    _waves_norm, _p1_ok, raw_bytes_len, exp_sha = _validate_stage_e_reveal_commit_v2(commit_rec)
    if raw_bytes_len == 0:
        return ()
    if not chk_p.exists():
        raise RuntimeError(
            f"Authoritative reveal commit record expects {raw_bytes_len} committed checkpoint bytes, "
            f"but checkpoint file {chk_p} does not exist."
        )
    raw = chk_p.read_bytes()
    if len(raw) < raw_bytes_len:
        raise RuntimeError(
            f"Checkpoint file {chk_p} has {len(raw)} bytes < authoritative committed_checkpoint_bytes={raw_bytes_len}."
        )
    committed_raw = raw[:raw_bytes_len]
    got_sha = hashlib.sha256(committed_raw).hexdigest()
    if got_sha != exp_sha:
        raise RuntimeError(
            f"Committed checkpoint SHA-256 mismatch: got {got_sha}, expected {exp_sha}."
        )
    rows: List[Dict[str, Any]] = []
    for line in committed_raw.decode("utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise RuntimeError("Committed Stage E checkpoint line is not a JSON object.")
        rows.append(obj)
    return tuple(rows)


def read_committed_stage_e_checkpoints(
    checkpoint_path: pathlib.Path,
    reveal_ledger_path: pathlib.Path,
) -> Tuple[Dict[str, Any], ...]:
    """
    Derive scored Stage E checkpoints STRICTLY from the single authoritative commit record
    (`reveal_ledger_path`, schema `stage_e_reveal_commit_v2`), validating the COMPLETE v2 schema
    (including `p1_committed` bool and every wave cell tuple) BEFORE any zero-byte return, slicing
    `checkpoint_path` to `[:committed_checkpoint_bytes]`, and REQUIRING a valid 64-hex
    `committed_checkpoint_sha256` for every nonempty committed prefix (fixes S2-R30, S2-R31 & S2-R32 P1 #2).

    Distinguishes positively confirmed absent commit records (`FileNotFoundError` -> `()`) from
    unreadable or malformed commit records (raises `RuntimeError`).
    """
    rev_p = pathlib.Path(reveal_ledger_path)
    chk_p = pathlib.Path(checkpoint_path)
    disk_state, commit_rec, disk_err = inspect_stage_e_reveal_commit_record_disk(rev_p)
    if disk_state == "absent":
        return ()
    if disk_state != "valid" or commit_rec is None:
        raise RuntimeError(f"Malformed/unreadable Stage E reveal commit record at {rev_p}: {disk_err}")
    return verify_committed_stage_e_checkpoint_prefix(chk_p, commit_rec)


class SGLangAppWorldBackend(CohortExecutionBackend):
    """
    Live `CohortExecutionBackend` with strict task-manifest binding across all methods,
    protected-split error & checkpoint sealing, work-conserving concurrency, and phase-separated
    first-touch residency tracking (distinguishing P1 arrival hits from post-P1 Full audit hits).
    """

    def __init__(
        self,
        pool: IsolatedAppWorldPool,
        tokenizer: ChatTemplateTokenizer,
        llm_client: SGLangHTTPClient,
        *,
        regime: str = "A_same_oracle_deterministic",
        full_harnesses: Optional[Sequence[HarnessConfig]] = None,
        p1_harnesses: Optional[Sequence[HarnessConfig]] = None,
        step_timeout_s: float = 120.0,
        task_timeout_s: float = 600.0,
        checkpoint_path: Optional[pathlib.Path] = None,
        reveal_ledger_path: Optional[pathlib.Path] = None,
        failed_wave_work_path: Optional[pathlib.Path] = None,
        config_sha256: Optional[str] = None,
        expected_digest_kind: Optional[str] = None,
        reference_outcomes: Optional[Mapping[Tuple[int, int], int]] = None,
        phase2_auth: Optional[Phase2ReleaseAuthorization] = None,
        p1_halting_gated: bool = False,
        enable_p1_continuation: bool = False,
        backend_revision: str = f"live_sglang_qwen3_{PINNED_QWEN3_REVISION[:8]}",
    ) -> None:
        if type(p1_halting_gated) is not bool:
            raise ValueError(f"p1_halting_gated must be strict bool, got {p1_halting_gated!r}.")
        if type(enable_p1_continuation) is not bool:
            raise ValueError(f"enable_p1_continuation must be strict bool, got {enable_p1_continuation!r}.")
        self._pool = pool
        self._tok = tokenizer
        self._llm = llm_client
        self._full_harnesses = tuple(full_harnesses) if full_harnesses is not None else make_default_full_harnesses()
        self._p1_harnesses = tuple(p1_harnesses) if p1_harnesses is not None else make_default_p1_harnesses()
        if enable_p1_continuation:
            if len(self._full_harnesses) != len(self._p1_harnesses):
                raise ValueError("enable_p1_continuation requires equal-length p1 and full harness rosters.")
            for h_p, h_f in zip(self._p1_harnesses, self._full_harnesses):
                if h_p.strategy == "working_memory" or h_f.strategy == "working_memory":
                    raise ValueError("enable_p1_continuation forbids working_memory summarizer harnesses.")
                if (
                    h_p.system_prompt != h_f.system_prompt
                    or h_p.strategy != h_f.strategy
                    or h_p.max_context_tokens != h_f.max_context_tokens
                    or h_p.max_generation_tokens != h_f.max_generation_tokens
                    or h_p.enable_thinking != h_f.enable_thinking
                    or h_p.temperature != h_f.temperature
                    or h_p.top_p != h_f.top_p
                    or h_p.decode_seed != h_f.decode_seed
                    or h_p.max_steps > h_f.max_steps
                ):
                    raise ValueError(
                        f"enable_p1_continuation requires causal prefix-identical p1/full harnesses on {h_f.name!r}."
                    )
        self.harness_roster_sha256: str = compute_harness_roster_sha256(self._full_harnesses)
        self._step_timeout_s = float(step_timeout_s)
        self._task_timeout_s = float(task_timeout_s)
        self._checkpoint_path = pathlib.Path(checkpoint_path) if checkpoint_path is not None else None
        self._reveal_ledger_path = pathlib.Path(reveal_ledger_path) if reveal_ledger_path is not None else None
        self._failed_wave_work_path = (
            pathlib.Path(failed_wave_work_path) if failed_wave_work_path is not None else None
        )
        self._config_sha256 = config_sha256
        self._expected_digest_kind = expected_digest_kind
        self._reference_outcomes: Optional[Dict[Tuple[int, int], int]] = (
            dict(reference_outcomes) if reference_outcomes is not None else None
        )
        self._phase2_auth = phase2_auth
        self._p1_halting_gated: bool = p1_halting_gated
        self._enable_p1_continuation: bool = enable_p1_continuation
        self._last_p1_traces: Dict[Tuple[int, int], BranchExecutionTrace] = {}
        self.supported_regimes = frozenset({regime})
        self.timing_provenance = "measured_wall"
        self.backend_revision = str(backend_revision)
        self.cache_counter_scope = "per_cohort"

        self._lock = threading.Lock()
        self._run_seq = 0
        self._active_task_manifest_sha256: Optional[str] = None
        self._is_protected_run = False
        self._warm_state_established = False
        self._global_prefix_tokens = 0
        self._first_touch_global_hits = 0
        self._first_touch_task_hits = 0
        self._first_touch_task_misses = 0
        self._estimated_residency = 0.0
        self._p1_executed_for_active_cohort = False
        self._p1_arrival_residency: Optional[float] = None
        self._post_p1_watermark_probe_succeeded: Optional[bool] = None
        self._post_p1_watermark_residency: Optional[float] = None
        self._post_p1_exec_residency: Optional[float] = None
        self._direct_full_residency: Optional[float] = None
        self._ordered_reveal_ledger: List[Tuple[Tuple[int, int, int], ...]] = []
        self._committed_p1: bool = False
        self._last_p1_halted_mask: Optional[Tuple[Tuple[int, ...], ...]] = None
        self._committed_checkpoint_bytes: int = 0
        self._committed_checkpoint_sha256: Optional[str] = None
        self._failed_wave_physical_work: List[Dict[str, Any]] = []
        self._trace_events: List[Any] = []
        self._cell_traces: Dict[Tuple[int, int], str] = {}
        self._known_outcomes: Dict[Tuple[int, int], int] = {}

        # Exact candidate-specific non-task system prefix length derived directly from rendered Turn-1
        # longest common token-ID prefix across two distinct dummy task instructions (zero `- 4` heuristic!).
        def _exact_non_task_prefix_tokens(h: HarnessConfig) -> int:
            sum_placeholder = _unbound_branch_summarizer if h.strategy == "working_memory" else None
            ids_a = HarnessContextBuilder(
                h, "prefix_probe_a", "ALPHA_TASK_X_918273", self._tok, summarizer=sum_placeholder
            ).build_next_prompt().token_ids
            ids_b = HarnessContextBuilder(
                h, "prefix_probe_b", "BETA_TASK_Y_465190", self._tok, summarizer=sum_placeholder
            ).build_next_prompt().token_ids
            n_min = min(len(ids_a), len(ids_b))
            k = 0
            while k < n_min and ids_a[k] == ids_b[k]:
                k += 1
            return k

        self._full_sys_prefix_by_name: Dict[str, int] = {
            h.name: _exact_non_task_prefix_tokens(h) for h in self._full_harnesses
        }
        self._p1_sys_prefix_by_name: Dict[str, int] = {
            h.name: _exact_non_task_prefix_tokens(h) for h in self._p1_harnesses
        }
        self._global_prefix_tokens = self._full_sys_prefix_by_name[self._full_harnesses[0].name]

    @property
    def harness_roster_size(self) -> int:
        return len(self._full_harnesses)

    def ordered_reveal_ledger(self) -> Tuple[Tuple[Tuple[int, int, int], ...], ...]:
        """Return deeply immutable ordered logical purchase/reveal ledger (forbidden on protected splits)."""
        with self._lock:
            if self._is_protected_run:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend.ordered_reveal_ledger() is forbidden on protected splits."
                )
            return tuple(
                tuple(tuple(int(x) for x in cell) for cell in wave)  # type: ignore[misc]
                for wave in self._ordered_reveal_ledger
            )

    def committed_reveal_commit_record(self) -> Dict[str, Any]:
        """
        Return a fresh copy of the single authoritative Stage E reveal/checkpoint commit record
        (forbidden on protected splits; fixes S2-R30 P0-3).
        """
        with self._lock:
            if self._is_protected_run:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend.committed_reveal_commit_record() is forbidden on protected splits."
                )
            return {
                "schema_version": "stage_e_reveal_commit_v2",
                "waves": [[list(cell) for cell in wave] for wave in self._ordered_reveal_ledger],
                "committed_wave_count": len(self._ordered_reveal_ledger),
                "p1_committed": bool(self._committed_p1),
                "committed_checkpoint_bytes": int(self._committed_checkpoint_bytes),
                "committed_checkpoint_sha256": self._committed_checkpoint_sha256,
            }

    def failed_wave_physical_work(self) -> Tuple[Dict[str, Any], ...]:
        """
        Return physical-work receipts for cells that completed inside an aborted/failed wave
        (kept strictly separate from `_ordered_reveal_ledger`; forbidden on protected splits).
        """
        with self._lock:
            if self._is_protected_run:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend.failed_wave_physical_work() is forbidden on protected splits."
                )
            return tuple(dict(row) for row in self._failed_wave_physical_work)

    def last_p1_halted_mask(self) -> Optional[Tuple[Tuple[int, ...], ...]]:
        """Return deeply immutable binary halted mask from the last committed `run_p1_proxy` call (forbidden on protected splits)."""
        with self._lock:
            if self._is_protected_run:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend.last_p1_halted_mask() is forbidden on protected splits."
                )
            return self._last_p1_halted_mask

    def residency_diagnostics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "p1_executed": bool(self._p1_executed_for_active_cohort or self._committed_p1),
                "p1_committed": bool(self._committed_p1),
                "post_p1_watermark_probe_succeeded": self._post_p1_watermark_probe_succeeded,
                "p1_arrival_first_touch_residency": self._p1_arrival_residency,
                "post_p1_watermark_probe_residency": self._post_p1_watermark_residency,
                "post_p1_exec_first_touch_residency": self._post_p1_exec_residency,
                "direct_full_first_touch_residency": self._direct_full_residency,
            }

    def _persist_reveal_ledger_locked(
        self,
        waves_override: Optional[Sequence[Sequence[Sequence[int]]]] = None,
        *,
        committed_checkpoint_bytes: Optional[int] = None,
        committed_checkpoint_sha256: Optional[str] = None,
        p1_committed: Optional[bool] = None,
    ) -> None:
        if self._is_protected_run or self._reveal_ledger_path is None:
            return
        waves_src = waves_override if waves_override is not None else self._ordered_reveal_ledger
        waves_payload = [[[int(x) for x in cell] for cell in wave] for wave in waves_src]
        chk_bytes = (
            int(committed_checkpoint_bytes)
            if committed_checkpoint_bytes is not None
            else int(self._committed_checkpoint_bytes)
        )
        chk_sha = (
            committed_checkpoint_sha256
            if committed_checkpoint_bytes is not None
            else self._committed_checkpoint_sha256
        )
        p1_flag = bool(self._committed_p1) if p1_committed is None else bool(p1_committed)
        payload = {
            "schema_version": "stage_e_reveal_commit_v2",
            "waves": waves_payload,
            "committed_wave_count": len(waves_payload),
            "p1_committed": p1_flag,
            "committed_checkpoint_bytes": chk_bytes,
            "committed_checkpoint_sha256": chk_sha,
        }
        self._reveal_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._reveal_ledger_path.with_suffix(self._reveal_ledger_path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self._reveal_ledger_path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def _inspect_authoritative_reveal_record_disk(
        self,
    ) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        """
        3-state inspection of the authoritative `stage_e_reveal_commit_v2` record on disk
        (`"absent"` | `"valid"` | `"indeterminate"`; fixes S2-R32 P0-6).
        """
        if self._is_protected_run or self._reveal_ledger_path is None:
            return ("absent", None, None)
        return inspect_stage_e_reveal_commit_record_disk(self._reveal_ledger_path)

    def _read_authoritative_reveal_record_disk(self) -> Optional[Dict[str, Any]]:
        state, rec, _err = self._inspect_authoritative_reveal_record_disk()
        return rec if state == "valid" else None

    def _rollback_checkpoint_in_place(
        self,
        *,
        pre_existed: bool,
        pre_size: int,
        min_authoritative_bytes: int = 0,
    ) -> None:
        """
        Zero-allocation in-place checkpoint rollback using `os.truncate` (or `unlink` when the
        checkpoint file did not exist prior to the wave and authoritative committed bytes == 0).
        Never creates a `.rb` copy, and NEVER truncates below `min_authoritative_bytes` referenced
        by the authoritative reveal commit record on disk (fixes S2-R30 P0-3 & S2-R31 P0-6).
        """
        if self._is_protected_run or self._checkpoint_path is None:
            return
        safe_size = max(int(pre_size), int(min_authoritative_bytes))
        try:
            if pre_existed or safe_size > 0:
                if self._checkpoint_path.exists():
                    cur_sz = int(self._checkpoint_path.stat().st_size)
                    if cur_sz > safe_size:
                        os.truncate(self._checkpoint_path, safe_size)
            elif self._checkpoint_path.exists():
                self._checkpoint_path.unlink()
        except Exception:
            pass

    @staticmethod
    def _build_failed_wave_record_from_trace(
        *,
        phase: str,
        route: str,
        task_index: int,
        task_id: str,
        candidate: int,
        harness_name: str,
        tr: BranchExecutionTrace,
        first_touch: Optional[Mapping[str, int]],
        wave_exc: BaseException,
    ) -> Dict[str, Any]:
        ft = first_touch or {}
        has_unk_llm = bool(tr.has_unknown_llm_usage)
        has_unk_sum = bool(tr.has_unknown_summarizer_usage)
        return {
            "phase": phase,
            "route": route,
            "logical_reveal_committed": False,
            "task_index": task_index,
            "task_id": task_id,
            "candidate": candidate,
            "harness": harness_name,
            "status": tr.eval_result.status,
            "tgc_pass": tr.eval_result.tgc_pass,
            "digest_kind": tr.eval_result.digest_kind,
            "terminal_reason": tr.terminal_reason,
            "llm_calls_issued": int(tr.llm_calls_issued),
            "llm_calls_completed": int(tr.llm_calls_completed),
            "llm_calls_failed": int(tr.llm_calls_failed),
            "llm_calls_outstanding": int(tr.llm_calls_outstanding),
            "has_unknown_llm_usage": has_unk_llm,
            "prompt_tokens": (None if has_unk_llm else int(tr.completed_prompt_tokens_total)),
            "completion_tokens": (None if has_unk_llm else int(tr.completed_completion_tokens_total)),
            "kv_cached_tokens": (None if has_unk_llm else int(tr.completed_kv_cached_tokens_total)),
            "completed_prompt_tokens": int(tr.completed_prompt_tokens_total),
            "completed_completion_tokens": int(tr.completed_completion_tokens_total),
            "completed_kv_cached_tokens": int(tr.completed_kv_cached_tokens_total),
            "first_touch_prompt_tokens": int(ft.get("prompt_tokens", 0)),
            "first_touch_cached_tokens": int(ft.get("cached_tokens", 0)),
            "summarizer_calls": int(tr.summarizer_calls_completed),
            "summarizer_calls_issued": int(tr.summarizer_calls_issued),
            "summarizer_calls_completed": int(tr.summarizer_calls_completed),
            "summarizer_calls_failed": int(tr.summarizer_calls_failed),
            "summarizer_calls_outstanding": int(tr.summarizer_calls_outstanding),
            "has_unknown_summarizer_usage": has_unk_sum,
            "summarizer_prompt_tokens": (
                None if has_unk_sum else int(tr.completed_summarizer_prompt_tokens)
            ),
            "summarizer_completion_tokens": (
                None if has_unk_sum else int(tr.completed_summarizer_completion_tokens)
            ),
            "completed_summarizer_prompt_tokens": int(tr.completed_summarizer_prompt_tokens),
            "completed_summarizer_completion_tokens": int(tr.completed_summarizer_completion_tokens),
            "llm_wall_ms": float(tr.llm_simulated_or_wall_ms),
            "wave_failure_exception": f"{type(wave_exc).__name__}: {wave_exc}",
        }

    @staticmethod
    def _build_failed_wave_record_from_snapshot(
        *,
        phase: str,
        route: str,
        snap: Mapping[str, Any],
        wave_exc: BaseException,
        task_index: Optional[int] = None,
        task_id_override: Optional[str] = None,
        candidate: Optional[int] = None,
        harness_override: Optional[str] = None,
        first_touch: Optional[Mapping[str, int]] = None,
        cell_exc: Optional[BaseException] = None,
    ) -> Dict[str, Any]:
        ft = first_touch or {}
        m_iss = int(snap.get("llm_calls_issued") or 0)
        m_cmp = int(snap.get("llm_calls_completed") or 0)
        m_fail = int(snap.get("llm_calls_failed") or 0)
        m_out = int(snap.get("llm_calls_outstanding") or max(0, m_iss - m_cmp - m_fail))
        has_unk_llm = bool(snap.get("has_unknown_llm_usage", (m_fail > 0 or m_out > 0)))
        comp_p = int(
            snap.get("completed_prompt_tokens_total")
            if snap.get("completed_prompt_tokens_total") is not None
            else (snap.get("prompt_tokens_total") or 0)
        )
        comp_c = int(
            snap.get("completed_completion_tokens_total")
            if snap.get("completed_completion_tokens_total") is not None
            else (snap.get("completion_tokens_total") or 0)
        )
        comp_k = int(
            snap.get("completed_kv_cached_tokens_total")
            if snap.get("completed_kv_cached_tokens_total") is not None
            else (snap.get("kv_cached_tokens_total") or 0)
        )
        s_iss = int(snap.get("summarizer_calls_issued") or 0)
        s_cmp = int(snap.get("summarizer_calls_completed") or 0)
        s_fail = int(snap.get("summarizer_calls_failed") or 0)
        s_out = int(snap.get("summarizer_calls_outstanding") or max(0, s_iss - s_cmp - s_fail))
        has_unk_sum = bool(snap.get("has_unknown_summarizer_usage", (s_fail > 0 or s_out > 0)))
        comp_sp = int(
            snap.get("completed_summarizer_prompt_tokens")
            if snap.get("completed_summarizer_prompt_tokens") is not None
            else (snap.get("summarizer_prompt_tokens") or 0)
        )
        comp_sc = int(
            snap.get("completed_summarizer_completion_tokens")
            if snap.get("completed_summarizer_completion_tokens") is not None
            else (snap.get("summarizer_completion_tokens") or 0)
        )
        rec: Dict[str, Any] = {
            "phase": phase,
            "route": route,
            "logical_reveal_committed": False,
            "task_id": (task_id_override if task_id_override is not None else snap.get("task_id")),
            "harness": (harness_override if harness_override is not None else snap.get("harness_name")),
            "status": snap.get("status"),
            "tgc_pass": snap.get("tgc_pass"),
            "terminal_reason": snap.get("terminal_reason"),
            "llm_calls_issued": m_iss,
            "llm_calls_completed": m_cmp,
            "llm_calls_failed": m_fail,
            "llm_calls_outstanding": m_out,
            "has_unknown_llm_usage": has_unk_llm,
            "prompt_tokens": (None if has_unk_llm else comp_p),
            "completion_tokens": (None if has_unk_llm else comp_c),
            "kv_cached_tokens": (None if has_unk_llm else comp_k),
            "completed_prompt_tokens": comp_p,
            "completed_completion_tokens": comp_c,
            "completed_kv_cached_tokens": comp_k,
            "summarizer_calls": s_cmp,
            "summarizer_calls_issued": s_iss,
            "summarizer_calls_completed": s_cmp,
            "summarizer_calls_failed": s_fail,
            "summarizer_calls_outstanding": s_out,
            "has_unknown_summarizer_usage": has_unk_sum,
            "summarizer_prompt_tokens": (None if has_unk_sum else comp_sp),
            "summarizer_completion_tokens": (None if has_unk_sum else comp_sc),
            "completed_summarizer_prompt_tokens": comp_sp,
            "completed_summarizer_completion_tokens": comp_sc,
            "llm_wall_ms": float(snap.get("llm_wall_ms") or 0.0),
            "aborted_by_sibling": bool(snap.get("aborted_by_sibling", False)),
            "wave_failure_exception": f"{type(wave_exc).__name__}: {wave_exc}",
        }
        if task_index is not None:
            rec["task_index"] = task_index
        if candidate is not None:
            rec["candidate"] = candidate
        if "job_id" in snap:
            rec["job_id"] = snap["job_id"]
        if "worker_still_active" in snap:
            rec["worker_still_active"] = bool(snap["worker_still_active"])
        if "late_completion_reconciled" in snap:
            rec["late_completion_reconciled"] = bool(snap["late_completion_reconciled"])
        if ft:
            rec["first_touch_prompt_tokens"] = int(ft.get("prompt_tokens", 0))
            rec["first_touch_cached_tokens"] = int(ft.get("cached_tokens", 0))
        if cell_exc is not None:
            rec["cell_failure_exception"] = f"{type(cell_exc).__name__}: {cell_exc}"
        return rec

    def _require_bound_tasks(self, tasks: Tuple[TaskDescriptor, ...]) -> None:
        is_prot = any(t.split in PROTECTED_SPLITS for t in tasks)
        if is_prot and (
            self._checkpoint_path is not None
            or self._reveal_ledger_path is not None
            or self._failed_wave_work_path is not None
        ):
            raise ProtectedSplitComplianceError(
                "SGLangAppWorldBackend forbids per-task checkpoint_path/reveal_ledger_path/failed_wave_work_path on protected splits."
            )
        manifest = _hash_task_manifest(tasks)
        with self._lock:
            if self._active_task_manifest_sha256 is None:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend execution method called without an active begin_cohort_run binding."
                )
            if manifest != self._active_task_manifest_sha256:
                raise ProtectedSplitComplianceError(
                    "SGLangAppWorldBackend tasks do not match the task manifest bound in begin_cohort_run."
                )

    def _append_checkpoint(self, record: Mapping[str, Any]) -> None:
        if self._is_protected_run or self._checkpoint_path is None:
            return
        rec_out = dict(record)
        if self._config_sha256 is not None:
            rec_out["config_sha256"] = self._config_sha256
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec_out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            with self._checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def _append_failed_wave_physical_work(self, record: Mapping[str, Any]) -> None:
        if self._is_protected_run:
            return
        rec_out = dict(record)
        if self._config_sha256 is not None:
            rec_out["config_sha256"] = self._config_sha256
        with self._lock:
            self._failed_wave_physical_work.append(dict(rec_out))
            if self._failed_wave_work_path is not None:
                try:
                    self._failed_wave_work_path.parent.mkdir(parents=True, exist_ok=True)
                    line = json.dumps(rec_out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                    with self._failed_wave_work_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                        fh.flush()
                except OSError:
                    # Preserve in-memory physical-work receipts even on persistent ENOSPC!
                    pass

    def _reset_phase_first_touch_counters(self) -> None:
        with self._lock:
            self._first_touch_global_hits = 0
            self._first_touch_task_hits = 0
            self._first_touch_task_misses = 0
            self._estimated_residency = 0.0

    def _record_first_touch(
        self, prompt_tokens: int, cached_tokens: int, *, sys_prefix_tokens: Optional[int] = None
    ) -> None:
        """
        Record ONE individual physical first-touch request subtracting its exact candidate-specific
        non-task system prefix allowance from BOTH hits AND the task-token denominator (fixes S2-R5 P0-5:
        uncached system tokens are NOT counted as task-specific misses!).
        """
        pref = max(0, self._global_prefix_tokens if sys_prefix_tokens is None else int(sys_prefix_tokens))
        p_toks = max(0, int(prompt_tokens))
        k_toks = min(p_toks, max(0, int(cached_tokens)))
        g_cap = min(k_toks, pref)
        t_hits = max(0, k_toks - g_cap)
        t_total = max(0, p_toks - pref)
        t_miss = max(0, t_total - t_hits)
        with self._lock:
            self._first_touch_global_hits += g_cap
            self._first_touch_task_hits += t_hits
            self._first_touch_task_misses += t_miss
            denom = self._first_touch_task_hits + self._first_touch_task_misses
            self._estimated_residency = (self._first_touch_task_hits / denom) if denom > 0 else 0.0

    def begin_cohort_run(
        self,
        cohort_id: str,
        tasks: Tuple[TaskDescriptor, ...],
        *,
        expected_num_candidates: Optional[int] = None,
    ) -> None:
        # Validate split membership/consistency & descriptor integrity FIRST so unknown/mixed splits
        # can NEVER slip through as unprotected (fixes S2-R16 P1 #3)!
        validated_tasks = _validate_task_descriptors(tasks, require_complete_families=False)
        is_prot = any(t.split in PROTECTED_SPLITS for t in validated_tasks)
        actual_roster_sha = compute_harness_roster_sha256(self._full_harnesses)
        if expected_num_candidates is not None and (
            type(expected_num_candidates) is not int or len(self._full_harnesses) != expected_num_candidates
        ):
            if is_prot:
                raise ProtectedSplitComplianceError(
                    "Protected split authorization failed on SGLangAppWorldBackend (details redacted)."
                )
            raise ValueError(
                f"SGLangAppWorldBackend harness roster size ({len(self._full_harnesses)}) != expected {expected_num_candidates!r}."
            )
        if len(self._full_harnesses) != len(self._p1_harnesses):
            if is_prot:
                raise ProtectedSplitComplianceError(
                    "Protected split authorization failed on SGLangAppWorldBackend (details redacted)."
                )
            raise ValueError("SGLangAppWorldBackend full and p1 harness roster lengths disagree.")
        if is_prot:
            try:
                if any(t.split == "test_challenge" for t in validated_tasks):
                    raise ProtectedSplitComplianceError("test_challenge_deferred")
                if type(self._phase2_auth) is not Phase2ReleaseAuthorization:
                    raise ProtectedSplitComplianceError("missing_auth")
                _revalidate_exact_dataclass(self._phase2_auth, Phase2ReleaseAuthorization)
                if self._phase2_auth.phase1_dev_gate_passed is not True:
                    raise ProtectedSplitComplianceError("gate_not_passed")
                if not all(
                    t.split == self._phase2_auth.approved_split for t in validated_tasks if t.split in PROTECTED_SPLITS
                ):
                    raise ProtectedSplitComplianceError("split_not_authorized")
                if self.harness_roster_sha256 != actual_roster_sha or self._phase2_auth.harness_roster_sha256 != actual_roster_sha:
                    raise ProtectedSplitComplianceError("roster_hash_mismatch")
            except BaseException:
                raise ProtectedSplitComplianceError(
                    "Protected split authorization failed on SGLangAppWorldBackend (details redacted)."
                ) from None
        else:
            if self.harness_roster_sha256 != actual_roster_sha:
                raise ValueError(
                    "SGLangAppWorldBackend harness_roster_sha256 does not match the backend's actual harness roster."
                )
        if is_prot and (
            self._checkpoint_path is not None
            or self._reveal_ledger_path is not None
            or self._failed_wave_work_path is not None
        ):
            raise ProtectedSplitComplianceError(
                "SGLangAppWorldBackend forbids per-task checkpoint_path/reveal_ledger_path/failed_wave_work_path on protected splits."
            )
        manifest = _hash_task_manifest(validated_tasks)
        with self._lock:
            self._is_protected_run = is_prot
            self._active_task_manifest_sha256 = manifest
            self._run_seq += 1
            self._first_touch_global_hits = 0
            self._first_touch_task_hits = 0
            self._first_touch_task_misses = 0
            self._estimated_residency = 0.0
            self._p1_executed_for_active_cohort = False
            self._p1_arrival_residency = None
            self._post_p1_watermark_probe_succeeded = None
            self._post_p1_watermark_residency = None
            self._post_p1_exec_residency = None
            self._direct_full_residency = None
            self._ordered_reveal_ledger.clear()
            self._committed_p1 = False
            self._last_p1_halted_mask = None
            self._last_p1_traces.clear()
            self._committed_checkpoint_bytes = 0
            self._committed_checkpoint_sha256 = None
            self._failed_wave_physical_work.clear()
            self._trace_events.clear()
            self._cell_traces.clear()
            self._known_outcomes.clear()

    def observe_cache(self, phase: str) -> CacheResidencySnapshot:
        with self._lock:
            return CacheResidencySnapshot(
                phase=phase,
                estimated_task_residency=min(1.0, max(0.0, self._estimated_residency)),
                global_prefix_hit_tokens=self._first_touch_global_hits,
                task_specific_hit_tokens=self._first_touch_task_hits,
                task_specific_miss_tokens=self._first_touch_task_misses,
                cache_counter_scope=self.cache_counter_scope,
            )

    def apply_residency_treatment(
        self, target_residency: float, lock_post_p1_residency: bool = True
    ) -> Tuple[CacheResidencySnapshot, Any]:
        if target_residency <= 0.1:
            self._llm.flush_cache(strict=True)
            self._reset_phase_first_touch_counters()
            with self._lock:
                self._warm_state_established = False
            return self.observe_cache("pre_p1"), ("flushed_cold",)
        with self._lock:
            if not self._warm_state_established:
                raise BackendCapabilityError(
                    "Warm residency treatment requires an established prefill/P1 KV state on live SGLang; "
                    "no-op warm treatments are forbidden."
                )
        return self.observe_cache("pre_p1"), ("warm_established",)

    def restore_residency_state(self, restore_token: Any) -> None:
        self._llm.flush_cache(strict=True)
        with self._lock:
            self._warm_state_established = False

    def _run_cells_work_conserving(
        self,
        tasks: Tuple[TaskDescriptor, ...],
        coords: Sequence[Tuple[int, int]],
        harnesses: Sequence[HarnessConfig],
        exp_prefix: str,
        *,
        prefix_traces_by_coord: Optional[Mapping[Tuple[int, int], BranchExecutionTrace]] = None,
    ) -> List[Tuple[int, int, BranchExecutionTrace, Dict[str, int]]]:
        if not coords:
            return []
        slot_q: std_queue.Queue[int] = std_queue.Queue()
        for s in range(self._pool.num_workers):
            slot_q.put(s)

        stop_event = threading.Event()
        active_lock = threading.Lock()
        active_clients: List[_ScopedSGLangClient] = []
        job_cond = threading.Condition()
        registered_jobs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        late_reconcile_lock = threading.Lock()
        wave_aborted_flag = [False]
        wave_exc_box: List[Optional[BaseException]] = [None]
        recorded_terminal_pairs: set[Tuple[int, int]] = set()
        reconciled_late_pairs: set[Tuple[int, int]] = set()
        route_tag_e = "p1_proxy" if exp_prefix.startswith("p1_") else "cell_batch"

        class _SiblingAbortError(RuntimeError):
            pass

        published_lock = threading.Lock()
        published_ok: Dict[Tuple[int, int], Tuple[int, int, BranchExecutionTrace, Dict[str, int]]] = {}
        published_fail: Dict[Tuple[int, int], Tuple[int, int, Dict[str, Any], Dict[str, int], BaseException]] = {}

        def _worker(
            pair: Tuple[int, int], job_state: Dict[str, Any]
        ) -> Tuple[int, int, BranchExecutionTrace, Dict[str, int]]:
            i, c = pair
            with job_cond:
                if stop_event.is_set() or job_state["state"] == "aborted_queued":
                    job_state["state"] = "skipped"
                    job_state["done"].set()
                    job_cond.notify_all()
                    raise _SiblingAbortError("Cell batch aborted after sibling fault.")
                job_state["state"] = "started"
                job_state["thread"] = threading.current_thread()
            s_idx: Optional[int] = None
            sc: Optional[_ScopedSGLangClient] = None
            ft: Dict[str, int] = {}
            tr: Optional[BranchExecutionTrace] = None
            try:
                if stop_event.is_set():
                    raise _SiblingAbortError("Cell batch aborted after sibling fault.")
                s_idx = slot_q.get()
                if stop_event.is_set():
                    raise _SiblingAbortError("Cell batch aborted after sibling fault.")
                h = harnesses[c]
                sc = self._llm.scoped_client(
                    arm_tag=exp_prefix,
                    task_id=("" if self._is_protected_run else tasks[i].task_id),
                    branch_name=h.name,
                    request_kind="main",
                )
                job_state["sc"] = sc
                with active_lock:
                    if stop_event.is_set():
                        raise _SiblingAbortError("Cell batch aborted after sibling fault.")
                    active_clients.append(sc)
                sum_fn = (
                    make_live_sglang_summarizer(sc, self._tok, decode_seed=h.decode_seed)
                    if h.strategy == "working_memory"
                    else None
                )
                tr = run_single_live_cell(
                    pool=self._pool,
                    slot_index=s_idx,
                    task=tasks[i],
                    harness=h,
                    tokenizer=self._tok,
                    llm=sc,
                    summarizer=sum_fn,
                    experiment_prefix=f"{exp_prefix}_{i}_{c}",
                    step_timeout_s=self._step_timeout_s,
                    task_timeout_s=self._task_timeout_s,
                    first_touch_out=ft,
                    prefix_trace=(prefix_traces_by_coord.get((i, c)) if prefix_traces_by_coord is not None else None),
                )
                _require_strict_ok_binary_outcome(
                    tr, expected_digest_kind=self._expected_digest_kind, redact_task_id=self._is_protected_run
                )
                with published_lock:
                    published_ok[(i, c)] = (i, c, tr, dict(ft))
                return i, c, tr, ft
            except BaseException as w_exc:
                # Ensure any non-ok trace rejected by `_require_strict_ok_binary_outcome` ALSO carries
                # its full completed-vs-unknown telemetry snapshot for failed-wave receipts (fixes S2-R30 P0-4)!
                if tr is not None and not hasattr(w_exc, "telemetry_snapshot"):
                    try:
                        w_exc.telemetry_snapshot = _trace_telemetry_snapshot(  # type: ignore[attr-defined]
                            tr, redact_task_id=self._is_protected_run
                        )
                    except Exception:
                        pass
                try:
                    w_exc._first_touch = dict(ft)  # type: ignore[attr-defined]
                except Exception:
                    pass
                snap_w = getattr(w_exc, "telemetry_snapshot", None)
                if isinstance(snap_w, Mapping):
                    m_iss = int(snap_w.get("llm_calls_issued") or 0)
                    m_cmp = int(snap_w.get("llm_calls_completed") or 0)
                    s_iss = int(snap_w.get("summarizer_calls_issued") or 0)
                    s_cmp = int(snap_w.get("summarizer_calls_completed") or 0)
                    if m_iss > 0 or m_cmp > 0 or s_iss > 0 or s_cmp > 0:
                        with published_lock:
                            if (i, c) not in published_ok:
                                published_fail[(i, c)] = (i, c, dict(snap_w), dict(ft), w_exc)
                with job_cond:
                    stop_event.set()
                with active_lock:
                    for ac in list(active_clients):
                        ac.cancel_active()
                raise
            finally:
                if sc is not None:
                    with active_lock:
                        try:
                            active_clients.remove(sc)
                        except ValueError:
                            pass
                if s_idx is not None:
                    slot_q.put(s_idx)
                with job_cond:
                    job_state["state"] = "finished"
                    job_state["done"].set()
                    job_cond.notify_all()
                # Reconcile late completion ONCE for any started worker that outlived the drain
                # deadline, without EVER advancing `_ordered_reveal_ledger` (fixes S2-R33 P0-5)!
                with late_reconcile_lock:
                    should_reconcile_late = (
                        wave_aborted_flag[0]
                        and not self._is_protected_run
                        and (i, c) not in recorded_terminal_pairs
                        and (i, c) not in reconciled_late_pairs
                    )
                    if should_reconcile_late:
                        reconciled_late_pairs.add((i, c))
                        w_exc_ref = wave_exc_box[0] or RuntimeError("Stage E failed wave late completion")
                if should_reconcile_late:
                    with published_lock:
                        ok_late = published_ok.get((i, c))
                        fail_late = published_fail.get((i, c))
                    try:
                        if ok_late is not None:
                            _il, _cl, tr_l, ft_l = ok_late
                            late_rec = self._build_failed_wave_record_from_trace(
                                phase=f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                                route=route_tag_e,
                                task_index=i,
                                task_id=tasks[i].task_id,
                                candidate=c,
                                harness_name=harnesses[c].name,
                                tr=tr_l,
                                first_touch=ft_l,
                                wave_exc=w_exc_ref,
                            )
                        elif fail_late is not None:
                            _il, _cl, snap_l, ft_l, c_exc_l = fail_late
                            late_rec = self._build_failed_wave_record_from_snapshot(
                                phase=f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                                route=route_tag_e,
                                snap=snap_l,
                                wave_exc=w_exc_ref,
                                task_index=i,
                                task_id_override=tasks[i].task_id,
                                candidate=c,
                                harness_override=harnesses[c].name,
                                first_touch=ft_l,
                                cell_exc=c_exc_l,
                            )
                        else:
                            u_late_e = _read_scoped_usage_snapshot(sc)
                            has_unk_le = bool(u_late_e["calls_failed"] > 0 or u_late_e["calls_outstanding"] > 0)
                            late_rec = {
                                "phase": f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                                "route": route_tag_e,
                                "logical_reveal_committed": False,
                                "task_index": i,
                                "task_id": tasks[i].task_id,
                                "candidate": c,
                                "harness": harnesses[c].name,
                                "status": "late_completion_reconciled",
                                "llm_calls_issued": u_late_e["calls_issued"],
                                "llm_calls_completed": u_late_e["calls_completed"],
                                "llm_calls_failed": u_late_e["calls_failed"],
                                "llm_calls_outstanding": u_late_e["calls_outstanding"],
                                "has_unknown_llm_usage": has_unk_le,
                                "has_unknown_summarizer_usage": False,
                                "prompt_tokens": (None if has_unk_le else u_late_e["completed_prompt_tokens"]),
                                "completion_tokens": (None if has_unk_le else u_late_e["completed_completion_tokens"]),
                                "kv_cached_tokens": (None if has_unk_le else u_late_e["completed_kv_cached_tokens"]),
                                "completed_prompt_tokens": u_late_e["completed_prompt_tokens"],
                                "completed_completion_tokens": u_late_e["completed_completion_tokens"],
                                "completed_kv_cached_tokens": u_late_e["completed_kv_cached_tokens"],
                                "wave_exception_type": type(w_exc_ref).__name__,
                                "wave_exception": str(w_exc_ref),
                            }
                        late_rec["job_id"] = f"{i}:{c}"
                        late_rec["late_completion_reconciled"] = True
                        late_rec["worker_still_active"] = False
                        self._append_failed_wave_physical_work(late_rec)
                    except Exception:
                        pass

        first_exc: Optional[BaseException] = None
        abort_started_mono_e: List[Optional[float]] = [None]
        collected_futs: set[Any] = set()
        futs_map: Dict[Any, Tuple[int, int]] = {}

        def _mark_e_abort(exc_obj: BaseException) -> None:
            nonlocal first_exc
            if first_exc is None or (
                isinstance(first_exc, _SiblingAbortError) and not isinstance(exc_obj, _SiblingAbortError)
            ):
                first_exc = exc_obj
            if abort_started_mono_e[0] is None:
                abort_started_mono_e[0] = time.monotonic()
            with job_cond:
                stop_event.set()
            with active_lock:
                for ac in list(active_clients):
                    ac.cancel_active()
            for rem_f in futs_map:
                rem_f.cancel()

        def _harvest_future(fut: Any, pair: Tuple[int, int]) -> None:
            nonlocal first_exc
            if fut in collected_futs:
                return
            collected_futs.add(fut)
            try:
                res_tup = fut.result()
                with published_lock:
                    published_ok.setdefault((pair[0], pair[1]), res_tup)
            except BaseException as exc:
                snap = getattr(exc, "telemetry_snapshot", None)
                if isinstance(snap, Mapping):
                    m_iss = int(snap.get("llm_calls_issued") or 0)
                    m_cmp = int(snap.get("llm_calls_completed") or 0)
                    s_iss = int(snap.get("summarizer_calls_issued") or 0)
                    s_cmp = int(snap.get("summarizer_calls_completed") or 0)
                    if m_iss > 0 or m_cmp > 0 or s_iss > 0 or s_cmp > 0:
                        ft_exc = getattr(exc, "_first_touch", None)
                        with published_lock:
                            if pair not in published_ok and pair not in published_fail:
                                published_fail[pair] = (
                                    pair[0],
                                    pair[1],
                                    dict(snap),
                                    dict(ft_exc) if isinstance(ft_exc, Mapping) else {},
                                    exc,
                                )
                _mark_e_abort(exc)

        # Start abort deadline at FIRST fault and NEVER block inside `ThreadPoolExecutor.__exit__(wait=True)`
        # or `as_completed(...)` before running bounded drain & persisting active-worker receipts
        # (fixes S2-R32 P0-3 & S2-R34 P0-3)!
        ex_e: Optional[ThreadPoolExecutor] = None
        try:
            ex_e = ThreadPoolExecutor(max_workers=self._pool.num_workers)
            try:
                for pair in coords:
                    with job_cond:
                        if stop_event.is_set():
                            break
                        j_state: Dict[str, Any] = {
                            "pair": pair,
                            "state": "queued",
                            "thread": None,
                            "done": threading.Event(),
                        }
                        registered_jobs[pair] = j_state
                    try:
                        fut_sub = ex_e.submit(_worker, pair, j_state)
                        futs_map[fut_sub] = pair
                    except BaseException:
                        with job_cond:
                            stop_event.set()
                            if j_state["state"] == "queued":
                                j_state["state"] = "aborted_queued"
                                j_state["done"].set()
                                job_cond.notify_all()
                        raise
                pending_futs_e = set(futs_map.keys())
                while pending_futs_e and first_exc is None:
                    done_batch_e, pending_futs_e = cf_wait(
                        pending_futs_e, timeout=0.05, return_when=FIRST_COMPLETED
                    )
                    for fut in done_batch_e:
                        _harvest_future(fut, futs_map[fut])
                        if first_exc is not None:
                            break
                    if stop_event.is_set() and first_exc is None:
                        if abort_started_mono_e[0] is None:
                            abort_started_mono_e[0] = time.monotonic()
                        break
            except BaseException as outer_exc:
                _mark_e_abort(outer_exc)
            if first_exc is None and not stop_event.is_set():
                ex_e.__exit__(None, None, None)
            else:
                ex_e.shutdown(wait=False, cancel_futures=True)
        except BaseException as exec_exit_exc:
            _mark_e_abort(exec_exit_exc)
            if ex_e is not None:
                try:
                    ex_e.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass

        # Drain EVERY actually-started worker (registered OR unregistered!) starting from the exact
        # first-fault timestamp BEFORE harvesting receipts!
        drain_base_e = abort_started_mono_e[0] if abort_started_mono_e[0] is not None else time.monotonic()
        drain_deadline_e = drain_base_e + max(5.0, min(60.0, float(self._step_timeout_s)))
        try:
            while True:
                with job_cond:
                    pending_e = [
                        j for j in registered_jobs.values()
                        if j["state"] == "started" and not j["done"].is_set()
                    ]
                    if not pending_e:
                        break
                    rem_de = drain_deadline_e - time.monotonic()
                    if rem_de <= 0.0:
                        break
                    job_cond.wait(timeout=min(0.05, rem_de))
                with active_lock:
                    for ac in list(active_clients):
                        ac.cancel_active()
            for j in list(registered_jobs.values()):
                t_j = j.get("thread")
                if t_j is not None and t_j is not threading.current_thread() and t_j.is_alive():
                    rem_je = max(0.0, drain_deadline_e - time.monotonic())
                    if rem_je > 0.0:
                        t_j.join(timeout=min(5.0, rem_je))
        except BaseException as drain_e_exc:
            if first_exc is None or isinstance(first_exc, _SiblingAbortError):
                first_exc = drain_e_exc

        with job_cond:
            unaccounted_e = [
                j["pair"]
                for j in registered_jobs.values()
                if j["state"] == "started" and not j["done"].is_set()
            ]
        if unaccounted_e and first_exc is None:
            first_exc = RuntimeError(
                f"Stage E cell batch aborted with unaccounted active worker(s): {unaccounted_e}"
            )
        for fut, pair in futs_map.items():
            if fut not in collected_futs and fut.done() and not fut.cancelled():
                _harvest_future(fut, pair)
        with published_lock:
            results: List[Tuple[int, int, BranchExecutionTrace, Dict[str, int]]] = [
                published_ok[p] for p in coords if p in published_ok
            ]
            failed_cell_records: List[Tuple[int, int, Dict[str, Any], Dict[str, int], BaseException]] = [
                published_fail[p] for p in coords if p in published_fail and p not in published_ok
            ]

        if first_exc is not None:
            # Lock in controller-owned accounting BEFORE raising so EVERY started coordinate
            # (completed, failed, OR still-active-at-abort!) is recorded in failed-wave physical
            # work and `unaccounted_started_workers` is ALWAYS attached onto `first_exc` (fixes S2-R33 P0-5)!
            with late_reconcile_lock:
                wave_aborted_flag[0] = True
                wave_exc_box[0] = first_exc
                if unaccounted_e:
                    try:
                        first_exc.unaccounted_started_workers = tuple(unaccounted_e)  # type: ignore[attr-defined]
                    except Exception:
                        pass
            if not self._is_protected_run:
                for i_res, c_res, tr_res, ft_res in results:
                    with late_reconcile_lock:
                        recorded_terminal_pairs.add((i_res, c_res))
                    try:
                        self._append_failed_wave_physical_work(
                            self._build_failed_wave_record_from_trace(
                                phase=f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                                route=route_tag_e,
                                task_index=i_res,
                                task_id=tasks[i_res].task_id,
                                candidate=c_res,
                                harness_name=harnesses[c_res].name,
                                tr=tr_res,
                                first_touch=ft_res,
                                wave_exc=first_exc,
                            )
                        )
                    except Exception:
                        pass
                for i_f, c_f, snap_f, ft_f, cell_exc in failed_cell_records:
                    with late_reconcile_lock:
                        recorded_terminal_pairs.add((i_f, c_f))
                    try:
                        self._append_failed_wave_physical_work(
                            self._build_failed_wave_record_from_snapshot(
                                phase=f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                                route=route_tag_e,
                                snap=snap_f,
                                wave_exc=first_exc,
                                task_index=i_f,
                                task_id_override=tasks[i_f].task_id,
                                candidate=c_f,
                                harness_override=harnesses[c_f].name,
                                first_touch=ft_f,
                                cell_exc=cell_exc,
                            )
                        )
                    except Exception:
                        pass
                for i_u, c_u in unaccounted_e:
                    with late_reconcile_lock:
                        already_done_u = (i_u, c_u) in recorded_terminal_pairs or (i_u, c_u) in reconciled_late_pairs
                    if already_done_u:
                        continue
                    u_snap_e = _read_scoped_usage_snapshot(registered_jobs[(i_u, c_u)].get("sc"))
                    try:
                        self._append_failed_wave_physical_work({
                            "job_id": f"{i_u}:{c_u}",
                            "phase": f"{exp_prefix}_failed_wave_uncommitted_physical_work",
                            "route": route_tag_e,
                            "logical_reveal_committed": False,
                            "task_index": i_u,
                            "task_id": tasks[i_u].task_id,
                            "candidate": c_u,
                            "harness": harnesses[c_u].name,
                            "status": "worker_still_active_at_abort",
                            "worker_still_active": True,
                            "late_completion_reconciled": False,
                            "llm_calls_issued": u_snap_e["calls_issued"],
                            "llm_calls_completed": u_snap_e["calls_completed"],
                            "llm_calls_failed": u_snap_e["calls_failed"],
                            "llm_calls_outstanding": u_snap_e["calls_outstanding"],
                            "has_unknown_llm_usage": True,
                            "has_unknown_summarizer_usage": bool(harnesses[c_u].strategy == "working_memory"),
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "kv_cached_tokens": None,
                            "completed_prompt_tokens": u_snap_e["completed_prompt_tokens"],
                            "completed_completion_tokens": u_snap_e["completed_completion_tokens"],
                            "completed_kv_cached_tokens": u_snap_e["completed_kv_cached_tokens"],
                            "wave_exception_type": type(first_exc).__name__,
                            "wave_exception": str(first_exc),
                        })
                    except Exception:
                        pass
            if self._is_protected_run:
                raise RuntimeError("Protected cohort cell execution failed (details redacted).") from None
            raise first_exc
        return results

    def run_p1_proxy(
        self, tasks: Tuple[TaskDescriptor, ...]
    ) -> Tuple[Tuple[Tuple[int, ...], ...], float, CacheResidencySnapshot]:
        self._require_bound_tasks(tasks)
        self._reset_phase_first_touch_counters()
        t0 = time.monotonic()
        n = len(tasks)
        m = len(self._p1_harnesses)
        coords = [(i, c) for i in range(n) for c in range(m)]
        grid: List[List[int]] = [[0] * m for _ in range(n)]
        halted_grid: List[List[int]] = [[0] * m for _ in range(n)]

        results = self._run_cells_work_conserving(tasks, coords, self._p1_harnesses, f"p1_r{self._run_seq}")
        pre_p1_chk_tracked = False
        pre_p1_chk_existed = False
        pre_p1_chk_size = 0
        post_p1_size: Optional[int] = None
        post_p1_sha: Optional[str] = None
        p1_commit_published = False
        staged_p1_ft: List[Tuple[int, int, int]] = []
        with self._lock:
            pre_p1_g = self._first_touch_global_hits
            pre_p1_h = self._first_touch_task_hits
            pre_p1_m = self._first_touch_task_misses
        post_p1_g = pre_p1_g
        post_p1_h = pre_p1_h
        post_p1_m = pre_p1_m
        post_p1_res = 0.0
        try:
            staged_p1_checkpoints: List[Dict[str, Any]] = []
            for i, c, tr, ft in results:
                raw_val = _require_strict_ok_binary_outcome(
                    tr, expected_digest_kind=self._expected_digest_kind, redact_task_id=self._is_protected_run
                )
                p1_h_c = self._p1_harnesses[c]
                is_halted = int(
                    tr.llm_calls_completed <= p1_h_c.max_steps
                    and tr.terminal_reason != "step_limit_reached"
                )
                halted_grid[i][c] = is_halted
                val = (raw_val if is_halted else 0) if self._p1_halting_gated else raw_val
                grid[i][c] = val
                if ft:
                    staged_p1_ft.append((
                        ft["prompt_tokens"],
                        ft["cached_tokens"],
                        self._p1_sys_prefix_by_name[self._p1_harnesses[c].name],
                    ))
                chk_entry: Dict[str, Any] = {
                    "phase": "p1",
                    "task_id": tasks[i].task_id,
                    "candidate": c,
                    "harness": self._p1_harnesses[c].name,
                    "tgc_pass": val,
                    "status": tr.eval_result.status,
                    "digest_kind": tr.eval_result.digest_kind,
                    "terminal_reason": tr.terminal_reason,
                    "llm_calls": tr.llm_calls_completed,
                    "prompt_tokens": tr.completed_prompt_tokens_total,
                    "completion_tokens": tr.completed_completion_tokens_total,
                    "kv_cached_tokens": tr.completed_kv_cached_tokens_total,
                    "first_touch_prompt_tokens": ft.get("prompt_tokens", 0),
                    "first_touch_cached_tokens": ft.get("cached_tokens", 0),
                    "llm_wall_ms": tr.llm_simulated_or_wall_ms,
                }
                if self._p1_halting_gated:
                    chk_entry["raw_tgc_pass"] = raw_val
                    chk_entry["halted_at_proxy_cap"] = bool(is_halted)
                staged_p1_checkpoints.append(chk_entry)
            for p_t, k_t, pref_t in staged_p1_ft:
                pref = max(0, int(pref_t))
                p_toks = max(0, int(p_t))
                k_toks = min(p_toks, max(0, int(k_t)))
                g_cap = min(k_toks, pref)
                t_hits = max(0, k_toks - g_cap)
                t_total = max(0, p_toks - pref)
                t_miss = max(0, t_total - t_hits)
                post_p1_g += g_cap
                post_p1_h += t_hits
                post_p1_m += t_miss
            p1_denom = post_p1_h + post_p1_m
            post_p1_res = (post_p1_h / p1_denom) if p1_denom > 0 else 0.0

            if not self._is_protected_run and self._checkpoint_path is not None:
                if self._checkpoint_path.exists():
                    pre_p1_chk_existed = True
                    pre_p1_chk_size = int(self._checkpoint_path.stat().st_size)
                pre_p1_chk_tracked = True
            for rec_p1 in staged_p1_checkpoints:
                self._append_checkpoint(rec_p1)
            if not self._is_protected_run and self._checkpoint_path is not None and self._checkpoint_path.exists():
                post_p1_size = int(self._checkpoint_path.stat().st_size)
                post_p1_sha = _sha256_file_prefix(self._checkpoint_path, post_p1_size)
            with self._lock:
                self._persist_reveal_ledger_locked(
                    waves_override=self._ordered_reveal_ledger,
                    committed_checkpoint_bytes=post_p1_size,
                    committed_checkpoint_sha256=post_p1_sha,
                    p1_committed=True,
                )
                p1_commit_published = True
                self._committed_p1 = True
                self._last_p1_halted_mask = tuple(tuple(r) for r in halted_grid)
                if self._enable_p1_continuation:
                    self._last_p1_traces = {(i_r, c_r): tr_r for (i_r, c_r, tr_r, _ft_r) in results}
                self._p1_executed_for_active_cohort = True
                self._p1_arrival_residency = post_p1_res
                if post_p1_size is not None:
                    self._committed_checkpoint_bytes = post_p1_size
                    self._committed_checkpoint_sha256 = post_p1_sha
                self._first_touch_global_hits = post_p1_g
                self._first_touch_task_hits = post_p1_h
                self._first_touch_task_misses = post_p1_m
                self._estimated_residency = post_p1_res
        except BaseException as p1_chk_exc:
            # 3-state inspection of authoritative commit record on disk ("absent" | "valid" | "indeterminate"):
            # On "indeterminate" (UNCONDITIONALLY, never overridden by an in-memory flag!), preserve BOTH
            # files untouched and stop recovery without truncating or classifying P1 (fixes S2-R33 P0-6)!
            disk_p1_state, disk_p1_rec, _disk_p1_err = self._inspect_authoritative_reveal_record_disk()
            if disk_p1_state == "indeterminate":
                if self._is_protected_run:
                    raise RuntimeError("Protected cohort P1 wave commit failed (details redacted).") from None
                raise
            disk_p1_bytes = int(disk_p1_rec["committed_checkpoint_bytes"]) if disk_p1_rec is not None else 0
            p1_already_committed_on_disk = bool(
                (self._reveal_ledger_path is None and p1_commit_published)
                or (
                    disk_p1_state == "valid"
                    and disk_p1_rec is not None
                    and disk_p1_rec.get("p1_committed") is True
                    and (
                        post_p1_size is None
                        or (
                            disk_p1_bytes >= post_p1_size
                            and disk_p1_rec.get("committed_checkpoint_sha256") == post_p1_sha
                        )
                    )
                )
            )
            if p1_already_committed_on_disk:
                with self._lock:
                    self._committed_p1 = True
                    self._last_p1_halted_mask = tuple(tuple(r) for r in halted_grid)
                    self._p1_executed_for_active_cohort = True
                    self._p1_arrival_residency = post_p1_res
                    if disk_p1_rec is not None:
                        self._committed_checkpoint_bytes = max(self._committed_checkpoint_bytes, disk_p1_bytes)
                        if disk_p1_rec.get("committed_checkpoint_sha256") is not None:
                            self._committed_checkpoint_sha256 = disk_p1_rec.get("committed_checkpoint_sha256")
                    self._first_touch_global_hits = post_p1_g
                    self._first_touch_task_hits = post_p1_h
                    self._first_touch_task_misses = post_p1_m
                    self._estimated_residency = post_p1_res
            else:
                if pre_p1_chk_tracked:
                    self._rollback_checkpoint_in_place(
                        pre_existed=pre_p1_chk_existed,
                        pre_size=pre_p1_chk_size,
                        min_authoritative_bytes=disk_p1_bytes,
                    )
                if not self._is_protected_run:
                    for i_res, c_res, tr_res, ft_res in results:
                        try:
                            self._append_failed_wave_physical_work(
                                self._build_failed_wave_record_from_trace(
                                    phase=f"p1_r{self._run_seq}_failed_wave_commit_uncommitted_physical_work",
                                    route="p1_proxy",
                                    task_index=i_res,
                                    task_id=tasks[i_res].task_id,
                                    candidate=c_res,
                                    harness_name=self._p1_harnesses[c_res].name,
                                    tr=tr_res,
                                    first_touch=ft_res,
                                    wave_exc=p1_chk_exc,
                                )
                            )
                        except Exception:
                            pass
            if self._is_protected_run:
                raise RuntimeError("Protected cohort P1 wave commit failed (details redacted).") from None
            raise

        mat = tuple(tuple(row) for row in grid)
        # Preserve P1 scan arrival hit rate separately from genuine post-P1 cache retention!
        p1_arrival_res = self.observe_cache("post_p1").estimated_task_residency
        # Genuine post-P1 watermark retention probe (1-token check on earliest task prompt after scan completes)
        self._reset_phase_first_touch_counters()
        try:
            p1_h0 = self._p1_harnesses[0]
            probe_builder = HarnessContextBuilder(
                p1_h0,
                tasks[0].task_id,
                tasks[0].instruction,
                self._tok,
                summarizer=(_unbound_branch_summarizer if p1_h0.strategy == "working_memory" else None),
            )
            probe_prompt = probe_builder.build_next_prompt()
            _, pr_p, _, pr_k, _, _ = self._llm.generate_raw_from_token_ids(
                probe_prompt.token_ids,
                max_generation_tokens=1,
                temperature=0.0,
                top_p=1.0,
                decode_seed=p1_h0.decode_seed,
                arm_tag=f"p1_r{self._run_seq}",
                task_id=("" if self._is_protected_run else tasks[0].task_id),
                branch_name=p1_h0.name,
                request_kind="post_p1_residency_probe",
            )
            self._record_first_touch(
                pr_p,
                pr_k,
                sys_prefix_tokens=self._p1_sys_prefix_by_name[p1_h0.name],
            )
        except BaseException:
            with self._lock:
                self._post_p1_watermark_probe_succeeded = False
            if self._is_protected_run:
                raise RuntimeError("Protected cohort post-P1 residency probe failed (details redacted).") from None
            raise
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        snap = self.observe_cache("post_p1")
        with self._lock:
            self._warm_state_established = True
            self._p1_executed_for_active_cohort = True
            self._post_p1_watermark_probe_succeeded = True
            self._p1_arrival_residency = p1_arrival_res
            self._post_p1_watermark_residency = snap.estimated_task_residency
            self._trace_events.append(["p1", _hash_binary_matrix(mat)])
        # Reset phase counters so subsequent Full audit batches measure genuine post-P1 first-touch hits!
        self._reset_phase_first_touch_counters()
        return mat, elapsed_ms, snap

    def execute_cell_batch(
        self, tasks: Tuple[TaskDescriptor, ...], batch: List[Tuple[int, int]]
    ) -> Tuple[Dict[Tuple[int, int], int], float]:
        self._require_bound_tasks(tasks)
        t0 = time.monotonic()
        out: Dict[Tuple[int, int], int] = {}
        with self._lock:
            p1_prefix_map: Optional[Dict[Tuple[int, int], BranchExecutionTrace]] = (
                dict(self._last_p1_traces)
                if (self._enable_p1_continuation and self._p1_executed_for_active_cohort and self._last_p1_traces)
                else None
            )
        if p1_prefix_map is not None:
            results = self._run_cells_work_conserving(
                tasks,
                batch,
                self._full_harnesses,
                f"full_r{self._run_seq}",
                prefix_traces_by_coord=p1_prefix_map,
            )
        else:
            results = self._run_cells_work_conserving(
                tasks,
                batch,
                self._full_harnesses,
                f"full_r{self._run_seq}",
            )

        # Stage the COMPLETE wave and snapshot pre-wave in-memory state BEFORE committing so ANY
        # interruption across staging, `stat()`, checkpoint appends, atomic rename, OR post-rename
        # in-memory assignment reconciles STRICTLY IDEMPOTENTLY against the authoritative disk commit
        # (never duplicating waves/counters, never truncating on indeterminate read; fixes S2-R32 P0-5/P0-6)!
        pre_chk_tracked = False
        pre_chk_existed = False
        pre_chk_size = 0
        post_chk_size: Optional[int] = None
        post_chk_sha: Optional[str] = None
        wave_commit_published = False
        staged_traces: Dict[Tuple[int, int], str] = {}
        staged_outcomes: Dict[Tuple[int, int], int] = {}
        staged_ft: List[Tuple[int, int, int]] = []
        ordered_batch: Optional[Tuple[Tuple[int, int, int], ...]] = None
        with self._lock:
            pre_waves_c = tuple(self._ordered_reveal_ledger)
            pre_g_c = self._first_touch_global_hits
            pre_h_c = self._first_touch_task_hits
            pre_m_c = self._first_touch_task_misses
            pre_trace_len_c = len(self._trace_events)
            p1_exec_flag_c = self._p1_executed_for_active_cohort
        post_g_c = pre_g_c
        post_h_c = pre_h_c
        post_m_c = pre_m_c
        post_res_c = 0.0
        expected_post_waves_c: Optional[Tuple[Tuple[Tuple[int, int, int], ...], ...]] = None
        expected_trace_ev_c: Optional[List[Any]] = None

        def _apply_cell_wave_in_memory_locked(
            target_waves: Tuple[Tuple[Tuple[int, int, int], ...], ...],
            c_bytes: Optional[int],
            c_sha: Optional[str],
        ) -> None:
            # Purely idempotent state assignment from pre-computed target snapshot (NEVER `+=` or
            # unconditional `.append()` — safe even if interrupted mid-function and re-invoked!).
            self._first_touch_global_hits = post_g_c
            self._first_touch_task_hits = post_h_c
            self._first_touch_task_misses = post_m_c
            self._estimated_residency = post_res_c
            if p1_exec_flag_c:
                self._post_p1_exec_residency = post_res_c
            else:
                self._direct_full_residency = post_res_c
            self._cell_traces.update(staged_traces)
            self._known_outcomes.update(staged_outcomes)
            self._ordered_reveal_ledger = list(target_waves)
            if c_bytes is not None:
                self._committed_checkpoint_bytes = int(c_bytes)
                self._committed_checkpoint_sha256 = c_sha
            if expected_trace_ev_c is not None and len(self._trace_events) == pre_trace_len_c:
                self._trace_events.append(expected_trace_ev_c)

        try:
            staged_checkpoints: List[Dict[str, Any]] = []
            for i, c, tr, ft in results:
                val = _require_strict_ok_binary_outcome(
                    tr, expected_digest_kind=self._expected_digest_kind, redact_task_id=self._is_protected_run
                )
                out[(i, c)] = val
                if ft:
                    staged_ft.append((
                        ft["prompt_tokens"],
                        ft["cached_tokens"],
                        self._full_sys_prefix_by_name[self._full_harnesses[c].name],
                    ))
                staged_traces[(i, c)] = _trace_cell_digest(tasks[i].task_id, self._full_harnesses[c].name, tr)
                staged_outcomes[(i, c)] = val
                staged_checkpoints.append({
                    "phase": "full_cell",
                    "task_id": tasks[i].task_id,
                    "candidate": c,
                    "harness": self._full_harnesses[c].name,
                    "tgc_pass": val,
                    "status": tr.eval_result.status,
                    "digest_kind": tr.eval_result.digest_kind,
                    "terminal_reason": tr.terminal_reason,
                    "llm_calls": tr.llm_calls_completed,
                    "prompt_tokens": tr.completed_prompt_tokens_total,
                    "completion_tokens": tr.completed_completion_tokens_total,
                    "kv_cached_tokens": tr.completed_kv_cached_tokens_total,
                    "first_touch_prompt_tokens": ft.get("prompt_tokens", 0),
                    "first_touch_cached_tokens": ft.get("cached_tokens", 0),
                    "summarizer_calls": tr.summarizer_calls,
                    "p1_continuation_replayed_steps": int(tr.fork_replay_verified),
                    "llm_wall_ms": tr.llm_simulated_or_wall_ms,
                })
            for p_t, k_t, pref_t in staged_ft:
                pref = max(0, int(pref_t))
                p_toks = max(0, int(p_t))
                k_toks = min(p_toks, max(0, int(k_t)))
                g_cap = min(k_toks, pref)
                t_hits = max(0, k_toks - g_cap)
                t_total = max(0, p_toks - pref)
                t_miss = max(0, t_total - t_hits)
                post_g_c += g_cap
                post_h_c += t_hits
                post_m_c += t_miss
            denom_c = post_h_c + post_m_c
            post_res_c = (post_h_c / denom_c) if denom_c > 0 else 0.0

            ordered_batch = tuple((int(i), int(c), int(out[(i, c)])) for (i, c) in batch)
            expected_post_waves_c = pre_waves_c + (ordered_batch,)
            expected_trace_ev_c = ["batch", [list(cell) for cell in ordered_batch]]
            if not self._is_protected_run and self._checkpoint_path is not None:
                if self._checkpoint_path.exists():
                    pre_chk_existed = True
                    pre_chk_size = int(self._checkpoint_path.stat().st_size)
                pre_chk_tracked = True
            for rec in staged_checkpoints:
                self._append_checkpoint(rec)
            if not self._is_protected_run and self._checkpoint_path is not None and self._checkpoint_path.exists():
                post_chk_size = int(self._checkpoint_path.stat().st_size)
                post_chk_sha = _sha256_file_prefix(self._checkpoint_path, post_chk_size)
            with self._lock:
                self._persist_reveal_ledger_locked(
                    waves_override=list(expected_post_waves_c),
                    committed_checkpoint_bytes=post_chk_size,
                    committed_checkpoint_sha256=post_chk_sha,
                )
                wave_commit_published = True
                _apply_cell_wave_in_memory_locked(expected_post_waves_c, post_chk_size, post_chk_sha)
        except BaseException as commit_exc:
            # 3-state inspection of authoritative commit record on disk ("absent" | "valid" | "indeterminate"):
            # On "indeterminate" (UNCONDITIONALLY, never overridden by an in-memory flag!), preserve BOTH
            # files untouched and stop recovery (fixes S2-R33 P0-6)!
            disk_state, disk_rec, _disk_err = self._inspect_authoritative_reveal_record_disk()
            if disk_state == "indeterminate":
                if self._is_protected_run:
                    raise RuntimeError("Protected cohort cell wave commit failed (details redacted).") from None
                raise
            disk_bytes = int(disk_rec["committed_checkpoint_bytes"]) if disk_rec is not None else 0
            disk_waves_t: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
                tuple(
                    tuple(tuple(int(x) for x in cell) for cell in w)  # type: ignore[misc]
                    for w in disk_rec["waves"]
                )
                if disk_rec is not None
                else ()
            )
            with self._lock:
                wave_already_committed_on_disk = bool(
                    (self._reveal_ledger_path is None and wave_commit_published)
                    or (
                        expected_post_waves_c is not None
                        and disk_state == "valid"
                        and disk_rec is not None
                        and disk_waves_t == expected_post_waves_c
                    )
                )
                if wave_already_committed_on_disk and expected_post_waves_c is not None:
                    eff_waves = disk_waves_t if disk_state == "valid" else expected_post_waves_c
                    eff_bytes = disk_bytes if disk_rec is not None else post_chk_size
                    eff_sha = (
                        disk_rec.get("committed_checkpoint_sha256")
                        if disk_rec is not None
                        else post_chk_sha
                    )
                    _apply_cell_wave_in_memory_locked(eff_waves, eff_bytes, eff_sha)
            if not wave_already_committed_on_disk:
                # Positively confirmed uncommitted: safe to truncate uncommitted trailing bytes
                # (never below `disk_bytes`) and record failed-wave physical work separately!
                if pre_chk_tracked:
                    self._rollback_checkpoint_in_place(
                        pre_existed=pre_chk_existed,
                        pre_size=pre_chk_size,
                        min_authoritative_bytes=disk_bytes,
                    )
                if not self._is_protected_run:
                    for i_res, c_res, tr_res, ft_res in results:
                        try:
                            self._append_failed_wave_physical_work(
                                self._build_failed_wave_record_from_trace(
                                    phase=f"full_r{self._run_seq}_failed_wave_commit_uncommitted_physical_work",
                                    route="cell_batch",
                                    task_index=i_res,
                                    task_id=tasks[i_res].task_id,
                                    candidate=c_res,
                                    harness_name=self._full_harnesses[c_res].name,
                                    tr=tr_res,
                                    first_touch=ft_res,
                                    wave_exc=commit_exc,
                                )
                            )
                        except Exception:
                            pass
            if self._is_protected_run:
                raise RuntimeError("Protected cohort cell wave commit failed (details redacted).") from None
            raise

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return out, elapsed_ms

    def run_full_forked_cohort(
        self,
        tasks: Tuple[TaskDescriptor, ...],
        tie_ranks: Tuple[int, ...],
        b_cells: int,
    ) -> FullExecutionReceipt:
        self._require_bound_tasks(tasks)
        t0 = time.monotonic()
        n = len(tasks)
        m = len(self._full_harnesses)
        if b_cells < m:
            raise ValueError(f"Full forked cohort requires b_cells={b_cells} >= M={m}.")
        tasks_per_wave = max(1, b_cells // m)
        grid: List[List[int]] = [[0] * m for _ in range(n)]
        measured_wave_sizes: List[int] = []

        for w_idx, start in enumerate(range(0, n, tasks_per_wave)):
            wave_tasks = tasks[start : start + tasks_per_wave]
            fork_wave_exc_box: List[Optional[BaseException]] = [None]
            fork_late_lock = threading.Lock()
            fork_late_seen_ids: set[int] = set()
            fork_phase_tag = f"forkfull_r{self._run_seq}_w{w_idx}_failed_wave_uncommitted_physical_work"

            def _on_fork_late_reconcile(
                late_snap: Dict[str, Any],
                *,
                _exc_box: List[Optional[BaseException]] = fork_wave_exc_box,
                _seen: set[int] = fork_late_seen_ids,
                _lock: threading.Lock = fork_late_lock,
                _phase: str = fork_phase_tag,
            ) -> None:
                if self._is_protected_run:
                    return
                jid_val = int(late_snap.get("job_id", -1))
                with _lock:
                    if jid_val in _seen:
                        return
                    _seen.add(jid_val)
                w_ref = _exc_box[0] or RuntimeError("Forked wave late worker completion")
                try:
                    self._append_failed_wave_physical_work(
                        self._build_failed_wave_record_from_snapshot(
                            phase=_phase,
                            route="full_forked",
                            snap=late_snap,
                            wave_exc=w_ref,
                        )
                    )
                except Exception:
                    pass

            try:
                metrics = run_parallel_forked_cohort(
                    pool=self._pool,
                    tasks=wave_tasks,
                    harnesses=self._full_harnesses,
                    tokenizer=self._tok,
                    llm=self._llm,
                    experiment_prefix=f"forkfull_r{self._run_seq}_w{w_idx}",
                    step_timeout_s=self._step_timeout_s,
                    task_timeout_s=self._task_timeout_s,
                    expected_digest_kind=self._expected_digest_kind,
                    redact_task_ids=self._is_protected_run,
                    on_late_reconcile=_on_fork_late_reconcile,
                )
            except BaseException as exc:
                fork_wave_exc_box[0] = exc
                if not self._is_protected_run:
                    # Preserve completed/started physical branch work from the failed forked wave
                    # WITHOUT double-counting shared fork generations (skip zero-generation pure
                    # follower mirrors!) and WITHOUT advancing `_ordered_reveal_ledger` (fixes S2-R29 P0-3 & S2-R34 P0-4)!
                    cohort_snaps = getattr(exc, "cohort_branch_telemetry", None)
                    if not cohort_snaps:
                        comp_sn = getattr(exc, "completed_branch_telemetry", ()) or ()
                        fail_sn = getattr(exc, "failed_branch_telemetry", ()) or ()
                        cohort_snaps = tuple(fail_sn) + tuple(comp_sn)
                    for sn in (cohort_snaps or ()):
                        if not isinstance(sn, Mapping):
                            continue
                        main_issued = int(sn.get("llm_calls_issued") or 0)
                        main_comp = int(sn.get("llm_calls_completed") or 0)
                        sum_issued = int(sn.get("summarizer_calls_issued") or 0)
                        sum_comp = int(sn.get("summarizer_calls_completed") or 0)
                        if (
                            main_issued == 0
                            and main_comp == 0
                            and sum_issued == 0
                            and sum_comp == 0
                            and not sn.get("worker_still_active")
                        ):
                            continue
                        try:
                            self._append_failed_wave_physical_work(
                                self._build_failed_wave_record_from_snapshot(
                                    phase=fork_phase_tag,
                                    route="full_forked",
                                    snap=sn,
                                    wave_exc=exc,
                                )
                            )
                        except Exception:
                            pass
                if self._is_protected_run:
                    raise RuntimeError("Protected forked cohort execution failed (details redacted).") from None
                raise
            # Stage AND commit the complete forked wave with strictly idempotent state assignment
            # and 3-state disk inspection so post-rename interrupts NEVER duplicate waves, double-count
            # residency counters, or falsely emit failed-wave receipts (fixes S2-R32 P0-5 & P0-6)!
            staged_outcomes_f: Dict[Tuple[int, int], int] = {}
            staged_traces_f: Dict[Tuple[int, int], str] = {}
            wave_reveal_entries: Optional[Tuple[Tuple[int, int, int], ...]] = None
            expected_post_waves_f: Optional[Tuple[Tuple[Tuple[int, int, int], ...], ...]] = None
            fork_commit_published = False
            with self._lock:
                pre_waves_f = tuple(self._ordered_reveal_ledger)
                pre_g_f = self._first_touch_global_hits
                pre_h_f = self._first_touch_task_hits
                pre_m_f = self._first_touch_task_misses
            post_g_f = pre_g_f
            post_h_f = pre_h_f
            post_m_f = pre_m_f
            for ft in metrics.first_touch_records:
                bname = str(ft.get("branch_name", self._full_harnesses[0].name))
                pref = max(0, int(self._full_sys_prefix_by_name.get(bname, self._global_prefix_tokens)))
                p_toks = max(0, int(ft["prompt_tokens"]))
                k_toks = min(p_toks, max(0, int(ft["cached_tokens"])))
                g_cap = min(k_toks, pref)
                t_hits = max(0, k_toks - g_cap)
                t_total = max(0, p_toks - pref)
                t_miss = max(0, t_total - t_hits)
                post_g_f += g_cap
                post_h_f += t_hits
                post_m_f += t_miss
            denom_f = post_h_f + post_m_f
            post_res_f = (post_h_f / denom_f) if denom_f > 0 else 0.0

            def _apply_fork_wave_in_memory_locked(
                target_waves: Tuple[Tuple[Tuple[int, int, int], ...], ...],
            ) -> None:
                # Purely idempotent state assignment (NEVER `+=` or unconditional `.append()`!).
                self._first_touch_global_hits = post_g_f
                self._first_touch_task_hits = post_h_f
                self._first_touch_task_misses = post_m_f
                self._estimated_residency = post_res_f
                self._cell_traces.update(staged_traces_f)
                self._known_outcomes.update(staged_outcomes_f)
                self._ordered_reveal_ledger = list(target_waves)

            try:
                wave_reveal_list: List[Tuple[int, int, int]] = []
                for offset, task in enumerate(wave_tasks):
                    i = start + offset
                    summary = metrics.summaries_by_task_id[task.task_id]
                    for c, h in enumerate(self._full_harnesses):
                        tr = summary.traces[h.name]
                        val = _require_strict_ok_binary_outcome(
                            tr, expected_digest_kind=self._expected_digest_kind, redact_task_id=self._is_protected_run
                        )
                        wave_reveal_list.append((int(i), int(c), int(val)))
                        staged_traces_f[(i, c)] = _trace_cell_digest(task.task_id, h.name, tr)
                        staged_outcomes_f[(i, c)] = val
                wave_reveal_entries = tuple(wave_reveal_list)
                expected_post_waves_f = pre_waves_f + (wave_reveal_entries,)
                with self._lock:
                    self._persist_reveal_ledger_locked(waves_override=list(expected_post_waves_f))
                    fork_commit_published = True
                    _apply_fork_wave_in_memory_locked(expected_post_waves_f)
            except BaseException as commit_f_exc:
                disk_f_state, disk_f_rec, _disk_f_err = self._inspect_authoritative_reveal_record_disk()
                if disk_f_state == "indeterminate":
                    if self._is_protected_run:
                        raise RuntimeError("Protected forked wave commit failed (details redacted).") from None
                    raise
                disk_f_waves: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
                    tuple(
                        tuple(tuple(int(x) for x in cell) for cell in w)  # type: ignore[misc]
                        for w in disk_f_rec["waves"]
                    )
                    if disk_f_rec is not None
                    else ()
                )
                with self._lock:
                    fork_already_committed_on_disk = bool(
                        (self._reveal_ledger_path is None and fork_commit_published)
                        or (
                            expected_post_waves_f is not None
                            and disk_f_state == "valid"
                            and disk_f_rec is not None
                            and disk_f_waves == expected_post_waves_f
                        )
                    )
                    if fork_already_committed_on_disk and expected_post_waves_f is not None:
                        eff_waves_f = disk_f_waves if disk_f_state == "valid" else expected_post_waves_f
                        _apply_fork_wave_in_memory_locked(eff_waves_f)
                if not fork_already_committed_on_disk and not self._is_protected_run:
                    for offset, task in enumerate(wave_tasks):
                        i_f = start + offset
                        summary_f = metrics.summaries_by_task_id.get(task.task_id)
                        if summary_f is None:
                            continue
                        for c_f, h_f in enumerate(self._full_harnesses):
                            tr_f = summary_f.traces.get(h_f.name)
                            if tr_f is None:
                                continue
                            if (
                                tr_f.llm_calls_issued == 0
                                and tr_f.llm_calls_completed == 0
                                and tr_f.summarizer_calls_issued == 0
                                and tr_f.summarizer_calls_completed == 0
                            ):
                                continue
                            try:
                                self._append_failed_wave_physical_work(
                                    self._build_failed_wave_record_from_trace(
                                        phase=f"forkfull_r{self._run_seq}_w{w_idx}_failed_wave_commit_uncommitted_physical_work",
                                        route="full_forked",
                                        task_index=i_f,
                                        task_id=task.task_id,
                                        candidate=c_f,
                                        harness_name=tr_f.harness_name,
                                        tr=tr_f,
                                        first_touch=None,
                                        wave_exc=commit_f_exc,
                                    )
                                )
                            except Exception:
                                pass
                if self._is_protected_run:
                    raise RuntimeError("Protected forked wave commit failed (details redacted).") from None
                raise
            for (i_k, c_k), val_k in staged_outcomes_f.items():
                grid[i_k][c_k] = val_k
            measured_wave_sizes.append(len(wave_tasks) * m)

        mat = tuple(tuple(row) for row in grid)
        tots = [sum(mat[i][c] for i in range(n)) for c in range(m)]
        w = exact_winner(tots, tie_ranks)
        wall_ms = (time.monotonic() - t0) * 1000.0
        wave_sizes_t = tuple(measured_wave_sizes)
        with self._lock:
            if self._p1_executed_for_active_cohort:
                self._post_p1_exec_residency = self._estimated_residency
            else:
                self._post_p1_exec_residency = None
                self._direct_full_residency = self._estimated_residency
            self._trace_events.append(["full_forked", list(wave_sizes_t), _hash_binary_matrix(mat)])
        return FullExecutionReceipt(
            winner=w,
            wave_sizes=wave_sizes_t,
            paid_tasks=n,
            reported_elapsed_ms=wall_ms,
            post_exec_cache=self.observe_cache("post_exec"),
            outcome_digest_sha256=_hash_binary_matrix(mat),
            full_census_verified=True,
            outcome_matrix=mat,
        )

    def revealed_cell_reference_agreement(self) -> Dict[str, Any]:
        """
        Compare ONLY committed wave-revealed live Full cells against separate reference outcomes
        (forbidden on protected splits; fixes S2-R29 P0-3 & S2-R33 P0-6).
        When `self._reveal_ledger_path` is configured, inspects the authoritative on-disk commit
        record FIRST so disk-ahead-of-memory or indeterminate disk states are NEVER misrepresented
        by stale in-memory wave lists!
        """
        with self._lock:
            if self._is_protected_run:
                raise ProtectedSplitComplianceError(
                    "revealed_cell_reference_agreement() is forbidden on protected splits."
                )
            ref_map = self._reference_outcomes
            rev_path = self._reveal_ledger_path
            chk_path = self._checkpoint_path
            mem_waves = tuple(self._ordered_reveal_ledger)
        if rev_path is not None:
            d_state, d_rec, d_err = inspect_stage_e_reveal_commit_record_disk(rev_path)
            if d_state == "indeterminate":
                return {
                    "available": False,
                    "revealed_cells_checked": 0,
                    "revealed_cells_matched": 0,
                    "mismatched_cells": 0,
                    "all_matched": None,
                    "indeterminate_disk_error": d_err,
                }
            if d_state == "valid" and d_rec is not None:
                if chk_path is not None and int(d_rec.get("committed_checkpoint_bytes", 0)) > 0:
                    try:
                        verify_committed_stage_e_checkpoint_prefix(chk_path, d_rec)
                    except Exception as pfx_exc:
                        return {
                            "available": False,
                            "revealed_cells_checked": 0,
                            "revealed_cells_matched": 0,
                            "mismatched_cells": 0,
                            "all_matched": None,
                            "indeterminate_disk_error": f"{type(pfx_exc).__name__}: {pfx_exc}",
                        }
                waves_src: Sequence[Sequence[Sequence[int]]] = d_rec["waves"]
            else:
                waves_src = ()
            return compute_revealed_cell_reference_agreement_from_waves(waves_src, ref_map)
        return compute_revealed_cell_reference_agreement_from_waves(mem_waves, ref_map)

    def aggregate_winner_tgc_and_exact_match(
        self, tasks: Tuple[TaskDescriptor, ...], tie_ranks: Tuple[int, ...], winner: int
    ) -> Tuple[float, bool]:
        self._require_bound_tasks(tasks)
        n = len(tasks)
        m = len(self._full_harnesses)
        src = self._reference_outcomes if self._reference_outcomes is not None else self._known_outcomes
        if len(src) < n * m:
            raise BackendCapabilityError(
                "Full reference outcome matrix not yet observed on live backend; provide separate reference or run census."
            )
        tots = [sum(src[(i, c)] for i in range(n)) for c in range(m)]
        true_w = exact_winner(tots, tie_ranks)
        return tots[winner] / n, (winner == true_w)

    def execution_trace_digest_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[str]:
        self._require_bound_tasks(tasks)
        with self._lock:
            payload = {
                "version": "live_sglang_trace_v3",
                "task_manifest_sha256": _hash_task_manifest(tasks),
                "events": self._trace_events,
            }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()

    def cell_trace_digests_sha256(self, tasks: Tuple[TaskDescriptor, ...]) -> Optional[Mapping[Tuple[int, int], str]]:
        self._require_bound_tasks(tasks)
        with self._lock:
            return MappingProxyType(dict(self._cell_traces))
