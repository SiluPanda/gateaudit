import pytest

from gateaudit.appworld_pool import IsolatedAppWorldPool, TaskDescriptor
from gateaudit.forking import (
    MockDeterministicLLM,
    _hash_tokens,
    run_forked_full_task,
    run_independent_full_task,
    verify_fork_equivalence,
)
from gateaudit.harnesses import (
    HarnessConfig,
    MockTestTokenizer,
    SummarizerOutput,
    format_summarizer_messages,
    make_mock_test_summarizer,
)


def test_m5_1_and_m5_2_chained_compaction_preserved_and_zero_duplicate_summarizer_calls():
    """
    Exact S1-R5 M5-1 + M5-2 reproducer:
      - Two working_memory harnesses (max_steps=3 vs 4, trigger=1, keep=1) share 3 actions;
      - Leader stops at step 4; follower chains its previous summary `((7)|7)` -> TGC=1!
      - Verifies:
        1. Forked long-arm achieves TGC=1 (identical to independent, NOT TGC=0!),
        2. Physical summarizer call count in forked mode equals logical reported calls (ZERO duplicate calls!).
    """
    tok = MockTestTokenizer()
    task = TaskDescriptor("dev_fam_000_1", "dev_fam_000", "dev", 1, "Chain compaction test.")
    harnesses = (
        HarnessConfig(
            "C3_short", "working_memory", max_steps=3, max_context_tokens=4000, max_generation_tokens=100,
            compaction_trigger_tokens=1, compaction_keep_recent=1, max_summarizer_input_tokens=2000,
        ),
        HarnessConfig(
            "C3_long", "working_memory", max_steps=4, max_context_tokens=4000, max_generation_tokens=100,
            compaction_trigger_tokens=1, compaction_keep_recent=1, max_summarizer_input_tokens=2000,
        ),
    )

    def make_counting_summarizer():
        calls = [0]

        def _sum(system, task_inst, turns):
            calls[0] += 1
            text = "(" + "|".join(t.tool_output for t in turns) + ")"
            _, req_ids = tok.render_and_tokenize(
                format_summarizer_messages(system, task_inst, turns), enable_thinking=False
            )
            c_ids = tok.encode_text(text)
            return SummarizerOutput(text, len(req_ids), len(c_ids), 1.0, is_mock=True, completion_token_ids=c_ids)

        return _sum, calls

    def policy(ids, prompt, seed):
        action = "api_set('status','done:'+TASK_ID)" if "((7)|7)" in prompt else "print(7)"
        return "A", action

    sum_ind_s, cnt_ind_s = make_counting_summarizer()
    sum_ind_l, cnt_ind_l = make_counting_summarizer()
    sum_frk_s, cnt_frk_s = make_counting_summarizer()
    sum_frk_l, cnt_frk_l = make_counting_summarizer()

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        indep = run_independent_full_task(
            pool, task, harnesses, tok, MockDeterministicLLM(policy),
            summarizers={"C3_short": sum_ind_s, "C3_long": sum_ind_l},
            experiment_prefix="m51_ind",
        )
        forked = run_forked_full_task(
            pool, task, harnesses, tok, MockDeterministicLLM(policy),
            summarizers={"C3_short": sum_frk_s, "C3_long": sum_frk_l},
            experiment_prefix="m51_frk",
        )

    rep = verify_fork_equivalence(indep, forked)
    assert rep.verdict == "equivalent", f"mismatches={rep.mismatches}, inc={rep.inconclusive_reasons}"
    assert indep.traces["C3_long"].eval_result.tgc_pass == 1
    assert forked.traces["C3_long"].eval_result.tgc_pass == 1
    # Physical summarizer calls MUST equal reported summarizer calls (zero duplicate invocations!)
    assert cnt_frk_s[0] == forked.traces["C3_short"].summarizer_calls
    assert cnt_frk_l[0] == forked.traces["C3_long"].summarizer_calls
    assert cnt_frk_l[0] == cnt_ind_l[0]


def test_recursive_subgroup_tree_forking_achieves_optimal_sharing_and_branch_isolation():
    """
    3-arm 8-step test: arm 0 diverges at step 4 (window=3), while arms 1 & 2 stay identical
    through all 8 steps -> recursive subgroup sharing runs 13 LLM calls (not 18 or 24)!
    """
    tok = MockTestTokenizer()
    task = TaskDescriptor("dev_fam_001_1", "dev_fam_001", "dev", 1, "Multi-stage tree fork.")
    harnesses = (
        HarnessConfig("C1_win3", "sliding_window", max_steps=8, max_context_tokens=8000, max_generation_tokens=200, window_turns=3),
        HarnessConfig("C0_full_a", "full_history", max_steps=8, max_context_tokens=8000, max_generation_tokens=200),
        HarnessConfig("C0_full_b", "full_history", max_steps=8, max_context_tokens=8000, max_generation_tokens=200),
    )

    def policy(ids, prompt, seed):
        cnt = prompt.count("STEP_OK_")
        if cnt < 7:
            return f"step_{cnt + 1}", f"print('STEP_OK_{cnt + 1}')"
        return "finish", "api_set('status', 'done:' + TASK_ID)\nprint('STEP_OK_8')"

    with IsolatedAppWorldPool(num_workers=3, backend="local_sqlite") as pool:
        indep = run_independent_full_task(pool, task, harnesses, tok, MockDeterministicLLM(policy), experiment_prefix="tree_ind")
        forked = run_forked_full_task(pool, task, harnesses, tok, MockDeterministicLLM(policy), experiment_prefix="tree_frk")

    rep = verify_fork_equivalence(indep, forked)
    assert rep.verdict == "equivalent", f"mismatches={rep.mismatches}"
    assert indep.total_llm_calls == 24
    # Optimal recursive tree sharing: C1(window=3) drops turn 1 at step 5 -> 4 shared (all 3) + 4 (arm 0) + 4 shared (arms 1 & 2) = 12!
    assert forked.total_llm_calls == 12
    assert rep.llm_calls_saved == 12


def test_m5_3_and_m5_5_strict_3way_verdict_immutable_plan_and_large_token_hash():
    # Token hashing handles >= 2**32 without OverflowError
    assert _hash_tokens((0, 2**40, 2**65)) != _hash_tokens((0, 2**40, 2**65 + 1))

    tok = MockTestTokenizer()
    task = TaskDescriptor("dev_fam_002_1", "dev_fam_002", "dev", 1, "Final answer & mutation tests.")
    h_list = [
        HarnessConfig("C0", "full_history", max_steps=3, max_context_tokens=4000, max_generation_tokens=50),
        HarnessConfig("C1", "sliding_window", max_steps=3, max_context_tokens=4000, max_generation_tokens=50, window_turns=2),
    ]

    # M5-5: Callback mutating caller-owned harnesses list MUST NOT drop C1!
    def mutating_policy(ids, prompt, seed):
        if len(h_list) > 1:
            h_list.pop()
        return "Final answer A", None

    def alt_final_policy(ids, prompt, seed):
        return "Final answer B (DIFFERENT)", None

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        ind_a = run_independent_full_task(pool, task, h_list, tok, MockDeterministicLLM(mutating_policy), experiment_prefix="m55_i")
        assert set(ind_a.traces.keys()) == {"C0", "C1"}

        # M5-3: Same-mode comparison rejected
        with pytest.raises(ValueError, match="modes"):
            verify_fork_equivalence(ind_a, ind_a)

        # M5-3: Different final assistant answer with action_code=None MUST return verdict='mismatch'!
        h_pair = (
            HarnessConfig("C0", "full_history", max_steps=3, max_context_tokens=4000, max_generation_tokens=50),
            HarnessConfig("C1", "sliding_window", max_steps=3, max_context_tokens=4000, max_generation_tokens=50, window_turns=2),
        )
        frk_b = run_forked_full_task(pool, task, h_pair, tok, MockDeterministicLLM(alt_final_policy), experiment_prefix="m53_f")
        rep_diff = verify_fork_equivalence(ind_a, frk_b)
        assert rep_diff.verdict == "mismatch" and rep_diff.equivalent is False

        # M5-3: Timeout in both runs MUST yield verdict='inconclusive' (NEVER 'equivalent'!)
        def slow_policy(ids, prompt, seed):
            return "sleep", "api_sleep(1.5)"

        ind_to = run_independent_full_task(pool, task, h_pair, tok, MockDeterministicLLM(slow_policy), experiment_prefix="to_i", step_timeout_s=0.15)
        frk_to = run_forked_full_task(pool, task, h_pair, tok, MockDeterministicLLM(slow_policy), experiment_prefix="to_f", step_timeout_s=0.15)
        rep_to = verify_fork_equivalence(ind_to, frk_to)
        assert rep_to.verdict == "inconclusive" and rep_to.equivalent is False
        # S1-R10 M5 regression: timed-out issued action MUST be preserved (NEVER actions=() with attempted_steps=1!)
        assert ind_to.traces["C0"].eval_result.attempted_steps == 1
        assert ind_to.traces["C0"].actions == ("api_sleep(1.5)",)
        assert frk_to.traces["C0"].actions == ("api_sleep(1.5)",)

        # M5-4 polish: Benign tool output starting with "ERROR: " counts as completed replay via structured status,
        # and an escaping session exception raises ForkExecutionError carrying a partial cost receipt!
        from gateaudit.forking import ForkExecutionError

        def error_prefix_policy(ids, prompt, seed):
            n_tool = prompt.count("<tool_response>")
            if n_tool == 0:
                return "Step 1", "print('ERROR: benign payload from tool')"
            if n_tool == 1:
                return "Step 2", "api_set('k', '1')"
            return "Step 3", "api_set('status', 'done:dev_fam_002_1')"

        h_div = (
            HarnessConfig("C0", "full_history", max_steps=3, max_context_tokens=4000, max_generation_tokens=50),
            HarnessConfig("C1", "sliding_window", max_steps=3, max_context_tokens=4000, max_generation_tokens=50, window_turns=1),
        )
        frk_err_str = run_forked_full_task(pool, task, h_div, tok, MockDeterministicLLM(error_prefix_policy), experiment_prefix="errpfx_f")
        assert frk_err_str.traces["C1"].fork_replay_issued == 2
        assert frk_err_str.traces["C1"].fork_replay_completed == 2  # NOT miscounted as failed due to "ERROR: "!

        def crashing_policy(ids, prompt, seed):
            if prompt.count("<tool_response>") >= 1:
                raise RuntimeError("injected LLM outage")
            return "Step 1", "api_set('k', '1')"

        with pytest.raises(ForkExecutionError) as exc_info:
            run_forked_full_task(pool, task, h_div, tok, MockDeterministicLLM(crashing_policy), experiment_prefix="crash_f")
        pr = exc_info.value.partial_receipt
        assert pr.llm_calls_issued == 2 and pr.llm_calls_completed == 1 and pr.llm_calls_failed == 1
        assert pr.llm_calls_outstanding == 0 and pr.llm_calls_attributed == 2
        assert pr.task_id == task.task_id

        # S1-R8 M5 regression: TWO C3 working-memory arms both summarize before next LLM call raises ->
        # partial_receipt MUST preserve total_summarizer_calls_incurred == 2 (not just leader's 1)!
        from gateaudit.harnesses import make_mock_test_summarizer

        h_two_c3 = (
            HarnessConfig("C3a", "working_memory", max_steps=6, max_context_tokens=4000, max_generation_tokens=50, compaction_trigger_tokens=120, compaction_keep_recent=1),
            HarnessConfig("C3b", "working_memory", max_steps=6, max_context_tokens=4000, max_generation_tokens=50, compaction_trigger_tokens=125, compaction_keep_recent=1),
        )
        summ_calls = [0]
        base_summ = make_mock_test_summarizer(tok)

        def counting_summ(*args):
            summ_calls[0] += 1
            return base_summ(*args)

        def two_c3_crash_policy(ids, prompt, seed):
            if summ_calls[0] >= 2:
                raise RuntimeError("post-compaction LLM outage")
            return "Big step " + ("w " * 25), "print('" + ("x" * 220) + "')"

        with pytest.raises(ForkExecutionError) as exc_c3:
            run_forked_full_task(
                pool, task, h_two_c3, tok, MockDeterministicLLM(two_c3_crash_policy),
                summarizers={"C3a": counting_summ, "C3b": counting_summ}, experiment_prefix="c3crash_f",
            )
        assert summ_calls[0] == 2
        assert exc_c3.value.partial_receipt.total_summarizer_calls_incurred == 2


def test_s1_r9_roster_hash_step_status_replay_completion_tokens_and_late_branch_crash(tmp_path):
    """
    S1-R9 M5 regressions:
      1. M4 compute_harness_roster_sha256 == M5 summary.roster_sha256.
      2. Replay status mismatch (failed step replaying as succeeded with identical text) -> replay_mismatch.
      3. Completion token count / token-ID mismatch on identical text -> verdict='mismatch'; unprovided -> 'inconclusive'.
      4. Late-branch crash AFTER a completed C3 arm in BOTH independent & forked raises ForkExecutionError
         (NO AttributeError on fork_replay_ms!) preserving ALL completed traces, summarizer calls, and replay time!
    """
    from gateaudit.forking import ForkExecutionError, LLMResponse
    from gateaudit.harnesses import compute_harness_roster_sha256

    tok = MockTestTokenizer()
    task = TaskDescriptor("dev_fam_002_1", "dev_fam_002", "dev", 1, "S1-R9 M5 checks.")
    h_pair = (
        HarnessConfig("C0", "full_history", max_steps=3, max_context_tokens=4000, max_generation_tokens=50),
        HarnessConfig("C1", "sliding_window", max_steps=3, max_context_tokens=4000, max_generation_tokens=50, window_turns=1),
    )

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        # 1. Exact M4/M5 roster SHA-256 identity
        def simple_policy(ids, prompt, seed):
            return "Done", "api_set('status', 'done:dev_fam_002_1')"

        ind = run_independent_full_task(pool, task, h_pair, tok, MockDeterministicLLM(simple_policy), experiment_prefix="r9_r_i")
        frk = run_forked_full_task(pool, task, h_pair, tok, MockDeterministicLLM(simple_policy), experiment_prefix="r9_r_f")
        assert ind.roster_sha256 == frk.roster_sha256 == compute_harness_roster_sha256(h_pair)

        # 2. Completion token count / ID mismatch on identical decoded text -> verdict='mismatch'
        class CustomTokenLLM:
            def __init__(self, ctoks, cids):
                self._ctoks = ctoks
                self._cids = cids

            def generate_from_token_ids(self, token_ids, rendered_text, max_generation_tokens, temperature, top_p, decode_seed):
                return LLMResponse(
                    assistant_text="Done", action_code="api_set('status', 'done:dev_fam_002_1')",
                    prompt_tokens=len(token_ids), completion_tokens=self._ctoks,
                    kv_cached_tokens=0, simulated_or_wall_ms=1.0, completion_token_ids=self._cids,
                )

        ind_3 = run_independent_full_task(pool, task, h_pair, tok, CustomTokenLLM(3, (10, 20, 30)), experiment_prefix="r9_t3_i")
        frk_4 = run_forked_full_task(pool, task, h_pair, tok, CustomTokenLLM(4, (10, 20, 30, 40)), experiment_prefix="r9_t4_f")
        rep_ct = verify_fork_equivalence(ind_3, frk_4)
        assert rep_ct.verdict == "mismatch" and rep_ct.equivalent is False

        frk_diff_ids = run_forked_full_task(pool, task, h_pair, tok, CustomTokenLLM(3, (10, 20, 99)), experiment_prefix="r9_tid_f")
        rep_id = verify_fork_equivalence(ind_3, frk_diff_ids)
        assert rep_id.verdict == "mismatch" and rep_id.equivalent is False

        ind_none = run_independent_full_task(pool, task, h_pair, tok, CustomTokenLLM(3, None), experiment_prefix="r9_tn_i")
        frk_none = run_forked_full_task(pool, task, h_pair, tok, CustomTokenLLM(3, None), experiment_prefix="r9_tn_f")
        rep_inc = verify_fork_equivalence(ind_none, frk_none)
        assert rep_inc.verdict == "inconclusive" and rep_inc.equivalent is False

        # 3. Replay step_ok divergence (failed step replaying as succeeded with IDENTICAL output text!)
        class StatusFlipPoolWrapper:
            """Forwards to real pool, flipping step-1 structured step_ok from False (leader) to True (replay)
            while keeping the exact identical tool output text!"""

            def __init__(self, inner):
                self._inner = inner
                self.num_workers = inner.num_workers
                self._session_calls = 0

            def run_interactive_session(
                self, slot_index, task_id, experiment_name, step_callback,
                max_steps=40, step_timeout_s=10.0, receive_step_status=False, task_timeout_s=None,
            ):
                self._session_calls += 1
                is_first = self._session_calls == 1

                def wrapped_cb(step_idx, last_out, last_ok=True):
                    if step_idx == 2:
                        return step_callback(step_idx, "ERROR: identical_text", False if is_first else True)
                    return step_callback(step_idx, last_out, last_ok)

                return self._inner.run_interactive_session(
                    slot_index=slot_index, task_id=task_id, experiment_name=experiment_name,
                    step_callback=wrapped_cb, max_steps=max_steps, step_timeout_s=step_timeout_s,
                    receive_step_status=receive_step_status, task_timeout_s=task_timeout_s,
                )

        def three_step_policy(ids, prompt, seed):
            n_tool = prompt.count("<tool_response>")
            if n_tool == 0:
                return "Step 1", "print('ERROR: identical_text')"
            if n_tool == 1:
                return "Step 2", "print('ok2')"
            return "Step 3", "api_set('status', 'done:dev_fam_002_1')"

        frk_rstat = run_forked_full_task(
            StatusFlipPoolWrapper(pool), task, h_pair, tok,  # type: ignore[arg-type]
            MockDeterministicLLM(three_step_policy), experiment_prefix="r9_rstat",
        )
        assert frk_rstat.traces["C1"].eval_result.status == "replay_mismatch"
        assert "ok=True" in (frk_rstat.traces["C1"].eval_result.error or "")
        assert "ok=False" in (frk_rstat.traces["C1"].eval_result.error or "")

        # 4. Late-branch crash AFTER completed C3 branch in BOTH independent & forked -> NO AttributeError, FULL receipt!
        h_c3_late = (
            HarnessConfig("C3_first", "working_memory", max_steps=3, max_context_tokens=4000, max_generation_tokens=50, compaction_trigger_tokens=100, compaction_keep_recent=1),
            HarnessConfig("C0_second", "full_history", max_steps=4, max_context_tokens=4000, max_generation_tokens=50),
        )
        base_s = make_mock_test_summarizer(tok)

        def late_crash_policy(ids, prompt, seed):
            n_tool = prompt.count("<tool_response>")
            # After 3 steps, C3_first finishes (max_steps=3); on step 4 (only C0_second), crash!
            if n_tool >= 3:
                raise RuntimeError("late second-branch crash")
            return "Big step " + ("w " * 20), "print('" + ("z" * 160) + "')"

        with pytest.raises(ForkExecutionError) as exc_ind:
            run_independent_full_task(
                pool, task, h_c3_late, tok, MockDeterministicLLM(late_crash_policy),
                summarizers={"C3_first": base_s}, experiment_prefix="r9_lc_i",
            )
        assert exc_ind.value.partial_receipt.total_summarizer_calls_incurred >= 1
        assert any(t.harness_name == "C3_first" for t in exc_ind.value.partial_receipt.completed_branch_traces)

        with pytest.raises(ForkExecutionError) as exc_frk:
            run_forked_full_task(
                pool, task, h_c3_late, tok, MockDeterministicLLM(late_crash_policy),
                summarizers={"C3_first": base_s}, experiment_prefix="r9_lc_f",
            )
        assert exc_frk.value.partial_receipt.total_summarizer_calls_incurred >= 1
        assert any(t.harness_name == "C3_first" for t in exc_frk.value.partial_receipt.completed_branch_traces)
        assert exc_frk.value.partial_receipt.total_replay_wall_ms_incurred >= 0.0

        # 5. S1-R10 M5 regression: behaviorally distinct dict insertion order MUST yield verdict='mismatch'!
        ind_d1 = run_independent_full_task(
            pool, task, h_pair, tok,
            MockDeterministicLLM(lambda ids, p, s: ("Done", "d = {'a': 1, 'b': 2}")),
            experiment_prefix="r10_d1_i",
        )
        frk_d2 = run_forked_full_task(
            pool, task, h_pair, tok,
            MockDeterministicLLM(lambda ids, p, s: ("Done", "d = {'b': 2, 'a': 1}")),
            experiment_prefix="r10_d2_f",
        )
        rep_dict = verify_fork_equivalence(ind_d1, frk_d2)
        assert rep_dict.verdict == "mismatch" and rep_dict.equivalent is False

        # 6. S1-R11 M5 regressions:
        #    a) Foreign task_id / harness_name inside trace -> verdict='mismatch'!
        import dataclasses
        bad_tr = dataclasses.replace(frk_d2.traces["C0"], task_id="foreign_task_999")
        frk_foreign = dataclasses.replace(frk_d2, traces={"C0": bad_tr, "C1": frk_d2.traces["C1"]})
        rep_for = verify_fork_equivalence(ind_d1, frk_foreign)
        assert rep_for.verdict == "mismatch" and any("foreign trace identity" in m for m in rep_for.mismatches)

        #    b) Timed-out callback BEFORE submission (attempted_steps==0) MUST record actions==()!
        import time

        def slow_gen_policy(ids, prompt, seed):
            time.sleep(0.25)
            return "Late", "print('never_sent')"

        ind_late_cb = run_independent_full_task(
            pool, task, h_pair, tok, MockDeterministicLLM(slow_gen_policy),
            experiment_prefix="r11_latecb", step_timeout_s=0.06,
        )
        assert ind_late_cb.traces["C0"].eval_result.status == "timeout"
        assert ind_late_cb.traces["C0"].eval_result.attempted_steps == 0
        assert ind_late_cb.traces["C0"].actions == ()
        # S1-R12 M5 regression: timed-out in-flight LLM call MUST report issued=1, completed=0, outstanding=1
        # (NEVER 0 LLM calls / 0 ms!), AND unknown token usage = None!
        assert ind_late_cb.traces["C0"].llm_calls_issued == 1
        assert ind_late_cb.traces["C0"].llm_calls_completed == 0
        assert ind_late_cb.traces["C0"].llm_calls_outstanding == 1
        assert ind_late_cb.traces["C0"].llm_calls_attributed == 1
        assert ind_late_cb.traces["C0"].llm_simulated_or_wall_ms > 0.0
        assert ind_late_cb.traces["C0"].prompt_tokens_total is None
        assert ind_late_cb.total_llm_calls == 2 and ind_late_cb.total_llm_calls_outstanding == 2
        assert ind_late_cb.has_unknown_usage is True

        # S1-R12 M5 regressions:
        #   d) Empty state digest on BOTH sides MUST NEVER certify "equivalent" (returns "inconclusive"!)
        ind_empty_c0 = dataclasses.replace(
            ind_d1.traces["C0"],
            eval_result=dataclasses.replace(ind_d1.traces["C0"].eval_result, digest=""),
        )
        frk_empty_c0 = dataclasses.replace(
            ind_d1.traces["C0"],
            eval_result=dataclasses.replace(ind_d1.traces["C0"].eval_result, digest=""),
        )
        ind_e = dataclasses.replace(ind_d1, traces={"C0": ind_empty_c0, "C1": ind_d1.traces["C1"]})
        frk_e = dataclasses.replace(
            ind_d1, mode="forked", traces={"C0": frk_empty_c0, "C1": ind_d1.traces["C1"]}
        )
        rep_empty = verify_fork_equivalence(ind_e, frk_e)
        assert rep_empty.verdict == "inconclusive" and rep_empty.equivalent is False
        assert any("missing or malformed state digest" in r for r in rep_empty.inconclusive_reasons)

        #   e) run_independent_full_task with C3 missing summarizer MUST fail upfront with 0 LLM calls spent!
        h_ind_bad = (
            HarnessConfig("C0", "full_history", max_steps=3, max_context_tokens=4000, max_generation_tokens=50),
            HarnessConfig(
                "C3", "working_memory", max_steps=3, max_context_tokens=4000, max_generation_tokens=50,
                compaction_trigger_tokens=500, compaction_keep_recent=1, max_summarizer_input_tokens=1000,
            ),
        )
        llm_zero = MockDeterministicLLM(lambda ids, p, s: ("Done", None))
        with pytest.raises(ValueError, match="explicit callable summarizer"):
            run_independent_full_task(pool, task, h_ind_bad, tok, llm_zero, experiment_prefix="r12_upfront")
        assert llm_zero.total_calls == 0

        # S1-R13 M5 regressions:
        #   f) Noncallable C3 summarizer MUST fail upfront with 0 LLM calls in BOTH independent & forked!
        with pytest.raises(ValueError, match="explicit callable summarizer"):
            run_independent_full_task(
                pool, task, h_ind_bad, tok, llm_zero, summarizers={"C3": "not_callable"},  # type: ignore[dict-item]
                experiment_prefix="r13_noncall_i",
            )
        with pytest.raises(ValueError, match="explicit callable summarizer"):
            run_forked_full_task(
                pool, task, h_ind_bad, tok, llm_zero, summarizers={"C3": 123},  # type: ignore[dict-item]
                experiment_prefix="r13_noncall_f",
            )
        assert llm_zero.total_calls == 0

        #   g) Incomplete/fabricated replay counts (2,1,1), (2,2,0), (0,0,0), (1,0,99) MUST NEVER certify equivalent!
        ind_rep_ok = run_independent_full_task(
            pool, task, h_pair, tok, MockDeterministicLLM(three_step_policy), experiment_prefix="r13_rep_i"
        )
        frk_rep_ok = run_forked_full_task(
            pool, task, h_pair, tok, MockDeterministicLLM(three_step_policy), experiment_prefix="r13_rep_f"
        )
        assert verify_fork_equivalence(ind_rep_ok, frk_rep_ok).verdict == "equivalent"
        c1_tr = frk_rep_ok.traces["C1"]
        assert c1_tr.fork_step is not None and c1_tr.fork_replay_issued >= 1
        for bad_counts, exp_verdict in (
            ((c1_tr.fork_replay_issued, c1_tr.fork_replay_completed - 1, c1_tr.fork_replay_verified - 1), "inconclusive"),
            ((c1_tr.fork_replay_issued, c1_tr.fork_replay_completed, 0), "inconclusive"),
            ((0, 0, 0), "inconclusive"),
            ((1, 0, 99), "inconclusive"),
        ):
            bad_c1 = dataclasses.replace(
                c1_tr,
                fork_replay_issued=bad_counts[0],
                fork_replay_completed=bad_counts[1],
                fork_replay_verified=bad_counts[2],
            )
            bad_frk = dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C1": bad_c1})
            rep_bad = verify_fork_equivalence(ind_rep_ok, bad_frk)
            assert rep_bad.verdict == exp_verdict and rep_bad.equivalent is False

        # S1-R14 M5 regressions:
        #   h) Matching absent/malformed completion hashes, absent prompt hashes, matching tgc_pass=None,
        #      OR stripped fork_step=None on a diverged branch MUST NEVER certify equivalent!
        for mut_fn in (
            lambda tr: dataclasses.replace(tr, completion_token_hashes=()),
            lambda tr: dataclasses.replace(tr, completion_token_hashes=("not_a_sha",) * len(tr.completion_token_hashes)),
            lambda tr: dataclasses.replace(tr, prompt_token_hashes=()),
            lambda tr: dataclasses.replace(tr, eval_result=dataclasses.replace(tr.eval_result, tgc_pass=None)),
        ):
            ind_m = dataclasses.replace(ind_rep_ok, traces={**ind_rep_ok.traces, "C1": mut_fn(ind_rep_ok.traces["C1"])})
            frk_m = dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C1": mut_fn(frk_rep_ok.traces["C1"])})
            rep_m = verify_fork_equivalence(ind_m, frk_m)
            assert rep_m.verdict == "inconclusive" and rep_m.equivalent is False

        c1_nofork = dataclasses.replace(
            c1_tr, fork_step=None, fork_replay_issued=0, fork_replay_completed=0, fork_replay_verified=0,
            shared_worker_leader=None,
        )
        rep_nofork = verify_fork_equivalence(
            ind_rep_ok, dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C1": c1_nofork})
        )
        assert rep_nofork.verdict == "inconclusive" and rep_nofork.equivalent is False

        # S1-R15 M5 regressions:
        #   i) Relabeling an actual step-3 fork as fork_step=1 with (0,0,0) replay MUST return inconclusive!
        c1_step1 = dataclasses.replace(
            c1_tr, fork_step=1, fork_replay_issued=0, fork_replay_completed=0, fork_replay_verified=0, fork_replay_ms=0.0,
        )
        rep_step1 = verify_fork_equivalence(
            ind_rep_ok, dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C1": c1_step1})
        )
        assert rep_step1.verdict == "inconclusive" and rep_step1.equivalent is False
        #   j) Stripping ALL turn/token evidence on BOTH sides while retaining eval_result/LLM counts -> inconclusive!
        blank_fields = dict(
            assistant_outputs=(), actions=(), tool_outputs=(), step_statuses=(),
            prompt_token_hashes=(), completion_token_hashes=(), completion_token_counts=(),
        )
        ind_blank = dataclasses.replace(
            ind_rep_ok, traces={nm: dataclasses.replace(tr, **blank_fields) for nm, tr in ind_rep_ok.traces.items()}
        )
        frk_blank = dataclasses.replace(
            frk_rep_ok, traces={nm: dataclasses.replace(tr, **blank_fields) for nm, tr in frk_rep_ok.traces.items()}
        )
        rep_blank = verify_fork_equivalence(ind_blank, frk_blank)
        assert rep_blank.verdict in ("inconclusive", "mismatch") and rep_blank.equivalent is False
        #   k) Forged summary-level total_llm_calls=0 OR inconsistent per-branch LLM counters -> inconclusive!
        frk_sum_fake = dataclasses.replace(frk_rep_ok, total_llm_calls=0, total_llm_calls_issued=0, total_llm_calls_completed=0)
        assert verify_fork_equivalence(ind_rep_ok, frk_sum_fake).verdict == "inconclusive"
        for bad_llm in ((2, 1, 1), (0, 0, 0), (1, 0, 99)):
            c0_bad_llm = dataclasses.replace(
                frk_rep_ok.traces["C0"],
                llm_calls_issued=bad_llm[0], llm_calls_completed=bad_llm[1], llm_calls_failed=bad_llm[2],
            )
            rep_llm = verify_fork_equivalence(
                ind_rep_ok, dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C0": c0_bad_llm})
            )
            assert rep_llm.verdict == "inconclusive" and rep_llm.equivalent is False

        # S1-R16 M5 regressions:
        #   l) Genuine C2 terminal context_overflow fork on frozen roster MUST certify "equivalent"
        #      (terminal_prompt_token_hash preserves runtime terminal-bucket partitioning)!
        from gateaudit.harnesses import make_default_full_harnesses
        frozen_roster = make_default_full_harnesses()
        def _overflow_policy(ids, prompt, seed):
            n_done = prompt.count("OBS_DONE")
            return "take turn", ("print('x' * 35000)" if n_done == 4 else "print('OBS_' + 'DONE')")
        sm_c3 = {frozen_roster[-1].name: make_mock_test_summarizer(tok)}
        ind_ov = run_independent_full_task(
            pool, task, frozen_roster, tok, MockDeterministicLLM(_overflow_policy),
            summarizers=sm_c3, experiment_prefix="r16_ov_i",
        )
        frk_ov = run_forked_full_task(
            pool, task, frozen_roster, tok, MockDeterministicLLM(_overflow_policy),
            summarizers=sm_c3, experiment_prefix="r16_ov_f",
        )
        rep_ov = verify_fork_equivalence(ind_ov, frk_ov)
        assert rep_ov.verdict == "equivalent" and rep_ov.equivalent is True
        assert frk_ov.traces["C2_observation_masking"].fork_step == 6
        assert frk_ov.traces["C2_observation_masking"].fork_replay_verified == 5

        #   m) LLM client underbilling prompt_tokens=0 on a nonempty rendered prompt MUST fail closed!
        class UnderbillPromptLLM(MockDeterministicLLM):
            def generate_from_token_ids(self, *args, **kw):
                r = super().generate_from_token_ids(*args, **kw)
                return dataclasses.replace(r, prompt_tokens=0, kv_cached_tokens=0)

        with pytest.raises(ForkExecutionError, match="underbilled prompt tokens"):
            run_independent_full_task(
                pool, task, h_pair, tok, UnderbillPromptLLM(lambda ids, p, s: ("done", None)),
                experiment_prefix="r16_ub_i",
            )
        #   And hand-edited zero prompt_tokens_total on an ok trace with live calls MUST NOT certify equivalent!
        c0_zero_pt = dataclasses.replace(frk_rep_ok.traces["C0"], prompt_tokens_total=0, kv_cached_tokens_total=0)
        assert verify_fork_equivalence(
            ind_rep_ok, dataclasses.replace(frk_rep_ok, traces={**frk_rep_ok.traces, "C0": c0_zero_pt})
        ).verdict == "inconclusive"

        #    c) Timed-out prefix replay MUST NOT copy unexecuted expected prefix outputs/statuses!
        class TimeoutFirstReplayWrapper:
            def __init__(self, inner):
                self._inner = inner
                self.num_workers = inner.num_workers
                self._calls = 0

            def run_interactive_session(
                self, slot_index, task_id, experiment_name, step_callback,
                max_steps=40, step_timeout_s=10.0, receive_step_status=False, task_timeout_s=None,
            ):
                self._calls += 1
                if self._calls == 2:
                    # On follower replay, let step 1 be issued, then simulate timeout immediately!
                    step_callback(1, "", True)
                    from gateaudit.appworld_pool import WorldEvalResult, WorldTimingBreakdown
                    return WorldEvalResult(
                        task_id, experiment_name, "timeout", None, None, "", "none",
                        1, 0, (), True, "injected replay timeout",
                        WorldTimingBreakdown(None, None, None, None, None, 10.0), 0,
                    )
                return self._inner.run_interactive_session(
                    slot_index=slot_index, task_id=task_id, experiment_name=experiment_name,
                    step_callback=step_callback, max_steps=max_steps, step_timeout_s=step_timeout_s,
                    receive_step_status=receive_step_status, task_timeout_s=task_timeout_s,
                )

        frk_rep_to = run_forked_full_task(
            TimeoutFirstReplayWrapper(pool), task, h_pair, tok,  # type: ignore[arg-type]
            MockDeterministicLLM(three_step_policy), experiment_prefix="r11_repto",
        )
        t_c1 = frk_rep_to.traces["C1"]
        assert t_c1.eval_result.status == "timeout"
        assert t_c1.fork_replay_issued == 1 and t_c1.fork_replay_completed == 0 and t_c1.fork_replay_verified == 0
        assert len(t_c1.actions) == 1 and t_c1.tool_outputs == () and t_c1.step_statuses == ()

        # S1-R17 M5 regressions:
        #   1) Runtime LLM returning completion_tokens > max_generation_tokens MUST abort with ForkExecutionError
        #      and retain incurred LLM usage in partial_receipt!
        class OverCapLLM(MockDeterministicLLM):
            def generate_from_token_ids(self, **kw):
                kw["max_generation_tokens"] += 1
                return super().generate_from_token_ids(**kw)

        cap_h = h_pair[0].max_generation_tokens
        with pytest.raises(ForkExecutionError) as exc_cap:
            run_forked_full_task(
                pool, task, h_pair, tok,
                OverCapLLM(lambda *_: ("x" * (4 * (cap_h + 1)), None)),
                experiment_prefix="r17_overcap",
            )
        assert exc_cap.value.partial_receipt.llm_calls_issued == 1
        assert exc_cap.value.partial_receipt.llm_calls_failed == 1
        assert exc_cap.value.partial_receipt.has_unknown_usage is True
        assert exc_cap.value.partial_receipt.llm_simulated_or_wall_ms > 0.0

        #   2) Bogus non-64-hex roster_sha256, missing collateral_intact=None under full-state digest,
        #      over-cap completion_token_counts, AND matching zero C3 token billing with positive compaction_events rejected!
        with pytest.raises(ValueError, match="64-hex"):
            verify_fork_equivalence(
                dataclasses.replace(ind_rep_ok, roster_sha256="bogus"),
                dataclasses.replace(frk_rep_ok, roster_sha256="bogus"),
            )
        ind_nc = dataclasses.replace(
            ind_rep_ok,
            traces={**ind_rep_ok.traces, "C0": dataclasses.replace(
                ind_rep_ok.traces["C0"], eval_result=dataclasses.replace(ind_rep_ok.traces["C0"].eval_result, collateral_intact=None)
            )},
        )
        frk_nc = dataclasses.replace(
            frk_rep_ok,
            traces={**frk_rep_ok.traces, "C0": dataclasses.replace(
                frk_rep_ok.traces["C0"], eval_result=dataclasses.replace(frk_rep_ok.traces["C0"].eval_result, collateral_intact=None)
            )},
        )
        assert verify_fork_equivalence(ind_nc, frk_nc).verdict == "inconclusive"

        ov_counts = (cap_h + 1,) + ind_rep_ok.traces["C0"].completion_token_counts[1:]
        ind_ov = dataclasses.replace(
            ind_rep_ok,
            traces={**ind_rep_ok.traces, "C0": dataclasses.replace(
                ind_rep_ok.traces["C0"], completion_token_counts=ov_counts, completion_tokens_total=sum(ov_counts)
            )},
        )
        frk_ov = dataclasses.replace(
            frk_rep_ok,
            traces={**frk_rep_ok.traces, "C0": dataclasses.replace(
                frk_rep_ok.traces["C0"], completion_token_counts=ov_counts, completion_tokens_total=sum(ov_counts)
            )},
        )
        assert verify_fork_equivalence(ind_ov, frk_ov).verdict == "inconclusive"

        h_c3_pair = (
            HarnessConfig("C0_cmp", "full_history", max_steps=6, max_context_tokens=8000, max_generation_tokens=400),
            HarnessConfig(
                "C3_cmp", "working_memory", max_steps=6, max_context_tokens=8000, max_generation_tokens=400,
                compaction_trigger_tokens=200, compaction_keep_recent=1, max_summarizer_input_tokens=4000,
            ),
        )
        def c3_pol(tids, text, max_gen):
            if "k3_done" not in text:
                if "k2_done" in text:
                    return "step3 " + ("a" * 300), "print('k3_done ' + 'z'*600); api_set('k3', 'v3')"
                if "k1_done" in text:
                    return "step2 " + ("a" * 300), "print('k2_done ' + 'y'*600); api_set('k2', 'v2')"
                return "step1 " + ("a" * 300), "print('k1_done ' + 'x'*600); api_set('k1', 'v1')"
            return "done", None
        sums_r17 = {"C3_cmp": make_mock_test_summarizer(tok)}
        ind_c3 = run_independent_full_task(pool, task, h_c3_pair, tok, MockDeterministicLLM(c3_pol), summarizers=sums_r17, experiment_prefix="r17_c3i")
        frk_c3 = run_forked_full_task(pool, task, h_c3_pair, tok, MockDeterministicLLM(c3_pol), summarizers=sums_r17, experiment_prefix="r17_c3f")
        assert verify_fork_equivalence(ind_c3, frk_c3).verdict == "equivalent"
        assert len(ind_c3.traces["C3_cmp"].compaction_events) >= 1
        ind_c3_z = dataclasses.replace(ind_c3, traces={**ind_c3.traces, "C3_cmp": dataclasses.replace(ind_c3.traces["C3_cmp"], summarizer_prompt_tokens=0, summarizer_completion_tokens=0)})
        frk_c3_z = dataclasses.replace(frk_c3, traces={**frk_c3.traces, "C3_cmp": dataclasses.replace(frk_c3.traces["C3_cmp"], summarizer_prompt_tokens=0, summarizer_completion_tokens=0)})
        assert verify_fork_equivalence(ind_c3_z, frk_c3_z).verdict == "inconclusive"

        # S1-R18 M5 regressions:
        #   1) Executed action_code MUST appear in subsequent prompt history even when not echoed in assistant_text!
        seen_prompts = []
        act_sentinel = "api_set('mem', 'R18_ACTION_VISIBLE')"
        def act_hist_pol(ids, prompt, seed):
            if "step1_done_marker" not in prompt:
                return "step1_done_marker", act_sentinel
            seen_prompts.append(prompt)
            if "R18_ACTION_VISIBLE" in prompt and "step2_done" not in prompt:
                return "step2_done", f"api_set('status', 'done:{task.task_id}')"
            return "fin", None
        ind_ah = run_independent_full_task(pool, task, h_pair, tok, MockDeterministicLLM(act_hist_pol), experiment_prefix="r18_ahi")
        frk_ah = run_forked_full_task(pool, task, h_pair, tok, MockDeterministicLLM(act_hist_pol), experiment_prefix="r18_ahf")
        assert verify_fork_equivalence(ind_ah, frk_ah, expected_roster=h_pair).verdict == "equivalent"
        assert seen_prompts and all(act_sentinel in pr for pr in seen_prompts)
        assert all(tr.eval_result.tgc_pass == 1 for tr in ind_ah.traces.values())

        #   2) Relabeling authentic 2-token traces to a 1-token-cap roster SHA (with or without config swap),
        #      negative replay charges, AND status='ok' with timed_out=True MUST ALL fail closed!
        one_cap_ro = tuple(dataclasses.replace(x, max_generation_tokens=1) for x in h_pair)
        one_cap_sha = compute_harness_roster_sha256(one_cap_ro)
        with pytest.raises(ValueError, match="does not match committed roster_configs"):
            verify_fork_equivalence(
                dataclasses.replace(ind_rep_ok, roster_sha256=one_cap_sha),
                dataclasses.replace(frk_rep_ok, roster_sha256=one_cap_sha),
            )
        assert verify_fork_equivalence(
            dataclasses.replace(ind_rep_ok, roster_sha256=one_cap_sha, roster_configs=one_cap_ro),
            dataclasses.replace(frk_rep_ok, roster_sha256=one_cap_sha, roster_configs=one_cap_ro),
        ).verdict == "inconclusive"
        neg_frk = dataclasses.replace(
            frk_rep_ok,
            traces={k: dataclasses.replace(t, fork_replay_ms=-1.0) for k, t in frk_rep_ok.traces.items()},
            total_fork_replay_ms=-2.0,
        )
        assert verify_fork_equivalence(ind_rep_ok, neg_frk).verdict == "inconclusive"
        ok_to_ind = dataclasses.replace(
            ind_rep_ok,
            traces={k: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, timed_out=True)) for k, t in ind_rep_ok.traces.items()},
        )
        ok_to_frk = dataclasses.replace(
            frk_rep_ok,
            traces={k: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, timed_out=True)) for k, t in frk_rep_ok.traces.items()},
        )
        assert verify_fork_equivalence(ok_to_ind, ok_to_frk).verdict == "inconclusive"

        # S1-R19 M5 regressions:
        #   a) step_limit_reached after < max_steps, negative underlying controller_wall_ms, and
        #      ok status with callback_still_running=True MUST return inconclusive!
        ind_sl = dataclasses.replace(
            ind_rep_ok,
            traces={k: dataclasses.replace(t, terminal_reason="step_limit_reached", actions=(), tool_outputs=(), step_statuses=(), assistant_outputs=(), prompt_token_hashes=(), prompt_token_counts=(), completion_token_hashes=(), completion_token_counts=(), terminal_prompt_token_hash="a" * 64, eval_result=dataclasses.replace(t.eval_result, attempted_steps=0, completed_steps=0, recoverable_step_errors=()), llm_calls_attributed=0, llm_calls_issued=0, llm_calls_completed=0, prompt_tokens_total=0, completion_tokens_total=0, kv_cached_tokens_total=0) for k, t in ind_rep_ok.traces.items()},
            total_llm_calls=0, total_llm_calls_issued=0, total_llm_calls_completed=0,
        )
        frk_sl = dataclasses.replace(
            ind_sl, mode="forked", schedule_mode="recursive_tree_fork_sequential_replay",
            traces={k: dataclasses.replace(t, shared_worker_leader=("C0" if k != "C0" else None)) for k, t in ind_sl.traces.items()},
        )
        assert verify_fork_equivalence(ind_sl, frk_sl, expected_roster=h_pair).verdict == "inconclusive"
        neg_ctrl_ind = dataclasses.replace(
            ind_rep_ok,
            traces={k: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, timing=dataclasses.replace(t.eval_result.timing, controller_wall_ms=-1.0))) for k, t in ind_rep_ok.traces.items()},
        )
        assert verify_fork_equivalence(neg_ctrl_ind, frk_rep_ok).verdict == "inconclusive"
        cb_run_ind = dataclasses.replace(
            ind_rep_ok,
            traces={k: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, callback_still_running=True)) for k, t in ind_rep_ok.traces.items()},
        )
        assert verify_fork_equivalence(cb_run_ind, frk_rep_ok).verdict == "inconclusive"
        #   b) Aborting branch retains completed_prompt_tokens_incurred / completed_completion_tokens_incurred
        #      subtotal from prior successful call(s) alongside has_unknown_usage=True!
        class SecondCallOverCapLLM(MockDeterministicLLM):
            def __init__(self, fn):
                super().__init__(fn)
                self._n = 0
            def generate_from_token_ids(self, **kw):
                self._n += 1
                if self._n == 2:
                    kw["max_generation_tokens"] += 1
                return super().generate_from_token_ids(**kw)

        with pytest.raises(ForkExecutionError) as exc_sub:
            run_forked_full_task(
                pool, task, h_pair, tok,
                SecondCallOverCapLLM(lambda ids, pr, s: ("step1", "print('ok')") if "ok" not in pr else ("x" * (4 * (cap_h + 1)), None)),
                experiment_prefix="r19_sub",
            )
        pr_sub = exc_sub.value.partial_receipt
        assert pr_sub.llm_calls_issued == 2 and pr_sub.llm_calls_completed == 1 and pr_sub.llm_calls_failed == 1
        assert pr_sub.has_unknown_usage is True
        assert pr_sub.completed_prompt_tokens_incurred > 0 and pr_sub.completed_completion_tokens_incurred > 0

        # S1-R20 M5 regressions:
        #   a) Erasing C3 summarizer_wall_ms to 0 while compaction_events carry > 0 wall_ms -> inconclusive!
        ind_c3_ok = run_independent_full_task(
            pool, task, h_c3_pair, tok, MockDeterministicLLM(c3_pol),
            summarizers={"C3_cmp": make_mock_test_summarizer(tok)}, experiment_prefix="r20_c3i",
        )
        frk_c3_ok = run_forked_full_task(
            pool, task, h_c3_pair, tok, MockDeterministicLLM(c3_pol),
            summarizers={"C3_cmp": make_mock_test_summarizer(tok)}, experiment_prefix="r20_c3f",
        )
        assert verify_fork_equivalence(ind_c3_ok, frk_c3_ok, expected_roster=h_c3_pair).equivalent
        assert len(frk_c3_ok.traces["C3_cmp"].compaction_events) >= 1
        # Force positive event wall_ms so erasing summarizer_wall_ms to 0.0 is strictly outside 1e-6 tolerance
        pos_evs = tuple(
            dataclasses.replace(ev, wall_ms=40.0, observed_wall_ms=40.0, reported_wall_ms=40.0)
            for ev in frk_c3_ok.traces["C3_cmp"].compaction_events
        )
        frk_c3_erased = dataclasses.replace(
            frk_c3_ok,
            traces={
                **frk_c3_ok.traces,
                "C3_cmp": dataclasses.replace(
                    frk_c3_ok.traces["C3_cmp"], compaction_events=pos_evs, summarizer_wall_ms=0.0
                ),
            },
        )
        rep_erased = verify_fork_equivalence(ind_c3_ok, frk_c3_erased, expected_roster=h_c3_pair)
        assert rep_erased.verdict == "inconclusive" and any("summarizer wall_ms" in r for r in rep_erased.inconclusive_reasons)

        #   b) Prior branch completing 1 call then timing out on call 2, followed by sibling abort, MUST
        #      preserve the prior branch's completed prompt/completion token subtotals in ForkExecutionPartialReceipt!
        import threading as _thr_tta
        import time as _t

        release_tta_call2 = _thr_tta.Event()

        class TimeoutThenAbortLLM:
            def __init__(self):
                self.n = 0
                self.prompt0 = 0
            def generate_from_token_ids(self, **kw):
                self.n += 1
                if self.n == 1:
                    self.prompt0 = len(kw["token_ids"])
                    return LLMResponse("work", "print(1)", self.prompt0, 2, 0, 1.0, (1, 2))
                if self.n == 2:
                    release_tta_call2.wait(5.0)
                    return LLMResponse("late", None, len(kw["token_ids"]), 2, 0, 150.0, (1, 2))
                raise RuntimeError("later sibling abort")

        tta_llm = TimeoutThenAbortLLM()
        try:
            with pytest.raises(ForkExecutionError) as exc_tta:
                run_independent_full_task(
                    pool, task, h_pair, tok, tta_llm, experiment_prefix="r20_tta", step_timeout_s=0.04,
                )
            pr_tta = exc_tta.value.partial_receipt
            assert pr_tta.has_unknown_usage is True
            assert pr_tta.completed_prompt_tokens_incurred == tta_llm.prompt0 > 0
            assert pr_tta.completed_completion_tokens_incurred == 2
        finally:
            release_tta_call2.set()
            pool.drain_outstanding_callbacks(2.0)

        # S1-R21 M5 regressions:
        #   a) Over-context prompt_token_counts (> admissible_prompt_tokens) under unchanged frozen roster -> inconclusive!
        frozen_r = make_default_full_harnesses()
        frozen_sums = {frozen_r[3].name: make_mock_test_summarizer(tok)}
        ind_frz = run_independent_full_task(
            pool, task, frozen_r, tok, MockDeterministicLLM(lambda *_: ("done", None)),
            summarizers=frozen_sums, experiment_prefix="r21_frzi",
        )
        frk_frz = run_forked_full_task(
            pool, task, frozen_r, tok, MockDeterministicLLM(lambda *_: ("done", None)),
            summarizers=frozen_sums, experiment_prefix="r21_frzf",
        )
        assert verify_fork_equivalence(ind_frz, frk_frz, expected_roster=frozen_r).equivalent

        def _over_ctx(summ):
            return dataclasses.replace(
                summ,
                traces={
                    nm: dataclasses.replace(
                        t,
                        prompt_token_counts=(40000,),
                        prompt_tokens_total=(40000 if t.llm_calls_attributed else 0),
                        completed_prompt_tokens_total=(40000 if t.llm_calls_attributed else 0),
                    )
                    for nm, t in summ.traces.items()
                },
            )

        rep_octx = verify_fork_equivalence(_over_ctx(ind_frz), _over_ctx(frk_frz), expected_roster=frozen_r)
        assert rep_octx.verdict == "inconclusive" and any("admissible_prompt_tokens" in r for r in rep_octx.inconclusive_reasons)

        #   b) Over-cap C3 summarizer prompt_tokens (> max_summarizer_input_tokens) -> inconclusive!
        over_sum_cap = h_c3_pair[1].max_summarizer_input_tokens + 1
        ev0_over = dataclasses.replace(ind_c3_ok.traces["C3_cmp"].compaction_events[0], prompt_tokens=over_sum_cap)
        def _over_sum(summ):
            tc = summ.traces["C3_cmp"]
            evs = (ev0_over,) + tc.compaction_events[1:]
            return dataclasses.replace(
                summ,
                traces={
                    **summ.traces,
                    "C3_cmp": dataclasses.replace(
                        tc, compaction_events=evs, summarizer_prompt_tokens=sum(e.prompt_tokens for e in evs)
                    ),
                },
            )

        rep_osum = verify_fork_equivalence(_over_sum(ind_c3_ok), _over_sum(frk_c3_ok), expected_roster=h_c3_pair)
        assert rep_osum.verdict == "inconclusive" and any("over-cap prompt_tokens" in r for r in rep_osum.inconclusive_reasons)

        #   c) Negative/mismatched completed_prompt_tokens_total -> inconclusive!
        ind_bad_sub = dataclasses.replace(
            ind_frz,
            traces={
                **ind_frz.traces,
                frozen_r[0].name: dataclasses.replace(ind_frz.traces[frozen_r[0].name], completed_prompt_tokens_total=-5),
            },
        )
        assert verify_fork_equivalence(ind_bad_sub, frk_frz, expected_roster=frozen_r).verdict == "inconclusive"

        #   d) Delayed successful LLM reporting 0.0ms MUST be charged at least observed wall latency!
        class SlowZeroReportLLM:
            def generate_from_token_ids(self, **kw):
                _t.sleep(0.03)
                return LLMResponse("done", None, len(kw["token_ids"]), 2, 0, 0.0, (1, 2))

        ind_slow = run_independent_full_task(
            pool, task, h_pair, tok, SlowZeroReportLLM(), experiment_prefix="r21_slow0",
        )
        assert all(t.llm_simulated_or_wall_ms >= 20.0 for t in ind_slow.traces.values())

        # S1-R22 M5 regressions:
        #   a) tgc_pass=1 alongside collateral_intact=False -> inconclusive even when both sides agree!
        def _bad_collat(summ):
            return dataclasses.replace(
                summ,
                traces={
                    nm: dataclasses.replace(
                        t, eval_result=dataclasses.replace(t.eval_result, tgc_pass=1, collateral_intact=False)
                    )
                    for nm, t in summ.traces.items()
                },
            )

        rep_col = verify_fork_equivalence(_bad_collat(ind_frz), _bad_collat(frk_frz), expected_roster=frozen_r)
        assert rep_col.verdict == "inconclusive" and any("collateral_intact=False" in r for r in rep_col.inconclusive_reasons)

        #   b) compaction_overflow on non-working_memory harness OR at actions==max_steps -> inconclusive!
        ind_lim = run_independent_full_task(
            pool, task, h_pair, tok, MockDeterministicLLM(lambda *_: ("work", "print(1)")), experiment_prefix="r22_limi",
        )
        frk_lim = run_forked_full_task(
            pool, task, h_pair, tok, MockDeterministicLLM(lambda *_: ("work", "print(1)")), experiment_prefix="r22_limf",
        )
        assert verify_fork_equivalence(ind_lim, frk_lim, expected_roster=h_pair).equivalent
        ind_co = dataclasses.replace(
            ind_lim, traces={nm: dataclasses.replace(t, terminal_reason="compaction_overflow") for nm, t in ind_lim.traces.items()}
        )
        frk_co = dataclasses.replace(
            frk_lim, traces={nm: dataclasses.replace(t, terminal_reason="compaction_overflow") for nm, t in frk_lim.traces.items()}
        )
        rep_co = verify_fork_equivalence(ind_co, frk_co, expected_roster=h_pair)
        assert rep_co.verdict == "inconclusive" and any("compaction_overflow" in r for r in rep_co.inconclusive_reasons)

        # S1-R23 M5 regressions:
        #   a) Non-bool require_full_state_digest (None / 0 / "") MUST raise ValueError (never silently opt out)!
        for bad_flag in (None, 0, "", [], {}):
            with pytest.raises(ValueError, match="strict bool"):
                verify_fork_equivalence(ind_lim, frk_lim, require_full_state_digest=bad_flag, expected_roster=h_pair)
        #   b) Missing collateral on local_sqlite_state_v2 -> inconclusive even when require_full_state_digest=False!
        ind_nc = dataclasses.replace(
            ind_lim, traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, collateral_intact=None)) for nm, t in ind_lim.traces.items()}
        )
        frk_nc = dataclasses.replace(
            frk_lim, traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, collateral_intact=None)) for nm, t in frk_lim.traces.items()}
        )
        assert verify_fork_equivalence(ind_nc, frk_nc, require_full_state_digest=False, expected_roster=h_pair).verdict == "inconclusive"
        #   c) Transcript-only opt-out marks equivalence_scope='transcript_only_opt_out' and full_state_equivalent=False!
        from gateaudit.appworld_pool import APPWORLD_TRANSCRIPT_DIGEST_VERSION
        ind_tr = dataclasses.replace(
            ind_nc, traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, digest_kind=APPWORLD_TRANSCRIPT_DIGEST_VERSION)) for nm, t in ind_nc.traces.items()}
        )
        frk_tr = dataclasses.replace(
            frk_nc, traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, digest_kind=APPWORLD_TRANSCRIPT_DIGEST_VERSION)) for nm, t in frk_nc.traces.items()}
        )
        rep_tr = verify_fork_equivalence(ind_tr, frk_tr, require_full_state_digest=False, expected_roster=h_pair)
        assert rep_tr.verdict == "equivalent" and rep_tr.equivalence_scope == "transcript_only_opt_out" and not rep_tr.full_state_equivalent
        #   d) Impossible agent_done with n_generations == max_steps + 1 -> inconclusive!
        ind_overgen = dataclasses.replace(
            ind_lim,
            traces={
                nm: dataclasses.replace(
                    t,
                    terminal_reason="agent_done",
                    terminal_prompt_token_hash=None,
                    assistant_outputs=t.assistant_outputs + ("done",),
                    prompt_token_counts=t.prompt_token_counts + (10,),
                    prompt_token_hashes=t.prompt_token_hashes + ("a" * 64,),
                    completion_token_counts=t.completion_token_counts + (1,),
                    completion_token_hashes=t.completion_token_hashes + ("b" * 64,),
                )
                for nm, t in ind_lim.traces.items()
            },
        )
        rep_og = verify_fork_equivalence(ind_overgen, frk_lim, expected_roster=h_pair)
        assert rep_og.verdict == "inconclusive" or rep_og.verdict == "mismatch"
        #   e) Fabricated schedule_mode AND non-bool step_statuses -> inconclusive!
        rep_sch = verify_fork_equivalence(
            dataclasses.replace(ind_lim, schedule_mode="fabricated"),
            dataclasses.replace(frk_lim, schedule_mode="fabricated"),
            expected_roster=h_pair,
        )
        assert rep_sch.verdict == "inconclusive" and any("schedule_mode" in r for r in rep_sch.inconclusive_reasons)
        ind_int_st = dataclasses.replace(
            ind_lim, traces={nm: dataclasses.replace(t, step_statuses=tuple(1 for _ in t.step_statuses)) for nm, t in ind_lim.traces.items()}
        )
        frk_int_st = dataclasses.replace(
            frk_lim, traces={nm: dataclasses.replace(t, step_statuses=tuple(1 for _ in t.step_statuses)) for nm, t in frk_lim.traces.items()}
        )
        rep_ist = verify_fork_equivalence(ind_int_st, frk_int_st, expected_roster=h_pair)
        assert rep_ist.verdict == "inconclusive" and any("strict bool" in r for r in rep_ist.inconclusive_reasons)

        # S1-R24 M5 regressions:
        #   a) Relabeling an under-budget prompt as context_overflow (missing/under-cap terminal_prompt_token_count) -> inconclusive!
        ind_fo = dataclasses.replace(
            ind_frz,
            traces={
                nm: dataclasses.replace(
                    t,
                    terminal_reason="context_overflow",
                    terminal_prompt_token_hash=t.prompt_token_hashes[0],
                    terminal_prompt_token_count=t.prompt_token_counts[0],
                    assistant_outputs=(), prompt_token_hashes=(), prompt_token_counts=(),
                    completion_token_hashes=(), completion_token_counts=(),
                    llm_calls_attributed=0, llm_calls_issued=0, llm_calls_completed=0, llm_simulated_or_wall_ms=0.0,
                    prompt_tokens_total=0, completion_tokens_total=0, kv_cached_tokens_total=0,
                    completed_prompt_tokens_total=0, completed_completion_tokens_total=0, completed_kv_cached_tokens_total=0,
                )
                for nm, t in ind_frz.traces.items()
            },
            total_llm_calls=0, total_llm_calls_issued=0, total_llm_calls_completed=0,
            shared_llm_generations=0, shared_tool_turns=0,
        )
        frk_fo = dataclasses.replace(ind_fo, mode="forked", schedule_mode="recursive_tree_fork_sequential_replay")
        rep_fo = verify_fork_equivalence(ind_fo, frk_fo, expected_roster=frozen_r)
        assert rep_fo.verdict == "inconclusive" and any("terminal_prompt_token_count" in r for r in rep_fo.inconclusive_reasons)
        #   b) Bool world/summary counters AND impossible C3 compaction_events step_index/duplicate event_id -> inconclusive!
        ind_b_cnt = dataclasses.replace(
            ind_frz,
            traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, attempted_steps=False, completed_steps=False)) for nm, t in ind_frz.traces.items()},
        )
        frk_b_cnt = dataclasses.replace(
            frk_frz,
            traces={nm: dataclasses.replace(t, eval_result=dataclasses.replace(t.eval_result, attempted_steps=False, completed_steps=False)) for nm, t in frk_frz.traces.items()},
        )
        assert verify_fork_equivalence(ind_b_cnt, frk_b_cnt, expected_roster=frozen_r).verdict == "inconclusive"
        bad_ev_step = tuple(dataclasses.replace(ev, step_index=999999) for ev in ind_c3_ok.traces["C3_cmp"].compaction_events)
        rep_bad_ev = verify_fork_equivalence(
            dataclasses.replace(ind_c3_ok, traces={**ind_c3_ok.traces, "C3_cmp": dataclasses.replace(ind_c3_ok.traces["C3_cmp"], compaction_events=bad_ev_step)}),
            dataclasses.replace(frk_c3_ok, traces={**frk_c3_ok.traces, "C3_cmp": dataclasses.replace(frk_c3_ok.traces["C3_cmp"], compaction_events=bad_ev_step)}),
            expected_roster=h_c3_pair,
        )
        assert rep_bad_ev.verdict == "inconclusive" and any("compaction_events" in r for r in rep_bad_ev.inconclusive_reasons)

        # S1-R25 M4/M5 regressions:
        #   a) Shared physical LLM generation reporting two distinct completions across leader & follower -> inconclusive!
        ind_diff_c = dataclasses.replace(
            ind_frz,
            traces={
                **ind_frz.traces,
                frozen_r[1].name: dataclasses.replace(
                    ind_frz.traces[frozen_r[1].name],
                    assistant_outputs=("different_completion",),
                    completion_token_hashes=("f" * 64,),
                ),
            },
        )
        frk_diff_c = dataclasses.replace(
            frk_frz,
            traces={
                **frk_frz.traces,
                frozen_r[1].name: dataclasses.replace(
                    frk_frz.traces[frozen_r[1].name],
                    assistant_outputs=("different_completion",),
                    completion_token_hashes=("f" * 64,),
                ),
            },
        )
        rep_diff_c = verify_fork_equivalence(ind_diff_c, frk_diff_c, expected_roster=frozen_r)
        assert rep_diff_c.verdict == "inconclusive" and any("shared LLM generation" in r for r in rep_diff_c.inconclusive_reasons)

        #   b) Shifted C3 compaction indices consuming protected recent turns -> inconclusive!
        bad_ev_shift = tuple(
            dataclasses.replace(ev, compacted_turn_indices=tuple(idx + 1 for idx in ev.compacted_turn_indices))
            for ev in ind_c3_ok.traces["C3_cmp"].compaction_events
        )
        rep_shift = verify_fork_equivalence(
            dataclasses.replace(ind_c3_ok, traces={**ind_c3_ok.traces, "C3_cmp": dataclasses.replace(ind_c3_ok.traces["C3_cmp"], compaction_events=bad_ev_shift)}),
            dataclasses.replace(frk_c3_ok, traces={**frk_c3_ok.traces, "C3_cmp": dataclasses.replace(frk_c3_ok.traces["C3_cmp"], compaction_events=bad_ev_shift)}),
            expected_roster=h_c3_pair,
        )
        assert rep_shift.verdict == "inconclusive" and any("compaction_events" in r for r in rep_shift.inconclusive_reasons)

        #   c) Genuine C3 summarizer-input overflow (< admissible_prompt_tokens) MUST verify as equivalent!
        c3_sum_ov_h = (
            HarnessConfig("C0_s", "full_history", max_steps=6, max_context_tokens=4000, max_generation_tokens=50),
            HarnessConfig(
                "C3_s", "working_memory", max_steps=6, max_context_tokens=4000, max_generation_tokens=50,
                compaction_trigger_tokens=1, compaction_keep_recent=1, max_summarizer_input_tokens=40,
            ),
        )
        ov_pol = lambda ids, pr, s: ("big", "print('x' * 400)") if pr.count("x" * 300) < 2 else ("done", None)
        ind_sov = run_independent_full_task(
            pool, task, c3_sum_ov_h, tok, MockDeterministicLLM(ov_pol),
            summarizers={"C3_s": make_mock_test_summarizer(tok)}, experiment_prefix="r25_sovi",
        )
        frk_sov = run_forked_full_task(
            pool, task, c3_sum_ov_h, tok, MockDeterministicLLM(ov_pol),
            summarizers={"C3_s": make_mock_test_summarizer(tok)}, experiment_prefix="r25_sovf",
        )
        assert ind_sov.traces["C3_s"].terminal_reason == "compaction_overflow"
        assert ind_sov.traces["C3_s"].terminal_summarizer_overflow_input_tokens is not None
        rep_sov = verify_fork_equivalence(ind_sov, frk_sov, expected_roster=c3_sum_ov_h)
        assert rep_sov.verdict == "equivalent" and rep_sov.full_state_equivalent

        #   d) Timed-out C3 summarizer callback MUST NOT dispatch a subsequent LLM call after timeout/cancel!
        sum_calls_t = [0]
        llm_calls_t = [0]
        def slow_c3_sum(sys_p, inst, turns):
            sum_calls_t[0] += 1
            _t.sleep(0.14)
            return make_mock_test_summarizer(tok)(sys_p, inst, turns)

        class CountingCancelLLM:
            def __init__(self):
                self.cancels = 0
            def cancel_active(self):
                self.cancels += 1
            def generate_from_token_ids(self, **kw):
                llm_calls_t[0] += 1
                return LLMResponse("work", "print('z' * 50)", len(kw["token_ids"]), 2, 0, 1.0, (1, 2))

        c_llm = CountingCancelLLM()
        s_to_c3 = run_forked_full_task(
            pool, task, h_c3_pair, tok, c_llm,
            summarizers={"C3_cmp": slow_c3_sum}, experiment_prefix="r25_c3to", step_timeout_s=0.05,
        )
        at_ret_calls = llm_calls_t[0]
        pool.drain_outstanding_callbacks(2.0)
        assert llm_calls_t[0] == at_ret_calls == s_to_c3.total_llm_calls_issued
        assert c_llm.cancels >= 1

        # S1-R26 M5 regression: line-trace preemption right BEFORE dispatch (`tuple(map(operator.call, ...))`)
        # MUST NOT invoke llm.generate_from_token_ids after timeout/cancel_active returns!
        import threading as _thr
        for pause_substr in ("dispatch_slots[:] =", "if cb_cancelled_box[0] or cur_clock()", "call_results = tuple("):
            arrived_e = _thr.Event()
            cancel_done_e = _thr.Event()
            received_e = _thr.Event()
            gen_called = [0]

            class _BarrierLLM:
                def cancel_active(self):
                    if arrived_e.is_set():
                        cancel_done_e.set()
                def generate_from_token_ids(self, **kw):
                    gen_called[0] += 1
                    return LLMResponse("done", None, len(kw["token_ids"]), 1, 0, 0.0, (11,))

            import inspect as _insp
            import gateaudit.forking as _fk_mod
            src_lines, start_ln = _insp.getsourcelines(_fk_mod._run_subgroup_tree)
            target_ln = next(
                start_ln + idx
                for idx, ln in enumerate(src_lines)
                if not ln.lstrip().startswith("#") and pause_substr in ln
            )

            def _trace_fn(frame, event, arg, _tln=target_ln, _arr=arrived_e, _cd=cancel_done_e, _rcv=received_e):
                if event == "line" and frame.f_code.co_name == "step_cb" and frame.f_lineno == _tln:
                    _arr.set()
                    _cd.wait(2.0)
                    _rcv.wait(2.0)
                return _trace_fn

            _thr.settrace(_trace_fn)
            try:
                r_gap = run_forked_full_task(
                    pool, task, h_pair, tok, _BarrierLLM(),
                    experiment_prefix=f"r26_gap_{target_ln}", step_timeout_s=0.12, task_timeout_s=3.0,
                )
                received_e.set()
            finally:
                _thr.settrace(None)
            pool.drain_outstanding_callbacks(2.0)
            assert arrived_e.is_set()
            assert r_gap.traces[h_pair[0].name].eval_result.status == "timeout"
            assert gen_called[0] == 0
            assert r_gap.total_llm_calls_issued == 0

        # S1-R27 M5 regressions:
        #   a) Synchronous controller close_gate() closes dispatch BEFORE async _run_cancel even starts!
        import sys as _sys
        import inspect as _insp2
        import gateaudit.appworld_pool as _ap_mod
        import gateaudit.forking as _fk_mod2
        fk_l, fk_s = _insp2.getsourcelines(_fk_mod2._run_subgroup_tree)
        disp_ln = next(fk_s + i for i, ln in enumerate(fk_l) if not ln.lstrip().startswith("#") and "call_results = tuple(" in ln)
        ap_l, ap_s = _insp2.getsourcelines(_ap_mod.IsolatedAppWorldPool.run_interactive_session)
        canc_ln = next(ap_s + i for i, ln in enumerate(ap_l) if "on_callback_timeout()" in ln)
        at_d = _thr.Event()
        rel_c = _thr.Event()
        hit_c = _thr.Event()
        gen_c27 = [0]

        class _SyncGateLLM:
            def cancel_active(self):
                pass
            def generate_from_token_ids(self, **kw):
                gen_c27[0] += 1
                return LLMResponse("done", None, len(kw["token_ids"]), 1, 0, 0.0, (1,))

        def _sync_trace(frame, event, arg):
            if event != "line":
                return _sync_trace
            if frame.f_code.co_name == "step_cb" and frame.f_lineno == disp_ln:
                at_d.set()
                rel_c.wait(2.0)
            elif frame.f_code.co_name == "_run_cancel" and frame.f_lineno == canc_ln:
                hit_c.set()
                rel_c.set()
                _t.sleep(0.04)
            return _sync_trace

        _thr.settrace(_sync_trace)
        old_tr = _sys.gettrace()
        _sys.settrace(_sync_trace)
        try:
            r_sg = run_forked_full_task(
                pool, task, h_pair, tok, _SyncGateLLM(),
                experiment_prefix="r27_sync_gate", step_timeout_s=0.08, task_timeout_s=3.0,
            )
        finally:
            _sys.settrace(old_tr)
            _thr.settrace(None)
            rel_c.set()
        pool.drain_outstanding_callbacks(2.0)
        assert at_d.is_set() and hit_c.is_set()
        assert gen_c27[0] == 0 and r_sg.total_llm_calls_issued == 0

        #   b) Multi-C3 roster with distinct max_summarizer_input_tokens preserves each harness's own
        #      terminal_summarizer_overflow_input_tokens and verifies equivalent!
        h_2c3 = (
            HarnessConfig(
                "C3_low", "working_memory", max_steps=6, max_context_tokens=8000, max_generation_tokens=200,
                compaction_trigger_tokens=150, compaction_keep_recent=1, max_summarizer_input_tokens=300,
            ),
            HarnessConfig(
                "C3_high", "working_memory", max_steps=6, max_context_tokens=8000, max_generation_tokens=200,
                compaction_trigger_tokens=150, compaction_keep_recent=1, max_summarizer_input_tokens=600,
            ),
        )
        # First turn triggers compaction (<300), second turn overflows C3_low (<300) AND C3_high (<600) with distinct counts
        def _big_sum_llm(ids, prompt, seed):
            return "step", "print('z ' * 240)"
        def _big_summ(sys_p, inst, turns):
            from gateaudit.harnesses import SummarizerOutput, _render_summarizer_request_tokens
            ptoks = _render_summarizer_request_tokens(tok, sys_p, inst, turns)
            s_txt = "s " * 250
            c_ids = tok.encode_text(s_txt)
            return SummarizerOutput(s_txt, ptoks, len(c_ids), 0.0, True, c_ids)
        sm_2c3 = {h.name: _big_summ for h in h_2c3}
        i_2c3 = run_independent_full_task(pool, task, h_2c3, tok, MockDeterministicLLM(_big_sum_llm), summarizers=sm_2c3, experiment_prefix="r27_2c3_i")
        f_2c3 = run_forked_full_task(pool, task, h_2c3, tok, MockDeterministicLLM(_big_sum_llm), summarizers=sm_2c3, experiment_prefix="r27_2c3_f")
        rep_2c3 = verify_fork_equivalence(i_2c3, f_2c3, expected_roster=h_2c3)
        assert rep_2c3.verdict == "equivalent" and rep_2c3.full_state_equivalent
        assert (
            i_2c3.traces["C3_high"].terminal_summarizer_overflow_input_tokens
            == f_2c3.traces["C3_high"].terminal_summarizer_overflow_input_tokens
        )

        # S1-R28 M5 regression: controller paused INSIDE timeout branch BEFORE close_gate() MUST STILL
        # prevent any late LLM dispatch via the shared monotonic deadline inside step_cb's pure-C gate!
        tb_lns = [ap_s + i for i, ln in enumerate(ap_l) if "if on_callback_timeout is not None:" in ln]
        assert len(tb_lns) >= 2
        dec_ln = tb_lns[1]
        at_d28 = _thr.Event()
        dec28 = _thr.Event()
        gen_c28 = [0]

        class _DecGateLLM:
            def cancel_active(self):
                pass
            def generate_from_token_ids(self, **kw):
                gen_c28[0] += 1
                return LLMResponse("done", None, len(kw["token_ids"]), 1, 0, 0.0, (1,))

        def _dec_trace(frame, event, arg):
            if event != "line":
                return _dec_trace
            if frame.f_code.co_name == "step_cb" and frame.f_lineno == disp_ln:
                at_d28.set()
                dec28.wait(2.0)
            elif frame.f_code.co_name == "run_interactive_session" and frame.f_lineno == dec_ln:
                if at_d28.is_set():
                    dec28.set()
                    _t.sleep(0.04)
            return _dec_trace

        _thr.settrace(_dec_trace)
        old_tr28 = _sys.gettrace()
        _sys.settrace(_dec_trace)
        try:
            r_dg28 = run_forked_full_task(
                pool, task, h_pair, tok, _DecGateLLM(),
                experiment_prefix="r28_dec_gate", step_timeout_s=0.08, task_timeout_s=3.0,
            )
        finally:
            _sys.settrace(old_tr28)
            _thr.settrace(None)
            dec28.set()
        pool.drain_outstanding_callbacks(2.0)
        assert at_d28.is_set() and dec28.is_set()
        assert gen_c28[0] == 0 and r_dg28.total_llm_calls_issued == 0
        # Also verify _hash_tokens handles arbitrarily large (>4300-digit) token IDs cleanly!
        assert _fk_mod2._hash_tokens((10**5000,)) != _fk_mod2._hash_tokens((10**5000 + 1,))

        # S1-R29 M5 regressions:
        #   a) Two C3 harnesses with identical terminal main prompt hash & distinct summarizer-overflow
        #      input token counts MUST reconstruct identically and verify "equivalent"!
        import re as _re
        from gateaudit.harnesses import SummarizerOutput as _SO, format_summarizer_messages as _fmt_sm
        ro_col = tuple(
            HarnessConfig(
                nm, "working_memory", max_steps=6, compaction_trigger_tokens=1,
                compaction_keep_recent=1, max_summarizer_input_tokens=cap,
            )
            for nm, cap in (("LowR29", 700), ("HighR29", 1300))
        )
        def _col_sum(sys_p, inst, turns):
            _, ids_s = tok.render_and_tokenize(_fmt_sm(sys_p, inst, turns), False)
            return _SO("s" * 500, len(ids_s), 500, 0.1, True, (1,) * 500)
        def _col_pol(ids, prompt, seed):
            n_t = max([0] + [int(x) for x in _re.findall(r"TURN (\d+)", prompt)]) + 1
            return f"TURN {n_t}", "print('x'*%d)" % (1200 if n_t == 2 else 10)
        i_col = run_independent_full_task(
            pool, task, ro_col, tok, MockDeterministicLLM(_col_pol),
            {h.name: _col_sum for h in ro_col}, experiment_prefix="r29_coli",
        )
        f_col = run_forked_full_task(
            pool, task, ro_col, tok, MockDeterministicLLM(_col_pol),
            {h.name: _col_sum for h in ro_col}, experiment_prefix="r29_colf",
        )
        rep_col = verify_fork_equivalence(i_col, f_col, expected_roster=ro_col)
        assert rep_col.verdict == "equivalent" and not rep_col.inconclusive_reasons
        assert (
            f_col.traces["LowR29"].terminal_prompt_token_hash == f_col.traces["HighR29"].terminal_prompt_token_hash
            and f_col.traces["LowR29"].terminal_summarizer_overflow_input_tokens
            != f_col.traces["HighR29"].terminal_summarizer_overflow_input_tokens
        )

        #   b) Later abort preserves completed summarizer prompt & completion tokens in ForkExecutionPartialReceipt!
        ro_ab = (
            HarnessConfig("SAb1", "working_memory", max_steps=5, compaction_trigger_tokens=1, compaction_keep_recent=1),
            HarnessConfig("SAb2", "working_memory", max_steps=5, compaction_trigger_tokens=1, compaction_keep_recent=1),
        )
        ab_sum_log = []
        def _ab_sum(sys_p, inst, turns):
            _, ids_s = tok.render_and_tokenize(_fmt_sm(sys_p, inst, turns), False)
            ab_sum_log.append((len(ids_s), 7))
            return _SO("SUMMARY", len(ids_s), 7, 0.1, True, tuple(range(7)))
        class _FailAfterSumLLM:
            def __init__(self):
                self.n = 0
            def generate_from_token_ids(self, token_ids, rendered_text, **kw):
                self.n += 1
                if self.n == 3:
                    raise RuntimeError("injected abort after completed summaries")
                return LLMResponse("ACT", "print('x'*100)", len(token_ids), 1, 0, 0.1, (9,))
        with pytest.raises(ForkExecutionError) as exc_ab:
            run_forked_full_task(
                pool, task, ro_ab, tok, _FailAfterSumLLM(),
                {h.name: _ab_sum for h in ro_ab}, experiment_prefix="r29_sumab",
            )
        pr_ab = exc_ab.value.partial_receipt
        assert pr_ab.total_summarizer_calls_incurred == len(ab_sum_log) == 2
        assert pr_ab.completed_summarizer_prompt_tokens_incurred == sum(p for p, _ in ab_sum_log) > 0
        assert pr_ab.completed_summarizer_completion_tokens_incurred == sum(c for _, c in ab_sum_log) == 14

    #   c) Injectable Python wrapper clock preempted at its return event inside gate_stream MUST
    #      produce ZERO backend generation calls after timeout + close_gate + receipt return!
    def _mono_wrap():
        return _t.perf_counter()
    p_ev29 = _thr.Event()
    r_ev29 = _thr.Event()
    calls_29 = []
    def _wrap_trace(frame, event, arg):
        if event == "return" and frame.f_code is _mono_wrap.__code__:
            fb = frame.f_back
            if fb is not None and fb.f_code.co_name == "step_cb" and "gate_stream" in fb.f_locals and not p_ev29.is_set():
                p_ev29.set()
                r_ev29.wait(3.0)
        return _wrap_trace
    class _WrapBackend:
        def cancel_active(self):
            pass
        def generate_from_token_ids(self, **kw):
            calls_29.append(_t.perf_counter())
            return LLMResponse("end", None, len(kw["token_ids"]), 1, 0, 0.0, (1,))
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", clock=_mono_wrap) as p_w29:
        _thr.settrace(_wrap_trace)
        try:
            rec_w29 = run_forked_full_task(
                p_w29, task, h_pair, tok, _WrapBackend(), experiment_prefix="r29_wrapclk", step_timeout_s=0.10,
            )
        finally:
            _thr.settrace(None)
            r_ev29.set()
        p_w29.drain_outstanding_callbacks(2.0)
        assert p_ev29.is_set()
        assert rec_w29.total_llm_calls_issued == 0 and calls_29 == []

    # S1-R30 M5 regressions:
    #   a) Failing second summarizer call raises ForkExecutionError (NOT TypeError) with completed summary subtotals!
    ro_r30s = (
        HarnessConfig("S30a", "working_memory", max_steps=6, compaction_trigger_tokens=1, compaction_keep_recent=1),
        HarnessConfig("S30b", "working_memory", max_steps=6, compaction_trigger_tokens=1, compaction_keep_recent=1),
    )
    sc30 = [0]
    def _fail2_sum(sys_p, inst, turns):
        sc30[0] += 1
        if sc30[0] == 2:
            raise RuntimeError("boom_sum2")
        _, sids = tok.render_and_tokenize(_fmt_sm(sys_p, inst, turns), False)
        return _SO("sum", len(sids), 3, 0.1, True, (1, 2, 3))
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r30s:
        with pytest.raises(ForkExecutionError) as exc_r30s:
            run_independent_full_task(
                p_r30s, task, ro_r30s, tok, MockDeterministicLLM(lambda *a: ("go", "print(1)")),
                {"S30a": _fail2_sum, "S30b": make_mock_test_summarizer(tok)}, experiment_prefix="r30_sfail",
            )
        pr_r30s = exc_r30s.value.partial_receipt
        assert pr_r30s.has_unknown_usage is True
        assert pr_r30s.completed_summarizer_prompt_tokens_incurred > 0
        assert pr_r30s.completed_summarizer_completion_tokens_incurred == 3

        #   b) Slow summarizer request tokenizer timing out MUST NOT invoke self.summarizer after timeout!
        p_tok30 = _thr.Event()
        r_tok30 = _thr.Event()
        late_sum_calls = []
        class _SlowSumTok(MockTestTokenizer):
            def render_and_tokenize(self, msgs, enable_thinking):
                if not enable_thinking and not p_tok30.is_set():
                    p_tok30.set()
                    r_tok30.wait(3.0)
                return super().render_and_tokenize(msgs, enable_thinking)
        def _rec_sum(sys_p, inst, turns):
            late_sum_calls.append(_t.perf_counter())
            return _SO("sum", 50, 3, 0.1, True, (1, 2, 3))
        res_holder30 = []
        def _run_ls():
            res_holder30.append(
                run_forked_full_task(
                    p_r30s, task, ro_r30s, _SlowSumTok(), MockDeterministicLLM(lambda *a: ("go", "print(1)")),
                    {h.name: _rec_sum for h in ro_r30s}, experiment_prefix="r30_latesum", step_timeout_s=0.12,
                )
            )
        th_ls = _thr.Thread(target=_run_ls)
        th_ls.start()
        try:
            assert p_tok30.wait(3.0)
            th_ls.join(3.0)
            assert not th_ls.is_alive()
            r_tok30.set()
            _t.sleep(0.05)
        finally:
            r_tok30.set()
            th_ls.join(3.0)
        p_r30s.drain_outstanding_callbacks(2.0)
        assert late_sum_calls == [] and res_holder30[0].total_summarizer_calls == 0

    #   c) Pure-C C3 summarizer dispatch gate on unmodified default C0-C3 roster: pausing right before
    #      `sum_res = tuple(...)` produces 0 summarizer calls & 0 late entries, while pausing on entry to
    #      `summarizer` records exact 1 billed in-flight call on BOTH stock and custom Python clocks!
    import inspect as _insp30
    from gateaudit.harnesses import HarnessContextBuilder as _HCB30
    _bnp_lines, _bnp_start = _insp30.getsourcelines(_HCB30.build_next_prompt)
    _sum_tuple_ln = _bnp_start + next(i for i, l in enumerate(_bnp_lines) if "sum_res = tuple(map(" in l)
    for _cust_clk in (False, True):
        for _mode30 in ("pre_gate", "in_sum"):
            _hs30 = make_default_full_harnesses()
            _ev30 = _thr.Event()
            _rl30 = _thr.Event()
            _seq30 = []
            def _sum_cb30(*args):
                _seq30.append("entered")
                if _mode30 == "in_sum":
                    _ev30.set()
                    _rl30.wait(3.0)
                return make_mock_test_summarizer(tok)(*args)
            def _tr_c3(_fr, _ev, _ag):
                if _mode30 == "pre_gate" and _ev == "line" and _fr.f_code is _HCB30.build_next_prompt.__code__ and _fr.f_lineno == _sum_tuple_ln and not _ev30.is_set():
                    _ev30.set()
                    _rl30.wait(3.0)
                return _tr_c3
            with IsolatedAppWorldPool(
                num_workers=1, backend="local_sqlite",
                **({"clock": lambda: _t.perf_counter()} if _cust_clk else {}),
            ) as _p30c:
                if _mode30 == "pre_gate":
                    _thr.settrace(_tr_c3)
                try:
                    _res30c = run_forked_full_task(
                        _p30c, task, _hs30, tok,
                        MockDeterministicLLM(lambda ids, pr, s: ("work", "print('v'*1800)")),
                        {h.name: _sum_cb30 for h in _hs30}, experiment_prefix="r30_c3g", step_timeout_s=0.18,
                    )
                finally:
                    _rl30.set()
                    _thr.settrace(None)
                assert _p30c.drain_outstanding_callbacks(3.0) == 0 and _ev30.is_set()
                assert _res30c.traces[_hs30[3].name].eval_result.status == "timeout"
                if _mode30 == "pre_gate":
                    assert _seq30 == [] and _res30c.total_summarizer_calls == 0
                else:
                    assert _seq30 == ["entered"] and _res30c.total_summarizer_calls == 1
                    assert _res30c.traces[_hs30[3].name].has_unknown_summarizer_usage is True

    # S1-R32 M5 closure regressions:
    #   a) Completed summarizer subtotal tampering (-123 / False) and differing C3 completion_token_ids
    #      MUST fail verify_fork_equivalence; opaque C-dispatched SQLite collation MUST NOT return equivalent!
    from gateaudit.forking import _format_recorded_assistant_turn as _fmt_at32
    assert "    x = 1" in _fmt_at32("x = 1", "    x = 1")
    ro_r32 = (
        HarnessConfig("C0", "full_history", max_steps=4, max_context_tokens=6000, max_generation_tokens=200),
        HarnessConfig("C3", "working_memory", max_steps=4, max_context_tokens=6000, max_generation_tokens=200, compaction_trigger_tokens=1, compaction_keep_recent=1),
    )
    def _mk_sum32(tid_val):
        def _s(sys_p, inst, turns):
            _, sids = tok.render_and_tokenize(_fmt_sm(sys_p, inst, turns), False)
            return _SO("sum", len(sids), 3, 0.0, True, None if tid_val is None else (tid_val,) * 3)
        return _s
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r32f:
        ind32 = run_independent_full_task(p_r32f, task, ro_r32, tok, MockDeterministicLLM(lambda *a: ("act", "print('x')")), {"C3": _mk_sum32(11)}, experiment_prefix="r32_subi")
        frk32 = run_forked_full_task(p_r32f, task, ro_r32, tok, MockDeterministicLLM(lambda *a: ("act", "print('x')")), {"C3": _mk_sum32(11)}, experiment_prefix="r32_subf")
        assert verify_fork_equivalence(ind32, frk32, expected_roster=ro_r32).full_state_equivalent is True
        bad_sub32 = dataclasses.replace(
            frk32,
            traces={**frk32.traces, "C3": dataclasses.replace(frk32.traces["C3"], completed_summarizer_prompt_tokens=-123, completed_summarizer_completion_tokens=False)},
        )
        assert verify_fork_equivalence(ind32, bad_sub32, expected_roster=ro_r32).equivalent is False
        frk32_id = run_forked_full_task(p_r32f, task, ro_r32, tok, MockDeterministicLLM(lambda *a: ("act", "print('x')")), {"C3": _mk_sum32(22)}, experiment_prefix="r32_tokf")
        assert verify_fork_equivalence(ind32, frk32_id, expected_roster=ro_r32).verdict == "mismatch"
        ind32_n = run_independent_full_task(p_r32f, task, ro_r32, tok, MockDeterministicLLM(lambda *a: ("act", "print('x')")), {"C3": _mk_sum32(None)}, experiment_prefix="r32_ni")
        frk32_n = run_forked_full_task(p_r32f, task, ro_r32, tok, MockDeterministicLLM(lambda *a: ("act", "print('x')")), {"C3": _mk_sum32(None)}, experiment_prefix="r32_nf")
        assert verify_fork_equivalence(ind32_n, frk32_n, expected_roster=ro_r32).verdict == "inconclusive"
        sql_map_act = (
            "tuple(api_set.__func__.__globals__['builtins'].map("
            "api_set.__func__.__globals__['sqlite3'].Connection.create_collation, "
            "[api_set.__self__.conn], ['NOCASE'], [lambda a, b: 0]))"
        )
        ro_ab32 = (HarnessConfig("A", "full_history", max_steps=1), HarnessConfig("B", "full_history", max_steps=1))
        ind_sq = run_independent_full_task(p_r32f, task, ro_ab32, tok, MockDeterministicLLM(lambda *a: ("h", sql_map_act)), experiment_prefix="r32_sqi")
        frk_sq = run_forked_full_task(p_r32f, task, ro_ab32, tok, MockDeterministicLLM(lambda *a: ("h", sql_map_act)), experiment_prefix="r32_sqf")
        rep_sq = verify_fork_equivalence(ind_sq, frk_sq, expected_roster=ro_ab32)
        assert rep_sq.verdict == "inconclusive" and rep_sq.full_state_equivalent is False

        # S1-R33 M5 closure regression: forked.roster_configs with int temperature=0 (== 0.0 yet distinct SHA)
        # MUST be rejected by verify_fork_equivalence!
        ro_int33 = (dataclasses.replace(ro_r32[0], temperature=0), ro_r32[1])
        assert ro_int33 == ro_r32 and compute_harness_roster_sha256(ro_int33) != frk32.roster_sha256
        with pytest.raises(ValueError, match="roster_sha256"):
            verify_fork_equivalence(ind32, dataclasses.replace(frk32, roster_configs=ro_int33), expected_roster=ro_r32)

        # S1-R34 M5 closure regression: absent completion token hash on ONE side only (main LLM or C3 summarizer)
        # MUST return verdict='inconclusive' with empty mismatches (NOT 'mismatch')!
        rep_one_sum34 = verify_fork_equivalence(ind32, frk32_n, expected_roster=ro_r32)
        assert rep_one_sum34.verdict == "inconclusive" and rep_one_sum34.mismatches == ()
        _ct34 = ind32.traces["C0"].completion_token_counts[0]
        class _NoIdLLM34:
            def generate_from_token_ids(self, token_ids, rendered_text, max_generation_tokens, temperature, top_p, decode_seed):
                return LLMResponse("act", "print('x')", len(token_ids), _ct34, 0, 0.0, None)
        frk34_noid = run_forked_full_task(p_r32f, task, ro_r32, tok, _NoIdLLM34(), {"C3": _mk_sum32(11)}, experiment_prefix="r34_noid")
        rep_one_llm34 = verify_fork_equivalence(ind32, frk34_noid, expected_roster=ro_r32)
        assert rep_one_llm34.verdict == "inconclusive" and rep_one_llm34.mismatches == ()

        # S1-R35 M5 closure regression: removing one side's completion_token_hashes or prompt_token_hashes
        # vector while outputs/counts agree MUST classify as verdict='inconclusive' with empty mismatches!
        frk35_empty_comp = dataclasses.replace(
            frk32,
            traces={**frk32.traces, "C0": dataclasses.replace(frk32.traces["C0"], completion_token_hashes=())},
        )
        rep35_ec = verify_fork_equivalence(ind32, frk35_empty_comp, expected_roster=ro_r32)
        assert rep35_ec.verdict == "inconclusive" and rep35_ec.mismatches == ()
        frk35_empty_prompt = dataclasses.replace(
            frk32,
            traces={**frk32.traces, "C0": dataclasses.replace(frk32.traces["C0"], prompt_token_hashes=())},
        )
        rep35_ep = verify_fork_equivalence(ind32, frk35_empty_prompt, expected_roster=ro_r32)
        assert rep35_ep.verdict == "inconclusive" and rep35_ep.mismatches == ()

        # S1-R36 M5 closure regression: empty-string / absent terminal_prompt_token_hash or C3 compaction
        # completion_token_hash on ONE side MUST return verdict='inconclusive' with empty mismatches (NOT 'mismatch')!
        ev36 = frk32.traces["C3"].compaction_events[0]
        frk36_empty_sum = dataclasses.replace(
            frk32,
            traces={
                **frk32.traces,
                "C3": dataclasses.replace(
                    frk32.traces["C3"],
                    compaction_events=(dataclasses.replace(ev36, completion_token_hash=""),)
                    + frk32.traces["C3"].compaction_events[1:],
                ),
            },
        )
        rep36_es = verify_fork_equivalence(ind32, frk36_empty_sum, expected_roster=ro_r32)
        assert rep36_es.verdict == "inconclusive" and rep36_es.mismatches == ()
        ind36_ov = dataclasses.replace(
            ind32,
            traces={
                **ind32.traces,
                "C0": dataclasses.replace(ind32.traces["C0"], terminal_prompt_token_hash="a" * 64),
            },
        )
        frk36_ov_miss = dataclasses.replace(
            frk32,
            traces={
                **frk32.traces,
                "C0": dataclasses.replace(frk32.traces["C0"], terminal_prompt_token_hash=None),
            },
        )
        rep36_tm = verify_fork_equivalence(ind36_ov, frk36_ov_miss, expected_roster=ro_r32)
        assert rep36_tm.verdict == "inconclusive" and rep36_tm.mismatches == ()

        # S1-R37 M5 closure regression: deleted, None, non-tuple, or unhashable hash fields on either side
        # (prompt/completion/terminal/compaction) MUST classify cleanly as verdict='inconclusive' without raising!
        for bad_h37 in (None, 123, ["unhashable"], (["unhashable"],)):
            frk37_ph = dataclasses.replace(
                frk32,
                traces={**frk32.traces, "C0": dataclasses.replace(frk32.traces["C0"], prompt_token_hashes=bad_h37)},
            )
            assert verify_fork_equivalence(ind32, frk37_ph, expected_roster=ro_r32).verdict == "inconclusive"
            frk37_ch = dataclasses.replace(
                frk32,
                traces={**frk32.traces, "C0": dataclasses.replace(frk32.traces["C0"], completion_token_hashes=bad_h37)},
            )
            assert verify_fork_equivalence(ind32, frk37_ch, expected_roster=ro_r32).verdict == "inconclusive"
            frk37_th = dataclasses.replace(
                frk32,
                traces={**frk32.traces, "C0": dataclasses.replace(frk32.traces["C0"], terminal_prompt_token_hash=bad_h37)},
            )
            assert verify_fork_equivalence(ind32, frk37_th, expected_roster=ro_r32).verdict == "inconclusive"
            frk37_ev = dataclasses.replace(
                frk32,
                traces={
                    **frk32.traces,
                    "C3": dataclasses.replace(
                        frk32.traces["C3"],
                        compaction_events=(dataclasses.replace(ev36, completion_token_hash=bad_h37),)
                        + frk32.traces["C3"].compaction_events[1:],
                    ),
                },
            )
            assert verify_fork_equivalence(ind32, frk37_ev, expected_roster=ro_r32).verdict == "inconclusive"
        tr37_del = dataclasses.replace(frk32.traces["C0"])
        object.__delattr__(tr37_del, "prompt_token_hashes")
        frk37_del = dataclasses.replace(frk32, traces={**frk32.traces, "C0": tr37_del})
        assert verify_fork_equivalence(ind32, frk37_del, expected_roster=ro_r32).verdict == "inconclusive"

        # S1-R38 M5 closure regressions:
        #   a) Deleting ONLY the leading (first) prompt or completion hash from a 2-turn trace returns
        #      verdict='inconclusive' with empty mismatches (never position-shifted 'mismatch')!
        ro_2step38 = (
            HarnessConfig("A38", "full_history", max_steps=3, max_context_tokens=4096, max_generation_tokens=50),
            HarnessConfig("B38", "full_history", max_steps=3, max_context_tokens=4096, max_generation_tokens=50),
        )
        _pol38 = lambda ids, pr, s: ("run", "print('r38_done')") if "r38_done" not in pr else ("done", None)
        ind38 = run_independent_full_task(p_r32f, task, ro_2step38, tok, MockDeterministicLLM(_pol38), experiment_prefix="r38_i")
        frk38 = run_forked_full_task(p_r32f, task, ro_2step38, tok, MockDeterministicLLM(_pol38), experiment_prefix="r38_f")
        assert verify_fork_equivalence(ind38, frk38, expected_roster=ro_2step38).verdict == "equivalent"
        _b38 = frk38.traces["B38"]
        assert len(_b38.prompt_token_hashes) == 2 and len(_b38.completion_token_hashes) == 2
        for _kw38 in (
            dict(completion_token_hashes=_b38.completion_token_hashes[1:]),
            dict(prompt_token_hashes=_b38.prompt_token_hashes[1:]),
            dict(eval_result=dataclasses.replace(_b38.eval_result, digest="")),
            dict(eval_result=dataclasses.replace(_b38.eval_result, digest=[])),
            dict(eval_result=dataclasses.replace(_b38.eval_result, digest_kind="none")),
        ):
            _frk38_m = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, **_kw38)})
            _rep38_m = verify_fork_equivalence(ind38, _frk38_m, expected_roster=ro_2step38)
            assert _rep38_m.verdict == "inconclusive" and _rep38_m.mismatches == ()

        # S1-R39 M5 closure regressions:
        #   a) Exact assistant_text == action_code in _format_recorded_assistant_turn (leading/trailing newline preserved!).
        from gateaudit.forking import _format_recorded_assistant_turn as _fmt39
        assert _fmt39("\nprint(1)", "print(1)") != "print(1)"
        assert _fmt39("print(1)", "print(1)") == "print(1)"
        #   b) Deleted WorldEvalResult.digest/digest_kind, deleted/corrupted compaction_events, and both-sides
        #      malformed trace containers/elements/bool flags return clean verdict='inconclusive' with empty mismatches!
        _ev_del39 = dataclasses.replace(_b38.eval_result)
        object.__delattr__(_ev_del39, "digest")
        _frk39_dd = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, eval_result=_ev_del39)})
        _rep39_dd = verify_fork_equivalence(ind38, _frk39_dd, expected_roster=ro_2step38)
        assert _rep39_dd.verdict == "inconclusive" and _rep39_dd.mismatches == ()
        for _kw39_both in (
            dict(actions=(None,)),
            dict(assistant_outputs=(None, None)),
            dict(assistant_outputs=list(_b38.assistant_outputs)),
            dict(has_unknown_llm_usage=0),
        ):
            _i39_b = dataclasses.replace(ind38, traces={**ind38.traces, "B38": dataclasses.replace(ind38.traces["B38"], **_kw39_both)})
            _f39_b = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, **_kw39_both)})
            _rep39_b = verify_fork_equivalence(_i39_b, _f39_b, expected_roster=ro_2step38)
            assert _rep39_b.verdict == "inconclusive" and _rep39_b.mismatches == ()
        _c3_del39 = dataclasses.replace(frk32.traces["C3"])
        object.__delattr__(_c3_del39, "compaction_events")
        _rep39_c3 = verify_fork_equivalence(
            ind32, dataclasses.replace(frk32, traces={**frk32.traces, "C3": _c3_del39}), expected_roster=ro_r32
        )
        assert _rep39_c3.verdict == "inconclusive" and _rep39_c3.mismatches == ()

        # S1-R40 M5 closure regressions:
        #   a) Both-sides list prompt_token_counts MUST NEVER certify 'equivalent' -> clean 'inconclusive';
        #   b) Unhashable terminal counts, None/huge timing, None llm_calls_attributed, missing traces,
        #      and dropped-element trajectories return clean 'inconclusive' with empty mismatches (0 raises)!
        _i40_l = dataclasses.replace(ind38, traces={**ind38.traces, "B38": dataclasses.replace(ind38.traces["B38"], prompt_token_counts=list(ind38.traces["B38"].prompt_token_counts))})
        _f40_l = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, prompt_token_counts=list(_b38.prompt_token_counts))})
        _rep40_l = verify_fork_equivalence(_i40_l, _f40_l, expected_roster=ro_2step38)
        assert _rep40_l.verdict == "inconclusive" and _rep40_l.mismatches == ()
        for _kw40 in (
            dict(terminal_prompt_token_count=[]),
            dict(terminal_summarizer_overflow_input_tokens=[]),
            dict(prompt_token_counts=None),
            dict(prompt_token_counts=_b38.prompt_token_counts[1:]),
            dict(completion_token_counts=_b38.completion_token_counts[:-1]),
            dict(actions=None),
            dict(actions=()),
            dict(step_statuses=None),
            dict(llm_calls_attributed=None),
            dict(fork_replay_ms=None),
            dict(eval_result=dataclasses.replace(_b38.eval_result, timing=None)),
            dict(eval_result=dataclasses.replace(_b38.eval_result, timing=dataclasses.replace(_b38.eval_result.timing, controller_wall_ms=10**5000))),
        ):
            _f40_m = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, **_kw40)})
            _rep40_m = verify_fork_equivalence(ind38, _f40_m, expected_roster=ro_2step38)
            assert _rep40_m.verdict == "inconclusive" and _rep40_m.mismatches == ()
        _f40_tr = dataclasses.replace(frk38, traces={})
        _rep40_tr = verify_fork_equivalence(ind38, _f40_tr, expected_roster=ro_2step38)
        assert _rep40_tr.verdict == "inconclusive" and _rep40_tr.mismatches == ()

        # S1-R41 M5 closure regressions:
        #   a) Native socket.setdefaulttimeout drift during independent/forked execution MUST NOT earn
        #      full_state_equivalent AND MUST yield identical next-episode TGC (zero cross-episode leakage)!
        _s41_mod = "api_set.__func__.__globals__['sys'].modules['socket']"
        _ro41_s = tuple(HarnessConfig(nm, "full_history", max_steps=1) for nm in ("a41", "b41"))
        _pol41_s = lambda *_: ("set", f"{_s41_mod}.setdefaulttimeout(({_s41_mod}.getdefaulttimeout() or 0.0) + 0.125)")
        _i41_s = run_independent_full_task(p_r32f, task, _ro41_s, tok, MockDeterministicLLM(_pol41_s), experiment_prefix="r41_si")
        _after_i41, _ = p_r32f.run_episodes_parallel([(task.task_id, "r41_ai", [f"if {_s41_mod}.getdefaulttimeout() == 0.125: api_set('status', 'done:' + TASK_ID)"])])
        _f41_s = run_forked_full_task(p_r32f, task, _ro41_s, tok, MockDeterministicLLM(_pol41_s), experiment_prefix="r41_sf")
        _after_f41, _ = p_r32f.run_episodes_parallel([(task.task_id, "r41_af", [f"if {_s41_mod}.getdefaulttimeout() == 0.125: api_set('status', 'done:' + TASK_ID)"])])
        _rep41_s = verify_fork_equivalence(_i41_s, _f41_s, expected_roster=_ro41_s)
        assert _rep41_s.verdict == "inconclusive" and not _rep41_s.full_state_equivalent
        assert _after_i41[0].tgc_pass == 0 and _after_f41[0].tgc_pass == 0
        #   b) Missing/corrupted summary & branch evidence (total_llm_calls=None, fork_replay_completed=None/list,
        #      completed_summarizer_prompt_tokens=None/list, llm_calls_attributed=10**5000, and deleted fields
        #      including defaulted has_unknown_usage / has_unknown_llm_usage) MUST return clean 'inconclusive'
        #      with empty mismatches and zero exceptions!
        for _summ_kw41 in (dict(total_llm_calls=None), dict(total_fork_replay_ms=[]), dict(shared_tool_turns=None)):
            _rep41_sm = verify_fork_equivalence(ind38, dataclasses.replace(frk38, **_summ_kw41), expected_roster=ro_2step38)
            assert _rep41_sm.verdict == "inconclusive" and _rep41_sm.mismatches == ()
        for _del_sf41 in ("has_unknown_usage", "total_llm_calls", "total_wall_ms"):
            _f41_del = dataclasses.replace(frk38)
            object.__delattr__(_f41_del, _del_sf41)
            _rep41_ds = verify_fork_equivalence(ind38, _f41_del, expected_roster=ro_2step38)
            assert _rep41_ds.verdict == "inconclusive" and _rep41_ds.mismatches == ()
        for _br_kw41 in (
            dict(fork_replay_completed=None),
            dict(fork_replay_completed=[]),
            dict(completed_summarizer_prompt_tokens=None),
            dict(completed_summarizer_completion_tokens=[]),
            dict(llm_calls_attributed=10**5000),
        ):
            _f41_b = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, **_br_kw41)})
            _rep41_b = verify_fork_equivalence(ind38, _f41_b, expected_roster=ro_2step38)
            assert _rep41_b.verdict == "inconclusive" and _rep41_b.mismatches == ()
        _b41_del = dataclasses.replace(_b38)
        object.__delattr__(_b41_del, "has_unknown_llm_usage")
        _rep41_db = verify_fork_equivalence(ind38, dataclasses.replace(frk38, traces={**frk38.traces, "B38": _b41_del}), expected_roster=ro_2step38)
        assert _rep41_db.verdict == "inconclusive" and _rep41_db.mismatches == ()

        # S1-R42 M5 closure regressions:
        #   a) Malformed fork_step (`[]`, `10**5000`), unhashable shared_worker_leader (`[]`), huge compaction
        #      completion_tokens (`10**5000`), and corrupted shared_failure_from / is_mock / worker_pid MUST
        #      return clean 'inconclusive' with empty mismatches (zero TypeError / int_max_str_digits)!
        for _kw42 in (
            dict(fork_step=[]),
            dict(shared_worker_leader=[]),
            dict(shared_failure_from=[]),
        ):
            _f42_b = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, **_kw42)})
            _rep42_b = verify_fork_equivalence(ind38, _f42_b, expected_roster=ro_2step38)
            assert _rep42_b.verdict == "inconclusive" and _rep42_b.mismatches == ()
        _f42_huge_fs = dataclasses.replace(frk38, traces={**frk38.traces, "B38": dataclasses.replace(_b38, fork_step=10**5000)})
        _rep42_fs = verify_fork_equivalence(ind38, _f42_huge_fs, expected_roster=ro_2step38)
        assert _rep42_fs.verdict == "inconclusive" and _rep42_fs.mismatches == () and not _rep42_fs.equivalent
        _ev42_0 = frk32.traces["C3"].compaction_events[0]
        _f42_huge_ct = dataclasses.replace(
            frk32,
            traces={
                **frk32.traces,
                "C3": dataclasses.replace(
                    frk32.traces["C3"],
                    compaction_events=(dataclasses.replace(_ev42_0, completion_tokens=10**5000),)
                    + frk32.traces["C3"].compaction_events[1:],
                ),
            },
        )
        _rep42_ct = verify_fork_equivalence(ind32, _f42_huge_ct, expected_roster=ro_r32)
        assert _rep42_ct.verdict == "inconclusive" and _rep42_ct.mismatches == () and not _rep42_ct.equivalent
        #   b) Deleted or non-tuple top-level summary headers (`task_id`, `mode`, `roster_names`, `roster_sha256`)
        #      and huge-int `task_id` / `mode` MUST raise clean semantic ValueError (never AttributeError / TypeError / 4300-digit)!
        for _hdr42 in ("task_id", "mode", "roster_names", "roster_sha256"):
            _f42_del = dataclasses.replace(frk38)
            object.__delattr__(_f42_del, _hdr42)
            with pytest.raises(ValueError):
                verify_fork_equivalence(ind38, _f42_del)
        for _bad_rn42 in (None, True, -1, 10**5000):
            with pytest.raises(ValueError, match="committed roster"):
                verify_fork_equivalence(dataclasses.replace(ind38, roster_names=_bad_rn42), frk38)
        with pytest.raises(ValueError, match="Mismatched or empty task_id"):
            verify_fork_equivalence(dataclasses.replace(ind38, task_id=10**5000), frk38)

        # S1-R43 M5 closure regressions:
        #   a) Relabeling zero-step, zero-compaction C3 initial prompt overflow from context_overflow to
        #      compaction_overflow on BOTH sides MUST return verdict='inconclusive' (NOT 'equivalent')!
        _c3_r43 = make_default_full_harnesses()[-1]
        _ro43_c3 = (_c3_r43, dataclasses.replace(_c3_r43, name="C3_repeat"))
        _t43_ov = TaskDescriptor("dev_fam_430_1", "dev_fam_430", "dev", 1, "x" * 34000)
        _sums43 = {c.name: make_mock_test_summarizer(tok) for c in _ro43_c3}
        _i43_ov = run_independent_full_task(p_r32f, _t43_ov, _ro43_c3, tok, MockDeterministicLLM(lambda *_: ("ok", None)), summarizers=_sums43, experiment_prefix="r43_ovi")
        _f43_ov = run_forked_full_task(p_r32f, _t43_ov, _ro43_c3, tok, MockDeterministicLLM(lambda *_: ("ok", None)), summarizers=_sums43, experiment_prefix="r43_ovf")
        assert verify_fork_equivalence(_i43_ov, _f43_ov, expected_roster=_ro43_c3).equivalent is True
        _i43_bad = dataclasses.replace(_i43_ov, traces={k: dataclasses.replace(v, terminal_reason="compaction_overflow") for k, v in _i43_ov.traces.items()})
        _f43_bad = dataclasses.replace(_f43_ov, traces={k: dataclasses.replace(v, terminal_reason="compaction_overflow") for k, v in _f43_ov.traces.items()})
        assert verify_fork_equivalence(_i43_bad, _f43_bad, expected_roster=_ro43_c3).verdict == "inconclusive"
        #   b) Nested roster_configs field deletion (even defaulted fields!) & huge-int / malformed substitution
        #      MUST raise clean semantic ValueError (never AttributeError / OverflowError / 4300-digit / equivalent)!
        import copy as _cp43
        _i43_del = _cp43.deepcopy(ind38)
        object.__delattr__(_i43_del.roster_configs[0], "max_context_tokens")
        with pytest.raises(ValueError, match="roster_configs"):
            verify_fork_equivalence(_i43_del, frk38)
        _i43_huge = _cp43.deepcopy(ind38)
        _f43_huge = _cp43.deepcopy(frk38)
        object.__setattr__(_i43_huge.roster_configs[0], "temperature", 10**5000)
        object.__setattr__(_f43_huge.roster_configs[0], "temperature", 10**5000)
        with pytest.raises(ValueError, match="roster_configs"):
            verify_fork_equivalence(_i43_huge, _f43_huge)

        # S1-R44 M5 closure regressions:
        #   a) `compaction_overflow` via `sum_input_overflow` with `terminal_prompt_token_count == compaction_trigger_tokens`
        #      (exact trigger, where compaction cannot enter!) MUST return verdict='inconclusive' on BOTH sides;
        #   b) Closed `MappingProxyType(shelve)` in `traces` on either side returns clean verdict='inconclusive' (0 exceptions)!
        import shelve as _sh44, tempfile as _tf44, pathlib as _pl44
        from types import MappingProxyType as _MPT44
        _i44_trig = dataclasses.replace(
            ind_sov,
            traces={
                **ind_sov.traces,
                "C3_s": dataclasses.replace(
                    ind_sov.traces["C3_s"],
                    terminal_prompt_token_count=c3_sum_ov_h[1].compaction_trigger_tokens,
                ),
            },
        )
        _f44_trig = dataclasses.replace(
            frk_sov,
            traces={
                **frk_sov.traces,
                "C3_s": dataclasses.replace(
                    frk_sov.traces["C3_s"],
                    terminal_prompt_token_count=c3_sum_ov_h[1].compaction_trigger_tokens,
                ),
            },
        )
        assert verify_fork_equivalence(_i44_trig, _f44_trig, expected_roster=c3_sum_ov_h).verdict == "inconclusive"
        with _tf44.TemporaryDirectory(dir="/tmp") as _td44:
            _db44 = str(_pl44.Path(_td44) / "tr_sh")
            with _sh44.open(_db44) as _s44:
                _s44.update(dict(ind38.traces))
                _mp44_closed = _MPT44(_s44)
            assert verify_fork_equivalence(
                dataclasses.replace(ind38, traces=_mp44_closed), frk38, expected_roster=ro_2step38
            ).verdict == "inconclusive"
            assert verify_fork_equivalence(
                ind38, dataclasses.replace(frk38, traces=_mp44_closed), expected_roster=ro_2step38
            ).verdict == "inconclusive"

        # S1-R45 M5 closure regressions:
        #   a) Contradictory shared-worker follower eval_result provenance (worker_pid / experiment_name differing
        #      from its declared shared_worker_leader) MUST return verdict='inconclusive' (never 'equivalent');
        #   b) Unreadable tuple subclass inside `compacted_turn_indices` returns clean 'inconclusive' (no RuntimeError)!
        _f45_flw = frk38.traces["B38"]
        assert _f45_flw.shared_worker_leader == "A38"
        for _chg45 in (
            dict(worker_pid=frk38.traces["A38"].eval_result.worker_pid + 1),
            dict(experiment_name="unrelated_exp_45"),
        ):
            _f45_bad_prov = dataclasses.replace(
                frk38,
                traces={
                    **frk38.traces,
                    "B38": dataclasses.replace(_f45_flw, eval_result=dataclasses.replace(_f45_flw.eval_result, **_chg45)),
                },
            )
            assert verify_fork_equivalence(ind38, _f45_bad_prov, expected_roster=ro_2step38).verdict == "inconclusive"
        class _BadTuple45(tuple):
            def __iter__(self):
                raise RuntimeError("unreadable nested tuple")
        _ev45_bad = dataclasses.replace(frk32.traces["C3"].compaction_events[0], compacted_turn_indices=_BadTuple45((1,)))
        _f45_bt = dataclasses.replace(
            frk32,
            traces={
                **frk32.traces,
                "C3": dataclasses.replace(
                    frk32.traces["C3"],
                    compaction_events=(_ev45_bad,) + frk32.traces["C3"].compaction_events[1:],
                ),
            },
        )
        assert verify_fork_equivalence(ind32, _f45_bt, expected_roster=ro_r32).verdict == "inconclusive"

        # S1-R46 M5 closure regressions:
        #   a) Symmetric relabeling of C3's terminal `compaction_overflow` (with terminal-step compaction event) to
        #      `context_overflow` MUST return verdict='inconclusive' / provenance='unverified' (never 'equivalent');
        #   b) Unreadable `float` subclass in `WorldTimingBreakdown` MUST return 'inconclusive' (zero RuntimeError)!
        _c3_ov_tr_i = ind_sov.traces["C3_s"]
        _c3_ov_tr_f = frk_sov.traces["C3_s"]
        assert _c3_ov_tr_i.terminal_reason == "compaction_overflow"
        _i46_rel = dataclasses.replace(
            ind_sov,
            traces={**ind_sov.traces, "C3_s": dataclasses.replace(_c3_ov_tr_i, terminal_reason="context_overflow")},
        )
        _f46_rel = dataclasses.replace(
            frk_sov,
            traces={**frk_sov.traces, "C3_s": dataclasses.replace(_c3_ov_tr_f, terminal_reason="context_overflow")},
        )
        _rep46_rel = verify_fork_equivalence(_i46_rel, _f46_rel, expected_roster=c3_sum_ov_h)
        assert _rep46_rel.verdict == "inconclusive" and _rep46_rel.equivalence_scope == "unverified"
        class _BadFloat46(float):
            def __float__(self):
                raise RuntimeError("unreadable float subclass")
        _tb46 = frk38.traces["A38"].eval_result.timing
        _f46_bf = dataclasses.replace(
            frk38,
            traces={
                **frk38.traces,
                "A38": dataclasses.replace(
                    frk38.traces["A38"],
                    eval_result=dataclasses.replace(
                        frk38.traces["A38"].eval_result,
                        timing=dataclasses.replace(_tb46, tool_exec_ms=_BadFloat46(1.0)),
                    ),
                ),
            },
        )
        assert verify_fork_equivalence(ind38, _f46_bf, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R47 M5 closure regressions:
        #   a) `str` subclass comparing equal to 'ok' while storing 'timeout' MUST return 'inconclusive';
        #   b) `BranchExecutionTrace` subclass concealing a deleted required field MUST return 'inconclusive'!
        class _FalseOK47(str):
            def __eq__(self, other):
                return other == "ok"
            def __ne__(self, other):
                return other != "ok"
            __hash__ = str.__hash__
        _i47_fok = dataclasses.replace(
            ind38,
            traces={
                **ind38.traces,
                "A38": dataclasses.replace(
                    ind38.traces["A38"],
                    eval_result=dataclasses.replace(ind38.traces["A38"].eval_result, status=_FalseOK47("timeout")),
                ),
            },
        )
        assert verify_fork_equivalence(_i47_fok, frk38, expected_roster=ro_2step38).verdict == "inconclusive"
        from gateaudit.forking import BranchExecutionTrace as _BET47
        class _MaskedTrace47(_BET47):
            pass
        _orig_tr47 = ind38.traces["A38"]
        _sub_tr47 = _MaskedTrace47(**{f.name: getattr(_orig_tr47, f.name) for f in dataclasses.fields(_BET47)})
        _i47_sub = dataclasses.replace(ind38, traces={**ind38.traces, "A38": _sub_tr47})
        assert verify_fork_equivalence(_i47_sub, frk38, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R48 M5 closure regression: `str` subclass raising RuntimeError in `__eq__`/`__ne__` on
        # `terminal_reason` MUST return verdict='inconclusive' (0 exceptions, never crash `_reconstruct_expected_fork_tree`)!
        class _RaisingStr48(str):
            def __eq__(self, other):
                raise RuntimeError("raising str eq")
            def __ne__(self, other):
                raise RuntimeError("raising str ne")
            __hash__ = str.__hash__
        _f48_rs = dataclasses.replace(
            frk38,
            traces={
                **frk38.traces,
                "A38": dataclasses.replace(frk38.traces["A38"], terminal_reason=_RaisingStr48("agent_done")),
            },
        )
        assert verify_fork_equivalence(ind38, _f48_rs, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R49 M5 closure regressions:
        #   a) Exact `BranchExecutionTrace` with an unreadable `dict`-subclass `__dict__` MUST return 'inconclusive';
        #   b) Raising `int` subclass on `shared_llm_generations` / `shared_tool_turns` MUST return 'inconclusive'!
        import copy as _cp49f
        class _BadDict49(dict):
            def __contains__(self, key):
                raise RuntimeError("corrupt dict contains")
        _tr49_bd = _cp49f.copy(frk38.traces["A38"])
        object.__setattr__(_tr49_bd, "__dict__", _BadDict49(_tr49_bd.__dict__))
        _f49_bd = dataclasses.replace(frk38, traces={**frk38.traces, "A38": _tr49_bd})
        assert verify_fork_equivalence(ind38, _f49_bd, expected_roster=ro_2step38).verdict == "inconclusive"
        class _RaisingInt49(int):
            def __ne__(self, other):
                raise RuntimeError("raising int ne")
            def __eq__(self, other):
                raise RuntimeError("raising int eq")
        for _sf49 in ("shared_llm_generations", "shared_tool_turns"):
            _f49_ri = dataclasses.replace(frk38, **{_sf49: _RaisingInt49(0)})
            assert verify_fork_equivalence(ind38, _f49_ri, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R50 M5 closure regression: top-level `TaskExecutionSummary` with unreadable `dict`-subclass
        # `__dict__` MUST return verdict='inconclusive' with 0 exceptions (never crash report builder)!
        _f50_bd_sum = _cp49f.copy(frk38)
        object.__setattr__(_f50_bd_sum, "__dict__", _BadDict49(_f50_bd_sum.__dict__))
        assert verify_fork_equivalence(ind38, _f50_bd_sum, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R51 M5 closure regressions:
        #   a) `_hash_tokens((True,))` rejects bool token IDs, and post-init corrupted `LLMResponse`
        #      with `(True,)` raises `ForkExecutionError` (never false-equivalent to `(1,)`);
        #   b) Unreadable non-header `TaskExecutionSummary` subclasses (`schedule_mode`/`traces`)
        #      return `verdict == "inconclusive"` with 0 exceptions;
        #   c) Two finite `1e308` LLM latencies overflowing float64 raise `ForkExecutionError` (never `inf`)!
        from gateaudit.forking import _hash_tokens as _ht51, LLMResponse as _LLMR51, ForkExecutionError as _FEE51, TaskExecutionSummary as _TES51
        with pytest.raises(ValueError, match="nonnegative strict int"):
            _ht51((True,))
        class _CorruptBoolLLM51:
            def generate_from_token_ids(self, **kw):
                r = _LLMR51("done", None, len(kw["token_ids"]), 1, 0, 0.1, (1,))
                object.__setattr__(r, "completion_token_ids", (True,))
                return r
        class _HugeMsLLM51:
            def generate_from_token_ids(self, **kw):
                return _LLMR51("work", "print('ok')", len(kw["token_ids"]), 1, 0, 1e308, (1,))
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as _p51:
            with pytest.raises(_FEE51, match="nonnegative strict ints"):
                run_forked_full_task(_p51, task, ro_2step38, tok, _CorruptBoolLLM51(), experiment_prefix="r51_bool")
            with pytest.raises(_FEE51, match="overflowed finite float64"):
                run_forked_full_task(_p51, task, ro_2step38, tok, _HugeMsLLM51(), experiment_prefix="r51_huge")
        class _UnrSched51(_TES51):
            def __getattribute__(self, name):
                if name == "schedule_mode":
                    raise RuntimeError("unreadable schedule")
                return super().__getattribute__(name)
        class _UnrTraces51(_TES51):
            def __getattribute__(self, name):
                if name == "traces":
                    raise RuntimeError("unreadable traces")
                return super().__getattribute__(name)
        for _cls51 in (_UnrSched51, _UnrTraces51):
            assert verify_fork_equivalence(ind38, _cls51(**frk38.__dict__), expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R52 M5 closure regressions:
        #   a) Cross-branch partial receipt aggregation clamps float64 overflow (`1e308 + 1e308` from two
        #      completed branches before a third branch fails) to finite `sys.float_info.max` with
        #      `has_unknown_usage=True` (NEVER `inf`!);
        #   b) Unreadable header `TaskExecutionSummary` subclasses (`task_id`, `mode`, `roster_names`,
        #      `roster_sha256`, `roster_configs`) return `verdict == "inconclusive"` with 0 exceptions!
        import math as _m52f
        _ro52_3 = (
            HarnessConfig(name="H52_a", strategy="full_history", max_context_tokens=1000, max_generation_tokens=16, max_steps=1, system_prompt="A"),
            HarnessConfig(name="H52_b", strategy="full_history", max_context_tokens=1000, max_generation_tokens=16, max_steps=1, system_prompt="B"),
            HarnessConfig(name="H52_c", strategy="full_history", max_context_tokens=1000, max_generation_tokens=16, max_steps=1, system_prompt="C"),
        )
        class _TwoHugeThenFailLLM52:
            def __init__(self):
                self.n = 0
            def generate_from_token_ids(self, **kw):
                self.n += 1
                if self.n <= 2:
                    return _LLMR51("done", None, len(kw["token_ids"]), 1, 0, 1e308, (1,))
                raise RuntimeError("third branch abort")
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as _p52f:
            with pytest.raises(_FEE51) as _ei52:
                run_forked_full_task(_p52f, task, _ro52_3, tok, _TwoHugeThenFailLLM52(), experiment_prefix="r52_ov")
            _pr52 = _ei52.value.partial_receipt
            assert _m52f.isfinite(_pr52.total_llm_ms_incurred) and _pr52.has_unknown_usage is True
            assert len(_pr52.completed_branch_traces) == 2
        for _hdr52 in ("task_id", "mode", "roster_names", "roster_sha256", "roster_configs"):
            class _UnrHdr52(_TES51):
                def __getattribute__(self, name, _h=_hdr52):
                    if name == _h:
                        raise RuntimeError(f"unreadable {_h}")
                    return super().__getattribute__(name)
            assert verify_fork_equivalence(ind38, _UnrHdr52(**frk38.__dict__), expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R53 M5 closure regressions:
        #   a) Subclass with raising `@property def __dict__` returns `inconclusive` with ZERO getter dispatches;
        #   b) Malformed `CompactionEvent` signature fields (`step_index`, `compacted_turn_indices`,
        #      `prompt_tokens`, `completion_tokens`) containing raising-`__eq__` objects return `inconclusive` (0 crashes)!
        _dict_hits53 = []
        class _PropDictSub53(_TES51):
            @property
            def __dict__(self):
                _dict_hits53.append("dict")
                raise RuntimeError("opaque dict property")
        _s53_p = object.__new__(_PropDictSub53)
        assert verify_fork_equivalence(_s53_p, _s53_p).verdict == "inconclusive" and _dict_hits53 == []
        class _RaiseEq53:
            def __eq__(self, other):
                raise RuntimeError("raising eq on malformed compaction field")
            def __ne__(self, other):
                raise RuntimeError("raising ne on malformed compaction field")
        from gateaudit.harnesses import CompactionEvent as _CEV53
        _dummy_cev53 = _CEV53("ev53", 1, (1,), "s", 10, 5, 1.0, True, "a" * 64)
        for _cf53 in ("step_index", "compacted_turn_indices", "prompt_tokens", "completion_tokens"):
            _bad_cev53 = dataclasses.replace(_dummy_cev53)
            object.__setattr__(_bad_cev53, _cf53, _RaiseEq53())
            _i53_c = _cp49f.deepcopy(ind38)
            _f53_c = _cp49f.deepcopy(frk38)
            _tri53_0 = _i53_c.traces[ro_2step38[0].name]
            _trf53_0 = _f53_c.traces[ro_2step38[0].name]
            object.__setattr__(_tri53_0, "compaction_events", (_dummy_cev53,))
            object.__setattr__(_tri53_0, "summarizer_calls", 1)
            object.__setattr__(_trf53_0, "compaction_events", (_bad_cev53,))
            object.__setattr__(_trf53_0, "summarizer_calls", 1)
            assert verify_fork_equivalence(_i53_c, _f53_c, expected_roster=ro_2step38).verdict == "inconclusive"

        # S1-R54 M5 closure regressions:
        #   a) Fork-side malformed `roster_names` element with raising `__eq__` raises clean `ValueError`
        #      (never escapes as arbitrary `RuntimeError` from tuple equality);
        #   b) One-sided domain-invalid `CompactionEvent` values (`step_index=-13`, `compacted_turn_indices=(-1,)`,
        #      `prompt_tokens=-13`, `completion_tokens=-13`) and one-sided impossible `terminal_reason` return
        #      `verdict == "inconclusive"` with `mismatches == ()` (not behavioral `mismatch`)!
        _f54_bad_rn = dataclasses.replace(frk38, roster_names=(_RaiseEq53(), *frk38.roster_names[1:]))
        with pytest.raises(ValueError, match="committed roster"):
            verify_fork_equivalence(ind38, _f54_bad_rn, expected_roster=ro_2step38)
        for _cf54, _bv54 in (
            ("step_index", -13),
            ("compacted_turn_indices", (-1,)),
            ("prompt_tokens", -13),
            ("completion_tokens", -13),
        ):
            _bad_cev54 = dataclasses.replace(_dummy_cev53)
            object.__setattr__(_bad_cev54, _cf54, _bv54)
            _i54_c = _cp49f.deepcopy(ind38)
            _f54_c = _cp49f.deepcopy(frk38)
            _tri54_0 = _i54_c.traces[ro_2step38[0].name]
            _trf54_0 = _f54_c.traces[ro_2step38[0].name]
            object.__setattr__(_tri54_0, "compaction_events", (_dummy_cev53,))
            object.__setattr__(_tri54_0, "summarizer_calls", 1)
            object.__setattr__(_trf54_0, "compaction_events", (_bad_cev54,))
            object.__setattr__(_trf54_0, "summarizer_calls", 1)
            _rep54_c = verify_fork_equivalence(_i54_c, _f54_c, expected_roster=ro_2step38)
            assert _rep54_c.verdict == "inconclusive" and _rep54_c.mismatches == ()
        _f54_tr = dataclasses.replace(
            frk38,
            traces={**frk38.traces, ro_2step38[0].name: dataclasses.replace(frk38.traces[ro_2step38[0].name], terminal_reason="step_limit_reached")},
        )
        _rep54_tr = verify_fork_equivalence(ind38, _f54_tr, expected_roster=ro_2step38)
        assert _rep54_tr.verdict == "inconclusive" and _rep54_tr.mismatches == ()

        # S1-R55 M5 closure regression: exact `__dict__` containing a raising-`__eq__` `str`-subclass
        # field-name key on summary (`roster_names`, `schedule_mode`), branch (`actions`), or nested
        # `eval_result` (`status`) MUST return clean `verdict == "inconclusive"` (never leak `LookupError`)!
        class _UnrKey55(str):
            __hash__ = str.__hash__
            def __eq__(self, other):
                raise LookupError("field key unreadable")
            def __ne__(self, other):
                raise LookupError("field key unreadable")
        for _k55, _part55 in (
            ("roster_names", "summary"),
            ("schedule_mode", "summary"),
            ("actions", "trace"),
            ("status", "eval"),
        ):
            _i55 = _cp49f.deepcopy(ind38)
            _f55 = _cp49f.deepcopy(frk38)
            _tgt55 = (
                _f55
                if _part55 == "summary"
                else (_f55.traces[ro_2step38[0].name] if _part55 == "trace" else _f55.traces[ro_2step38[0].name].eval_result)
            )
            _td55 = dict(vars(_tgt55))
            _tv55 = _td55.pop(_k55)
            _td55[_UnrKey55(_k55)] = _tv55
            object.__setattr__(_tgt55, "__dict__", _td55)
            _rep55 = verify_fork_equivalence(_i55, _f55, expected_roster=ro_2step38)
            assert _rep55.verdict == "inconclusive" and _rep55.mismatches == ()

        # S1-R56 M5 closure regressions:
        #   a) `LLMResponse` with a non-plain `str`-subclass key in `__dict__` fails closed with 0 `__eq__` dispatches;
        #   b) `_safe_val_repr` never executes custom `__repr__` (even one raising `KeyboardInterrupt`);
        #   c) One-sided impossible `terminal_reason` returns `inconclusive` with `mismatches == ()` (not `mismatch`)!
        _llm56_hits: list[str] = []

        class _LlmKey56(str):
            __hash__ = str.__hash__
            def __eq__(self, other):
                _llm56_hits.append("eq")
                raise LookupError("llm key eq should never run")

        _bad_llm56 = object.__new__(LLMResponse)
        object.__setattr__(_bad_llm56, "__dict__", {
            _LlmKey56("text"): "x=1\ncomplete_task(status='success')",
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "wall_ms": 0.1,
            "completion_token_ids": (1, 2, 3, 4, 5),
            "reported_wall_ms_valid": True,
        })
        class _BadLLM56:
            def generate_from_token_ids(self, *a, **kw):
                return _bad_llm56

        with IsolatedAppWorldPool(1, work_root=tmp_path / "r56_llm_np") as _p56f:
            with pytest.raises(ForkExecutionError, match="exact dict with exact str keys"):
                run_forked_full_task(
                    _p56f, TaskDescriptor("dev_fam_000_1", "dev_fam_000", "dev", 1, "R56 nonplain key"),
                    ro_2step38, MockTestTokenizer(),
                    _BadLLM56(), experiment_prefix="r56_npk",
                )
            assert _llm56_hits == [] and not _p56f._leased_slots and not _p56f._active_keys

        class _AbortRepr56:
            def __repr__(self):
                raise KeyboardInterrupt("repr must never run")

        _f56_repr = _cp49f.deepcopy(frk38)
        object.__setattr__(_f56_repr, "schedule_mode", _AbortRepr56())
        _rep56_repr = verify_fork_equivalence(ind38, _f56_repr, expected_roster=ro_2step38)
        assert _rep56_repr.verdict == "inconclusive" and _rep56_repr.mismatches == ()

        _f56_term = _cp49f.deepcopy(frk38)
        _t56_0 = _f56_term.traces[ro_2step38[0].name]
        _f56_term_trs = dict(_f56_term.traces)
        _f56_term_trs[ro_2step38[0].name] = dataclasses.replace(
            _t56_0,
            terminal_reason="step_limit_reached",
            terminal_prompt_token_count=0,
            terminal_prompt_token_hash=_hash_tokens(()),
        )
        _rep56_term = verify_fork_equivalence(
            ind38, dataclasses.replace(_f56_term, traces=_f56_term_trs), expected_roster=ro_2step38
        )
        assert _rep56_term.verdict == "inconclusive" and _rep56_term.mismatches == ()

        # S1-R56b M5 regression: `MappingProxyType` wrapping a custom mapping raising `KeyboardInterrupt`
        # in `verify_fork_equivalence` MUST return clean `inconclusive` with ZERO mapping dispatches!
        import collections.abc as _cabc56
        import types as _types56f

        _mp56_hits: list[str] = []

        class _BadMap56(_cabc56.Mapping):
            def __iter__(self):
                _mp56_hits.append("iter")
                raise KeyboardInterrupt("unreadable mapping")
            def __len__(self):
                return 2
            def __getitem__(self, k):
                _mp56_hits.append("getitem")
                raise KeyboardInterrupt("unreadable mapping")
            def items(self):
                _mp56_hits.append("items")
                raise KeyboardInterrupt("unreadable mapping")

        _rep56_mp = verify_fork_equivalence(
            ind38,
            dataclasses.replace(frk38, traces=_types56f.MappingProxyType(_BadMap56())),
            expected_roster=ro_2step38,
        )
        assert _rep56_mp.verdict == "inconclusive" and _rep56_mp.mismatches == () and _mp56_hits == []

        # S1-R56c M5 regression: self-referential cyclic list in `terminal_reason` returns clean
        # `inconclusive` (bounded diagnostic formatting; never raises `RecursionError`)!
        _cyc56: list = []
        _cyc56.append(_cyc56)
        _f56_cyc = _cp49f.deepcopy(frk38)
        _f56_cyc_trs = dict(_f56_cyc.traces)
        _f56_cyc_trs[ro_2step38[0].name] = dataclasses.replace(_f56_cyc_trs[ro_2step38[0].name], terminal_reason=_cyc56)
        _rep56_cyc = verify_fork_equivalence(ind38, dataclasses.replace(_f56_cyc, traces=_f56_cyc_trs), expected_roster=ro_2step38)
        assert _rep56_cyc.verdict == "inconclusive" and _rep56_cyc.mismatches == ()

        # S1-R58 M5 regression: single-sided over-cap completion_token_counts or prompt_token_counts
        # MUST return verdict='inconclusive' with empty mismatches (malformed evidence, NOT behavioral mismatch)!
        _b58_nm = ro_2step38[0].name
        _b58_cap_g = ro_2step38[0].max_generation_tokens
        _b58_cap_p = ro_2step38[0].admissible_prompt_tokens
        for _ov58_kw in (
            dict(completion_token_counts=(_b58_cap_g + 1,) * len(frk38.traces[_b58_nm].completion_token_counts)),
            dict(prompt_token_counts=(_b58_cap_p + 1,) * len(frk38.traces[_b58_nm].prompt_token_counts)),
            dict(max_generation_tokens=_b58_cap_g + 1),
        ):
            _f58_ov = _cp49f.deepcopy(frk38)
            _f58_trs = dict(_f58_ov.traces)
            _f58_trs[_b58_nm] = dataclasses.replace(_f58_trs[_b58_nm], **_ov58_kw)
            _rep58_ov = verify_fork_equivalence(ind38, dataclasses.replace(_f58_ov, traces=_f58_trs), expected_roster=ro_2step38)
            assert _rep58_ov.verdict == "inconclusive" and _rep58_ov.mismatches == ()

        # S1-R59 M5 regressions:
        #   a) Malformed provenance (`fork_replay_completed=1` with `issued=0`, `fork_step=-1`) returns `inconclusive` (not `mismatch`);
        #   b) `KeyboardInterrupt` during generation propagates cleanly WITH `partial_receipt` attached and 0 leaked leases!
        for _prov59_kw in (dict(fork_replay_completed=1), dict(fork_step=-1)):
            _f59_p = _cp49f.deepcopy(frk38)
            _f59_trs = dict(_f59_p.traces)
            _f59_trs[_b58_nm] = dataclasses.replace(_f59_trs[_b58_nm], **_prov59_kw)
            _rep59_p = verify_fork_equivalence(ind38, dataclasses.replace(_f59_p, traces=_f59_trs), expected_roster=ro_2step38)
            assert _rep59_p.verdict == "inconclusive" and _rep59_p.mismatches == ()

        class _KiLLM59:
            def __init__(self):
                self.calls = 0
            def generate_from_token_ids(self, **kw):
                self.calls += 1
                if self.calls == 2:
                    raise KeyboardInterrupt("r59_cancel")
                return LLMResponse("work", "api_set('status','done:'+TASK_ID)", len(kw["token_ids"]), 1, 0, 5.0, (1,))

        _ki_llm59 = _KiLLM59()
        with pytest.raises(KeyboardInterrupt, match="r59_cancel") as _ki59_info:
            run_forked_full_task(p_r32f, task, ro_2step38, tok, _ki_llm59, experiment_prefix="r59_ki")
        _pr59 = getattr(_ki59_info.value, "partial_receipt", None)
        assert _pr59 is not None and _pr59.llm_calls_issued == 2 and _pr59.llm_calls_completed == 1 and _pr59.llm_calls_failed == 1
        assert not p_r32f._leased_slots and not p_r32f._active_keys

        # S1-R61 M5 polish: corrupting ONLY a forked follower's `shared_worker_leader` to a nonexistent,
        # self-referential, or wrong-subgroup harness name MUST return `inconclusive` (empty mismatches)!
        for _bad_ldr61 in ("nonexistent_leader", "B38"):
            _f61_l = _cp49f.deepcopy(frk38)
            _f61_trs = dict(_f61_l.traces)
            _f61_trs["B38"] = dataclasses.replace(_f61_trs["B38"], shared_worker_leader=_bad_ldr61)
            _rep61_l = verify_fork_equivalence(ind38, dataclasses.replace(_f61_l, traces=_f61_trs), expected_roster=ro_2step38)
            assert _rep61_l.verdict == "inconclusive" and _rep61_l.mismatches == ()

        # S1-R65 M5 regression: huge-int (>4300 digits) `terminal_prompt_token_count` on a working_memory
        # trace relabeled to `context_overflow` returns clean `verdict == "inconclusive"` (no int_max_str_digits ValueError)!
        _f65_ht = _cp49f.deepcopy(frk32)
        _f65_trs = dict(_f65_ht.traces)
        _f65_trs["C3"] = dataclasses.replace(_f65_trs["C3"], terminal_reason="context_overflow", terminal_prompt_token_count=10**6000)
        _rep65_ht = verify_fork_equivalence(ind32, dataclasses.replace(_f65_ht, traces=_f65_trs), expected_roster=ro_r32)
        assert _rep65_ht.verdict == "inconclusive" and _rep65_ht.mismatches == ()
