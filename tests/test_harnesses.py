import pytest

from gateaudit.harnesses import (
    HarnessConfig,
    HarnessContextBuilder,
    MockTestTokenizer,
    ProxyFallbackTracker,
    ProxyPolicyConfig,
    SummarizerOutput,
    diagnose_proxy_separation,
    first_prompt_divergence_step,
    format_summarizer_messages,
    longest_common_prefix_tokens,
    make_default_full_harnesses,
    make_default_p1_harnesses,
    make_mock_test_summarizer,
    render_qwen3_chat_messages,
)


def test_m4_1_qwen3_chat_template_exact_newlines_and_tool_response_framing():
    # Official Qwen3-8B b968826 fixtures: thinking=False MUST end with TWO newlines after </think>!
    r_on = render_qwen3_chat_messages([("system", "S"), ("user", "Q")], enable_thinking=True)
    r_off = render_qwen3_chat_messages([("system", "S"), ("user", "Q")], enable_thinking=False)
    assert r_on.endswith("<|im_start|>assistant\n")
    assert r_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # Tool outputs MUST be wrapped inside user + <tool_response>, NOT literal <|im_start|>tool
    r_tool = render_qwen3_chat_messages(
        [("system", "S"), ("user", "Q"), ("assistant", "A"), ("tool", "O")],
        enable_thinking=True,
    )
    assert "<|im_start|>tool" not in r_tool
    assert "<|im_start|>user\n<tool_response>\nO\n</tool_response><|im_end|>\n" in r_tool

    # Byte-exact mock tokenizer preserves newline difference (r_off has extra \n vs single \n)
    tok = MockTestTokenizer()
    assert tok.encode_text("</think>\n\n") != tok.encode_text("</think>\n")

    # Strict token ID validation rejects bool / float / negative in longest_common_prefix_tokens
    with pytest.raises(ValueError):
        longest_common_prefix_tokens([True, 2], [1, 2])
    with pytest.raises(ValueError):
        longest_common_prefix_tokens([-1, 2], [-1, 2])


def test_m4_2_m4_3_m4_4_terminal_contract_c2_non_expanding_and_idempotent_c3_billing():
    tok = MockTestTokenizer()
    sum_fn = make_mock_test_summarizer(tok)

    # M4-2: max_steps=1 enforces terminal contract and refuses record_turn past limit!
    cfg_step = HarnessConfig("C0_1", "full_history", max_steps=1, max_context_tokens=2000, max_generation_tokens=100)
    b1 = HarnessContextBuilder(cfg_step, "t1", "Solve it.", tok)
    p1 = b1.build_next_prompt()
    assert p1.is_terminal is False
    b1.record_turn(1, "act", "out")
    p2 = b1.build_next_prompt()
    assert p2.is_terminal is True and p2.terminal_reason == "step_limit_reached"
    with pytest.raises(RuntimeError):
        b1.record_turn(2, "act2", "out2")

    # M4-3 / S1-R10: Frozen C2 spec masks ALL tool outputs older than K_o turns using exact UTF-8 byte & line counts!
    c2_cfg = HarnessConfig("C2", "observation_masking", max_steps=10, max_context_tokens=4000, max_generation_tokens=50, mask_keep_recent=4)
    b_c2 = HarnessContextBuilder(c2_cfg, "t1", "task", tok)
    b_c2.build_next_prompt(); b_c2.record_turn(1, "a1", "界" * 100)  # 100 chars = 300 UTF-8 bytes!
    for step in range(2, 6):
        b_c2.build_next_prompt()
        b_c2.record_turn(step, f"a{step}", "ok")  # short observations!
    rp6 = b_c2.build_next_prompt()
    assert rp6.intervention_active is True
    assert "bytes=300 lines=1" in rp6.rendered_text
    # Even short turn-2 observation gets masked at step 7 when older than K_o=4!
    b_c2.record_turn(6, "a6", "ok")
    rp7 = b_c2.build_next_prompt()
    assert "[OBSERVATION_MASKED step=2 bytes=2 lines=1" in rp7.rendered_text

    # M4-4: SummarizerOutput rejects NaN / bool / fractional tokens strictly!
    with pytest.raises(ValueError):
        SummarizerOutput("x", float("nan"), 1, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SummarizerOutput("x", 10, True, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SummarizerOutput("x", 10, 5, True)  # type: ignore[arg-type]

    # M4-4: Idempotent repeated build_next_prompt() on C3 returns exact same cached CompactionEvent!
    c3_cfg = HarnessConfig(
        "C3", "working_memory", max_steps=10, max_context_tokens=2000, max_generation_tokens=200,
        compaction_trigger_tokens=550, compaction_keep_recent=1, max_summarizer_input_tokens=1500,
    )
    b3 = HarnessContextBuilder(c3_cfg, "t1", "Solve task.", tok, summarizer=sum_fn)
    for step in range(1, 5):
        rp = b3.build_next_prompt()
        if rp.is_terminal:
            break
        b3.record_turn(step, f"action_{step}", "payload " * 25)
    rp_a = b3.build_next_prompt()
    calls_after_a = b3.total_summarizer_calls
    rp_b = b3.build_next_prompt()
    assert rp_a is rp_b
    assert rp_a.compaction_event is not None and rp_b.compaction_event == rp_a.compaction_event
    assert calls_after_a >= 1 and b3.total_summarizer_calls == calls_after_a


def test_m4_5_m4_6_proxy_policy_validation_ties_and_persistent_fallback_tracker():
    # M4-5: NaN thresholds and non-bool already_used_fallback MUST be rejected!
    with pytest.raises(ValueError):
        ProxyPolicyConfig(max_all_agree_frac=float("nan"))
    with pytest.raises(ValueError):
        ProxyPolicyConfig(max_disagreement_error_rate=float("nan"))
    with pytest.raises(ValueError):
        diagnose_proxy_separation([[0, 0]], [[1, 0]], [0, 1], already_used_fallback="False")  # type: ignore[arg-type]

    # M4-6: Tied full leaders with perfect proxy is NOT proxy collapse!
    tied = [[1, 0, 0, 0], [0, 1, 0, 0]]
    rep_allow_tie = diagnose_proxy_separation(tied, tied, [0, 1, 2, 3], ProxyPolicyConfig(require_unique_full_winner=False))
    assert rep_allow_tie.decision == "ok" and rep_allow_tie.cheap_winner_matches_full_winner is True
    rep_req_uniq = diagnose_proxy_separation(tied, tied, [0, 1, 2, 3], ProxyPolicyConfig(require_unique_full_winner=True))
    assert rep_req_uniq.decision == "stop_tied_full_leaders"

    # Persistent ProxyFallbackTracker enforces single-use fallback across two diagnostic calls
    # AND S1-R9 M4 regression: terminal stop_proxy_collapsed stays permanently absorbing on 3rd+ call!
    tracker = ProxyFallbackTracker()
    cheap_zero = [[0, 0, 0, 0]] * 10
    full_sep = [[1, 0, 0, 0]] * 6 + [[0, 1, 0, 0]] * 4
    r1 = tracker.evaluate_and_record(cheap_zero, full_sep, [0, 1, 2, 3])
    assert r1.decision == "invoke_single_fallback" and tracker.fallback_used is True
    r2 = tracker.evaluate_and_record(cheap_zero, full_sep, [0, 1, 2, 3])
    assert r2.decision == "stop_proxy_collapsed" and tracker.stopped is True
    r3 = tracker.evaluate_and_record(full_sep, full_sep, [0, 1, 2, 3])
    assert r3.decision == "stop_proxy_collapsed"


def test_s1_r9_c3_rendered_summarizer_cap_and_pinned_hf_revision():
    from gateaudit.harnesses import HuggingFaceChatTokenizerAdapter, PINNED_QWEN3_REVISION, format_summarizer_messages

    tok = MockTestTokenizer()

    # 1. When even a single turn + chat framing exceeds max_summarizer_input_tokens=180 -> compaction_overflow (0 calls)!
    c3_impossible = HarnessConfig(
        "C3_imposs", "working_memory", max_steps=10, max_context_tokens=2000, max_generation_tokens=100,
        compaction_trigger_tokens=150, compaction_keep_recent=1, max_summarizer_input_tokens=180,
    )
    b_imp = HarnessContextBuilder(c3_impossible, "t1", "Short task.", tok, summarizer=make_mock_test_summarizer(tok))
    b_imp.build_next_prompt(); b_imp.record_turn(1, "act_1", "x" * 160)
    b_imp.build_next_prompt(); b_imp.record_turn(2, "act_2", "x" * 160)
    rp_imp = b_imp.build_next_prompt()
    assert rp_imp.is_terminal is True and rp_imp.terminal_reason == "compaction_overflow"
    assert b_imp.total_summarizer_calls == 0

    # 2. When cap=650 fits chat framing + 1 turn (571 tok) but NOT 2 turns (770 tok) -> rendered request strictly <= cap!
    cap = 650
    observed_rendered_tokens = []

    def inspecting_summarizer(system, task_inst, turns):
        _, rendered_ids = tok.render_and_tokenize(
            format_summarizer_messages(system, task_inst, turns), enable_thinking=False
        )
        observed_rendered_tokens.append(len(rendered_ids))
        return SummarizerOutput("compact", len(rendered_ids), 7, 1.0, is_mock=True)

    c3_tight = HarnessConfig(
        "C3_tight", "working_memory", max_steps=10, max_context_tokens=2000, max_generation_tokens=100,
        compaction_trigger_tokens=300, compaction_keep_recent=1, max_summarizer_input_tokens=cap,
    )
    b = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=inspecting_summarizer)
    for step in range(1, 5):
        rp = b.build_next_prompt()
        if rp.is_terminal:
            break
        b.record_turn(step, f"act_{step}", "x" * 100)
    b.build_next_prompt()
    assert len(observed_rendered_tokens) >= 1
    assert all(n <= cap for n in observed_rendered_tokens)

    # 3. Rogue summarizer reporting prompt_tokens > max_summarizer_input_tokens MUST fail loudly
    #    AND S1-R11 M4 regression: STILL bill the physically incurred call & latency!
    def rogue_summarizer(system, task_inst, turns):
        return SummarizerOutput("compact", cap + 50, 7, 123.0, is_mock=True)

    b_rogue = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=rogue_summarizer)
    b_rogue.build_next_prompt(); b_rogue.record_turn(1, "act_1", "x" * 100)
    b_rogue.build_next_prompt(); b_rogue.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(ValueError, match="exceeding cap"):
        b_rogue.build_next_prompt()
    assert b_rogue.total_summarizer_calls == 1
    assert b_rogue.total_summarizer_prompt_tokens == cap + 50
    assert b_rogue.total_summarizer_wall_ms == 123.0

    # 3b. S1-R12 M4 regressions: underbilling prompt_tokens=0 on known rendered request MUST fail loudly
    #     with unknown usage flagged (NEVER silently recording 0), AND raising TimeoutError MUST still
    #     record total_summarizer_calls==1 and unknown prompt/completion usage (None, NOT 0)!
    def underbilling_summarizer(system, task_inst, turns):
        return SummarizerOutput("compact", 0, 7, 1.0, is_mock=True)

    b_under = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=underbilling_summarizer)
    b_under.build_next_prompt(); b_under.record_turn(1, "act_1", "x" * 100)
    b_under.build_next_prompt(); b_under.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(ValueError, match="underbilled"):
        b_under.build_next_prompt()
    assert b_under.total_summarizer_calls == 1 and b_under.total_summarizer_calls_failed == 1
    assert b_under.has_unknown_summarizer_usage is True
    assert b_under.total_summarizer_prompt_tokens is None
    assert b_under.total_summarizer_min_sent_prompt_tokens > 0

    def timeout_summarizer(system, task_inst, turns):
        raise TimeoutError("summarizer backend timed out")

    b_to = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=timeout_summarizer)
    b_to.build_next_prompt(); b_to.record_turn(1, "act_1", "x" * 100)
    b_to.build_next_prompt(); b_to.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(TimeoutError):
        b_to.build_next_prompt()
    assert b_to.total_summarizer_calls == 1 and b_to.total_summarizer_calls_issued == 1
    assert b_to.total_summarizer_calls_completed == 0 and b_to.total_summarizer_calls_failed == 1
    assert b_to.has_unknown_summarizer_usage is True
    assert b_to.total_summarizer_prompt_tokens is None and b_to.total_summarizer_completion_tokens is None
    assert b_to.total_summarizer_min_sent_prompt_tokens > 0

    # 3c. S1-R13 M4 regressions:
    #     a) 200-token summary billed as 1 completion token MUST be rejected as underbilled (unknown usage)!
    def underbill_comp_summarizer(system, task_inst, turns):
        _, r_ids = tok.render_and_tokenize(format_summarizer_messages(system, task_inst, turns), enable_thinking=False)
        return SummarizerOutput("x" * 200, len(r_ids), 1, 1.0, is_mock=True)

    b_uc = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=underbill_comp_summarizer)
    b_uc.build_next_prompt(); b_uc.record_turn(1, "act_1", "x" * 100)
    b_uc.build_next_prompt(); b_uc.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(ValueError, match="underbilled"):
        b_uc.build_next_prompt()
    assert b_uc.has_unknown_summarizer_usage is True and b_uc.total_summarizer_completion_tokens is None

    #     b) HF chat_template mutated BETWEEN text render and token-ID render MUST raise RuntimeError!
    class _MidMutateHF:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        vocab_size = 151936

        def apply_chat_template(self, msgs, tokenize=False, **kw):
            if not tokenize:
                self.chat_template = "MUTATED_MID_CALL"
                return "ok"
            return [1, 2]

    mid_adapter = HuggingFaceChatTokenizerAdapter(_MidMutateHF(), "Qwen/Qwen3-8B", PINNED_QWEN3_REVISION)
    with pytest.raises(RuntimeError, match="mutated"):
        mid_adapter.render_and_tokenize([("user", "hi")], enable_thinking=False)

    # 3d. S1-R14 M4 nit regression: exception while encoding returned summary MUST clear active timer
    #     so summarizer_usage_snapshot() reports outstanding==0, failed==1, and frozen wall_ms!
    class _FailEncodeTokenizer(MockTestTokenizer):
        def __init__(self):
            super().__init__()
            self.fail_on_summary = False

        def encode_text(self, text: str):
            if self.fail_on_summary and text == "BOOM_SUMMARY":
                raise RuntimeError("tokenizer encode boom")
            return super().encode_text(text)

    tok_fe = _FailEncodeTokenizer()

    def boom_summ(system, task_inst, turns):
        _, r_ids = tok_fe.render_and_tokenize(format_summarizer_messages(system, task_inst, turns), enable_thinking=False)
        tok_fe.fail_on_summary = True
        return SummarizerOutput("BOOM_SUMMARY", len(r_ids), 12, 5.0, is_mock=True)

    b_fe = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok_fe, summarizer=boom_summ)
    b_fe.build_next_prompt(); b_fe.record_turn(1, "act_1", "x" * 100)
    b_fe.build_next_prompt(); b_fe.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(RuntimeError, match="tokenizer encode boom"):
        b_fe.build_next_prompt()
    snap_fe1 = b_fe.summarizer_usage_snapshot()
    assert snap_fe1["outstanding"] == 0 and snap_fe1["failed"] == 1 and snap_fe1["has_unknown_usage"] is True
    import time
    time.sleep(0.02)
    snap_fe2 = b_fe.summarizer_usage_snapshot()
    assert snap_fe2["wall_ms"] == snap_fe1["wall_ms"]

    # 3e. S1-R15 M4 regression: delayed summarizer reporting wall_ms=0.0 MUST NEVER underbill wall_ms;
    #     both CompactionEvent and summarizer_usage_snapshot record observed_wall_ms vs reported_wall_ms!
    def delayed_zero_wall_summ(system, task_inst, turns):
        time.sleep(0.03)
        _, r_ids = tok.render_and_tokenize(format_summarizer_messages(system, task_inst, turns), enable_thinking=False)
        return SummarizerOutput("ok", len(r_ids), 2, 0.0, is_mock=True)

    b_dw = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=delayed_zero_wall_summ)
    b_dw.build_next_prompt(); b_dw.record_turn(1, "act_1", "x" * 100)
    b_dw.build_next_prompt(); b_dw.record_turn(2, "act_2", "x" * 100)
    rp_dw = b_dw.build_next_prompt()
    snap_dw = b_dw.summarizer_usage_snapshot()
    assert rp_dw.compaction_event is not None
    assert snap_dw["observed_wall_ms"] >= 25.0 and snap_dw["reported_wall_ms"] == 0.0
    assert snap_dw["wall_ms"] >= 25.0 and rp_dw.compaction_event.wall_ms >= 25.0
    assert rp_dw.compaction_event.observed_wall_ms >= 25.0 and rp_dw.compaction_event.reported_wall_ms == 0.0

    # 3f. S1-R18 M4 regression: empty summary with 0 completion tokens MUST be rejected (aligned with M5 verifier)!
    def empty_summ(system, task_inst, turns):
        _, r_ids = tok.render_and_tokenize(format_summarizer_messages(system, task_inst, turns), enable_thinking=False)
        return SummarizerOutput("", len(r_ids), 0, 1.0, is_mock=True)

    b_emp = HarnessContextBuilder(c3_tight, "t1", "Short task.", tok, summarizer=empty_summ)
    b_emp.build_next_prompt(); b_emp.record_turn(1, "act_1", "x" * 100)
    b_emp.build_next_prompt(); b_emp.record_turn(2, "act_2", "x" * 100)
    with pytest.raises(ValueError, match="empty summary"):
        b_emp.build_next_prompt()
    assert b_emp.summarizer_usage_snapshot()["failed"] == 1 and b_emp.summarizer_usage_snapshot()["has_unknown_usage"] is True

    # 4. HuggingFaceChatTokenizerAdapter rejects unpinned "main", empty chat_template, AND post-init template mutation!
    class _DummyHF:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        vocab_size = 151936

        def apply_chat_template(self, msgs, tokenize=False, **kw):
            return [1, 2] if tokenize else "ok"

    class _NoTplHF:
        chat_template = ""

    with pytest.raises(ValueError, match="40-hex"):
        HuggingFaceChatTokenizerAdapter(_DummyHF(), "Qwen/Qwen3-8B", "main")
    with pytest.raises(ValueError, match="chat_template"):
        HuggingFaceChatTokenizerAdapter(_NoTplHF(), "Qwen/Qwen3-8B", PINNED_QWEN3_REVISION)
    dummy = _DummyHF()
    ok_adapter = HuggingFaceChatTokenizerAdapter(dummy, "Qwen/Qwen3-8B", PINNED_QWEN3_REVISION)
    assert ok_adapter.is_mock is False and len(ok_adapter.template_sha256) == 64
    dummy.chat_template = "MUTATED_TEMPLATE"
    with pytest.raises(RuntimeError, match="mutated"):
        ok_adapter.render_and_tokenize([("user", "hi")], enable_thinking=False)


def test_m4_7_divergence_step_alignment_and_censoring_distinction():
    tok = MockTestTokenizer()
    cfg0 = HarnessConfig("C0", "full_history", max_steps=10, max_context_tokens=4000, max_generation_tokens=200)
    cfg2 = HarnessConfig("C2", "observation_masking", max_steps=10, max_context_tokens=4000, max_generation_tokens=200, mask_keep_recent=2)
    b0 = HarnessContextBuilder(cfg0, "t1", "Solve it.", tok)
    b2 = HarnessContextBuilder(cfg2, "t1", "Solve it.", tok)
    t0, t2 = [], []
    for step in range(1, 5):
        t0.append(b0.build_next_prompt())
        t2.append(b2.build_next_prompt())
        b0.record_turn(step, f"a{step}", "long observation text " * 10)
        b2.record_turn(step, f"a{step}", "long observation text " * 10)

    # Step 4 is true token_mismatch when C2 masks step 1's long observation
    div = first_prompt_divergence_step({"C0": t0, "C2": t2})
    assert div.kind == "token_mismatch" and div.step == 4

    # Early termination / different trajectory length -> length_censoring (NOT token_mismatch!)
    div_cens = first_prompt_divergence_step({"C0": t0[:3], "C2": t2[:2]})
    assert div_cens.kind == "length_censoring" and div_cens.step == 3

    # Misaligned step_index MUST raise ValueError (never silently compare step 1 vs step 4!)
    with pytest.raises(ValueError, match="Misaligned step_index"):
        first_prompt_divergence_step({"C0": t0[1:], "C2": t2[1:]})

    # Default full & P1 factories remain aligned
    assert len(make_default_full_harnesses()) == 4 and len(make_default_p1_harnesses()) == 4

    # S1-R30 M4 regression: completed_prompt_tokens / completed_completion_tokens remain exact ints
    # even after a subsequent summarizer failure marks total prompt_tokens/completion_tokens as None!
    tok_r30 = MockTestTokenizer()
    cfg_r30 = HarnessConfig("C3_r30", "working_memory", max_steps=6, compaction_trigger_tokens=1, compaction_keep_recent=1)
    call_r30 = [0]
    def _flaky_sum(sys_p, inst, turns):
        call_r30[0] += 1
        if call_r30[0] == 2:
            raise RuntimeError("second summary fails")
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        return SummarizerOutput("ok sum", len(rids), len(cids), 0.1, True, tuple(cids))
    b_r30 = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_flaky_sum)
    b_r30.record_turn(1, "a1", "o1 " * 20)
    b_r30.record_turn(2, "a2", "o2 " * 20)
    b_r30.build_next_prompt()
    snap1 = b_r30.summarizer_usage_snapshot()
    assert snap1["completed_prompt_tokens"] == snap1["prompt_tokens"] > 0 and snap1["completed_completion_tokens"] == 6
    b_r30.record_turn(3, "a3", "o3 " * 20)
    with pytest.raises(RuntimeError, match="second summary fails"):
        b_r30.build_next_prompt()
    snap2 = b_r30.summarizer_usage_snapshot()
    assert snap2["has_unknown_usage"] is True and snap2["prompt_tokens"] is None
    assert snap2["completed_prompt_tokens"] == snap1["completed_prompt_tokens"] and snap2["completed_completion_tokens"] == 6

    # S1-R38 M4 nit regression: C3 summarizer-input overflow sets first_intervention_step alongside intervention_active=True!
    cfg_r38 = HarnessConfig(
        "C3_r38", "working_memory", max_steps=6, max_context_tokens=400, max_generation_tokens=20,
        compaction_trigger_tokens=120, compaction_keep_recent=1, max_summarizer_input_tokens=110,
    )
    b_r38 = HarnessContextBuilder(cfg_r38, "dev_fam_000_1", "inst", tok_r30, summarizer=_flaky_sum)
    b_r38.record_turn(1, "a1", "payload " * 25)
    b_r38.record_turn(2, "a2", "ok")
    rp_r38 = b_r38.build_next_prompt()
    assert rp_r38.is_terminal is True and rp_r38.terminal_reason == "compaction_overflow"
    assert rp_r38.intervention_active is True and b_r38.first_intervention_step == rp_r38.step_index == 3

    # S1-R43 M4 nit regression: post-init damaged SummarizerOutput (wall_ms=NaN) MUST be rejected with
    # finite observed elapsed wall_ms billed and failed call counted!
    def _nan_sum43(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        so = SummarizerOutput("ok sum", len(rids), len(cids), 0.1, True, tuple(cids))
        object.__setattr__(so, "wall_ms", float("nan"))
        return so
    b_r43 = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_nan_sum43)
    b_r43.record_turn(1, "a1", "o1 " * 20)
    b_r43.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="malformed SummarizerOutput"):
        b_r43.build_next_prompt()
    import math as _m43h
    snap43 = b_r43.summarizer_usage_snapshot()
    assert snap43["completed"] == 0 and snap43["failed"] == 1
    assert _m43h.isfinite(snap43["wall_ms"]) and _m43h.isfinite(snap43["observed_wall_ms"])

    # S1-R44 M4 regressions: deleted defaulted `is_mock` on exact-class SummarizerOutput AND subclass
    # overriding `__post_init__` to pass `wall_ms=NaN` MUST BOTH be rejected cleanly with finite billing!
    def _del_mock_sum44(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        so = SummarizerOutput("ok sum", len(rids), len(cids), 0.1, True, tuple(cids))
        object.__delattr__(so, "is_mock")
        return so
    b_r44_del = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_del_mock_sum44)
    b_r44_del.record_turn(1, "a1", "o1 " * 20)
    b_r44_del.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="missing required field"):
        b_r44_del.build_next_prompt()
    assert b_r44_del.summarizer_usage_snapshot()["failed"] == 1

    class _SubSumOut44(SummarizerOutput):
        def __post_init__(self):
            pass
    def _sub_nan_sum44(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        return _SubSumOut44("ok sum", len(rids), len(cids), float("nan"), True, tuple(cids))
    b_r44_sub = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_sub_nan_sum44)
    b_r44_sub.record_turn(1, "a1", "o1 " * 20)
    b_r44_sub.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="exact SummarizerOutput"):
        b_r44_sub.build_next_prompt()
    snap44_sub = b_r44_sub.summarizer_usage_snapshot()
    assert snap44_sub["completed"] == 0 and snap44_sub["failed"] == 1 and _m43h.isfinite(snap44_sub["wall_ms"])

    # S1-R45 M4 nit regression: two individually finite max-float summarizer latencies overflowing aggregate wall_ms
    # MUST be rejected with finite wall_ms retained and has_unknown_usage=True!
    import sys as _sys45h
    def _maxf_sum45(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        return SummarizerOutput("ok sum", len(rids), len(cids), _sys45h.float_info.max, True, tuple(cids))
    b_r45_ov = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_maxf_sum45)
    b_r45_ov.record_turn(1, "a1", "o1 " * 20)
    b_r45_ov.record_turn(2, "a2", "o2 " * 20)
    b_r45_ov.build_next_prompt()
    b_r45_ov.record_turn(3, "a3", "o3 " * 20)
    b_r45_ov.record_turn(4, "a4", "o4 " * 20)
    with pytest.raises(ValueError, match="overflowed finite float64"):
        b_r45_ov.build_next_prompt()
    snap45_ov = b_r45_ov.summarizer_usage_snapshot()
    assert snap45_ov["completed"] == 1 and snap45_ov["failed"] == 1 and snap45_ov["has_unknown_usage"] is True
    assert _m43h.isfinite(snap45_ov["wall_ms"])

    # S1-R46 M4 closure regression: after one valid max-float summarizer latency, a second huge finite call failing
    # via underbill, overcap, or empty MUST keep wall_ms and reported_wall_ms strictly finite with has_unknown_usage=True!
    for _mode46 in ("underbill", "overcap", "empty"):
        _calls46 = [0]
        def _two_huge_sum46(sys_p, inst, turns, _m=_mode46, _c=_calls46):
            _c[0] += 1
            _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
            cids = tok_r30.encode_text("ok sum")
            if _c[0] == 1:
                return SummarizerOutput("ok sum", len(rids), len(cids), _sys45h.float_info.max, True, tuple(cids))
            if _m == "underbill":
                return SummarizerOutput("ok sum", len(rids) - 1, len(cids), _sys45h.float_info.max, True, tuple(cids))
            if _m == "overcap":
                return SummarizerOutput("ok sum", cfg_r30.max_summarizer_input_tokens + 1, len(cids), _sys45h.float_info.max, True, tuple(cids))
            return SummarizerOutput("", len(rids), 0, _sys45h.float_info.max, True, ())
        b_r46 = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_two_huge_sum46)
        b_r46.record_turn(1, "a1", "o1 " * 20)
        b_r46.record_turn(2, "a2", "o2 " * 20)
        b_r46.build_next_prompt()
        b_r46.record_turn(3, "a3", "o3 " * 20)
        b_r46.record_turn(4, "a4", "o4 " * 20)
        with pytest.raises(ValueError):
            b_r46.build_next_prompt()
        snap46 = b_r46.summarizer_usage_snapshot()
        assert snap46["completed"] == 1 and snap46["failed"] == 1 and snap46["has_unknown_usage"] is True
        assert _m43h.isfinite(snap46["wall_ms"]) and _m43h.isfinite(snap46["reported_wall_ms"])

    # S1-R47 M4 closure regression: stateful float subclass in `SummarizerOutput.wall_ms` MUST be rejected!
    class _UnstableWall47(float):
        def __new__(cls):
            o = super().__new__(cls, 0.0)
            o.n = 0
            return o
        def __float__(self):
            self.n += 1
            return 0.0 if self.n <= 2 else -5.0
    def _unstable_sum47(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        so = SummarizerOutput("ok sum", len(rids), len(cids), 0.0, True, tuple(cids))
        object.__setattr__(so, "wall_ms", _UnstableWall47())
        return so
    b_r47_u = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_unstable_sum47)
    b_r47_u.record_turn(1, "a1", "o1 " * 20)
    b_r47_u.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="strict int/float"):
        b_r47_u.build_next_prompt()
    snap47_u = b_r47_u.summarizer_usage_snapshot()
    assert snap47_u["completed"] == 0 and snap47_u["failed"] == 1 and snap47_u["reported_wall_ms"] == 0.0

    # S1-R48 M4 closure regression: custom iterable in `completion_token_ids` that mutates `prompt_tokens=NaN`
    # mid-iteration MUST be rejected without dispatching `__iter__`, billing 1 failure and 0 NaN totals!
    def _late_ids_sum48(sys_p, inst, turns):
        _, rids = tok_r30.render_and_tokenize(format_summarizer_messages(sys_p, inst, turns), False)
        cids = tok_r30.encode_text("ok sum")
        so = SummarizerOutput("ok sum", len(rids), len(cids), 0.0, True, tuple(cids))
        class _LateIds48:
            def __iter__(self):
                object.__setattr__(so, "prompt_tokens", float("nan"))
                yield from cids
        object.__setattr__(so, "completion_token_ids", _LateIds48())
        return so
    b_r48_l = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=_late_ids_sum48)
    b_r48_l.record_turn(1, "a1", "o1 " * 20)
    b_r48_l.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="exact tuple"):
        b_r48_l.build_next_prompt()
    snap48_l = b_r48_l.summarizer_usage_snapshot()
    assert snap48_l["completed"] == 0 and snap48_l["failed"] == 1 and snap48_l["has_unknown_usage"] is True
    assert snap48_l["prompt_tokens"] is None and snap48_l["completed_prompt_tokens"] == 0

    # S1-R49 M4 closure regression: atomic `dict.copy` snapshot rejects torn receipt under synchronized
    # concurrent `vars(so).update(summary_text='', prompt_tokens=4000)` where neither receipt is valid!
    import sys as _sys49h, threading as _thr49h
    _so49_torn = SummarizerOutput("S", 1, 1, 0.0, True, (1,))
    object.__setattr__(_so49_torn, "prompt_tokens", 0)
    _ev49_ready = _thr49h.Event()
    _ev49_done = _thr49h.Event()
    def _sw49():
        if _ev49_ready.wait(2.0):
            vars(_so49_torn).update(summary_text="", prompt_tokens=4000)
            _ev49_done.set()
    _th49 = _thr49h.Thread(target=_sw49)
    _th49.start()
    def _tr49(frame, event, arg):
        if frame.f_code is HarnessContextBuilder.build_next_prompt.__code__ and event == "line" and not _ev49_done.is_set():
            if "so_copy" in frame.f_locals:
                _ev49_ready.set()
                _ev49_done.wait(2.0)
        return _tr49
    b_r49_t = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=lambda *a: _so49_torn)
    b_r49_t.record_turn(1, "a1", "o1 " * 20)
    b_r49_t.record_turn(2, "a2", "o2 " * 20)
    try:
        _sys49h.settrace(_tr49)
        with pytest.raises(ValueError):
            b_r49_t.build_next_prompt()
    finally:
        _sys49h.settrace(None)
        _ev49_ready.set()
        _th49.join()
    assert b_r49_t.summarizer_usage_snapshot()["completed"] == 0 and b_r49_t.summarizer_usage_snapshot()["failed"] == 1

    # S1-R50 M4 closure regression: concurrent in-place slice replacement on exact `list` token IDs
    # (`[1]*6 -> [2]*6`) during `SummarizerOutput` construction MUST freeze atomically to either
    # `(1,)*6` or `(2,)*6` — NEVER a torn hybrid `(1,1,2,2,2,2)`!
    from gateaudit.harnesses import _validate_token_ids as _vtid50
    _raw50 = [1] * 6
    _ev50_r = _thr49h.Event()
    _ev50_d = _thr49h.Event()
    def _mut50():
        if _ev50_r.wait(2.0):
            _raw50[:] = [2] * 6
            _ev50_d.set()
    _th50 = _thr49h.Thread(target=_mut50)
    _th50.start()
    def _tr50(frame, event, arg):
        if frame.f_code is _vtid50.__code__ and event == "line" and not _ev50_d.is_set():
            if len(frame.f_locals.get("out", ())) == 2:
                _ev50_r.set()
                _ev50_d.wait(2.0)
        return _tr50
    try:
        _sys49h.settrace(_tr50)
        _so50 = SummarizerOutput("summary", 10, 6, 1.0, True, _raw50)
    finally:
        _sys49h.settrace(None)
        _ev50_r.set()
        _th50.join()
    assert _so50.completion_token_ids in ((1,) * 6, (2,) * 6)

    # S1-R51 M4 closure regression: post-init injected mutable `list` on `SummarizerOutput.completion_token_ids`
    # MUST be rejected at consumer boundary (blocking combined `vars(o).update` + detached-list edit torn reads!),
    # while ordinary `SummarizerOutput(..., [65])` freezes atomically to immutable `(65,)` and succeeds!
    _so51_mut = SummarizerOutput("ok sum", 2000, 1, 1.0, True, (65,))
    object.__setattr__(_so51_mut, "completion_token_ids", [65])
    b_r51_m = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=lambda *a: _so51_mut)
    b_r51_m.record_turn(1, "a1", "o1 " * 20)
    b_r51_m.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="exact tuple at consumer boundary"):
        b_r51_m.build_next_prompt()
    assert b_r51_m.summarizer_usage_snapshot()["completed"] == 0 and b_r51_m.summarizer_usage_snapshot()["failed"] == 1
    assert SummarizerOutput("ok sum", 2000, 1, 1.0, True, [65]).completion_token_ids == (65,)

    # S1-R52 M4 closure regression: metaclass `__eq__` spoofing (`Alias == int/float/list/tuple`) MUST be
    # defeated by pointer-identity `is` checks on both `wall_ms` and `completion_token_ids`!
    class _AliasMeta52(type):
        def __eq__(cls, other):
            return other in (int, float, list, tuple)
    class _FakeWall52(metaclass=_AliasMeta52):
        def __float__(self):
            return 1.5
    class _FakeToks52(metaclass=_AliasMeta52):
        def __iter__(self):
            return iter((65,))
    with pytest.raises(ValueError, match="wall_ms"):
        SummarizerOutput("ok sum", 2000, 1, _FakeWall52(), True, (65,))
    with pytest.raises(ValueError, match="exact tuple, list, or None"):
        SummarizerOutput("ok sum", 2000, 1, 1.0, True, _FakeToks52())

    # S1-R56 M4 closure regression: a SummarizerOutput whose __dict__ contains a non-plain `str`-subclass
    # key with custom `__eq__` MUST fail closed at the consumer boundary with ZERO key-`__eq__` dispatches!
    _key56_hits: list[str] = []

    class _Key56(str):
        __hash__ = str.__hash__
        def __eq__(self, other):
            _key56_hits.append("eq")
            raise LookupError("key eq should never run")

    _so56_np = object.__new__(SummarizerOutput)
    object.__setattr__(_so56_np, "__dict__", {
        _Key56("summary_text"): "ok sum",
        "prompt_tokens": 2000,
        "completion_tokens": 1,
        "wall_ms": 1.0,
        "reported_wall_ms_valid": True,
        "completion_token_ids": (65,),
    })
    b_r56_np = HarnessContextBuilder(cfg_r30, "dev_fam_000_1", "inst", tok_r30, summarizer=lambda *a: _so56_np)
    b_r56_np.record_turn(1, "a1", "o1 " * 20)
    b_r56_np.record_turn(2, "a2", "o2 " * 20)
    with pytest.raises(ValueError, match="exact dict with exact str keys"):
        b_r56_np.build_next_prompt()
    assert _key56_hits == [] and b_r56_np.summarizer_usage_snapshot()["failed"] == 1

    # S1-R61 M4 polish: malformed C3 compaction preview output `(None, (False,)*1601)` MUST raise
    # `ValueError` instead of being silently classified as physical `compaction_overflow`!
    class _BadPreviewTok61(MockTestTokenizer):
        def render_and_tokenize(self, msgs, enable_thinking=True):
            if not enable_thinking:
                return None, (False,) * 1601  # type: ignore[return-value]
            return super().render_and_tokenize(msgs, enable_thinking)

    import dataclasses as _dc61
    _tok61_bp = _BadPreviewTok61()
    _cfg61_bp = _dc61.replace(
        make_default_full_harnesses()[-1],
        compaction_trigger_tokens=400,
        compaction_keep_recent=1,
        max_summarizer_input_tokens=1600,
    )
    _b61_bp = HarnessContextBuilder(_cfg61_bp, "dev_fam_000_1", "task", _tok61_bp, make_mock_test_summarizer(_tok61_bp))
    _b61_bp.record_turn(1, "x", "a" * 320)
    _b61_bp.record_turn(2, "y", "b" * 320)
    with pytest.raises(ValueError, match="C3 compaction preview"):
        _b61_bp.build_next_prompt()

    # S1-R62 M4 regression: canonical mock preview with appended valid int token IDs (or drifted text) MUST
    # raise ValueError BEFORE overflow classification (never false `compaction_overflow` with 0 issued calls)!
    for _drift62 in ("ids", "text"):
        class _DriftPreview62(MockTestTokenizer):
            def render_and_tokenize(self, msgs, enable_thinking=True, _k=_drift62):
                s_t, ids_t = super().render_and_tokenize(msgs, enable_thinking)
                if enable_thinking:
                    return s_t, ids_t
                return (s_t, ids_t + (17,) * 1601) if _k == "ids" else ("bad", ids_t)

        _tok62 = _DriftPreview62()
        _b62 = HarnessContextBuilder(_cfg61_bp, "dev_fam_000_1", "task", _tok62, make_mock_test_summarizer(_tok62))
        _b62.record_turn(1, "x", "a" * 320)
        _b62.record_turn(2, "y", "b" * 320)
        with pytest.raises(ValueError, match="C3 compaction preview.*drifted"):
            _b62.build_next_prompt()
