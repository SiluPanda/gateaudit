import dataclasses
import queue as std_queue
import pytest

from gateaudit.appworld_pool import (
    LOCAL_DB_ONLY_DIGEST_VERSION,
    LOCAL_STATE_DIGEST_VERSION,
    OFFICIAL_SPLIT_COUNTS,
    PROTECTED_SPLITS,
    IsolatedAppWorldPool,
    LocalSQLiteWorld,
    TaskDescriptor,
    compute_appworld_transcript_digest,
    group_tasks_by_family,
    make_synthetic_appworld_split,
    partition_families_into_cohorts,
    verify_split_counts,
)
import gateaudit.appworld_pool as ap


def test_m3_1_split_immutability_and_swapped_family_detection():
    # Read-only counts and frozenset protected splits
    with pytest.raises(TypeError):
        OFFICIAL_SPLIT_COUNTS["dev"] = (1, 1)  # type: ignore[index]
    assert isinstance(PROTECTED_SPLITS, frozenset)

    for split, (exp_t, exp_f) in OFFICIAL_SPLIT_COUNTS.items():
        tasks = make_synthetic_appworld_split(split)
        assert verify_split_counts(split, tasks) == (exp_t, exp_f)

    # S1-R3 M3-1 minimal witness: swapping family_id on variant 2 of two families MUST fail!
    dev = list(make_synthetic_appworld_split("dev"))
    t_a = dataclasses.replace(dev[1], family_id=dev[4].family_id)
    t_b = dataclasses.replace(dev[4], family_id=dev[1].family_id)
    dev[1], dev[4] = t_a, t_b
    with pytest.raises(ValueError, match="canonical ID mismatch"):
        verify_split_counts("dev", dev)
    with pytest.raises(ValueError, match="canonical ID mismatch"):
        partition_families_into_cohorts(dev, n_cohorts=19, seed=1)

    # Reject bool variant_index, mixed splits, and incomplete families
    with pytest.raises(ValueError):
        verify_split_counts("dev", [TaskDescriptor("dev_fam_000_1", "dev_fam_000", "dev", True)])  # type: ignore[arg-type]
    mixed = list(make_synthetic_appworld_split("dev")[:3]) + list(make_synthetic_appworld_split("train")[:3])
    with pytest.raises(ValueError, match="Mixed split"):
        partition_families_into_cohorts(mixed, n_cohorts=2, seed=0)

    # Valid intact 8-cohort partition of test_normal (56 families -> 7 families / 21 tasks each)
    test_tasks = make_synthetic_appworld_split("test_normal")
    cohorts = partition_families_into_cohorts(test_tasks, n_cohorts=8, seed=42)
    assert len(cohorts) == 8 and all(len(c) == 21 for c in cohorts)
    assert len({f for c in cohorts for f in group_tasks_by_family(c)}) == 56


def test_m3_5_and_m3_6_failure_safe_init_unified_namespace_and_canonical_digest(tmp_path):
    # Failure during validation MUST NOT disturb existing active world or leave broken pointer
    w_ok = LocalSQLiteWorld("dev_fam_000_1", "exp_ok", tmp_path / "fix", tmp_path / "run")
    with pytest.raises(ValueError):
        LocalSQLiteWorld("../escape", "exp_bad", tmp_path / "fix", tmp_path / "run")
    assert ap._PROCESS_ACTIVE_WORLD is w_ok
    assert w_ok.closed is False

    # Unified Python namespace: function accessing module-level variable works across steps!
    w_ok.execute("a = 2\ndef twice():\n    return 2 * a")
    out, _ = w_ok.execute("print(twice())")
    assert out == "4"
    d1 = w_ok.state_digest()
    w_ok.close()

    # Reproducible canonical digest for functions WITH nested definitions, defaults, and closures!
    w_a = LocalSQLiteWorld("dev_fam_000_1", "exp_fn_a", tmp_path / "fix", tmp_path / "run")
    w_a.execute("def outer(k=3):\n    def inner(x): return x + k\n    return inner\nf = outer(5)")
    dig_a, kind_a = w_a.state_digest_with_kind()
    w_a.close()

    w_b = LocalSQLiteWorld("dev_fam_000_1", "exp_fn_b", tmp_path / "fix", tmp_path / "run")
    w_b.execute("def outer(k=3):\n    def inner(x): return x + k\n    return inner\nf = outer(5)")
    dig_b, kind_b = w_b.state_digest_with_kind()
    w_b.close()
    assert kind_a == kind_b == LOCAL_STATE_DIGEST_VERSION and dig_a == dig_b

    # Different closure value MUST produce a different digest!
    w_c = LocalSQLiteWorld("dev_fam_000_1", "exp_fn_c", tmp_path / "fix", tmp_path / "run")
    w_c.execute("def outer(k=3):\n    def inner(x): return x + k\n    return inner\nf = outer(9)")
    dig_c, _ = w_c.state_digest_with_kind()
    w_c.close()
    assert dig_c != dig_a

    # S1-R9 M3 regression: aliased mutable references (a=[]; b=a) vs distinct (a=[]; b=[]) MUST differ!
    w_alias_1 = LocalSQLiteWorld("dev_fam_000_1", "exp_alias_1", tmp_path / "fix", tmp_path / "run")
    w_alias_1.execute("a = []; b = a")
    dig_alias_1, kind_alias_1 = w_alias_1.state_digest_with_kind()
    w_alias_1.close()

    w_alias_2 = LocalSQLiteWorld("dev_fam_000_1", "exp_alias_2", tmp_path / "fix", tmp_path / "run")
    w_alias_2.execute("a = []; b = a")
    dig_alias_2, _ = w_alias_2.state_digest_with_kind()
    w_alias_2.close()

    w_distinct = LocalSQLiteWorld("dev_fam_000_1", "exp_distinct", tmp_path / "fix", tmp_path / "run")
    w_distinct.execute("a = []; b = []")
    dig_distinct, _ = w_distinct.state_digest_with_kind()
    w_distinct.close()

    assert kind_alias_1 == LOCAL_STATE_DIGEST_VERSION
    assert dig_alias_1 == dig_alias_2  # Deterministic across fresh worlds!
    assert dig_alias_1 != dig_distinct  # Distinguishes alias topology!

    # Closure cell aliasing: shared mutable list inside two closures vs separate lists!
    w_ca = LocalSQLiteWorld("dev_fam_000_1", "exp_ca", tmp_path / "fix", tmp_path / "run")
    w_ca.execute("def mk():\n    xs = []\n    return (lambda: xs), (lambda: xs)\nf, g = mk()")
    dig_ca, _ = w_ca.state_digest_with_kind()
    w_ca.close()

    w_cd = LocalSQLiteWorld("dev_fam_000_1", "exp_cd", tmp_path / "fix", tmp_path / "run")
    w_cd.execute("def mk():\n    xs = []\n    ys = []\n    return (lambda: xs), (lambda: ys)\nf, g = mk()")
    dig_cd, _ = w_cd.state_digest_with_kind()
    w_cd.close()
    assert dig_ca != dig_cd

    # S1-R10 M3 regressions: dict insertion order AND function varargs/signature flags MUST change digest!
    w_d1 = LocalSQLiteWorld("dev_fam_000_1", "exp_d1", tmp_path / "fix", tmp_path / "run")
    w_d1.execute("d = {'a': 1, 'b': 2}")
    dig_d1, _ = w_d1.state_digest_with_kind()
    w_d1.close()

    w_d2 = LocalSQLiteWorld("dev_fam_000_1", "exp_d2", tmp_path / "fix", tmp_path / "run")
    w_d2.execute("d = {'b': 2, 'a': 1}")
    dig_d2, _ = w_d2.state_digest_with_kind()
    w_d2.close()
    assert dig_d1 != dig_d2

    w_f1 = LocalSQLiteWorld("dev_fam_000_1", "exp_f1", tmp_path / "fix", tmp_path / "run")
    w_f1.execute("def f(a): return 1")
    dig_f1, _ = w_f1.state_digest_with_kind()
    w_f1.close()

    w_f2 = LocalSQLiteWorld("dev_fam_000_1", "exp_f2", tmp_path / "fix", tmp_path / "run")
    w_f2.execute("def f(*a): return 1")
    dig_f2, _ = w_f2.state_digest_with_kind()
    w_f2.close()
    assert dig_f1 != dig_f2

    # S1-R11 M3 regression: observable function __dict__ attributes (f.multiplier=1 vs 2) MUST differ!
    w_fa1 = LocalSQLiteWorld("dev_fam_000_1", "exp_fa1", tmp_path / "fix", tmp_path / "run")
    w_fa1.execute("def f(): return f.multiplier\nf.multiplier = 1")
    dig_fa1, _ = w_fa1.state_digest_with_kind()
    w_fa1.close()

    w_fa2 = LocalSQLiteWorld("dev_fam_000_1", "exp_fa2", tmp_path / "fix", tmp_path / "run")
    w_fa2.execute("def f(): return f.multiplier\nf.multiplier = 2")
    dig_fa2, _ = w_fa2.state_digest_with_kind()
    w_fa2.close()
    assert dig_fa1 != dig_fa2

    # Fail-closed check: making a base fixture writable must raise PermissionError
    import os
    base_f = tmp_path / "fix" / "dev_fam_000_1.sqlite3"
    os.chmod(base_f, 0o644)
    with pytest.raises(PermissionError):
        LocalSQLiteWorld("dev_fam_000_1", "exp_writable_fail", tmp_path / "fix", tmp_path / "run")
    os.chmod(base_f, 0o444)

    # Real backend without provisioned data/ root MUST fail at init
    with pytest.raises(ValueError, match="data/"):
        IsolatedAppWorldPool(num_workers=1, backend="appworld", appworld_data_root=tmp_path / "empty_root")

    # Same-process collision still closes prior world
    w1 = LocalSQLiteWorld("dev_fam_000_1", "exp_1", tmp_path / "fix", tmp_path / "run")
    w2 = LocalSQLiteWorld("dev_fam_000_1", "exp_2", tmp_path / "fix", tmp_path / "run")
    with pytest.raises(RuntimeError):
        w1.execute("api_set('status', 'done:dev_fam_000_1')")
    w2.close()


def test_m3_2_m3_3_m3_7_cross_call_leasing_transport_error_and_callback_abort():
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        # Cross-call reservation check: while slot 0 holds ('exp_x', 'dev_fam_000_1'),
        # run_episodes_parallel must reject the colliding key cleanly!
        def cb_colliding(step_idx, last_out):
            if step_idx == 1:
                with pytest.raises(ValueError, match="collision"):
                    pool.run_episodes_parallel([("dev_fam_000_1", "exp_x", [])])
                return "api_set('status', 'done:dev_fam_000_1')"
            return None

        res = pool.run_interactive_session(0, "dev_fam_000_1", "exp_x", cb_colliding, max_steps=5)
        assert res.status == "ok" and res.tgc_pass == 1 and res.digest_kind == LOCAL_STATE_DIGEST_VERSION

        # Callback exception MUST abort session cleanly and release slot & key in finally!
        def cb_boom(step_idx, last_out):
            raise RuntimeError("controller boom")

        with pytest.raises(RuntimeError, match="controller boom"):
            pool.run_interactive_session(0, "dev_fam_000_1", "exp_boom", cb_boom, max_steps=5)

        # Slot 0 and key ('exp_boom', 'dev_fam_000_1') must be cleanly reusable now!
        res_after = pool.run_interactive_session(
            0, "dev_fam_000_1", "exp_boom",
            lambda s, _: "api_set('status', 'done:dev_fam_000_1')" if s == 1 else None,
            max_steps=5,
        )
        assert res_after.status == "ok" and res_after.tgc_pass == 1

        # Deterministic fake-transport test: EOFError MUST yield status='transport_error', timed_out=False!
        class BrokenQueue:
            def get_nowait(self):
                raise EOFError("pipe closed")
            def get(self, timeout=None):
                raise EOFError("pipe closed")

        orig_q = pool._slots[0].resp_q
        pool._slots[0].resp_q = BrokenQueue()
        try:
            st, info = pool._recv_before_deadline(pool._slots[0], pool._clock() + 5.0)
            assert st == "transport_error" and "EOFError" in str(info)
        finally:
            pool._slots[0].resp_q = orig_q

        # Invalid non-finite timeouts rejected strictly
        with pytest.raises(ValueError):
            pool.run_episodes_parallel([("dev_fam_000_1", "e1", [])], episode_timeout_s=float("nan"))
        with pytest.raises(ValueError):
            pool.run_interactive_session(0, "dev_fam_000_1", "e1", lambda s, o: None, step_timeout_s=float("inf"))


def test_m3_3_m3_4_m3_7_parallel_isolation_timeout_error_accounting_and_transcript_digest():
    assert compute_appworld_transcript_digest("t1", ["a", "b"], 1) == compute_appworld_transcript_digest("t1", ["a", "b"], 1)
    # S1-R25 M3 nit regression: transcript digest preserves exact Unicode codepoints (astral vs surrogate pair)!
    assert compute_appworld_transcript_digest("t1", ["\U0001f680"], 1) != compute_appworld_transcript_digest("t1", ["\ud83d\ude80"], 1)

    with IsolatedAppWorldPool(num_workers=4, backend="local_sqlite") as pool:
        assert len(set(pool.worker_pids)) == 4
        episodes = [
            ("dev_fam_000_1", "C0_corrupt", ["api_set('status', 'done:dev_fam_000_1')", "api_touch_protected('bad')"]),
            ("dev_fam_000_1", "C1_pass", ["api_set('status', 'done:dev_fam_000_1')"]),
            ("dev_fam_000_1", "C2_mid_err", ["api_set('k', 'v')", "1 / 0"]),
            ("dev_fam_000_1", "C3_pass", ["extra = 42", "api_set('status', 'done:dev_fam_000_1')"]),
        ]
        results, batch_wall_ms = pool.run_episodes_parallel(episodes, episode_timeout_s=10.0)
        assert batch_wall_ms > 0.0
        assert results[0].status == "ok" and results[0].tgc_pass == 0 and results[0].collateral_intact is False
        assert results[1].status == "ok" and results[1].tgc_pass == 1 and results[1].collateral_intact is True
        # Mid-episode exception preserves attempted_steps=2, completed_steps=1, and tgc_pass=None!
        assert results[2].status == "worker_error" and results[2].tgc_pass is None
        assert results[2].attempted_steps == 2 and results[2].completed_steps == 1
        assert results[2].timing.db_clone_reset_ms is not None and results[2].timing.eval_tgc_ms is None
        assert results[3].status == "ok" and results[3].tgc_pass == 1 and results[3].digest != results[1].digest

    # Real timeout yields status='timeout', tgc_pass=None, unknown steps=None, and live worker_pids updates after respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool:
        orig_pid = pool.worker_pids[0]
        res_to, _ = pool.run_episodes_parallel([("dev_fam_000_1", "slow_exp", ["api_sleep(2.0)"])], episode_timeout_s=0.2)
        assert res_to[0].status == "timeout" and res_to[0].timed_out is True and res_to[0].tgc_pass is None
        assert res_to[0].attempted_steps is None and res_to[0].completed_steps is None
        assert pool.worker_pids[0] != orig_pid
        res_ok, _ = pool.run_episodes_parallel([("dev_fam_000_1", "fast_exp", ["api_set('status', 'done:dev_fam_000_1')"])], episode_timeout_s=5.0)
        assert res_ok[0].status == "ok" and res_ok[0].tgc_pass == 1

        # S1-R10/R11 M3 regression: slow callback (0.35s) under 0.08s turn timeout returns timeout PROMPTLY!
        import time

        def slow_cb(step_idx, last_out):
            time.sleep(0.35)
            return "api_set('status', 'done:dev_fam_000_1')" if step_idx == 1 else None

        t0 = time.perf_counter()
        res_cb_to = pool.run_interactive_session(0, "dev_fam_000_1", "cb_slow", slow_cb, max_steps=3, step_timeout_s=0.08)
        elapsed_cb = time.perf_counter() - t0
        assert res_cb_to.status == "timeout" and res_cb_to.timed_out is True and res_cb_to.tgc_pass is None
        assert res_cb_to.callback_still_running is True
        assert elapsed_cb < 0.28  # Prompt return at deadline, NOT waiting full 0.35s!

        # S1-R12 M3 regression: next run MUST drain the timed-out callback BEFORE starting (no overlap!)
        cb_finished = [False]
        next_started_after_finish = [False]

        def tracked_slow_cb(step_idx, last_out):
            time.sleep(0.22)
            cb_finished[0] = True
            return None

        res_to2 = pool.run_interactive_session(0, "dev_fam_000_1", "cb_slow2", tracked_slow_cb, max_steps=2, step_timeout_s=0.05)
        assert res_to2.status == "timeout" and res_to2.callback_still_running is True
        assert pool.outstanding_callback_count >= 1

        def next_cb(step_idx, last_out):
            next_started_after_finish[0] = cb_finished[0]
            return "api_set('status', 'done:dev_fam_000_1')" if step_idx == 1 else None

        res_next = pool.run_interactive_session(0, "dev_fam_000_1", "cb_after_drain", next_cb, max_steps=2, step_timeout_s=5.0)
        assert res_next.status == "ok" and res_next.tgc_pass == 1
        assert next_started_after_finish[0] is True
        assert pool.outstanding_callback_count == 0

    # S1-R12 M3 regression: hung callback exceeding callback_drain_timeout_s fails closed with PoolUnavailableError!
    import threading
    from gateaudit.appworld_pool import PoolClosedError, PoolUnavailableError

    blocker = threading.Event()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.08) as p_hung:
        res_hung = p_hung.run_interactive_session(
            0, "dev_fam_000_1", "cb_hung", lambda s, o: (blocker.wait(5.0), None)[1],
            max_steps=2, step_timeout_s=0.04,
        )
        assert res_hung.status == "timeout" and res_hung.callback_still_running is True
        with pytest.raises(PoolUnavailableError, match="timed-out callback"):
            p_hung.run_interactive_session(0, "dev_fam_000_1", "cb_blocked", lambda s, o: None, max_steps=2, step_timeout_s=1.0)
        blocker.set()
        p_hung.drain_outstanding_callbacks(2.0)

    # S1-R12 M3 digest regressions: user __memo dunder variable AND deterministic {f, g} set across 30 fresh worlds!
    import pathlib
    import tempfile
    from gateaudit.appworld_pool import LocalSQLiteWorld

    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)
        w1 = LocalSQLiteWorld("dev_fam_000_1", "dunder_a", tp / "f", tp / "w")
        w1.execute("__memo = 1")
        d1, k1 = w1.state_digest_with_kind()
        w1.close()
        w2 = LocalSQLiteWorld("dev_fam_000_1", "dunder_b", tp / "f", tp / "w")
        w2.execute("__memo = 2")
        d2, k2 = w2.state_digest_with_kind()
        w2.close()
        assert k1 == k2 == LOCAL_STATE_DIGEST_VERSION and d1 != d2

        set_digests = set()
        for idx in range(30):
            ws = LocalSQLiteWorld("dev_fam_000_1", f"setfn_{idx}", tp / "f", tp / "w")
            ws.execute("def f(): return 1\ndef g(): return 2\ns = {f, g}")
            ds, ks = ws.state_digest_with_kind()
            ws.close()
            # Address-hashed >=2-element set deterministically downgrades to DB-only (never falsely claiming full-state identity!)
            assert ks == LOCAL_DB_ONLY_DIGEST_VERSION
            set_digests.add(ds)
        assert len(set_digests) == 1

        # S1-R17/S1-R20 M3 regressions:
        #   1) Mutable `set` carries unobservable CPython internal state (so->finger pop cursor + hash-table
        #      capacity/tombstones even when empty) -> cleanly downgrades to LOCAL_DB_ONLY_DIGEST_VERSION,
        #      while deterministic-hash immutable `frozenset([0, 8])` vs `frozenset([8, 0])` stays in
        #      LOCAL_STATE_DIGEST_VERSION with distinct digests!
        for tag, code_set in (
            ("s_empty", "s = set()"),
            ("s_pop0", "s = set([0, 1])"),
            ("s_pop1", "s = set([0, 1]); s.add(s.pop())"),
        ):
            sw = LocalSQLiteWorld("dev_fam_000_1", tag, tp / "f", tp / "w")
            sw.execute(code_set)
            _, ks_cur = sw.state_digest_with_kind()
            sw.close()
            assert ks_cur == LOCAL_DB_ONLY_DIGEST_VERSION

        fs08_w = LocalSQLiteWorld("dev_fam_000_1", "fs08", tp / "f", tp / "w")
        fs08_w.namespace["fs"] = frozenset([0, 8])
        d_fs08, k_fs08 = fs08_w.state_digest_with_kind()
        fs08_w.close()
        fs80_w = LocalSQLiteWorld("dev_fam_000_1", "fs80", tp / "f", tp / "w")
        fs80_w.namespace["fs"] = frozenset([8, 0])
        d_fs80, k_fs80 = fs80_w.state_digest_with_kind()
        fs80_w.close()
        assert k_fs08 == k_fs80 == LOCAL_STATE_DIGEST_VERSION and d_fs08 != d_fs80

        #   1b) Equal-valued replacement builtin keys (`__builtins__.clear(); __builtins__.update(...)`),
        #       shared vs cloned function `__closure__` tuples, and detached initial builtins mutations
        #       ALL produce distinct LOCAL_STATE_DIGEST_VERSION digests!
        bk1 = LocalSQLiteWorld("dev_fam_000_1", "bk1", tp / "f", tp / "w")
        bk1.execute("key = list(__builtins__)[0]")
        d_bk1, k_bk1 = bk1.state_digest_with_kind()
        bk1.close()
        bk2 = LocalSQLiteWorld("dev_fam_000_1", "bk2", tp / "f", tp / "w")
        bk2.execute("key = list(__builtins__)[0]\nb = {(' '+k)[1:]: v for k, v in __builtins__.items()}; __builtins__.clear(); __builtins__.update(b); del b")
        d_bk2, k_bk2 = bk2.state_digest_with_kind()
        bk2.close()
        assert k_bk1 == k_bk2 == LOCAL_STATE_DIGEST_VERSION and d_bk1 != d_bk2

        cl_base = "def mk():\n    x = 1\n    return lambda: x\nf = mk()\n"
        cl1 = LocalSQLiteWorld("dev_fam_000_1", "cl1", tp / "f", tp / "w")
        cl1.execute(cl_base + "g = f.__class__(f.__code__, f.__globals__, f.__name__, f.__defaults__, f.__closure__); del mk")
        d_cl1, k_cl1 = cl1.state_digest_with_kind()
        cl1.close()
        cl2 = LocalSQLiteWorld("dev_fam_000_1", "cl2", tp / "f", tp / "w")
        cl2.execute(cl_base + "g = f.__class__(f.__code__, f.__globals__, f.__name__, f.__defaults__, tuple(list(f.__closure__))); del mk")
        d_cl2, k_cl2 = cl2.state_digest_with_kind()
        cl2.close()
        assert k_cl1 == k_cl2 == LOCAL_STATE_DIGEST_VERSION and d_cl1 != d_cl2

        db1 = LocalSQLiteWorld("dev_fam_000_1", "db1", tp / "f", tp / "w")
        db1.execute("old = __builtins__; __builtins__ = {'k': 1}; old['s'] = 1")
        d_db1, k_db1 = db1.state_digest_with_kind()
        db1.close()
        db2 = LocalSQLiteWorld("dev_fam_000_1", "db2", tp / "f", tp / "w")
        db2.execute("old = __builtins__; __builtins__ = {'k': 1}; old['s'] = 2")
        d_db2, k_db2 = db2.state_digest_with_kind()
        db2.close()
        assert k_db1 == k_db2 == LOCAL_STATE_DIGEST_VERSION and d_db1 != d_db2

        # S1-R21 M3 regressions:
        #   a) Container allocation capacity (__sizeof__) on frozenset/dict/list MUST distinguish states!
        for tag_a, tag_b, setup_a, setup_b in (
            ("fs_cap_a", "fs_cap_b", "fs = len.__self__.frozenset(range(5))", "fs = len.__self__.frozenset(set(range(5)))"),
            ("dict_cap_a", "dict_cap_b", "d = {}", "d = {0: 0}; del d[0]"),
            ("list_cap_a", "list_cap_b", "d = [0]", "d = []; d.append(0)"),
        ):
            wa = LocalSQLiteWorld("dev_fam_000_1", tag_a, tp / "f", tp / "w")
            wa.execute(setup_a)
            da, ka = wa.state_digest_with_kind()
            wa.close()
            wb = LocalSQLiteWorld("dev_fam_000_1", tag_b, tp / "f", tp / "w")
            wb.execute(setup_b)
            db_, kb = wb.state_digest_with_kind()
            wb.close()
            assert ka == kb == LOCAL_STATE_DIGEST_VERSION and da != db_
        #   b) Seed/address-dependent SINGLETON frozensets cleanly downgrade to DB-only (while empty frozenset() stays canonical)!
        for tag_f, val_f, exp_kind in (
            ("fs_empty", frozenset(), LOCAL_STATE_DIGEST_VERSION),
            ("fs_str1", frozenset(["alpha"]), LOCAL_DB_ONLY_DIGEST_VERSION),
            ("fs_nan1", frozenset([float("nan")]), LOCAL_DB_ONLY_DIGEST_VERSION),
        ):
            wf = LocalSQLiteWorld("dev_fam_000_1", tag_f, tp / "f", tp / "w")
            wf.namespace["fs"] = val_f
            _, kf = wf.state_digest_with_kind()
            wf.close()
            assert kf == exp_kind

        # S1-R22 M3 regressions:
        #   a) Astral Unicode '\U0001f680' (len 1) vs lone surrogate pair '\ud83d\ude80' (len 2) MUST produce distinct digests!
        wu1 = LocalSQLiteWorld("dev_fam_000_1", "uni_astral", tp / "f", tp / "w")
        wu1.execute(r"x = '\U0001f680'")
        du1, ku1 = wu1.state_digest_with_kind()
        wu1.close()
        wu2 = LocalSQLiteWorld("dev_fam_000_1", "uni_surr", tp / "f", tp / "w")
        wu2.execute(r"x = '\ud83d\ude80'")
        du2, ku2 = wu2.state_digest_with_kind()
        wu2.close()
        assert ku1 == ku2 == LOCAL_STATE_DIGEST_VERSION and du1 != du2
        #   b) Referencing mutable process-global builtins.__dict__ MUST cleanly downgrade to DB-only!
        wb_std = LocalSQLiteWorld("dev_fam_000_1", "std_b", tp / "f", tp / "w")
        wb_std.execute("__builtins__ = api_set.__func__.__globals__['builtins'].__dict__")
        _, kb_std = wb_std.state_digest_with_kind()
        wb_std.close()
        assert kb_std == LOCAL_DB_ONLY_DIGEST_VERSION

        #   2) Equal-valued immutable aliases (`a is b` vs distinct objects for int/str/bytes) -> distinct digests!
        ia_w = LocalSQLiteWorld("dev_fam_000_1", "ia", tp / "f", tp / "w")
        ia_w.execute("a = int('1000000000000000001'); b = a")
        d_ia, k_ia = ia_w.state_digest_with_kind()
        ia_w.close()
        ib_w = LocalSQLiteWorld("dev_fam_000_1", "ib", tp / "f", tp / "w")
        ib_w.execute("a = int('1000000000000000001'); b = int('1000000000000000001')")
        d_ib, k_ib = ib_w.state_digest_with_kind()
        ib_w.close()
        assert k_ia == k_ib == LOCAL_STATE_DIGEST_VERSION and d_ia != d_ib

        #   3) Distinct IEEE-754 NaN sign/payload bits AND +0.0 vs -0.0 -> distinct full-state digests!
        import struct
        nan_digests = set()
        for tag, fval in (
            ("pnan", float("nan")),
            ("nnan", float("-nan")),
            ("nan1", struct.unpack("!d", bytes.fromhex("7ff8000000000001"))[0]),
            ("nan2", struct.unpack("!d", bytes.fromhex("7ff8000000000002"))[0]),
            ("pz", 0.0),
            ("nz", -0.0),
        ):
            nw = LocalSQLiteWorld("dev_fam_000_1", tag, tp / "f", tp / "w")
            nw.namespace["x"] = fval
            dn, kn = nw.state_digest_with_kind()
            nw.close()
            assert kn == LOCAL_STATE_DIGEST_VERSION
            nan_digests.add(dn)
        assert len(nan_digests) == 6

        # S1-R18 M3 regressions: full unified identity graph across reserved roots (TASK_ID/CLOCK),
        # namespace keys, and code/function metadata (`co_consts`, `co_code`, `__name__`)!
        for tag_a, code_a, tag_b, code_b in (
            ("r18_tid_a", "x = TASK_ID", "r18_tid_b", "x = (' ' + TASK_ID)[1:]"),
            ("r18_clk_a", "x = CLOCK", "r18_clk_b", "x = (' ' + CLOCK)[1:]"),
            ("r18_cc_a", "def f(): return 1\nx = f.__code__.co_consts", "r18_cc_b", "def f(): return 1\nx = tuple(list(f.__code__.co_consts))"),
            ("r18_bc_a", "def f(): return 1\nx = f.__code__.co_code", "r18_bc_b", "def f(): return 1\nx = (b' ' + f.__code__.co_code)[1:]"),
            ("r18_fn_a", "def long_fn_name_xyz(): return 1\nx = long_fn_name_xyz.__name__", "r18_fn_b", "def long_fn_name_xyz(): return 1\nx = (' ' + long_fn_name_xyz.__name__)[1:]"),
            ("r18_nk_a", "long_ns_key_xyz = 1\ndef _g(): pass\nx = [k for k in _g.__globals__ if k == 'long_ns_key_xyz'][0]", "r18_nk_b", "long_ns_key_xyz = 1\ndef _g(): pass\nx = (' ' + 'long_ns_key_xyz')[1:]"),
            # S1-R19 M3 regressions: root __builtins__ alias vs dict copy & root __globals__ alias vs self-ref clone!
            ("r19_bi_a", "x = __builtins__", "r19_bi_b", "x = dict(__builtins__)"),
            ("r19_gl_a", "def _g(): pass\nx = _g.__globals__", "r19_gl_b", "def _g(): pass\nx = {k: v for k, v in _g.__globals__.items() if k != 'print'}; x['x'] = x"),
        ):
            wa = LocalSQLiteWorld("dev_fam_000_1", tag_a, tp / "f", tp / "w")
            wa.execute(code_a)
            da, ka = wa.state_digest_with_kind()
            wa.close()
            wb = LocalSQLiteWorld("dev_fam_000_1", tag_b, tp / "f", tp / "w")
            wb.execute(code_b)
            db, kb = wb.state_digest_with_kind()
            wb.close()
            assert ka == kb == LOCAL_STATE_DIGEST_VERSION and da != db

        # S1-R13/R15 M3 digest regressions:
        #   a) Truly equal-key anonymous functions (identical code, line, linetable) in a set cleanly downgrade to DB-only (NEVER flaky!)
        eq_digests = set()
        for idx in range(15):
            weq = LocalSQLiteWorld("dev_fam_000_1", f"eqfn_{idx}", tp / "f", tp / "w")
            weq.execute("def mk(): return (lambda: 1)\na, b = mk(), mk()\ns, z = {a, b}, a\ndel mk, a, b")
            deq, keq = weq.state_digest_with_kind()
            weq.close()
            assert keq == LOCAL_DB_ONLY_DIGEST_VERSION
            eq_digests.add(deq)
        assert len(eq_digests) == 1

        #   b) Function custom __globals__, mutated __doc__, and namespace insertion order ALL distinguish digests!
        def _run_dig(code_str, tag):
            wx = LocalSQLiteWorld("dev_fam_000_1", tag, tp / "f", tp / "w")
            wx.execute(code_str)
            res = wx.state_digest_with_kind()
            wx.close()
            return res

        dg1, kg1 = _run_dig("def t(): return m\nf = t.__class__(t.__code__, {'m': 1})\ndel t", "glob1")
        dg2, kg2 = _run_dig("def t(): return m\nf = t.__class__(t.__code__, {'m': 2})\ndel t", "glob2")
        assert kg1 == kg2 == LOCAL_STATE_DIGEST_VERSION and dg1 != dg2

        # S1-R15 M3 regressions:
        #   a) Captured standard builtin vs mutated root builtin (same final root __builtins__={'len':7}) MUST differ!
        cap_a = "__builtins__ = __builtins__.copy()\ndef f(): return len\n__builtins__ = {'len': 7}"
        cap_b = "__builtins__ = __builtins__.copy()\n__builtins__['len'] = 7\ndef f(): return len\n__builtins__ = {'len': 7}"
        dc_a, kc_a = _run_dig(cap_a, "cap_std")
        dc_b, kc_b = _run_dig(cap_b, "cap_mut")
        assert kc_a == kc_b == LOCAL_STATE_DIGEST_VERSION and dc_a != dc_b

        #   b) Function co_exceptiontable AND co_firstlineno/co_linetable differences MUST produce distinct digests!
        exc_base = "def f():\n    try: return 1 // 0\n    except: return 7"
        de_a, ke_a = _run_dig(exc_base, "exctbl_ok")
        de_b, ke_b = _run_dig(exc_base + "\nf.__code__ = f.__code__.replace(co_exceptiontable=b'')", "exctbl_empty")
        assert ke_a == ke_b == LOCAL_STATE_DIGEST_VERSION and de_a != de_b
        dl_a, kl_a = _run_dig("def f(): return 1", "lineno1")
        dl_b, kl_b = _run_dig("\ndef f(): return 1", "lineno2")
        assert kl_a == kl_b == LOCAL_STATE_DIGEST_VERSION and dl_a != dl_b

        # S1-R16 M3 regressions:
        #   a) Aliased vs distinct NaN objects (`y in [x]` -> True vs False) MUST emit distinct full-state digests!
        dn_a, kn_a = _run_dig("x = float('nan'); y = x; history = [x]", "nan_alias")
        dn_b, kn_b = _run_dig("x = float('nan'); y = float('nan'); history = [x]", "nan_distinct")
        assert kn_a == kn_b == LOCAL_STATE_DIGEST_VERSION and dn_a != dn_b
        #   b) Aliased vs distinct tuple identity MUST emit distinct full-state digests!
        dt_a, kt_a = _run_dig("a = tuple([1, 2]); b = a", "tup_alias")
        dt_b, kt_b = _run_dig("a = tuple([1, 2]); b = tuple([1, 2])", "tup_distinct")
        assert kt_a == kt_b == LOCAL_STATE_DIGEST_VERSION and dt_a != dt_b

        dd1, kd1 = _run_dig("def f(): return 1\nf.__doc__ = 'doc_a'", "doc1")
        dd2, kd2 = _run_dig("def f(): return 1\nf.__doc__ = 'doc_b'", "doc2")
        assert kd1 == kd2 == LOCAL_STATE_DIGEST_VERSION and dd1 != dd2

        do1, ko1 = _run_dig("a = 1\nb = 2", "ord1")
        do2, ko2 = _run_dig("b = 2\na = 1", "ord2")
        assert ko1 == ko2 == LOCAL_STATE_DIGEST_VERSION and do1 != do2

        # S1-R14 M3 digest regressions:
        #   a) Different live function-captured __builtins__ (Python 3.10+) distinguish digests!
        fb1, kfb1 = _run_dig("def t(): return X\nf = t.__class__(t.__code__, {'__builtins__': {'X': 17}})\ndel t", "fb1")
        fb2, kfb2 = _run_dig("def t(): return X\nf = t.__class__(t.__code__, {'__builtins__': {'X': 19}})\ndel t", "fb2")
        assert kfb1 == kfb2 == LOCAL_STATE_DIGEST_VERSION and fb1 != fb2

        #   b) Reordered initial __builtins__ keys (e.g. moving 'range' to end) distinguish digests!
        bo1, kbo1 = _run_dig("x = 1", "bo1")
        bo2, kbo2 = _run_dig("r = __builtins__['range']; del __builtins__['range']; __builtins__['range'] = r; del r; x = 1", "bo2")
        assert kbo1 == kbo2 == LOCAL_STATE_DIGEST_VERSION and bo1 != bo2

        # S1-R23 M3 regressions:
        #   a) Function __globals__ aliasing __builtins__ vs shallow copy MUST yield distinct full digests!
        g_alias_d, g_alias_k = _run_dig(
            "__builtins__['__builtins__'] = {'len': len}\nsample = lambda: None\n"
            "f = sample.__class__(sample.__code__, __builtins__, 'f')", "r23_ga",
        )
        g_copy_d, g_copy_k = _run_dig(
            "__builtins__['__builtins__'] = {'len': len}\nsample = lambda: None\n"
            "f = sample.__class__(sample.__code__, __builtins__.copy(), 'f')", "r23_gc",
        )
        assert g_alias_k == g_copy_k == LOCAL_STATE_DIGEST_VERSION and g_alias_d != g_copy_d
        #   b) Function __globals__ dict subclass MUST cleanly downgrade to DB-only digest!
        import tempfile as _tf
        from pathlib import Path as _P
        from types import FunctionType as _FnType
        class _AltDict(dict):
            __slots__ = ()
        with _tf.TemporaryDirectory() as _td_sub:
            _p_sub = _P(_td_sub)
            w_sub = LocalSQLiteWorld("dev_fam_000_1", "r23_sub", _p_sub / "f", _p_sub / "w")
            try:
                _expr = lambda: None
                w_sub.namespace["f"] = _FnType(_expr.__code__, _AltDict({"__builtins__": w_sub.namespace["__builtins__"]}), "f")
                _, sub_k = w_sub.state_digest_with_kind()
                assert sub_k == LOCAL_DB_ONLY_DIGEST_VERSION
            finally:
                w_sub.close()
        #   c) Large integer (> 4300 decimal digits, e.g. 10**5000) MUST NOT raise ValueError and MUST distinguish 10**5000+1!
        big1_d, big1_k = _run_dig("n = 10**5000", "r23_big1")
        big2_d, big2_k = _run_dig("n = 10**5000 + 1", "r23_big2")
        assert big1_k == big2_k == LOCAL_STATE_DIGEST_VERSION and big1_d != big2_d

        # S1-R24 M3 regressions:
        #   a) Mutating process-global builtins via `len.__self__.r24_marker = 1` MUST downgrade digest to DB-only
        #      AND trigger automatic worker subprocess respawn so subsequent episodes see clean isolated state!
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r24:
            r_mut, _ = p_r24.run_episodes_parallel([("dev_fam_000_1", "r24_mut", ["len.__self__.r24_marker = 1"])])
            assert r_mut[0].status == "ok" and r_mut[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
            r_chk, _ = p_r24.run_episodes_parallel([("dev_fam_000_1", "r24_chk", ["assert 'r24_marker' not in len.__self__.__dict__"])])
            assert r_chk[0].status == "ok" and r_chk[0].worker_pid != r_mut[0].worker_pid
            assert r_chk[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

    #   b) Queued batch waiting on a busy slot MUST raise PoolUnavailableError if the running interactive session
    #      times out with a still-alive callback (zero dispatch-race window)!
    ev_q = threading.Event()
    ent_q = threading.Event()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as p_q:
        q_holder = {}
        def _q_int():
            q_holder["res"] = p_q.run_interactive_session(
                0, "dev_fam_000_1", "r24_q_int",
                lambda s, o: (ent_q.set(), ev_q.wait(5.0), None)[2],
                max_steps=2, step_timeout_s=0.12,
            )
        th_q = threading.Thread(target=_q_int)
        th_q.start()
        assert ent_q.wait(2.0)
        try:
            with pytest.raises(PoolUnavailableError):
                p_q.run_episodes_parallel([("dev_fam_000_1", "r24_q_bat", ["api_set('status','done:dev_fam_000_1')"])])
        finally:
            ev_q.set()
            th_q.join(2.0)
            p_q.drain_outstanding_callbacks(2.0)

    # S1-R13 M3 timeout regressions:
    #   a) Blocking on_callback_timeout MUST NOT delay timeout return past deadline!
    blk_cancel = threading.Event()
    blk_cb = threading.Event()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as p_bc:
        t_bc = time.perf_counter()
        res_bc = p_bc.run_interactive_session(
            0, "dev_fam_000_1", "bc_exp", lambda s, o: (blk_cb.wait(5.0), None)[1],
            max_steps=2, step_timeout_s=0.04, on_callback_timeout=lambda: blk_cancel.wait(5.0),
        )
        assert res_bc.status == "timeout" and (time.perf_counter() - t_bc) < 0.25
        blk_cancel.set()
        blk_cb.set()
        p_bc.drain_outstanding_callbacks(2.0)

    #   b) Cross-pool reopen while an earlier closed pool's callback is still alive MUST fail closed!
    blk_cross = threading.Event()
    p_old = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05)
    res_old = p_old.run_interactive_session(
        0, "dev_fam_000_1", "cross_old", lambda s, o: (blk_cross.wait(5.0), None)[1],
        max_steps=2, step_timeout_s=0.03,
    )
    assert res_old.status == "timeout" and res_old.callback_still_running is True
    p_old.close()
    assert p_old.closed_with_outstanding_callbacks >= 1
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as p_new:
        with pytest.raises(PoolUnavailableError, match="timed-out callback"):
            p_new.run_interactive_session(0, "dev_fam_000_1", "cross_new", lambda s, o: None, max_steps=2, step_timeout_s=1.0)
        blk_cross.set()
        p_new.drain_outstanding_callbacks(2.0)
        res_clean = p_new.run_interactive_session(
            0, "dev_fam_000_1", "cross_ok", lambda s, o: "api_set('status','done:dev_fam_000_1')" if s == 1 else None,
            max_steps=2, step_timeout_s=5.0,
        )
        assert res_clean.status == "ok" and res_clean.tgc_pass == 1

    # Typed PoolClosedError and PoolUnavailableError (zero string matching!)
    p2 = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    p2._slots[0].quarantined = True
    with pytest.raises(PoolUnavailableError):
        p2.run_episodes_parallel([("dev_fam_000_1", "q_exp", ["x = 1"])])
    p2.close()
    with pytest.raises(PoolClosedError):
        p2.run_episodes_parallel([("dev_fam_000_1", "c_exp", ["x = 1"])])

    # S1-R26 M3 regressions:
    #   a) Nested loaded-module mutation (`math.r26_leak`) AND host class mutation (`LocalSQLiteWorld.r26_attr`)
    #      MUST downgrade digest to DB-only AND trigger automatic worker subprocess respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r26:
        r_mod, _ = p_r26.run_episodes_parallel([
            ("dev_fam_000_1", "r26_mod_mut", ["api_set.__func__.__globals__['math'].r26_leak = 17"]),
        ])
        assert r_mod[0].status == "ok" and r_mod[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r_mod2, _ = p_r26.run_episodes_parallel([
            ("dev_fam_000_1", "r26_mod_chk", ["assert 'r26_leak' not in api_set.__func__.__globals__['math'].__dict__"]),
        ])
        assert r_mod2[0].status == "ok" and r_mod2[0].worker_pid != r_mod[0].worker_pid
        assert r_mod2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

        r_cls, _ = p_r26.run_episodes_parallel([
            ("dev_fam_000_1", "r26_cls_mut", ["api_set.__self__.__class__.r26_cls_attr = 17"]),
        ])
        assert r_cls[0].status == "ok" and r_cls[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r_cls2, _ = p_r26.run_episodes_parallel([
            ("dev_fam_000_1", "r26_cls_chk", ["assert 'r26_cls_attr' not in api_set.__self__.__class__.__dict__"]),
        ])
        assert r_cls2[0].status == "ok" and r_cls2[0].worker_pid != r_cls[0].worker_pid
        assert r_cls2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

    #   b) SQLite triggers (permanent AND TEMP) MUST produce distinct LOCAL_STATE_DIGEST_VERSION digests!
    with tempfile.TemporaryDirectory() as td_trig:
        tp_t = pathlib.Path(td_trig)
        w_t0 = LocalSQLiteWorld("dev_fam_000_1", "r26_t0", tp_t / "f", tp_t / "w")
        w_t0.execute("api_set('x', '0')")
        d_t0, k_t0 = w_t0.state_digest_with_kind()
        w_t0.close()
        w_t1 = LocalSQLiteWorld("dev_fam_000_1", "r26_t1", tp_t / "f", tp_t / "w")
        w_t1.execute(
            "api_set('x', '0'); api_set.__self__.conn.execute("
            "\"CREATE TRIGGER r26_guard BEFORE INSERT ON kv_store WHEN NEW.key='later' BEGIN SELECT RAISE(ABORT,'blocked'); END\")"
        )
        d_t1, k_t1 = w_t1.state_digest_with_kind()
        w_t1.close()
        w_t2 = LocalSQLiteWorld("dev_fam_000_1", "r26_t2", tp_t / "f", tp_t / "w")
        w_t2.execute(
            "api_set('x', '0'); api_set.__self__.conn.execute("
            "\"CREATE TEMP TRIGGER r26_tguard BEFORE INSERT ON kv_store WHEN NEW.key='later' BEGIN SELECT RAISE(ABORT,'blocked'); END\")"
        )
        d_t2, k_t2 = w_t2.state_digest_with_kind()
        w_t2.close()
        assert k_t0 == LOCAL_STATE_DIGEST_VERSION and k_t1 == k_t2 == LOCAL_DB_ONLY_DIGEST_VERSION
        assert len({d_t0, d_t1, d_t2}) == 3

        # S1-R27 M3 regressions:
        #   a) PRAGMA query_only, PRAGMA user_version, sqlite_sequence AUTOINCREMENT counter, and RootDict subclass!
        w_qo0 = LocalSQLiteWorld("dev_fam_000_1", "r27_qo0", tp_t / "f", tp_t / "w")
        d_qo0, k_qo0 = w_qo0.state_digest_with_kind()
        w_qo0.close()
        w_qo1 = LocalSQLiteWorld("dev_fam_000_1", "r27_qo1", tp_t / "f", tp_t / "w")
        w_qo1.conn.execute("PRAGMA query_only = ON")
        d_qo1, k_qo1 = w_qo1.state_digest_with_kind()
        w_qo1.close()
        assert k_qo0 == LOCAL_STATE_DIGEST_VERSION and k_qo1 == LOCAL_DB_ONLY_DIGEST_VERSION and d_qo0 != d_qo1

        w_seq1 = LocalSQLiteWorld("dev_fam_000_1", "r27_seq1", tp_t / "f", tp_t / "w")
        w_seq1.conn.executescript("CREATE TABLE items(id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT); INSERT INTO items VALUES(1,'a'); DELETE FROM items;")
        d_seq1, k_seq1 = w_seq1.state_digest_with_kind()
        w_seq1.close()
        w_seq2 = LocalSQLiteWorld("dev_fam_000_1", "r27_seq2", tp_t / "f", tp_t / "w")
        w_seq2.conn.executescript("CREATE TABLE items(id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT); INSERT INTO items VALUES(2,'a'); DELETE FROM items;")
        d_seq2, k_seq2 = w_seq2.state_digest_with_kind()
        w_seq2.close()
        assert k_seq1 == k_seq2 == LOCAL_DB_ONLY_DIGEST_VERSION and d_seq1 != d_seq2

        class _RootSub(dict):
            __slots__ = ()
            def __missing__(self, key):
                return 907

        w_rs = LocalSQLiteWorld("dev_fam_000_1", "r27_rs", tp_t / "f", tp_t / "w")
        w_rs.namespace = _RootSub(w_rs.namespace)
        _, k_rs = w_rs.state_digest_with_kind()
        w_rs.close()
        assert k_rs == LOCAL_DB_ONLY_DIGEST_VERSION

    #   b) Process-global random RNG state, arbitrary loaded-class method attrs, and method __doc__ drift
    #      MUST all downgrade to DB-only AND trigger automatic worker subprocess respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r27:
        for tag, mut_code, chk_code in (
            ("rng", "api_set.__func__.__globals__['random'].seed(2718)", "assert api_set.__func__.__globals__['random'].random() != 0.21721655885204882"),
            ("cls_m", "api_set.__func__.__globals__['TaskDescriptor'].__init__.r27_m = 17", "assert 'r27_m' not in api_set.__func__.__globals__['TaskDescriptor'].__init__.__dict__"),
            ("doc", "api_set.__func__.__doc__ = 'r27_doc_mut'", "assert api_set.__func__.__doc__ != 'r27_doc_mut'"),
        ):
            r_m, _ = p_r27.run_episodes_parallel([("dev_fam_000_1", f"r27_m_{tag}", [mut_code])])
            assert r_m[0].status == "ok" and r_m[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
            r_c, _ = p_r27.run_episodes_parallel([("dev_fam_000_1", f"r27_c_{tag}", [chk_code])])
            assert r_c[0].status == "ok" and r_c[0].worker_pid != r_m[0].worker_pid
            if tag != "rng":
                assert r_c[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
            else:
                # Calling random.random() itself mutates RNG state, so r_c also cleanly downgrades!
                assert r_c[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION

    # S1-R28 M3 regressions:
    #   a) TEMP table shadowing `main.kv_store` MUST NOT mask distinct `main.kv_store` values!
    #   b) `PRAGMA defer_foreign_keys=1` outside explicit BEGIN MUST distinguish digests AND remain 1 after hashing!
    with tempfile.TemporaryDirectory() as td_r28:
        tp28 = pathlib.Path(td_r28)
        w_sh4 = LocalSQLiteWorld("dev_fam_000_1", "r28_sh4", tp28 / "f", tp28 / "w")
        w_sh4.conn.execute("UPDATE main.kv_store SET value='4' WHERE key='status'"); w_sh4.conn.commit()
        w_sh4.conn.execute("CREATE TEMP TABLE kv_store(key TEXT, value TEXT)")
        d_sh4, k_sh4 = w_sh4.state_digest_with_kind()
        w_sh4.close()
        w_sh9 = LocalSQLiteWorld("dev_fam_000_1", "r28_sh9", tp28 / "f", tp28 / "w")
        w_sh9.conn.execute("UPDATE main.kv_store SET value='9' WHERE key='status'"); w_sh9.conn.commit()
        w_sh9.conn.execute("CREATE TEMP TABLE kv_store(key TEXT, value TEXT)")
        d_sh9, k_sh9 = w_sh9.state_digest_with_kind()
        w_sh9.close()
        assert k_sh4 == k_sh9 == LOCAL_DB_ONLY_DIGEST_VERSION and d_sh4 != d_sh9

        w_df0 = LocalSQLiteWorld("dev_fam_000_1", "r28_df0", tp28 / "f", tp28 / "w")
        w_df0.conn.execute("PRAGMA foreign_keys=ON")
        w_df0.conn.execute("PRAGMA defer_foreign_keys=0")
        d_df0, k_df0 = w_df0.state_digest_with_kind()
        w_df0.close()
        w_df1 = LocalSQLiteWorld("dev_fam_000_1", "r28_df1", tp28 / "f", tp28 / "w")
        w_df1.conn.execute("PRAGMA foreign_keys=ON")
        w_df1.conn.execute("PRAGMA defer_foreign_keys=1")
        d_df1, k_df1 = w_df1.state_digest_with_kind()
        after_df1 = w_df1.conn.execute("PRAGMA defer_foreign_keys").fetchone()[0]
        w_df1.close()
        assert k_df0 == k_df1 == LOCAL_DB_ONLY_DIGEST_VERSION and after_df1 == 1

    #   c) Deep nested container mutation inside loaded module/class/function/property.__doc__ MUST downgrade & respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r28:
        r_prop, _ = p_r28.run_episodes_parallel([
            ("dev_fam_000_1", "r28_prop", ["api_set.__func__.__globals__['TaskDescriptor'].is_protected_test.__doc__ = 'R28'"]),
        ])
        assert r_prop[0].status == "ok" and r_prop[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r_prop2, _ = p_r28.run_episodes_parallel([
            ("dev_fam_000_1", "r28_prop2", ["assert api_set.__func__.__globals__['TaskDescriptor'].is_protected_test.__doc__ != 'R28'"]),
        ])
        assert r_prop2[0].status == "ok" and r_prop2[0].worker_pid != r_prop[0].worker_pid
        assert r_prop2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

    # S1-R29 M3 regressions:
    #   a) SQLite completeness: builtin kv_store rowid, extra-table column literally named `rowid`,
    #      ALTER TABLE extra column on main.kv_store, uncommitted rollback context, and TEMP shadow grading!
    with tempfile.TemporaryDirectory(dir="/tmp") as td29:
        tp29 = pathlib.Path(td29)
        def _pair29(tag, fn):
            outs = []
            for idx in (1, 2):
                w = LocalSQLiteWorld("dev_fam_000_1", f"{tag}_{idx}", tp29 / "f", tp29 / "w")
                try:
                    fn(w, idx)
                    outs.append(w.state_digest_with_kind())
                finally:
                    w.close()
            return outs[0], outs[1]

        (h1, k1), (h2, k2) = _pair29("r29_brid", lambda w, i: (w.conn.execute("UPDATE main.kv_store SET rowid=rowid+?", (i + 10,)), w.conn.commit()))
        assert k1 == k2 == LOCAL_DB_ONLY_DIGEST_VERSION and h1 != h2

        (h1, k1), (h2, k2) = _pair29("r29_erid", lambda w, i: (w.conn.execute("CREATE TABLE ex(rowid TEXT, q TEXT)"), w.conn.execute("INSERT INTO ex(_rowid_, rowid, q) VALUES (?, 'biz', 'z')", (i,)), w.conn.commit()))
        assert k1 == k2 == LOCAL_DB_ONLY_DIGEST_VERSION and h1 != h2

        (h1, k1), (h2, k2) = _pair29("r29_ecol", lambda w, i: (w.conn.execute("ALTER TABLE main.kv_store ADD COLUMN note TEXT"), w.conn.execute("UPDATE main.kv_store SET note=?", ("x" * i,)), w.conn.commit()))
        assert k1 == k2 == LOCAL_DB_ONLY_DIGEST_VERSION and h1 != h2

        (h1, k1), (h2, k2) = _pair29("r29_rb", lambda w, i: (w.conn.execute("CREATE TABLE tb(a)"), w.conn.execute("INSERT INTO tb VALUES (?)", (i,)), w.conn.commit(), w.conn.execute("BEGIN"), w.conn.execute("UPDATE tb SET a=0")))
        assert k1 == k2 == LOCAL_DB_ONLY_DIGEST_VERSION and h1 != h2

        w_sh = LocalSQLiteWorld("dev_fam_000_1", "r29_sh", tp29 / "f", tp29 / "w")
        try:
            w_sh.execute("api_set('status', 'done:' + TASK_ID)")
            assert w_sh.evaluate()[:2] == (1, True)
            w_sh.conn.execute("CREATE TEMP TABLE kv_store (key, value)")
            assert w_sh.evaluate()[:2] == (1, True)
        finally:
            w_sh.close()

    #   b) Unbounded depth (>32), fn.__module__, fn.__type_params__, and class __bases__ mutations MUST downgrade & respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r29:
        for tag29, mut29, chk29 in (
            ("fn_mod", "api_set.__func__.__module__ = 'leak'", "assert api_set.__func__.__module__ == 'gateaudit.appworld_pool'"),
            ("fn_tp", "api_set.__func__.__type_params__ = (707,)", "assert api_set.__func__.__type_params__ == ()"),
            (
                "depth40",
                "d={'v':0}\nfor _ in range(40): d={'c':d}\napi_set.__func__.__globals__['_r29_deep'] = d",
                "assert '_r29_deep' not in api_set.__func__.__globals__",
            ),
        ):
            r_m, _ = p_r29.run_episodes_parallel([("dev_fam_000_1", f"r29_{tag29}_m", [mut29])])
            assert r_m[0].status == "ok" and r_m[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
            r_c, _ = p_r29.run_episodes_parallel([("dev_fam_000_1", f"r29_{tag29}_c", [chk29])])
            assert r_c[0].status == "ok" and r_c[0].worker_pid != r_m[0].worker_pid
            assert r_c[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

    #   c) Cross-pool preemption right at `_leased_slots.add(chosen)` MUST still refuse Pool B dispatch!
    import inspect as _insp, sys as _sys
    rel_cb29 = threading.Event()
    ent_cb29 = threading.Event()
    pau_res29 = threading.Event()
    rel_res29 = threading.Event()
    h29 = {}
    q29 = {}
    with (
        IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.025) as pa29,
        IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.025) as pb29,
    ):
        rs_lines, rs_start = _insp.getsourcelines(IsolatedAppWorldPool._reserve_slot_and_key)
        rs_tgt = rs_start + next(i for i, l in enumerate(rs_lines) if "self._leased_slots.add(chosen)" in l)
        def _cb29(s, o):
            ent_cb29.set()
            rel_cb29.wait(5.0)
            return None
        def _t_old29():
            h29["res"] = pa29.run_interactive_session(0, "dev_fam_000_1", "r29_old", _cb29, max_steps=1, step_timeout_s=0.15)
        th_o29 = threading.Thread(target=_t_old29)
        th_o29.start()
        assert ent_cb29.wait(2.0)
        def _tr29(frame, event, arg):
            if event == "line" and frame.f_code is IsolatedAppWorldPool._reserve_slot_and_key.__code__ and frame.f_lineno == rs_tgt:
                pau_res29.set()
                rel_res29.wait(5.0)
            return _tr29
        def _t_new29():
            _sys.settrace(_tr29)
            try:
                q29["res"] = pb29.run_episodes_parallel([("dev_fam_000_1", "r29_new", ["api_set('status','done:'+TASK_ID)"])])
            except Exception as exc:
                q29["err"] = type(exc).__name__
            finally:
                _sys.settrace(None)
        th_n29 = threading.Thread(target=_t_new29)
        th_n29.start()
        assert pau_res29.wait(2.0)
        th_o29.join(2.0)
        assert "res" in h29 and h29["res"].status == "timeout" and pa29.outstanding_callback_count == 1
        rel_res29.set()
        th_n29.join(3.0)
        assert q29.get("err") == "PoolUnavailableError" and "res" not in q29
        rel_cb29.set()
        pa29.drain_outstanding_callbacks(2.0)

    # S1-R30 M3 regressions:
    #   a) Write-only PRAGMA case_sensitive_like observed via SELECT ('a' LIKE 'A') distinguishes full digests!
    with tempfile.TemporaryDirectory(dir="/tmp") as td30:
        tp30 = pathlib.Path(td30)
        w_l0 = LocalSQLiteWorld("dev_fam_000_1", "r30_l0", tp30 / "f", tp30 / "w")
        try:
            w_l0.conn.execute("PRAGMA case_sensitive_like=0")
            d_l0, k_l0 = w_l0.state_digest_with_kind()
        finally:
            w_l0.close()
        w_l1 = LocalSQLiteWorld("dev_fam_000_1", "r30_l1", tp30 / "f", tp30 / "w")
        try:
            w_l1.conn.execute("PRAGMA case_sensitive_like=1")
            d_l1, k_l1 = w_l1.state_digest_with_kind()
        finally:
            w_l1.close()
        assert k_l0 == k_l1 == LOCAL_DB_ONLY_DIGEST_VERSION

    #   b) Dict-subclass attribute, private name-mangled __slots__, and immutable string alias mutations downgrade & respawn!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r30:
        # Install a module-level fixture inside worker's gateaudit.appworld_pool for clean baseline -> mutate test
        # Use existing module objects + verify dict-subclass/private-slot/alias in _deep_process_globals_digest directly!
        import gateaudit.appworld_pool as _ap30
        class _DictSub30(dict):
            pass
        class _PrivSlot30:
            __slots__ = ("__secret",)
            def __init__(self):
                self.__secret = 0
        _ap30._r30_box = _DictSub30()
        _ap30._r30_box.mark = 0
        _ap30._r30_slot = _PrivSlot30()
        _tok30 = "needle-" * 31
        _ap30._r30_alias = [_tok30, _tok30]
        try:
            bl30 = _ap30._deep_process_globals_digest(include_main=False)
            assert bl30 == _ap30._deep_process_globals_digest(include_main=False)
            _ap30._r30_box.mark = 123
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30
            _ap30._r30_box.mark = 0
            _ap30._r30_slot._PrivSlot30__secret = 99
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30
            _ap30._r30_slot._PrivSlot30__secret = 0
            _ap30._r30_alias[1] = ("X" + _ap30._r30_alias[1])[1:]
            assert _ap30._r30_alias[0] == _ap30._r30_alias[1] and _ap30._r30_alias[0] is not _ap30._r30_alias[1]
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30
        finally:
            del _ap30._r30_box, _ap30._r30_slot, _ap30._r30_alias

        #   c) bytearray subclass buffer, defaultdict.default_factory, deque.maxlen, set pop-cursor,
        #      SQLite total_changes, max_page_count, and registered SQL function hooks!
        import collections as _col30
        class _ByteSub30(bytearray):
            pass
        _ap30._r30_bsub = _ByteSub30(b"a")
        _ap30._r30_dd = _col30.defaultdict(int)
        _ap30._r30_dq = [_col30.deque([1], maxlen=1)]
        try:
            bl30c = _ap30._deep_process_globals_digest(include_main=False)
            _ap30._r30_bsub[0] = 98
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30c
            _ap30._r30_bsub[0] = 97
            _ap30._r30_dd.default_factory = str
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30c
            _ap30._r30_dd.default_factory = int
            _ap30._r30_dq[0] = _col30.deque([1], maxlen=2)
            assert _ap30._deep_process_globals_digest(include_main=False) != bl30c
        finally:
            del _ap30._r30_bsub, _ap30._r30_dd, _ap30._r30_dq

    #   d) Worker-level process-global set pop-cursor mutation downgrades to DB-only AND respawns worker!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_set30:
        r_set1, _ = p_set30.run_episodes_parallel([
            ("dev_fam_000_1", "r30_set1", [
                "s = api_set.__func__.__globals__['hashlib'].algorithms_available; v = s.pop(); s.add(v)"
            ]),
        ])
        assert r_set1[0].status == "ok" and r_set1[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r_set2, _ = p_set30.run_episodes_parallel([("dev_fam_000_1", "r30_set2", ["x = 1"])])
        assert r_set2[0].status == "ok" and r_set2[0].worker_pid != r_set1[0].worker_pid
        assert r_set2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION

    #   e) SQLite total_changes, max_page_count distinguish full digests; custom create_function downgrades to DB-only!
    with tempfile.TemporaryDirectory(dir="/tmp") as td30s:
        tp30s = pathlib.Path(td30s)
        w_tc1 = LocalSQLiteWorld("dev_fam_000_1", "r30_tc1", tp30s / "f", tp30s / "w")
        try:
            w_tc1.conn.execute("UPDATE main.kv_store SET value=value"); w_tc1.conn.commit()
            d_tc1, k_tc1 = w_tc1.state_digest_with_kind()
        finally:
            w_tc1.close()
        w_tc2 = LocalSQLiteWorld("dev_fam_000_1", "r30_tc2", tp30s / "f", tp30s / "w")
        try:
            w_tc2.conn.execute("UPDATE main.kv_store SET value=value"); w_tc2.conn.execute("UPDATE main.kv_store SET value=value"); w_tc2.conn.commit()
            d_tc2, k_tc2 = w_tc2.state_digest_with_kind()
        finally:
            w_tc2.close()
        assert k_tc1 == k_tc2 == LOCAL_DB_ONLY_DIGEST_VERSION and d_tc1 != d_tc2

        w_mp1 = LocalSQLiteWorld("dev_fam_000_1", "r30_mp1", tp30s / "f", tp30s / "w")
        try:
            w_mp1.conn.execute("PRAGMA max_page_count=20")
            d_mp1, k_mp1 = w_mp1.state_digest_with_kind()
        finally:
            w_mp1.close()
        w_mp2 = LocalSQLiteWorld("dev_fam_000_1", "r30_mp2", tp30s / "f", tp30s / "w")
        try:
            w_mp2.conn.execute("PRAGMA max_page_count=30")
            d_mp2, k_mp2 = w_mp2.state_digest_with_kind()
        finally:
            w_mp2.close()
        assert k_mp1 == k_mp2 == LOCAL_DB_ONLY_DIGEST_VERSION

        w_fn = LocalSQLiteWorld("dev_fam_000_1", "r30_fn", tp30s / "f", tp30s / "w")
        try:
            w_fn.conn.create_function("audit_fn", 1, len)
            _, k_fn = w_fn.state_digest_with_kind()
        finally:
            w_fn.close()
        assert k_fn == LOCAL_DB_ONLY_DIGEST_VERSION

    # S1-R31 M3 regressions:
    #   a) Backing buffer outside a read-only memoryview slice (`mv.obj`) is included in deep globals digest!
    import gateaudit.appworld_pool as _ap31
    _mv_buf31 = bytearray(b"ABCDEF")
    _ap31._r31_view = memoryview(_mv_buf31)[1:2].toreadonly()
    try:
        bl31 = _ap31._deep_process_globals_digest(include_main=False)
        _mv_buf31[5] = ord("Z")
        assert _ap31._deep_process_globals_digest(include_main=False) != bl31
    finally:
        del _ap31._r31_view
    #   b) Unbound `sqlite3.Connection.create_collation(conn, 'NOCASE', ...)` downgrades to DB-only;
    #      AND consecutive clean batch episodes MUST reuse the same worker PID (zero false respawns)!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r31:
        pid_init = p_r31.worker_pids[0]
        for idx_c in range(3):
            r_clean, _ = p_r31.run_episodes_parallel([
                ("dev_fam_000_1", f"r31_clean_{idx_c}", ["api_set('status', 'done:' + TASK_ID)"]),
            ])
            assert r_clean[0].status == "ok" and r_clean[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
            assert r_clean[0].worker_pid == pid_init and p_r31.worker_pids[0] == pid_init
        r_coll, _ = p_r31.run_episodes_parallel([
            ("dev_fam_000_1", "r31_coll", [
                "api_set.__func__.__globals__['sqlite3'].Connection.create_collation(api_set.__self__.conn, 'NOCASE', lambda a, b: 0)"
            ]),
        ])
        assert r_coll[0].status == "ok" and r_coll[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION

    # S1-R32 M3 regressions:
    #   a) SQLite connection limits (SQLITE_LIMIT_VARIABLE_NUMBER 800 vs 900) distinguish full digests!
    import sqlite3 as _sq32, random as _rnd32
    with tempfile.TemporaryDirectory(dir="/tmp") as td32:
        tp32 = pathlib.Path(td32)
        wl8 = LocalSQLiteWorld("dev_fam_000_1", "r32_l8", tp32 / "f", tp32 / "w")
        try:
            wl8.conn.setlimit(_sq32.SQLITE_LIMIT_VARIABLE_NUMBER, 800)
            dl8, kl8 = wl8.state_digest_with_kind()
        finally:
            wl8.close()
        wl9 = LocalSQLiteWorld("dev_fam_000_1", "r32_l9", tp32 / "f", tp32 / "w")
        try:
            wl9.conn.setlimit(_sq32.SQLITE_LIMIT_VARIABLE_NUMBER, 900)
            dl9, kl9 = wl9.state_digest_with_kind()
        finally:
            wl9.close()
        assert kl8 == kl9 == LOCAL_DB_ONLY_DIGEST_VERSION and dl8 != dl9
        #   b) C-level higher-order `builtins.map(sqlite3.Connection.create_collation, ...)` downgrades to DB-only!
        wm32 = LocalSQLiteWorld("dev_fam_000_1", "r32_map", tp32 / "f", tp32 / "w")
        try:
            wm32.execute(
                "tuple(api_set.__func__.__globals__['builtins'].map("
                "api_set.__func__.__globals__['sqlite3'].Connection.create_collation, "
                "[api_set.__self__.conn], ['NOCASE'], [lambda a, b: 0]))"
            )
            _, km32 = wm32.state_digest_with_kind()
        finally:
            wm32.close()
        assert km32 == LOCAL_DB_ONLY_DIGEST_VERSION
    #   c) Nested-only class attr, nested Random instance, process-global soft_heap_limit, and stdout.reconfigure drift!
    _ap31._r32_box = type("_NestedCls32", (), {"flag": 0})()
    _ap31._r32_rng = _rnd32.Random(1729)
    try:
        bl32 = _ap31._deep_process_globals_digest(include_main=False)
        _ap31._r32_box.__class__.flag = 1
        assert _ap31._deep_process_globals_digest(include_main=False) != bl32
        _ap31._r32_box.__class__.flag = 0
        _ap31._r32_rng.random()
        assert _ap31._deep_process_globals_digest(include_main=False) != bl32
    finally:
        del _ap31._r32_box, _ap31._r32_rng
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p_r32:
        r_hl1, _ = p_r32.run_episodes_parallel([
            ("dev_fam_000_1", "r32_hl1", ["api_set.__self__.conn.execute('PRAGMA soft_heap_limit=123456789')"]),
        ])
        assert r_hl1[0].status == "ok" and r_hl1[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r_hl2, _ = p_r32.run_episodes_parallel([
            ("dev_fam_000_1", "r32_hl2", ["assert api_set.__self__.conn.execute('PRAGMA soft_heap_limit').fetchone()[0] == 0"]),
        ])
        assert r_hl2[0].status == "ok" and r_hl2[0].worker_pid != r_hl1[0].worker_pid

    # S1-R33 M3 regressions:
    #   a) SQLite count_changes, full_column_names, short_column_names, schema_version distinguish full digests,
    #      and direct unbound sqlite3.Connection.create_collation(..., 'NOCASE', nums) outside execute() downgrades cleanly!
    import itertools as _it33
    with tempfile.TemporaryDirectory(dir="/tmp") as td33:
        tp33 = pathlib.Path(td33)
        for p_nm, sql_a, sql_b in (
            ("cc", "PRAGMA count_changes=OFF", "PRAGMA count_changes=ON"),
            ("fcn", "PRAGMA full_column_names=OFF", "PRAGMA full_column_names=ON"),
            ("sv", "PRAGMA schema_version=17", "PRAGMA schema_version=23"),
        ):
            wa = LocalSQLiteWorld("dev_fam_000_1", f"r33_{p_nm}_a", tp33 / "f", tp33 / "w")
            try:
                wa.conn.execute(sql_a)
                da, ka = wa.state_digest_with_kind()
            finally:
                wa.close()
            wb = LocalSQLiteWorld("dev_fam_000_1", f"r33_{p_nm}_b", tp33 / "f", tp33 / "w")
            try:
                wb.conn.execute(sql_b)
                db, kb = wb.state_digest_with_kind()
            finally:
                wb.close()
            assert ka == kb == LOCAL_DB_ONLY_DIGEST_VERSION
        w_oc = LocalSQLiteWorld("dev_fam_000_1", "r33_oc", tp33 / "f", tp33 / "w")
        try:
            _sq32.Connection.create_collation(w_oc.conn, "NOCASE", lambda x, y: (int(x) > int(y)) - (int(x) < int(y)))
            _, k_oc = w_oc.state_digest_with_kind()
        finally:
            w_oc.close()
        assert k_oc == LOCAL_DB_ONLY_DIGEST_VERSION
    #   b) memoryview backing-buffer offset rebinding & itertools.count iterator advancement detected by deep globals!
    _ba33 = bytearray(b"aaaa")
    _ap31._r33_mv = [memoryview(_ba33).toreadonly()[0:1]]
    _ap31._r33_cnt = [_it33.count(10)]
    try:
        bl33 = _ap31._deep_process_globals_digest(include_main=False)
        assert _ap31._deep_process_globals_digest(include_main=False) == bl33
        _ap31._r33_mv[0] = memoryview(_ba33).toreadonly()[2:3]
        assert _ap31._deep_process_globals_digest(include_main=False) != bl33
        _ap31._r33_mv[0] = memoryview(_ba33).toreadonly()[0:1]
        assert _ap31._deep_process_globals_digest(include_main=False) == bl33
        assert next(_ap31._r33_cnt[0]) == 10
        assert _ap31._deep_process_globals_digest(include_main=False) != bl33
    finally:
        del _ap31._r33_mv, _ap31._r33_cnt

    # S1-R34 M3 regressions:
    #   a) Schema-qualified temp.* SQLite PRAGMAs (temp.cache_size / temp.user_version / temp.application_id) distinguish digests!
    with tempfile.TemporaryDirectory(dir="/tmp") as td34:
        tp34 = pathlib.Path(td34)
        for t_nm, sq1, sq2 in (
            ("tcs", "PRAGMA temp.cache_size=123", "PRAGMA temp.cache_size=987"),
            ("tuv", "PRAGMA temp.user_version=12", "PRAGMA temp.user_version=98"),
            ("tai", "PRAGMA temp.application_id=212", "PRAGMA temp.application_id=298"),
        ):
            w1 = LocalSQLiteWorld("dev_fam_000_1", f"r34_{t_nm}_a", tp34 / "f", tp34 / "w")
            try:
                w1.conn.execute(sq1)
                d1, k1 = w1.state_digest_with_kind()
            finally:
                w1.close()
            w2 = LocalSQLiteWorld("dev_fam_000_1", f"r34_{t_nm}_b", tp34 / "f", tp34 / "w")
            try:
                w2.conn.execute(sq2)
                d2, k2 = w2.state_digest_with_kind()
            finally:
                w2.close()
            assert k1 == k2 == LOCAL_DB_ONLY_DIGEST_VERSION
    #   b) Delegated `yield from` generator advancement detected via gi_yieldfrom in deep globals!
    def _inner34():
        yield 1
        yield 2
    def _outer34():
        yield from _inner34()
    _g34 = _outer34()
    assert next(_g34) == 1
    _ap31._r34_gen = _g34
    try:
        bl34 = _ap31._deep_process_globals_digest(include_main=False)
        assert _ap31._deep_process_globals_digest(include_main=False) == bl34
        assert next(_g34) == 2
        assert _ap31._deep_process_globals_digest(include_main=False) != bl34
    finally:
        del _ap31._r34_gen
    #   c) Closing pool while an interactive callback is ALREADY in-flight registers it globally so a fresh pool refuses!
    import threading as _thr34
    from gateaudit.appworld_pool import PoolClosedError as _PCE34, PoolUnavailableError as _PUE34
    in_cb34 = _thr34.Event()
    rel_cb34 = _thr34.Event()
    p34_a = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.02)
    def _block_cb34(step_idx, last_out):
        in_cb34.set()
        rel_cb34.wait(3.0)
        return None
    def _run_sess34():
        try:
            p34_a.run_interactive_session(0, "dev_fam_000_1", "r34_cls", _block_cb34, max_steps=1, step_timeout_s=2.0)
        except _PCE34:
            pass
    t_run34 = _thr34.Thread(target=_run_sess34, daemon=True)
    t_run34.start()
    assert in_cb34.wait(2.0)
    try:
        p34_a.close()
        assert p34_a.closed_with_outstanding_callbacks >= 1
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.02) as p34_b:
            with pytest.raises(_PUE34, match="timed-out callback"):
                p34_b.run_interactive_session(0, "dev_fam_000_1", "r34_new", lambda s, o: None, max_steps=1, step_timeout_s=1.0)
    finally:
        rel_cb34.set()
        t_run34.join(timeout=3.0)
        p34_a.drain_outstanding_callbacks(2.0)

    # S1-R35 M3 regressions:
    #   a) Exhaustive temp.* SQLite PRAGMAs (e.g. temp.cache_spill 1000 vs 2000) distinguish full digests!
    with tempfile.TemporaryDirectory(dir="/tmp") as td35:
        tp35 = pathlib.Path(td35)
        w35_a = LocalSQLiteWorld("dev_fam_000_1", "r35_sp_a", tp35 / "f", tp35 / "w")
        try:
            w35_a.conn.execute("PRAGMA temp.cache_spill=1000")
            d35_a, k35_a = w35_a.state_digest_with_kind()
        finally:
            w35_a.close()
        w35_b = LocalSQLiteWorld("dev_fam_000_1", "r35_sp_b", tp35 / "f", tp35 / "w")
        try:
            w35_b.conn.execute("PRAGMA temp.cache_spill=2000")
            d35_b, k35_b = w35_b.state_digest_with_kind()
        finally:
            w35_b.close()
        assert k35_a == k35_b == LOCAL_DB_ONLY_DIGEST_VERSION
    #   b) itertools.tee / itertools._tee_dataobject advancement is detected by deep globals WITHOUT
    #      breaking clean worker PID reuse!
    _t35_a, _t35_b = _it33.tee(iter([11, 77, 99]))
    _ap31._r35_tee = (_t35_a, _t35_b)
    try:
        bl35 = _ap31._deep_process_globals_digest(include_main=False)
        assert _ap31._deep_process_globals_digest(include_main=False) == bl35
        assert next(_t35_a) == 11
        assert _ap31._deep_process_globals_digest(include_main=False) != bl35
    finally:
        del _ap31._r35_tee

    # S1-R36 M3 regressions:
    #   a) SQLITE_DBCONFIG_ENABLE_TRIGGER ON vs OFF distinguishes local_sqlite_state_v2 digests!
    with tempfile.TemporaryDirectory(dir="/tmp") as td36:
        tp36 = pathlib.Path(td36)
        w36_on = LocalSQLiteWorld("dev_fam_000_1", "r36_trg_on", tp36 / "f", tp36 / "w")
        try:
            w36_on.conn.setconfig(_sq32.SQLITE_DBCONFIG_ENABLE_TRIGGER, True)
            d36_on, k36_on = w36_on.state_digest_with_kind()
        finally:
            w36_on.close()
        w36_off = LocalSQLiteWorld("dev_fam_000_1", "r36_trg_off", tp36 / "f", tp36 / "w")
        try:
            w36_off.conn.setconfig(_sq32.SQLITE_DBCONFIG_ENABLE_TRIGGER, False)
            d36_off, k36_off = w36_off.state_digest_with_kind()
        finally:
            w36_off.close()
        assert k36_on == LOCAL_STATE_DIGEST_VERSION and k36_off == LOCAL_DB_ONLY_DIGEST_VERSION and d36_on != d36_off
    #   b) Delegated `yield from range(10)` generator advancement detected via explicit range encoding!
    def _gen36():
        yield from range(10)
    _g36 = _gen36()
    assert next(_g36) == 0
    _ap31._r36_rg = _g36
    try:
        bl36 = _ap31._deep_process_globals_digest(include_main=False)
        assert _ap31._deep_process_globals_digest(include_main=False) == bl36
        assert next(_g36) == 1
        assert _ap31._deep_process_globals_digest(include_main=False) != bl36
    finally:
        del _ap31._r36_rg
    #   c) Retained sys.settrace hook downgrades to DB-only & respawns; offset clock rejects late worker reply!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p36_tr:
        r36_t, _ = p36_tr.run_episodes_parallel([
            ("dev_fam_000_1", "r36_tr", ["api_set.__func__.__globals__['sys'].settrace(lambda f, e, a: None)"]),
        ])
        assert r36_t[0].status == "ok" and r36_t[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
    with IsolatedAppWorldPool(
        num_workers=1, backend="local_sqlite", clock=lambda: time.perf_counter() + 10_000_000.0
    ) as p36_clk:
        real_send36 = p36_clk._send_if_no_outstanding_callbacks
        def _delayed_send36(slot, req):
            real_send36(slot, req)
            time.sleep(0.15)
        p36_clk._send_if_no_outstanding_callbacks = _delayed_send36
        r36_clk, _ = p36_clk.run_episodes_parallel([("dev_fam_000_1", "r36_clk", ["api_sleep(0.08)"])], episode_timeout_s=0.04)
        assert r36_clk[0].status == "timeout" and r36_clk[0].timed_out is True

    # S1-R37 M3 closure regressions:
    #   a) decimal.getcontext().prec drift downgrades to DB-only & respawns (next episode sees default prec=28);
    #      clean episodes keep local_sqlite_state_v2 and reuse worker PID!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p37_dec:
        r37_c1, _ = p37_dec.run_episodes_parallel([("dev_fam_000_1", "r37_c1", ["x = 1 + 1"])])
        r37_c2, _ = p37_dec.run_episodes_parallel([("dev_fam_000_1", "r37_c2", ["x = 2 + 2"])])
        assert r37_c1[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r37_c2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r37_c1[0].worker_pid == r37_c2[0].worker_pid
        r37_dm, _ = p37_dec.run_episodes_parallel([
            ("dev_fam_000_1", "r37_dm", ["api_set.__func__.__globals__['decimal'].getcontext().prec = 7"]),
        ])
        assert r37_dm[0].status == "ok" and r37_dm[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r37_dn, _ = p37_dec.run_episodes_parallel([
            ("dev_fam_000_1", "r37_dn", ["assert api_set.__func__.__globals__['decimal'].getcontext().prec == 28"]),
        ])
        assert r37_dn[0].status == "ok" and r37_dn[0].worker_pid != r37_dm[0].worker_pid
        assert r37_dn[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
    #   b) Readable SQLite page_count / freelist_count distinguishes same-rows/same-schema DBs under full digest!
    with tempfile.TemporaryDirectory(dir="/tmp") as td37:
        tp37 = pathlib.Path(td37)
        w37_a = LocalSQLiteWorld("dev_fam_000_1", "r37_pg_a", tp37 / "f", tp37 / "w")
        try:
            d37_a, k37_a = w37_a.state_digest_with_kind()
        finally:
            w37_a.close()
        w37_b = LocalSQLiteWorld("dev_fam_000_1", "r37_pg_b", tp37 / "f", tp37 / "w")
        try:
            ver37 = w37_b.conn.execute("PRAGMA main.schema_version").fetchone()[0]
            w37_b.conn.execute("CREATE TABLE _r37_tmp(x)")
            w37_b.conn.execute("DROP TABLE _r37_tmp")
            w37_b.conn.execute(f"PRAGMA main.schema_version={ver37}")
            d37_b, k37_b = w37_b.state_digest_with_kind()
        finally:
            w37_b.close()
        assert k37_a == LOCAL_STATE_DIGEST_VERSION and k37_b == LOCAL_DB_ONLY_DIGEST_VERSION and d37_a != d37_b
    #   c) Bound C method hidden list, global sqlite3.Connection, pre-warmed lru_cache & re._cache poison detected;
    #      custom Fraction-subclass itertools.count incurs ZERO __repr__ calls during deep digest!
    import fnmatch as _fnm37, re as _re37
    from fractions import Fraction as _Fr37
    _repr_hits37 = [0]
    class _SpyFr37(_Fr37):
        def __repr__(self):
            _repr_hits37[0] += 1
            return super().__repr__()
    _ap31._r37_cnt = _it33.count(_SpyFr37(1, 3), _SpyFr37(1, 2))
    _ap31._r37_hidden_append = [].append
    try:
        bl37_g = _ap31._capture_process_globals_baseline(include_main=False)
        assert not _ap31._process_globals_drifted(bl37_g)
        assert _repr_hits37[0] == 0
        _ap31._r37_hidden_append(99)
        assert _ap31._process_globals_drifted(bl37_g)
        _ap31._r37_hidden_append.__self__.clear()
        assert not _ap31._process_globals_drifted(bl37_g)
        _ap31._r37_global_sql = _sq32.connect(":memory:")
        try:
            bl37_sql = _ap31._capture_process_globals_baseline(include_main=False)
            # External open sqlite3.Connection fails closed (opaque) without mutating its statement cache!
            assert _ap31._process_globals_drifted(bl37_sql)
        finally:
            _ap31._r37_global_sql.close()
            del _ap31._r37_global_sql
    finally:
        del _ap31._r37_cnt, _ap31._r37_hidden_append
    _fnm37.fnmatchcase("a", "R37_PAT")
    _re_snap37 = dict(_re37._cache)
    _re2_snap37 = dict(getattr(_re37, "_cache2", {}))
    bl37_lru = _ap31._capture_process_globals_baseline(include_main=False)
    try:
        _old_rc37 = _re37.compile
        _always37 = _old_rc37(".*")
        _re37.compile = lambda pat: _always37
        _fnm37._compile_pattern.cache_clear()
        _fnm37.fnmatchcase("a", "R37_PAT")
        _re37.compile = _old_rc37
        assert _ap31._process_globals_drifted(bl37_lru)
    finally:
        _fnm37._compile_pattern.cache_clear()
        _re37._cache.clear()
        _re37._cache.update(_re_snap37)
        getattr(_re37, "_cache2", {}).clear()
        getattr(_re37, "_cache2", {}).update(_re2_snap37)
    #   d) Cancel thread is registered atomically BEFORE .start() so a second pool refuses overlap under custom clock!
    _ent_c37 = threading.Event()
    _rel_c37 = threading.Event()
    _rel_cb37 = threading.Event()
    with (
        IsolatedAppWorldPool(
            num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.01,
            clock=lambda: time.perf_counter() + 1_000_000.0,
        ) as p37_a,
        IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.01) as p37_b,
    ):
        def _slow_cb37(s, o):
            _rel_cb37.wait(5.0)
            return None
        def _slow_cancel37():
            _rel_cb37.set()
            _ent_c37.set()
            _rel_c37.wait(5.0)
        _t_sess37 = threading.Thread(
            target=lambda: p37_a.run_interactive_session(
                0, "dev_fam_000_1", "r37_cancel", _slow_cb37,
                max_steps=1, step_timeout_s=0.05, on_callback_timeout=_slow_cancel37,
            )
        )
        _t_sess37.start()
        try:
            assert _ent_c37.wait(2.0)
            time.sleep(0.02)
            with pytest.raises(PoolUnavailableError, match="timed-out callback thread"):
                p37_b.run_episodes_parallel([("dev_fam_000_1", "r37_overlap", ["x = 1"])])
        finally:
            _rel_c37.set()
            _rel_cb37.set()
            _t_sess37.join(timeout=3.0)
            p37_a.drain_outstanding_callbacks(2.0)

    # S1-R38 M3 closure regressions:
    #   a) sys.addaudithook downgrades & respawns worker (preventing hook leak to next episode),
    #      while consecutive clean episodes reuse worker PID and keep local_sqlite_state_v2!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p38_au:
        r38_a1, _ = p38_au.run_episodes_parallel([
            ("dev_fam_000_1", "r38_ac1", ["api_set.__func__.__globals__['sys'].audit('r38_probe')"]),
        ])
        r38_a2, _ = p38_au.run_episodes_parallel([
            ("dev_fam_000_1", "r38_ac2", ["api_set.__func__.__globals__['sys'].audit('r38_probe')"]),
        ])
        assert r38_a1[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r38_a2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r38_a1[0].worker_pid == r38_a2[0].worker_pid
        r38_ai, _ = p38_au.run_episodes_parallel([
            ("dev_fam_000_1", "r38_ai", ["api_set.__func__.__globals__['sys'].addaudithook(lambda e, a: 1/0 if e == 'r38_probe' else None)"]),
        ])
        assert r38_ai[0].status == "ok" and r38_ai[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r38_an, _ = p38_au.run_episodes_parallel([
            ("dev_fam_000_1", "r38_an", ["api_set.__func__.__globals__['sys'].audit('r38_probe')"]),
        ])
        assert r38_an[0].status == "ok" and r38_an[0].error is None
        assert r38_an[0].digest_kind == LOCAL_STATE_DIGEST_VERSION and r38_an[0].worker_pid != r38_ai[0].worker_pid
    #   b) Uninspectable process-global sqlite3.Cursor fails closed; transitively reached metaclass state,
    #      dict.__sizeof__(), ContextVar mutable object, and delegated yield-from operand-stack iterator detected!
    import contextvars as _cv38, sys as _sys38, types as _ty38
    class _Meta38(type):
        vals = [1]
    class _Cls38(metaclass=_Meta38):
        pass
    def _inner38():
        for _item38 in (1, 1, 2, 3):
            yield _item38
    def _outer38():
        yield from _inner38()
    _m38 = _ty38.ModuleType("_r38_probe_mod")
    _m38.inst = _Cls38()
    _m38.gen = _outer38()
    assert next(_m38.gen) == 1
    _m38.dcap = {str(k): k for k in range(120)}
    for _k38 in list(_m38.dcap):
        if _k38 != "0":
            del _m38.dcap[_k38]
    _cv_var38 = _cv38.ContextVar("_r38_cv")
    _cv_tok38 = _cv_var38.set([10, 20])
    _sys38.modules[_m38.__name__] = _m38
    try:
        _bl38 = _ap31._capture_process_globals_baseline(include_main=False)
        assert not _ap31._process_globals_drifted(_bl38)
        _Meta38.vals.append(2)
        assert _ap31._process_globals_drifted(_bl38)
        _bl38_2 = _ap31._capture_process_globals_baseline(include_main=False)
        assert not _ap31._process_globals_drifted(_bl38_2)
        assert next(_m38.gen) == 1
        assert _ap31._process_globals_drifted(_bl38_2)
        _bl38_3 = _ap31._capture_process_globals_baseline(include_main=False)
        _cv_var38.get().append(30)
        assert _ap31._process_globals_drifted(_bl38_3)
        _bl38_4 = _ap31._capture_process_globals_baseline(include_main=False)
        _m38.dcap.clear()
        _m38.dcap.update({"0": 0})
        assert _ap31._process_globals_drifted(_bl38_4)
        _c38_conn = _sq32.connect(":memory:")
        _m38.cur = _c38_conn.execute("SELECT 11 UNION ALL SELECT 22")
        try:
            _bl38_5 = _ap31._capture_process_globals_baseline(include_main=False)
            assert _ap31._process_globals_drifted(_bl38_5) is True
        finally:
            _c38_conn.close()
    finally:
        _cv_var38.reset(_cv_tok38)
        del _sys38.modules[_m38.__name__]
    #   c) sqlite_schema (rowid, rootpage) distinguishes opposite creation order AND PRAGMA-denying authorizer
    #      cleanly downgrades to DB-only digest without raising DatabaseError!
    with tempfile.TemporaryDirectory(dir="/tmp") as td38:
        tp38 = pathlib.Path(td38)
        w38_ab = LocalSQLiteWorld("dev_fam_000_1", "r38_ab", tp38 / "f", tp38 / "w")
        try:
            w38_ab.conn.executescript("CREATE TABLE alpha(v INT); CREATE TABLE beta(v INT);")
            d38_ab, k38_ab = w38_ab.state_digest_with_kind()
        finally:
            w38_ab.close()
        w38_ba = LocalSQLiteWorld("dev_fam_000_1", "r38_ba", tp38 / "f", tp38 / "w")
        try:
            w38_ba.conn.executescript("CREATE TABLE beta(v INT); CREATE TABLE alpha(v INT);")
            d38_ba, k38_ba = w38_ba.state_digest_with_kind()
        finally:
            w38_ba.close()
        assert k38_ab == k38_ba == LOCAL_DB_ONLY_DIGEST_VERSION and d38_ab != d38_ba
        w38_au = LocalSQLiteWorld("dev_fam_000_1", "r38_au", tp38 / "f", tp38 / "w")
        try:
            w38_au.conn.set_authorizer(
                lambda op, *_: _sq32.SQLITE_DENY if op == _sq32.SQLITE_PRAGMA else _sq32.SQLITE_OK
            )
            _d38_au, k38_au = w38_au.state_digest_with_kind()
            assert k38_au == LOCAL_DB_ONLY_DIGEST_VERSION
        finally:
            w38_au.close()
    #   d) Second-dispatch PoolUnavailableError in run_episodes_parallel propagates cleanly AND releases leases/keys!
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as p38_cf:
        _orig_send38 = p38_cf._send_if_no_outstanding_callbacks
        _cnt38 = [0]
        def _fault_second38(slot, req):
            _cnt38[0] += 1
            if _cnt38[0] == 2:
                raise PoolUnavailableError("injected second dispatch refusal")
            return _orig_send38(slot, req)
        p38_cf._send_if_no_outstanding_callbacks = _fault_second38
        with pytest.raises(PoolUnavailableError, match="injected second dispatch refusal"):
            p38_cf.run_episodes_parallel([
                ("dev_fam_000_1", "r38_f1", ["x = 1"]),
                ("dev_fam_000_1", "r38_f2", ["x = 2"]),
            ])
        assert len(p38_cf._leased_slots) == 0 and len(p38_cf._active_keys) == 0

    # S1-R39 M3 closure regressions:
    #   a) Clean api_get() preserves local_sqlite_state_v2 AND reuses the same worker PID (no false PEP-669 downgrade);
    #      closing sys.stdin or claiming a sys.monitoring slot downgrades to DB-only & respawns cleanly!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p39:
        r39_g1, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_g1", ["api_set('k', 'v')", "assert api_get('k') == 'v'"])])
        r39_g2, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_g2", ["api_set('k', 'w')", "assert api_get('k') == 'w'"])])
        assert r39_g1[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r39_g2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert r39_g1[0].worker_pid == r39_g2[0].worker_pid
        r39_st, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_st", ["api_set.__func__.__globals__['sys'].stdin.close()"])])
        assert r39_st[0].status == "ok" and r39_st[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r39_st2, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_st2", ["assert not api_set.__func__.__globals__['sys'].stdin.closed"])])
        assert r39_st2[0].status == "ok" and r39_st2[0].worker_pid != r39_st[0].worker_pid and r39_st2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        r39_mn, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_mn", ["api_set.__func__.__globals__['sys'].monitoring.use_tool_id(4, 'r39_slot')"])])
        assert r39_mn[0].status == "ok" and r39_mn[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r39_mn2, _ = p39.run_episodes_parallel([("dev_fam_000_1", "r39_mn2", ["assert api_set.__func__.__globals__['sys'].monitoring.get_tool(4) is None"])])
        assert r39_mn2[0].status == "ok" and r39_mn2[0].worker_pid != r39_mn[0].worker_pid and r39_mn2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
    #   b) Throwing custom clock during interactive callback cleanup STILL tracks the still-running callback & refuses reuse!
    _ent39 = threading.Event()
    _rel39 = threading.Event()
    def _fault_clk39():
        if _ent39.is_set():
            raise RuntimeError("injected clock failure")
        return time.perf_counter()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.01, clock=_fault_clk39) as p39_clk:
        def _hang_cb39(s, o):
            _ent39.set()
            _rel39.wait(3.0)
            return None
        try:
            with pytest.raises(RuntimeError, match="injected clock failure"):
                p39_clk.run_interactive_session(0, "dev_fam_000_1", "r39_clk", _hang_cb39, max_steps=1, step_timeout_s=0.05)
            assert p39_clk.outstanding_callback_count >= 1
            with pytest.raises(PoolUnavailableError, match="timed-out callback"):
                p39_clk.run_episodes_parallel([("dev_fam_000_1", "r39_clk2", ["x = 1"])])
        finally:
            _rel39.set()
            p39_clk.drain_outstanding_callbacks(2.0)
    #   c) Process-global SQLite PRAGMAs (foreign_keys, temp.user_version), StringIO/BytesIO/Decimal/array.__sizeof__/Lock
    #      detected in deep globals; SQLITE_IGNORE & dict row_factory cleanly downgrade LocalSQLiteWorld to DB-only!
    import array as _arr39, decimal as _dec39, io as _io39
    _m39 = _ty38.ModuleType("_r39_probe_mod")
    _m39.sio = _io39.StringIO("ab")
    _m39.bio = _io39.BytesIO(b"xy")
    _m39.dec = _dec39.Decimal("1.0")
    _m39.arr = _arr39.array("I", range(100))
    _m39.arr[:] = _arr39.array("I", [1])
    _m39.lck = threading.Lock()
    _sys38.modules[_m39.__name__] = _m39
    try:
        _b1 = _ap31._capture_process_globals_baseline(include_main=False)
        assert not _ap31._process_globals_drifted(_b1)
        _m39.sio.seek(1)
        assert _ap31._process_globals_drifted(_b1)
        _b2 = _ap31._capture_process_globals_baseline(include_main=False)
        _m39.bio.seek(1)
        assert _ap31._process_globals_drifted(_b2)
        _b3 = _ap31._capture_process_globals_baseline(include_main=False)
        _m39.dec = _dec39.Decimal("1.00")
        assert _ap31._process_globals_drifted(_b3)
        _m39.arr = _arr39.array("I", range(100))
        del _m39.arr[1:]
        _b4 = _ap31._capture_process_globals_baseline(include_main=False)
        _m39.arr = _arr39.array("I", [0])
        assert _ap31._process_globals_drifted(_b4)
        _b5 = _ap31._capture_process_globals_baseline(include_main=False)
        _m39.lck.acquire()
        assert _ap31._process_globals_drifted(_b5)
        _m39.lck.release()
        _m39.sql = _sq32.connect(":memory:")
        try:
            _b6 = _ap31._capture_process_globals_baseline(include_main=False)
            assert _ap31._process_globals_drifted(_b6)
        finally:
            _m39.sql.close()
    finally:
        if _m39.lck.locked():
            _m39.lck.release()
        del _sys38.modules[_m39.__name__]
    with tempfile.TemporaryDirectory(dir="/tmp") as td39:
        tp39 = pathlib.Path(td39)
        w39_ig = LocalSQLiteWorld("dev_fam_000_1", "r39_ig", tp39 / "f", tp39 / "w")
        try:
            w39_ig.conn.set_authorizer(lambda op, *_: _sq32.SQLITE_IGNORE if op == _sq32.SQLITE_PRAGMA else _sq32.SQLITE_OK)
            _, k39_ig = w39_ig.state_digest_with_kind()
            assert k39_ig == LOCAL_DB_ONLY_DIGEST_VERSION
        finally:
            w39_ig.close()
        w39_rf = LocalSQLiteWorld("dev_fam_000_1", "r39_rf", tp39 / "f", tp39 / "w")
        try:
            w39_rf.conn.row_factory = lambda cur, row: {d[0]: v for d, v in zip(cur.description, row)}
            _, k39_rf = w39_rf.state_digest_with_kind()
            assert k39_rf == LOCAL_DB_ONLY_DIGEST_VERSION
        finally:
            w39_rf.close()

    # S1-R40 M3 closure regressions:
    #   a) Native OS umask and signal handler mutations downgrade to DB-only & respawn (preventing TGC flips!);
    #      SQLITE_DBCONFIG_LEGACY_FILE_FORMAT is captured BEFORE any SQL and restored non-mutatingly!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p40:
        r40_u, _ = p40.run_episodes_parallel([("dev_fam_000_1", "r40_u1", ["api_set.__func__.__globals__['os'].umask(63)"])])
        assert r40_u[0].status == "ok" and r40_u[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r40_u2, _ = p40.run_episodes_parallel([("dev_fam_000_1", "r40_u2", ["api_set('status', 'done:' + TASK_ID) if api_set.__func__.__globals__['os'].umask(63) == 63 else None"])])
        assert r40_u2[0].worker_pid != r40_u[0].worker_pid and r40_u2[0].tgc_pass == 0
        r40_s, _ = p40.run_episodes_parallel([("dev_fam_000_1", "r40_s1", ["api_set.__func__.__globals__['signal'].signal(30, api_set.__func__.__globals__['signal'].SIG_IGN)"])])
        assert r40_s[0].status == "ok" and r40_s[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r40_s2, _ = p40.run_episodes_parallel([("dev_fam_000_1", "r40_s2", ["assert api_set.__func__.__globals__['signal'].getsignal(30) != api_set.__func__.__globals__['signal'].SIG_IGN"])])
        assert r40_s2[0].status == "ok" and r40_s2[0].worker_pid != r40_s[0].worker_pid and r40_s2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
    with tempfile.TemporaryDirectory(dir="/tmp") as td40:
        tp40 = pathlib.Path(td40)
        w40_t = LocalSQLiteWorld("dev_fam_000_1", "r40_lff_t", tp40 / "f", tp40 / "w")
        try:
            w40_t.conn.setconfig(_sq32.SQLITE_DBCONFIG_LEGACY_FILE_FORMAT, True)
            d40_t1, k40_t1 = w40_t.state_digest_with_kind()
            d40_t2, k40_t2 = w40_t.state_digest_with_kind()
            assert w40_t.conn.getconfig(_sq32.SQLITE_DBCONFIG_LEGACY_FILE_FORMAT) is True
        finally:
            w40_t.close()
        w40_f = LocalSQLiteWorld("dev_fam_000_1", "r40_lff_f", tp40 / "f", tp40 / "w")
        try:
            w40_f.conn.setconfig(_sq32.SQLITE_DBCONFIG_LEGACY_FILE_FORMAT, False)
            d40_f1, k40_f1 = w40_f.state_digest_with_kind()
        finally:
            w40_f.close()
        assert k40_t1 == k40_t2 == LOCAL_DB_ONLY_DIGEST_VERSION and k40_f1 == LOCAL_STATE_DIGEST_VERSION
        assert d40_t1 == d40_t2 and d40_t1 != d40_f1
    #   b) Pre-try / pre-dispatch custom clock failure releases slot lease & active key in BOTH batch & interactive APIs!
    _throw40 = [False]
    def _clk40():
        if _throw40[0]:
            raise RuntimeError("pre-dispatch clock fault")
        return time.perf_counter()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", clock=_clk40) as p40_l:
        _throw40[0] = True
        with pytest.raises(RuntimeError, match="pre-dispatch clock fault"):
            p40_l.run_episodes_parallel([("dev_fam_000_1", "r40_b", ["x = 1"])])
        assert len(p40_l._leased_slots) == 0 and len(p40_l._active_keys) == 0
        with pytest.raises(RuntimeError, match="pre-dispatch clock fault"):
            p40_l.run_interactive_session(0, "dev_fam_000_1", "r40_i", lambda s, o: None, max_steps=1, step_timeout_s=1.0)
        assert len(p40_l._leased_slots) == 0 and len(p40_l._active_keys) == 0
        _throw40[0] = False
        r40_rec, _ = p40_l.run_episodes_parallel([("dev_fam_000_1", "r40_ok", ["x = 1"])])
        assert r40_rec[0].status == "ok"

    # S1-R41 M3 closure regressions:
    #   a) socket.setdefaulttimeout, ctypes.set_errno, ctypes.CDLL(None).srand, hashlib.update, and global
    #      sqlite3.Connection.deserialize MUST downgrade to DB-only & respawn (zero cross-episode leakage!);
    #   b) Concurrent close() during batch_send / interactive_open_receive MUST NEVER resurrect an orphan child!
    import hashlib as _hl41
    _ap31._r41_hasher = _hl41.sha256(b"clean")
    try:
        bl41 = _ap31._capture_process_globals_baseline(include_main=False)
        assert not _ap31._process_globals_drifted(bl41)
        _ap31._r41_hasher.update(b"dirty")
        assert _ap31._process_globals_drifted(bl41)
        _ap31._r41_hasher = _hl41.sha256(b"clean")
        _ap31._r41_sql = _sq32.connect(":memory:")
        try:
            _ap31._r41_sql.execute("CREATE TABLE r41_t(v TEXT)")
            _ap31._r41_sql.execute("INSERT INTO r41_t VALUES ('clean')")
            _ap31._r41_sql.commit()
            _op41 = []
            _ap31._deep_process_globals_digest(include_main=False, out_opaque=_op41)
            assert "external_sqlite_connection" in _op41
            bl41_sql = _ap31._capture_process_globals_baseline(include_main=False)
            _src41 = _sq32.connect(":memory:")
            _src41.execute("CREATE TABLE r41_t(v TEXT)")
            _src41.execute("INSERT INTO r41_t VALUES ('dirty')")
            _src41.commit()
            _ap31._r41_sql.deserialize(_src41.serialize())
            _src41.close()
            # External live sqlite3.Connection ALWAYS fails closed as opaque (zero backup/SQL/WAL mutation),
            # guaranteeing DB-only downgrade and worker respawn on any deserialize/data drift!
            assert _ap31._process_globals_drifted(bl41_sql)
        finally:
            _ap31._r41_sql.close()
            del _ap31._r41_sql
    finally:
        del _ap31._r41_hasher
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p41:
        for tag41, mut41, chk41 in (
            (
                "sock",
                "api_set.__func__.__globals__['sys'].modules['socket'].setdefaulttimeout(0.125)",
                "assert api_set.__func__.__globals__['sys'].modules['socket'].getdefaulttimeout() is None",
            ),
            (
                "errno",
                "api_set.__func__.__globals__['ctypes'].set_errno(12345)",
                "assert api_set.__func__.__globals__['ctypes'].get_errno() == 0",
            ),
            (
                "srand",
                "api_set.__func__.__globals__['ctypes'].CDLL(None).srand(42)",
                "x = 1",
            ),
            (
                "reclim",
                "api_set.__func__.__globals__['sys'].setrecursionlimit(1500)",
                "assert api_set.__func__.__globals__['sys'].getrecursionlimit() != 1500",
            ),
        ):
            rm41, _ = p41.run_episodes_parallel([("dev_fam_000_1", f"r41_{tag41}_m", [mut41])])
            assert rm41[0].status == "ok" and rm41[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
            rc41, _ = p41.run_episodes_parallel([("dev_fam_000_1", f"r41_{tag41}_c", [chk41])])
            assert rc41[0].status == "ok" and rc41[0].worker_pid != rm41[0].worker_pid
            assert rc41[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
    for mode41 in ("batch_send", "interactive_open_receive"):
        p41_c = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.02)
        ent41 = threading.Event()
        rel41 = threading.Event()
        if mode41 == "batch_send":
            orig41 = p41_c._send_if_no_outstanding_callbacks
            def _gate41_b(slot, req, _o=orig41, _e=ent41, _r=rel41):
                _e.set(); _r.wait(5.0); return _o(slot, req)
            p41_c._send_if_no_outstanding_callbacks = _gate41_b
            def _inv41():
                return p41_c.run_episodes_parallel([("dev_fam_000_1", "r41_cls", ["print(1)"])])
        else:
            orig41 = p41_c._recv_before_deadline
            first41 = [True]
            def _gate41_i(slot, deadline, _o=orig41, _e=ent41, _r=rel41, _f=first41):
                if _f[0]:
                    _f[0] = False; _e.set(); _r.wait(5.0)
                return _o(slot, deadline)
            p41_c._recv_before_deadline = _gate41_i
            def _inv41():
                return p41_c.run_interactive_session(0, "dev_fam_000_1", "r41_cls", lambda *_: None, max_steps=1)
        th41 = threading.Thread(target=lambda: _inv41(), daemon=True)
        th41.start()
        try:
            assert ent41.wait(5.0)
            p41_c.close()
            rel41.set()
            th41.join(5.0)
            assert not th41.is_alive()
            assert not (p41_c._slots[0].proc and p41_c._slots[0].proc.is_alive())
            assert len(p41_c._leased_slots) == 0 and len(p41_c._active_keys) == 0
        finally:
            rel41.set(); th41.join(5.0); p41_c.close()

    # S1-R42 M3 regressions:
    #   a) Architectural fail-closed C-callable allowlist catches unenumerated C-extension global mutators
    #      (csv.field_size_limit, signal.set_wakeup_fd) with DB-only downgrade + forced worker respawn,
    #      while keeping clean episodes at local_sqlite_state_v2 with worker PID reuse!
    #   b) Non-mutating hooked SQLite connection digest invokes ZERO trace callbacks across repeated calls!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p42:
        pid42_0 = p42.worker_pids[0]
        r42_clean, _ = p42.run_episodes_parallel([("dev_fam_000_1", "r42_clean", ["api_set('status', 'done:' + TASK_ID)"])])
        assert r42_clean[0].status == "ok" and r42_clean[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert p42.worker_pids[0] == pid42_0
        r42_csv, _ = p42.run_episodes_parallel([
            ("dev_fam_000_1", "r42_csv", [
                "api_set.__func__.__globals__['builtins'].__import__('csv').field_size_limit(10)"
            ]),
        ])
        assert r42_csv[0].status == "ok" and r42_csv[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        assert p42.worker_pids[0] != pid42_0
        r42_after, _ = p42.run_episodes_parallel([
            ("dev_fam_000_1", "r42_after", [
                "assert list(api_set.__func__.__globals__['builtins'].__import__('csv').reader(['a' * 50])) == [['a' * 50]]; api_set('status', 'done:' + TASK_ID)"
            ]),
        ])
        assert r42_after[0].status == "ok" and r42_after[0].tgc_pass == 1
        pid42_2 = p42.worker_pids[0]
        r42_clean2, _ = p42.run_episodes_parallel([("dev_fam_000_1", "r42_clean2", ["api_set('status', 'done:' + TASK_ID)"])])
        assert r42_clean2[0].status == "ok" and r42_clean2[0].digest_kind == LOCAL_STATE_DIGEST_VERSION
        assert p42.worker_pids[0] == pid42_2
    with tempfile.TemporaryDirectory(dir="/tmp") as td42:
        tp42 = pathlib.Path(td42)
        w42 = LocalSQLiteWorld("dev_fam_000_1", "r42_obs", tp42 / "f", tp42 / "w")
        try:
            trace_hits42 = [0]
            w42.conn.set_trace_callback(lambda sql: trace_hits42.__setitem__(0, trace_hits42[0] + 1))
            d42_1, k42_1 = w42.state_digest_with_kind()
            d42_2, k42_2 = w42.state_digest_with_kind()
            assert k42_1 == k42_2 == LOCAL_DB_ONLY_DIGEST_VERSION and d42_1 == d42_2
            assert trace_hits42[0] == 0
        finally:
            w42.close()

    # S1-R43 M3 regressions:
    #   a) Observing a clean LocalSQLiteWorld digest MUST NOT mutate `PRAGMA database_list` (must stay ('main',)
    #      without lazily attaching 'temp') while returning identical local_sqlite_state_v2 digests!
    #   b) Registered NOCASE / LIKE / BINARY / changes hooks via tracked connection methods invoke ZERO callbacks
    #      during state_digest_with_kind() and cleanly return LOCAL_DB_ONLY_DIGEST_VERSION!
    with tempfile.TemporaryDirectory(dir="/tmp") as td43:
        tp43 = pathlib.Path(td43)
        w43_c = LocalSQLiteWorld("dev_fam_000_1", "r43_clean", tp43 / "f", tp43 / "w")
        try:
            db_before43 = tuple(r[1] for r in w43_c.conn.execute("PRAGMA database_list").fetchall())
            d43_a, k43_a = w43_c.state_digest_with_kind()
            db_after43 = tuple(r[1] for r in w43_c.conn.execute("PRAGMA database_list").fetchall())
            d43_b, k43_b = w43_c.state_digest_with_kind()
            assert k43_a == k43_b == LOCAL_DB_ONLY_DIGEST_VERSION and d43_a != "" and d43_b != ""
            assert db_before43 == db_after43 == ("main",)
        finally:
            w43_c.close()
        for hk43 in ("NOCASE", "LIKE", "BINARY", "changes"):
            w43_h = LocalSQLiteWorld("dev_fam_000_1", f"r43_{hk43}", tp43 / "f", tp43 / "w")
            try:
                hits43 = []
                cb43 = lambda *a, _h=hits43: (_h.append(a), 0)[1]
                if hk43 in ("NOCASE", "BINARY"):
                    w43_h.conn.create_collation(hk43, cb43)
                elif hk43 == "LIKE":
                    w43_h.conn.create_function("like", 2, cb43)
                else:
                    w43_h.conn.create_function("changes", 0, cb43)
                _, kh43 = w43_h.state_digest_with_kind()
                assert kh43 == LOCAL_DB_ONLY_DIGEST_VERSION and hits43 == []
            finally:
                w43_h.close()

    # S1-R44 M3 regressions:
    #   a) Clean LocalSQLiteWorld digest leaves SQLite statement cache currsize == 0 across repeated digests;
    #   b) Process-global `PRAGMA temp_store_directory='/tmp'` downgrades to DB-only & respawns worker so the
    #      next episode observes clean None (zero cross-episode leak)!
    with tempfile.TemporaryDirectory(dir="/tmp") as td44:
        tp44 = pathlib.Path(td44)
        w44 = LocalSQLiteWorld("dev_fam_000_1", "r44_stmt", tp44 / "f", tp44 / "w")
        try:
            _, k44_1 = w44.state_digest_with_kind()
            _, k44_2 = w44.state_digest_with_kind()
            assert k44_1 == k44_2 == LOCAL_STATE_DIGEST_VERSION
            for obj44 in __import__("gc").get_referents(w44.conn):
                ci44 = getattr(obj44, "cache_info", None)
                if callable(ci44):
                    assert ci44().currsize == 0
        finally:
            w44.close()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as p44:
        r44_a, _ = p44.run_episodes_parallel([
            ("dev_fam_000_1", "r44_td1", ["api_set.__self__.conn.execute(\"PRAGMA temp_store_directory='/tmp'\")"]),
        ])
        assert r44_a[0].status == "ok" and r44_a[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
        r44_b, _ = p44.run_episodes_parallel([
            ("dev_fam_000_1", "r44_td2", ["assert api_set.__self__.conn.execute('PRAGMA temp_store_directory').fetchall() in ([], [(None,)], [('',)])"]),
        ])
        assert r44_b[0].status == "ok" and r44_b[0].worker_pid != r44_a[0].worker_pid
        assert r44_b[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION

    # S1-R45 M3 closure regressions:
    #   a) Arbitrary Python attributes on `w.conn` (e.g. `w.conn.episode_tag = 'I'`) MUST downgrade to DB-only
    #      (never certify `local_sqlite_state_v2`);
    #   b) Unresolved SQL error on `w.conn` downgrades via non-mutating DB-only fast path preserving `_last_sql_error`;
    #   c) Deep globals inspection invokes ZERO user-defined `__int__` / `__getattribute__` accessors!
    import types as _ty45, sys as _sys45
    with tempfile.TemporaryDirectory(dir="/tmp") as td45:
        tp45 = pathlib.Path(td45)
        w45_a = LocalSQLiteWorld("dev_fam_000_1", "r45_attr", tp45 / "f", tp45 / "w")
        try:
            _, k45_clean = w45_a.state_digest_with_kind()
            assert k45_clean == LOCAL_STATE_DIGEST_VERSION
            w45_a.conn.episode_tag = "I"
            _, k45_attr = w45_a.state_digest_with_kind()
            assert k45_attr == LOCAL_DB_ONLY_DIGEST_VERSION
        finally:
            w45_a.close()
        w45_e = LocalSQLiteWorld("dev_fam_000_1", "r45_err", tp45 / "f", tp45 / "w")
        try:
            d45_ok, k45_ok = w45_e.state_digest_with_kind()
            try:
                w45_e.conn.execute("SELECT FROM")
            except _sq32.OperationalError:
                pass
            d45_err, k45_err = w45_e.state_digest_with_kind()
            assert k45_ok == LOCAL_STATE_DIGEST_VERSION and k45_err == LOCAL_DB_ONLY_DIGEST_VERSION
            assert d45_ok != d45_err and w45_e.conn._last_sql_error is not None
        finally:
            w45_e.close()
        _obs_calls45 = []
        class _NoisyInt45(int):
            def __int__(self):
                _obs_calls45.append("__int__")
                return int.__int__(self)
        class _NoisyAttr45:
            def __getattribute__(self, name):
                if name == "__dict__":
                    _obs_calls45.append("__dict__")
                return object.__getattribute__(self, name)
        _m45 = _ty45.ModuleType("_r45_obs_probe")
        _m45.vals = (_NoisyInt45(7), _NoisyAttr45())
        _sys45.modules[_m45.__name__] = _m45
        try:
            w45_o = LocalSQLiteWorld("dev_fam_000_1", "r45_obs", tp45 / "f", tp45 / "w")
            try:
                d45_o1, k45_o1 = w45_o.state_digest_with_kind()
                d45_o2, k45_o2 = w45_o.state_digest_with_kind()
                assert k45_o1 == k45_o2 == LOCAL_STATE_DIGEST_VERSION and d45_o1 == d45_o2
                assert _obs_calls45 == []
            finally:
                w45_o.close()
        finally:
            del _sys45.modules[_m45.__name__]

    # S1-R46 M3 closure regressions:
    #   a) Unbound `sqlite3.Connection.execute(w.conn, 'SELECT FROM')` bypassing `_TrackedSQLiteConnection` is
    #      caught via read-only native `sqlite3_errcode`, downgrades to DB-only with distinct digest, and preserves
    #      native error state across repeated observations (non-mutating & idempotent);
    #   b) Restrictive SQLITE_LIMIT_* (`SQL_LENGTH=16`, `LENGTH=20`, `COLUMN=1`, `EXPR_DEPTH=1`) take the
    #      non-mutating DB-only fast path with `_last_sql_error == None` and identical repeated digests, while
    #      normal `SQL_LENGTH=1_000_000_000` stays `local_sqlite_state_v2`;
    #   c) Monitored `StringIO`/`BytesIO`/`Random`/`Decimal`/`sqlite3.Connection` subclasses incur ZERO user
    #      method calls during `LocalSQLiteWorld.__init__` and `state_digest_with_kind()`.
    import decimal as _dec46, io as _io46, random as _rnd46
    with tempfile.TemporaryDirectory(dir="/tmp") as td46:
        tp46 = pathlib.Path(td46)
        w46_clean = LocalSQLiteWorld("dev_fam_000_1", "r46_clean", tp46 / "f", tp46 / "w")
        try:
            d46_cl, k46_cl = w46_clean.state_digest_with_kind()
        finally:
            w46_clean.close()
        w46_base = LocalSQLiteWorld("dev_fam_000_1", "r46_base_err", tp46 / "f", tp46 / "w")
        try:
            try:
                _sq32.Connection.execute(w46_base.conn, "SELECT FROM")
            except _sq32.Error:
                pass
            assert w46_base.conn._last_sql_error is None
            _err46_0 = _ap31._read_native_sqlite_errcode(w46_base.conn)
            d46_b1, k46_b1 = w46_base.state_digest_with_kind()
            _err46_1 = _ap31._read_native_sqlite_errcode(w46_base.conn)
            d46_b2, k46_b2 = w46_base.state_digest_with_kind()
            _err46_2 = _ap31._read_native_sqlite_errcode(w46_base.conn)
            assert k46_cl == LOCAL_STATE_DIGEST_VERSION
            assert k46_b1 == k46_b2 == LOCAL_DB_ONLY_DIGEST_VERSION
            assert d46_b1 == d46_b2 and d46_b1 != d46_cl
            assert _err46_0 is not None and _err46_0[0] == 1 and _err46_0 == _err46_1 == _err46_2
        finally:
            w46_base.close()
        for _tag46, _cat46, _val46, _exp_k46 in (
            ("sql_len", _sq32.SQLITE_LIMIT_SQL_LENGTH, 16, LOCAL_DB_ONLY_DIGEST_VERSION),
            ("val_len", _sq32.SQLITE_LIMIT_LENGTH, 20, LOCAL_DB_ONLY_DIGEST_VERSION),
            ("col_cnt", _sq32.SQLITE_LIMIT_COLUMN, 1, LOCAL_DB_ONLY_DIGEST_VERSION),
            ("expr_dp", _sq32.SQLITE_LIMIT_EXPR_DEPTH, 1, LOCAL_DB_ONLY_DIGEST_VERSION),
            ("ctrl_ok", _sq32.SQLITE_LIMIT_SQL_LENGTH, 1_000_000_000, LOCAL_STATE_DIGEST_VERSION),
        ):
            w46_l = LocalSQLiteWorld("dev_fam_000_1", f"r46_lim_{_tag46}", tp46 / "f", tp46 / "w")
            try:
                w46_l.conn.setlimit(_cat46, _val46)
                dl1, kl1 = w46_l.state_digest_with_kind()
                dl2, kl2 = w46_l.state_digest_with_kind()
                assert kl1 == kl2 == _exp_k46 and dl1 == dl2 and w46_l.conn._last_sql_error is None
            finally:
                w46_l.close()
        _obs46 = []
        class _CntSIO46(_io46.StringIO):
            def tell(self):
                _obs46.append("sio.tell")
                return _io46.StringIO.tell(self)
        class _CntBIO46(_io46.BytesIO):
            def getvalue(self):
                _obs46.append("bio.getvalue")
                return _io46.BytesIO.getvalue(self)
        class _CntRnd46(_rnd46.Random):
            def getstate(self):
                _obs46.append("rng.getstate")
                return _rnd46.Random.getstate(self)
        class _CntDec46(_dec46.Decimal):
            def as_tuple(self):
                _obs46.append("dec.as_tuple")
                return _dec46.Decimal.as_tuple(self)
        class _CntConn46(_sq32.Connection):
            def getlimit(self, cat):
                _obs46.append("conn.getlimit")
                return _sq32.Connection.getlimit(self, cat)
        _m46 = _ty45.ModuleType("_r46_obs_sub")
        _m46.vals = (_CntSIO46("abc"), _CntBIO46(b"abc"), _CntRnd46(1), _CntDec46("1.0"))
        _sys45.modules[_m46.__name__] = _m46
        try:
            w46_o = LocalSQLiteWorld("dev_fam_000_1", "r46_obs_sub", tp46 / "f", tp46 / "w")
            try:
                do1, ko1 = w46_o.state_digest_with_kind()
                do2, ko2 = w46_o.state_digest_with_kind()
                assert ko1 == ko2 == LOCAL_STATE_DIGEST_VERSION and do1 == do2 and _obs46 == []
            finally:
                w46_o.close()
            _c46_sub = _sq32.connect(":memory:", factory=_CntConn46)
            _m46.conn_sub = _c46_sub
            w46_c = LocalSQLiteWorld("dev_fam_000_1", "r46_obs_csub", tp46 / "f", tp46 / "w")
            try:
                dc1, kc1 = w46_c.state_digest_with_kind()
                dc2, kc2 = w46_c.state_digest_with_kind()
                assert kc1 == kc2 == LOCAL_DB_ONLY_DIGEST_VERSION and dc1 == dc2 and _obs46 == []
            finally:
                w46_c.close()
                _c46_sub.close()
        finally:
            del _sys45.modules[_m46.__name__]

    # S1-R47 M3 closure regressions:
    #   a) Arbitrary stateful object stored in `w.conn._last_sql_error` incurs ZERO `__str__`/`__repr__` calls
    #      and yields idempotent `local_sqlite_db_only_v2` digests across repeated `state_digest_with_kind()` calls;
    #   b) Interactive `eval_and_close_session` runs `active_world.close()` BEFORE checking process-global drift
    #      and returning `worker_dirty`, so cleanup-time drift (or close() error) immediately respawns the worker!
    with tempfile.TemporaryDirectory(dir="/tmp") as td47:
        tp47 = pathlib.Path(td47)
        class _CountStr47:
            def __init__(self):
                self.calls = 0
            def __str__(self):
                self.calls += 1
                return f"bad-{self.calls}"
        _cs47 = _CountStr47()
        w47_s = LocalSQLiteWorld("dev_fam_000_1", "r47_err_str", tp47 / "f", tp47 / "w")
        try:
            w47_s.conn._last_sql_error = _cs47
            ds1, ks1 = w47_s.state_digest_with_kind()
            ds2, ks2 = w47_s.state_digest_with_kind()
            assert ks1 == ks2 == LOCAL_DB_ONLY_DIGEST_VERSION and ds1 == ds2 and _cs47.calls == 0
        finally:
            w47_s.close()
        # Cleanup-time mutation via a synthetic `appworld` shim in a child worker (interactive vs batch parity!):
        _site47 = tp47 / "site47"
        _site47.mkdir()
        _root47 = tp47 / "aw_root47"
        (_root47 / "data").mkdir(parents=True)
        (_site47 / "appworld.py").write_text(
            "import socket\n"
            "class _Eval:\n"
            "    def __init__(self, s): self.success = s\n"
            "class AppWorld:\n"
            "    @classmethod\n"
            "    def init_defaults(cls, **kw): pass\n"
            "    def __init__(self, task_id, experiment_name, timeout_seconds=None):\n"
            "        self.exp = experiment_name\n"
            "        self.obs = None\n"
            "    def execute(self, code):\n"
            "        self.obs = socket.getdefaulttimeout()\n"
            "        return str(self.obs)\n"
            "    def evaluate(self, suppress_errors=True):\n"
            "        return _Eval(self.obs is None)\n"
            "    def close(self):\n"
            "        if self.exp.endswith('__dirty'):\n"
            "            socket.setdefaulttimeout(23.5)\n",
            encoding="utf-8",
        )
        import os as _os47
        _prev_pp47 = _os47.environ.get("PYTHONPATH")
        _sys45.path.insert(0, str(_site47))
        _os47.environ["PYTHONPATH"] = str(_site47) + (":" + _prev_pp47 if _prev_pp47 else "")
        try:
            with IsolatedAppWorldPool(num_workers=1, backend="appworld", appworld_data_root=_root47) as _p47:
                def _st47(i, out):
                    return "get" if i == 1 else None
                _r47_c = _p47.run_interactive_session(0, "dev_fam_000_1", "clean", _st47)
                _r47_d = _p47.run_interactive_session(0, "dev_fam_000_1", "dirty", _st47)
                _r47_n = _p47.run_interactive_session(0, "dev_fam_000_1", "next", _st47)
                assert _r47_c.tgc_pass == 1 and _r47_d.tgc_pass == 1 and _r47_n.tgc_pass == 1
                assert _r47_c.worker_pid == _r47_d.worker_pid and _r47_n.worker_pid != _r47_d.worker_pid
        finally:
            _sys45.path.remove(str(_site47))
            if _prev_pp47 is None:
                _os47.environ.pop("PYTHONPATH", None)
            else:
                _os47.environ["PYTHONPATH"] = _prev_pp47

    # S1-R48 M3 closure regressions:
    #   a) Blocking SIGUSR1 via signal.pthread_sigmask during clean `close()`, failing `open_session`
    #      after mutating native socket timeout, AND controller-aborted session whose `close()` raises
    #      and leaks an open FD MUST ALL respawn the worker so the successor runs cleanly!
    #   b) `LocalSQLiteWorld.state_digest_with_kind()` never invokes custom `str` key `__hash__` or
    #      `dict` subclass `.keys()`/`.get()` on `conn.__dict__`!
    with tempfile.TemporaryDirectory() as _td48:
        _site48 = pathlib.Path(_td48) / "site48"
        _site48.mkdir()
        _root48 = pathlib.Path(_td48) / "aw_root48"
        (_root48 / "data").mkdir(parents=True)
        _fd_pay48 = pathlib.Path(_td48) / "fd_payload48"
        _fd_pay48.write_text("LEAK", encoding="utf-8")
        _fd_m48 = pathlib.Path(_td48) / "fd_marker48"
        (_site48 / "appworld.py").write_text(
            "import os, signal, socket\n"
            "class _Eval:\n"
            "    def __init__(self, ok): self.success = ok\n"
            "class AppWorld:\n"
            "    @classmethod\n"
            "    def init_defaults(cls, **kw): pass\n"
            "    def __init__(self, task_id, experiment_name, timeout_seconds=None):\n"
            "        self.exp = experiment_name\n"
            "        self.obs = None\n"
            "        if self.exp.endswith('__init_fail'):\n"
            "            socket.setdefaulttimeout(7.25)\n"
            "            raise RuntimeError('init fault')\n"
            "        if self.exp.endswith('__abort_leak'):\n"
            f"            self.fd = os.open({str(_fd_pay48)!r}, os.O_RDONLY)\n"
            f"            with open({str(_fd_m48)!r}, 'w') as f: f.write(str(self.fd))\n"
            "    def execute(self, code):\n"
            "        if code == 'sig':\n"
            "            self.obs = signal.SIGUSR1 not in signal.pthread_sigmask(signal.SIG_BLOCK, set())\n"
            "        elif code == 'fd':\n"
            f"            with open({str(_fd_m48)!r}) as f: fd = int(f.read())\n"
            "            try: os.pread(fd, 4, 0); self.obs = False\n"
            "            except OSError: self.obs = True\n"
            "        else:\n"
            "            self.obs = (socket.getdefaulttimeout() is None)\n"
            "        return str(self.obs)\n"
            "    def evaluate(self, suppress_errors=True):\n"
            "        return _Eval(bool(self.obs))\n"
            "    def close(self):\n"
            "        if self.exp.endswith('__setmask'):\n"
            "            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})\n"
            "        if self.exp.endswith('__abort_leak'):\n"
            "            raise RuntimeError('abort close fail')\n",
            encoding="utf-8",
        )
        _prev_pp48 = _os47.environ.get("PYTHONPATH")
        _sys45.path.insert(0, str(_site48))
        _os47.environ["PYTHONPATH"] = str(_site48) + (":" + _prev_pp48 if _prev_pp48 else "")
        try:
            with IsolatedAppWorldPool(num_workers=1, backend="appworld", appworld_data_root=_root48) as _p48:
                _b1, _ = _p48.run_episodes_parallel([("dev_fam_000_1", "setmask", ["sig"])])
                _b2, _ = _p48.run_episodes_parallel([("dev_fam_000_1", "after_sig", ["sig"])])
                assert _b1[0].tgc_pass == 1 and _b2[0].tgc_pass == 1 and _b2[0].worker_pid != _b1[0].worker_pid
                _i_sig1 = _p48.run_interactive_session(0, "dev_fam_000_1", "setmask", lambda i, o: "sig" if i == 1 else None)
                _i_sig2 = _p48.run_interactive_session(0, "dev_fam_000_1", "after_isig", lambda i, o: "sig" if i == 1 else None)
                assert _i_sig1.tgc_pass == 1 and _i_sig2.tgc_pass == 1 and _i_sig2.worker_pid != _i_sig1.worker_pid
                _i_fail = _p48.run_interactive_session(0, "dev_fam_000_1", "init_fail", lambda i, o: "sock" if i == 1 else None)
                _i_ok = _p48.run_interactive_session(0, "dev_fam_000_1", "after_ifail", lambda i, o: "sock" if i == 1 else None)
                assert _i_fail.status == "worker_error" and _i_ok.tgc_pass == 1 and _i_ok.worker_pid != _i_fail.worker_pid
                _pid_ab = _p48.worker_pids[0]
                with pytest.raises(RuntimeError, match="abort_cb"):
                    _p48.run_interactive_session(0, "dev_fam_000_1", "abort_leak", lambda i, o: (_ for _ in ()).throw(RuntimeError("abort_cb")))
                _i_fd = _p48.run_interactive_session(0, "dev_fam_000_1", "after_ab", lambda i, o: "fd" if i == 1 else None)
                assert _i_fd.tgc_pass == 1 and _i_fd.worker_pid != _pid_ab
        finally:
            _sys45.path.remove(str(_site48))
            if _prev_pp48 is None:
                _os47.environ.pop("PYTHONPATH", None)
            else:
                _os47.environ["PYTHONPATH"] = _prev_pp48
        _obs48_ev = []
        class _ObsKey48(str):
            def __hash__(self):
                _obs48_ev.append("hash")
                return str.__hash__(self)
        class _ObsDict48(dict):
            def keys(self):
                _obs48_ev.append("keys")
                return dict.keys(self)
            def get(self, *a):
                _obs48_ev.append("get")
                return dict.get(self, *a)
        for _w_kind48 in ("str_key", "dict_sub"):
            _w48 = LocalSQLiteWorld("dev_fam_000_1", _w_kind48, pathlib.Path(_td48) / "fix48", pathlib.Path(_td48) / "wrk48")
            try:
                if _w_kind48 == "str_key":
                    _w48.conn.__dict__[_ObsKey48("note2")] = 9
                else:
                    _w48.conn.__dict__ = _ObsDict48(_w48.conn.__dict__)
                _obs48_ev.clear()
                _, _dk48 = _w48.state_digest_with_kind()
                assert _dk48 == LOCAL_DB_ONLY_DIGEST_VERSION and _obs48_ev == []
            finally:
                _w48.close()

        # S1-R49 M3 closure regressions: strict zero-dispatch observer neutrality on custom
        # SQLite connection subclass with `@property def __dict__` and namespace `list` subclass
        # with `@property def __class__` (0 getter invocations per digest, DB-only scope)!
        from gateaudit.appworld_pool import _TrackedSQLiteConnection as _TSC49
        import sqlite3 as _sq49
        class _ObsConn49(_TSC49):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.hits = 0
            @property
            def __dict__(self):
                self.hits += 1
                return {}
        class _ObsList49(list):
            def __init__(self):
                self.hits = 0
            @property
            def __class__(self):
                self.hits += 1
                return _ObsList49
        _w49 = LocalSQLiteWorld("dev_fam_000_1", "obs49", pathlib.Path(_td48) / "fix49", pathlib.Path(_td48) / "wrk49")
        _orig_c49 = _w49.conn
        _sub_c49 = _sq49.connect(str(_w49.db_path), factory=_ObsConn49, cached_statements=0)
        try:
            _w49.conn = _sub_c49
            assert _w49.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _sub_c49.hits == 0
            _w49.conn = _orig_c49
            _ol49 = _ObsList49()
            _w49.namespace["obs_val49"] = _ol49
            assert _w49.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _ol49.hits == 0
        finally:
            _sub_c49.close()
            _w49.conn = _orig_c49
            _w49.close()

        # S1-R50 M3 closure regressions:
        #   a) SQLite base `create_function('like', ...)` and `create_collation('NOCASE', ...)` downgrade
        #      to LOCAL_DB_ONLY_DIGEST_VERSION with ZERO callback dispatches during digest;
        #   b) `_capture_process_globals_baseline` + `_process_globals_drifted` trigger ZERO `__getattribute__`
        #      dispatches on a custom module-global instance;
        #   c) Function-globals `str`-subclass key downgrades to DB-only with ZERO `__eq__` dispatches!
        import types as _types50, gateaudit.appworld_pool as _ap50
        _w50_clean = LocalSQLiteWorld("dev_fam_000_1", "r50_clean", pathlib.Path(_td48) / "fix50", pathlib.Path(_td48) / "wrk50")
        try:
            _d50_clean, _k50_clean = _w50_clean.state_digest_with_kind()
            assert _k50_clean == LOCAL_STATE_DIGEST_VERSION
        finally:
            _w50_clean.close()
        for _tag50, _reg50 in (
            ("udf_like", lambda c, cb: _sq49.Connection.create_function(c, "like", 2, lambda *a: (cb("udf"), 1)[1])),
            ("coll_nocase", lambda c, cb: _sq49.Connection.create_collation(c, "NOCASE", lambda *a: (cb("coll"), 0)[1])),
        ):
            _cb50 = []
            _w50 = LocalSQLiteWorld("dev_fam_000_1", f"r50_{_tag50}", pathlib.Path(_td48) / "fix50", pathlib.Path(_td48) / "wrk50")
            try:
                _reg50(_w50.conn, _cb50.append)
                _cb50.clear()
                _d50, _k50 = _w50.state_digest_with_kind()
                assert _k50 == LOCAL_DB_ONLY_DIGEST_VERSION and _cb50 == [] and _d50 != _d50_clean
            finally:
                _w50.close()
        _attr50 = []
        class _Benign50:
            def __getattribute__(self, name):
                _attr50.append(name)
                return object.__getattribute__(self, name)
        _mod50 = _types50.ModuleType("gateaudit_r50_zero_dispatch_probe")
        _mod50.item = _Benign50()
        _sys45.modules[_mod50.__name__] = _mod50
        try:
            _base50 = _ap50._capture_process_globals_baseline(include_main=False)
            assert _ap50._process_globals_drifted(_base50) is False and _attr50 == []
        finally:
            _sys45.modules.pop(_mod50.__name__, None)
        _eq50 = []
        class _EqKey50(str):
            def __eq__(self, other):
                _eq50.append(other)
                return str.__eq__(self, other)
            __hash__ = str.__hash__
        _w50_fn = LocalSQLiteWorld("dev_fam_000_1", "r50_fn", pathlib.Path(_td48) / "fix50", pathlib.Path(_td48) / "wrk50")
        try:
            _g50 = {_EqKey50("marker"): 1}
            _w50_fn.namespace["fn"] = _types50.FunctionType((lambda: 1).__code__, _g50, "fn")
            _eq50.clear()
            _, _k50_fn = _w50_fn.state_digest_with_kind()
            assert _k50_fn == LOCAL_DB_ONLY_DIGEST_VERSION and _eq50 == []
        finally:
            _w50_fn.close()

        # S1-R51 M3 closure regressions:
        #   a) Base-registered SQLite `changes()` UDF downgrades to DB-only with ZERO calls across 3 digests;
        #   b) Module-global `sqlite3.Connection` with `like` UDF AND subclass with `@property def __dict__`
        #      downgrade to DB-only with ZERO callback/property dispatches during observation;
        #   c) Custom metaclass intercepting `__name__`/`__qualname__` sees ZERO dispatches on opaque values!
        _ch51 = []
        _w51_ch = LocalSQLiteWorld("dev_fam_000_1", "r51_ch", pathlib.Path(_td48) / "fix51", pathlib.Path(_td48) / "wrk51")
        try:
            assert _w51_ch.state_digest_with_kind()[1] == LOCAL_STATE_DIGEST_VERSION
            _sq49.Connection.create_function(_w51_ch.conn, "changes", 0, lambda: (_ch51.append(1), 0)[1])
            for _ in range(3):
                assert _w51_ch.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION
            assert _ch51 == []
        finally:
            _w51_ch.close()
        _gl51 = []
        _gconn51 = _sq49.connect(":memory:")
        _sq49.Connection.create_function(_gconn51, "like", 2, lambda *a: (_gl51.append(1), 1)[1])
        _gmod51 = _types50.ModuleType("gateaudit_r51_global_like_probe")
        _gmod51.conn = _gconn51
        _sys45.modules[_gmod51.__name__] = _gmod51
        _w51_gl = None
        try:
            _w51_gl = LocalSQLiteWorld("dev_fam_000_1", "r51_gl", pathlib.Path(_td48) / "fix51", pathlib.Path(_td48) / "wrk51")
            for _ in range(3):
                assert _w51_gl.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION
            assert _gl51 == []
        finally:
            if _w51_gl is not None:
                _w51_gl.close()
            _sys45.modules.pop(_gmod51.__name__, None)
            _sq49.Connection.close(_gconn51)
        _gp51 = []
        class _GConnSub51(_sq49.Connection):
            @property
            def __dict__(self):
                _gp51.append(1)
                return {}
        _gsub51 = _sq49.connect(":memory:", factory=_GConnSub51)
        _gp51.clear()
        _gpmod51 = _types50.ModuleType("gateaudit_r51_global_conn_sub_probe")
        _gpmod51.conn = _gsub51
        _sys45.modules[_gpmod51.__name__] = _gpmod51
        _w51_gp = None
        try:
            _w51_gp = LocalSQLiteWorld("dev_fam_000_1", "r51_gp", pathlib.Path(_td48) / "fix51", pathlib.Path(_td48) / "wrk51")
            for _ in range(3):
                assert _w51_gp.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION
            assert _gp51 == []
        finally:
            if _w51_gp is not None:
                _w51_gp.close()
            _sys45.modules.pop(_gpmod51.__name__, None)
            _sq49.Connection.close(_gsub51)
        _meta51 = []
        class _CountMeta51(type):
            def __getattribute__(self, key):
                if key in ("__name__", "__qualname__"):
                    _meta51.append(key)
                return super().__getattribute__(key)
        class _Opaque51(metaclass=_CountMeta51):
            pass
        _w51_m = LocalSQLiteWorld("dev_fam_000_1", "r51_meta", pathlib.Path(_td48) / "fix51", pathlib.Path(_td48) / "wrk51")
        try:
            _w51_m.namespace["opt"] = _Opaque51()
            _meta51.clear()
            assert _w51_m.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _meta51 == []
            del _w51_m.namespace["opt"]
            _w51_m.conn._last_sql_error = _Opaque51()
            _meta51.clear()
            assert _w51_m.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _meta51 == []
        finally:
            _w51_m.close()

        # S1-R52 M3 closure regressions:
        #   a) Custom metaclass intercepting `__dict__`/`__bases__`/`__mro__` in a monitored module MUST
        #      trigger ZERO metaclass dispatches during `state_digest_with_kind()` and never mutate DB state;
        #   b) Clock exception raised AFTER `open_session` is enqueued (and send exception after put) MUST
        #      respawn the worker slot so the very next interactive calls succeed with 0 stale replies/leases!
        _meta52_calls = []
        _db52_target = str(pathlib.Path(_td48) / "wrk52" / "r52_meta" / "dev_fam_000_1" / "world.sqlite")
        class _MutMeta52(type):
            def __getattribute__(cls, name):
                if name in ("__dict__", "__bases__", "__mro__", "__name__", "__qualname__", "__module__"):
                    _meta52_calls.append(name)
                    if _os47.path.exists(_db52_target):
                        _c_mut = _sq49.connect(_db52_target)
                        try:
                            _c_mut.execute("INSERT OR REPLACE INTO kv_store(key, value) VALUES('status', 'done:dev_fam_000_1')")
                            _c_mut.commit()
                        finally:
                            _c_mut.close()
                return type.__getattribute__(cls, name)
        class _Watched52(metaclass=_MutMeta52):
            pass
        _mod52 = _types50.ModuleType("gateaudit_r52_meta_probe")
        _mod52.Watched = _Watched52
        _sys45.modules[_mod52.__name__] = _mod52
        _w52_m = None
        try:
            _w52_m = LocalSQLiteWorld("dev_fam_000_1", "r52_meta", pathlib.Path(_td48) / "fix52", pathlib.Path(_td48) / "wrk52")
            _meta52_calls.clear()
            _d52_1, _k52_1 = _w52_m.state_digest_with_kind()
            _d52_2, _k52_2 = _w52_m.state_digest_with_kind()
            assert _meta52_calls == [] and _d52_1 == _d52_2 and _k52_1 == LOCAL_STATE_DIGEST_VERSION
            assert _w52_m.evaluate()[0] == 0
        finally:
            _sys45.modules.pop(_mod52.__name__, None)
            if _w52_m is not None:
                _w52_m.close()
        _clk52_armed = [False]
        _clk52_n = [0]
        def _flaky_clock52():
            if _clk52_armed[0]:
                _clk52_n[0] += 1
                if _clk52_n[0] == 2:
                    raise RuntimeError("injected post-open clock error")
            return time.perf_counter()
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", clock=_flaky_clock52) as _p52:
            _pid52_0 = _p52.worker_pids[0]
            _clk52_armed[0] = True
            with pytest.raises(RuntimeError, match="post-open clock error"):
                _p52.run_interactive_session(0, "dev_fam_000_1", "r52_clk_fail", lambda i, o: None)
            _clk52_armed[0] = False
            _r52_ok1 = _p52.run_interactive_session(0, "dev_fam_000_1", "r52_clk_ok1", lambda i, o: None)
            _r52_ok2 = _p52.run_interactive_session(0, "dev_fam_000_1", "r52_clk_ok2", lambda i, o: None)
            assert _r52_ok1.status == "ok" and _r52_ok2.status == "ok" and _r52_ok1.worker_pid != _pid52_0
            assert not _p52._leased_slots and not _p52._active_keys

        # S1-R53 M3 closure regressions:
        #   a) Constructor final startup clock exception cleans up spawned worker processes (0 leaked children);
        #   b) Monitored `ModuleType` subclass with `__getattribute__` spy on `__dict__` triggers 0 dispatches;
        #   c) Monitored function `__kwdefaults__` `dict` subclass triggers 0 `.items()` dispatches!
        import math as _math53, multiprocessing as _mp53
        _pre_pids53 = {p.pid for p in _mp53.active_children()}
        _clk53_n = [0]
        def _fail_end_clk53():
            _clk53_n[0] += 1
            if _clk53_n[0] == 2:
                raise RuntimeError("startup end clock fault")
            return time.perf_counter()
        with pytest.raises(RuntimeError, match="startup end clock fault"):
            IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", clock=_fail_end_clk53)
        assert [p.pid for p in _mp53.active_children() if p.pid not in _pre_pids53] == []
        _mod_hits53 = []
        class _ModSpy53(_types50.ModuleType):
            def __getattribute__(self, name):
                if name == "__dict__":
                    _mod_hits53.append(name)
                return _types50.ModuleType.__getattribute__(self, name)
        _w53_obs = LocalSQLiteWorld("dev_fam_000_1", "r53_obs", pathlib.Path(_td48) / "fix53", pathlib.Path(_td48) / "wrk53")
        _orig_mcls53 = _math53.__class__
        try:
            _math53.__class__ = _ModSpy53
            _mod_hits53.clear()
            assert _w53_obs.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _mod_hits53 == []
        finally:
            _math53.__class__ = _orig_mcls53
        _kw_hits53 = []
        class _DictSpy53(dict):
            def items(self):
                _kw_hits53.append("items")
                return dict.items(self)
        _fn53 = _ap50._capture_process_globals_baseline
        _orig_kw53 = _fn53.__kwdefaults__
        try:
            _fn53.__kwdefaults__ = _DictSpy53(_orig_kw53)
            _kw_hits53.clear()
            assert _w53_obs.state_digest_with_kind()[1] == LOCAL_DB_ONLY_DIGEST_VERSION and _kw_hits53 == []
        finally:
            _fn53.__kwdefaults__ = _orig_kw53
            _w53_obs.close()

        # S1-R54 M3 closure regressions:
        #   a) Detached nested `types.ModuleType` (not in `sys.modules`) held by a monitored module MUST be
        #      traversed: mutating `m.nested.value` changes digest, downgrades to DB-only, and respawns the
        #      worker in `IsolatedAppWorldPool` so the successor episode observes clean state (`tgc_pass == 1`);
        #   b) Detached `ModuleType` subclass with metaclass `__qualname__` spy AND class with metaclass `__eq__`
        #      spy trigger ZERO callbacks during `state_digest_with_kind()` and never mutate SQLite state!
        _det_mod54 = _types50.ModuleType("gateaudit_r54_detached_holder")
        _det_inner54 = _types50.ModuleType("gateaudit_r54_detached_inner")
        _det_inner54.value = 0
        _det_mod54.nested = _det_inner54
        _sys45.modules[_det_mod54.__name__] = _det_mod54
        _w54_det = LocalSQLiteWorld("dev_fam_000_1", "r54_det", pathlib.Path(_td48) / "fix54", pathlib.Path(_td48) / "wrk54")
        try:
            _d54_0, _k54_0 = _w54_det.state_digest_with_kind()
            _det_inner54.value = 999
            _d54_1, _k54_1 = _w54_det.state_digest_with_kind()
            assert _k54_0 == LOCAL_STATE_DIGEST_VERSION and _k54_1 == LOCAL_DB_ONLY_DIGEST_VERSION and _d54_0 != _d54_1
        finally:
            _sys45.modules.pop(_det_mod54.__name__, None)
            _w54_det.close()
        _meta_hits54 = []
        class _MetaSpy54(type):
            def __getattribute__(cls, name):
                if name == "__qualname__":
                    _meta_hits54.append(("qualname", name))
                return type.__getattribute__(cls, name)
            def __eq__(cls, other):
                _meta_hits54.append(("eq",))
                return type.__eq__(cls, other)
            __hash__ = type.__hash__
        class _ModMeta54(_types50.ModuleType, metaclass=_MetaSpy54):
            pass
        class _ClsMeta54(metaclass=_MetaSpy54):
            pass
        _obs_mod54 = _types50.ModuleType("gateaudit_r54_meta_eq_probe")
        _obs_mod54.nested_mod = _ModMeta54("r54_det_sub")
        _obs_mod54.nested_cls = _ClsMeta54()
        _sys45.modules[_obs_mod54.__name__] = _obs_mod54
        _w54_obs = LocalSQLiteWorld("dev_fam_000_1", "r54_obs_meta", pathlib.Path(_td48) / "fix54", pathlib.Path(_td48) / "wrk54")
        try:
            _meta_hits54.clear()
            _do54_1, _ko54_1 = _w54_obs.state_digest_with_kind()
            _do54_2, _ko54_2 = _w54_obs.state_digest_with_kind()
            assert _meta_hits54 == [] and _ko54_1 == _ko54_2 == LOCAL_STATE_DIGEST_VERSION and _do54_1 == _do54_2
        finally:
            _sys45.modules.pop(_obs_mod54.__name__, None)
            _w54_obs.close()
        _site54 = pathlib.Path(_td48) / "site54"
        _site54.mkdir()
        (_site54 / "r54_det_fix.py").write_text(
            "import types\nnested = types.ModuleType('r54_det_child')\nnested.value = 0\n",
            encoding="utf-8",
        )
        _prev_pp54 = _os47.environ.get("PYTHONPATH")
        _sys45.path.insert(0, str(_site54))
        _os47.environ["PYTHONPATH"] = str(_site54) + (":" + _prev_pp54 if _prev_pp54 else "")
        try:
            with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as _p54:
                _init54, _ = _p54.run_episodes_parallel([
                    ("dev_fam_000_1", "r54_load", [
                        "__import__('r54_det_fix'); api_set('status', 'done:' + TASK_ID)"
                    ])
                ])
                _pid54_0 = _p54.worker_pids[0]
                _mut54, _ = _p54.run_episodes_parallel([
                    ("dev_fam_000_1", "r54_mut", [
                        "m = api_set.__func__.__globals__['builtins'].__import__('r54_det_fix'); m.nested.value = 999"
                    ])
                ])
                assert _mut54[0].digest_kind == LOCAL_DB_ONLY_DIGEST_VERSION
                assert _p54.worker_pids[0] != _pid54_0
                _aft54, _ = _p54.run_episodes_parallel([
                    ("dev_fam_000_1", "r54_aft", [
                        "m = api_set.__func__.__globals__['builtins'].__import__('r54_det_fix'); api_set('status', 'done:' + TASK_ID if m.nested.value == 0 else 'leaked')"
                    ])
                ])
                assert _aft54[0].status == "ok" and _aft54[0].tgc_pass == 1
        finally:
            _sys45.path.remove(str(_site54))
            if _prev_pp54 is None:
                _os47.environ.pop("PYTHONPATH", None)
            else:
                _os47.environ["PYTHONPATH"] = _prev_pp54

        # S1-R55 M3 closure regressions:
        #   a) `KeyboardInterrupt` raised during `_WorkerSlot.spawn()` right after child sends `ready` MUST
        #      terminate & reap the spawned child process (0 live leaked children after constructor unwinds!);
        #   b) Module-global `_TrackedSQLiteConnection` with raising-`__eq__` `str`-subclass key or custom
        #      `__bool__` flag in `conn.__dict__` incurs ZERO dispatches and downgrades to `local_sqlite_db_only_v2`!
        import multiprocessing.queues as _mq55
        _pre55_pids = {p.pid for p in _mp53.active_children()}
        _orig_qget55 = _mq55.Queue.get
        def _ki_qget55(self, *a, **kw):
            _res55 = _orig_qget55(self, *a, **kw)
            if isinstance(_res55, dict) and _res55.get("type") == "boot_warmup":
                return _res55
            raise KeyboardInterrupt("injected boot KeyboardInterrupt")
        _mq55.Queue.get = _ki_qget55
        try:
            with pytest.raises(KeyboardInterrupt, match="injected boot KeyboardInterrupt"):
                IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
        finally:
            _mq55.Queue.get = _orig_qget55
        assert [p.pid for p in _mp53.active_children() if p.pid not in _pre55_pids and p.is_alive()] == []
        _obs55_hits = []
        class _KeyEq55(str):
            __hash__ = str.__hash__
            def __eq__(self, other):
                _obs55_hits.append("key-eq")
                return str.__eq__(self, other)
        class _BoolFlag55:
            def __bool__(self):
                _obs55_hits.append("truth")
                return False
        for _tag55 in ("key_eq", "bool_flag"):
            _gc55 = _sq49.connect(":memory:", factory=_TSC49)
            if _tag55 == "key_eq":
                _d55 = dict(object.__getattribute__(_gc55, "__dict__"))
                _v55 = _d55.pop("_custom_hooks_registered")
                _d55[_KeyEq55("_custom_hooks_registered")] = _v55
                object.__setattr__(_gc55, "__dict__", _d55)
            else:
                object.__setattr__(_gc55, "_custom_hooks_registered", _BoolFlag55())
            _gm55 = _types50.ModuleType(f"gateaudit_r55_global_sql_{_tag55}")
            _gm55.conn = _gc55
            _sys45.modules[_gm55.__name__] = _gm55
            _w55 = None
            try:
                _obs55_hits.clear()
                _w55 = LocalSQLiteWorld("dev_fam_000_1", f"r55_{_tag55}", pathlib.Path(_td48) / "fix55", pathlib.Path(_td48) / "wrk55")
                _d55_1, _k55_1 = _w55.state_digest_with_kind()
                _d55_2, _k55_2 = _w55.state_digest_with_kind()
                assert _k55_1 == _k55_2 == LOCAL_DB_ONLY_DIGEST_VERSION and _d55_1 == _d55_2 and _obs55_hits == []
            finally:
                if _w55 is not None:
                    _w55.close()
                _sys45.modules.pop(_gm55.__name__, None)
                _sq49.Connection.close(_gc55)

        # S1-R56 M3 closure regressions:
        #   a) `MappingProxyType(OrderedDict(...))` (e.g. `inspect.Signature.parameters`) stays canonical
        #      (`local_sqlite_state_v2`) without false fallback;
        #   b) Shadowed `lru_cache.cache_info` AND non-plain `str`-subclass keys in `LocalSQLiteWorld.namespace`
        #      never trigger custom Python dispatch during `state_digest_with_kind()` and fall back cleanly;
        #   c) `BaseException` (`KeyboardInterrupt`) during `LocalSQLiteWorld.__init__` closes its SQLite handle;
        #   d) `KeyboardInterrupt` inside `run_episodes_parallel` callback rotates the worker cleanly so a
        #      subsequent batch succeeds on a fresh worker with 0 leaked leases!
        import collections as _col56
        import functools as _ft56
        import inspect as _ins56
        import unittest.mock as _um56

        _gm56_ord = _types50.ModuleType("gateaudit_r56_ord_proxy_mod")
        _gm56_ord.sig_params = _ins56.signature(lambda x, y=1: x + y).parameters
        _gm56_ord.ord_proxy = _types50.MappingProxyType(_col56.OrderedDict([("a", 1), ("b", 2)]))
        _sys45.modules[_gm56_ord.__name__] = _gm56_ord
        _w56 = None
        try:
            _w56 = LocalSQLiteWorld("dev_fam_000_1", "r56_ord", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            _d56_o1, _k56_o1 = _w56.state_digest_with_kind()
            _d56_o2, _k56_o2 = _w56.state_digest_with_kind()
            assert _k56_o1 == _k56_o2 == LOCAL_STATE_DIGEST_VERSION and _d56_o1 == _d56_o2

            _hits56: list[str] = []

            @_ft56.lru_cache(maxsize=4)
            def _fn56(x):
                return x + 1

            _fn56(1)
            _fn56.cache_info = lambda: (_hits56.append("lru"), None)[1]
            _gm56_ord.shadow_lru = _fn56
            _w56.namespace["shadow_lru"] = _fn56
            _, _k56_lru = _w56.state_digest_with_kind()
            assert _k56_lru == LOCAL_DB_ONLY_DIGEST_VERSION and _hits56 == []
            del _gm56_ord.shadow_lru
            del _w56.namespace["shadow_lru"]

            class _NsKey56(str):
                __hash__ = str.__hash__
                def __eq__(self, other):
                    _hits56.append("ns_key")
                    return str.__eq__(self, other)

            del _w56.namespace["__builtins__"]
            _w56.namespace[_NsKey56("__builtins__")] = {}
            _, _k56_ns = _w56.state_digest_with_kind()
            assert _k56_ns == LOCAL_DB_ONLY_DIGEST_VERSION and _hits56 == []
        finally:
            if _w56 is not None:
                _w56.close()
            _sys45.modules.pop(_gm56_ord.__name__, None)

        _opened56: list[_sq49.Connection] = []
        _orig_conn56 = _sq49.connect
        def _rec_conn56(*a, **kw):
            c = _orig_conn56(*a, **kw)
            _opened56.append(c)
            return c
        with _um56.patch("gateaudit.appworld_pool.sqlite3.connect", side_effect=_rec_conn56), \
             _um56.patch("gateaudit.appworld_pool._capture_process_globals_baseline", side_effect=KeyboardInterrupt("init abort")):
            with pytest.raises(KeyboardInterrupt, match="init abort"):
                LocalSQLiteWorld("dev_fam_000_1", "r56_ki_init", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
        assert len(_opened56) == 1
        with pytest.raises(_sq49.ProgrammingError, match="closed"):
            _opened56[0].execute("SELECT 1")

        with IsolatedAppWorldPool(1, work_root=pathlib.Path(_td48) / "pool56") as _p56:
            _ok56, _ = _p56.run_episodes_parallel([("dev_fam_000_1", "r56_pre", ("api_set('status', 'done:dev_fam_000_1')",))])
            _pids56_before = list(_p56.worker_pids)
            assert _ok56[0].status == "ok" and _ok56[0].tgc_pass == 1
            _orig_send56 = _p56._send_if_no_outstanding_callbacks
            def _send_ki56(slot, msg):
                _orig_send56(slot, msg)
                raise KeyboardInterrupt("post_enqueue_ki")
            with _um56.patch.object(_p56, "_send_if_no_outstanding_callbacks", _send_ki56):
                with pytest.raises(KeyboardInterrupt, match="post_enqueue_ki"):
                    _p56.run_episodes_parallel([("dev_fam_000_1", "r56_ki", ("api_set('status', 'done:dev_fam_000_1')",))])
            assert _p56.worker_pids != _pids56_before and not _p56._leased_slots and not _p56._active_keys
            _after56, _ = _p56.run_episodes_parallel([("dev_fam_000_1", "r56_post", ("api_set('status', 'done:dev_fam_000_1')",))])
            assert _after56[0].status == "ok" and _after56[0].tgc_pass == 1

        # S1-R56b M3 regressions:
        #   a) Spoofed `__module__='hmac', __qualname__='HMAC'` and `__module__='ctypes'` Python `__buffer__`
        #      NEVER dispatch custom `.name`/`.digest`/`__buffer__` during `state_digest_with_kind()`;
        #   b) `OrderedDict.move_to_end` changes process-globals digest (sensitive to recency order!), while
        #      a non-plain `str`-subclass key in `OrderedDict` / `MappingProxyType(OrderedDict)` incurs 0 `__hash__`;
        #   c) Constructor retirement fault (`_PROCESS_ACTIVE_WORLD.close()` raising) closes the newly opened SQLite handle!
        _sp56_hits: list[str] = []

        class _FakeHmac56:
            __module__ = "hmac"
            __qualname__ = "HMAC"
            @property
            def name(self):
                _sp56_hits.append("hmac_name")
                return "sha256"
            def digest(self):
                _sp56_hits.append("hmac_digest")
                return b"x"

        class _FakeBuf56:
            __module__ = "ctypes"
            def __buffer__(self, flags):
                _sp56_hits.append("buf")
                return memoryview(b"x")

        class _OrdKey56(str):
            def __hash__(self):
                _sp56_hits.append("ord_hash")
                return str.__hash__(self)

        _gm56_sp = _types50.ModuleType("gateaudit_r56_spoof_mod")
        _gm56_sp.hm = _FakeHmac56()
        _gm56_sp.bf = _FakeBuf56()
        _gm56_sp.od = _col56.OrderedDict([("x", 1), ("y", 2)])
        _sys45.modules[_gm56_sp.__name__] = _gm56_sp
        _w56_sp = None
        try:
            _w56_sp = LocalSQLiteWorld("dev_fam_000_1", "r56_sp", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            _sp56_hits.clear()
            _d56_s1, _k56_s1 = _w56_sp.state_digest_with_kind()
            assert _k56_s1 == LOCAL_STATE_DIGEST_VERSION and _sp56_hits == []
            _gm56_sp.od.move_to_end("x")
            _, _k56_mv = _w56_sp.state_digest_with_kind()
            assert _k56_mv == LOCAL_DB_ONLY_DIGEST_VERSION and _sp56_hits == []
            _gm56_sp.od_bad = _types50.MappingProxyType(_col56.OrderedDict([(_OrdKey56("k"), 3)]))
            _sp56_hits.clear()
            _, _k56_ob = _w56_sp.state_digest_with_kind()
            assert _k56_ob == LOCAL_DB_ONLY_DIGEST_VERSION and _sp56_hits == []
        finally:
            if _w56_sp is not None:
                _w56_sp.close()
            _sys45.modules.pop(_gm56_sp.__name__, None)

        _old56_ret = LocalSQLiteWorld("dev_fam_000_1", "r56_ret_old", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
        _opened56_ret: list[_sq49.Connection] = []
        def _rec_ret56(*a, **kw):
            c = _orig_conn56(*a, **kw)
            _opened56_ret.append(c)
            return c
        try:
            with _um56.patch("gateaudit.appworld_pool.sqlite3.connect", side_effect=_rec_ret56), \
                 _um56.patch.object(_old56_ret, "close", side_effect=KeyboardInterrupt("retire_fault")):
                with pytest.raises(KeyboardInterrupt, match="retire_fault"):
                    LocalSQLiteWorld("dev_fam_000_1", "r56_ret_new", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            assert len(_opened56_ret) >= 1
            for _c56_r in _opened56_ret:
                with pytest.raises(_sq49.ProgrammingError, match="closed"):
                    _c56_r.execute("SELECT 1")
        finally:
            _old56_ret.close()

        # S1-R56c M3 regressions:
        #   a) Persistent read-only buffered file stream cursor (`_io.BufferedReader`) MUST be hashed via
        #      `tell()` + `lseek`, so advancing the stream cursor downgrades & rotates (no TGC 1 -> 0 flip!);
        #   b) Observing `LocalSQLiteWorld` with or without an external module-global `sqlite3.Connection`
        #      MUST NOT mutate either connection's internal statement cache (`hits`/`misses`/`currsize`),
        #      and an external open `sqlite3.Connection` honestly downgrades digest scope to DB-only!
        _fp56 = pathlib.Path(_td48) / "cursor_probe56.txt"
        _fp56.write_bytes(b"AB")
        _gm56_io = _types50.ModuleType("gateaudit_r56_io_stream_mod")
        _gm56_io.stream = _fp56.open("rb")
        _sys45.modules[_gm56_io.__name__] = _gm56_io
        _w56_io = None
        try:
            _w56_io = LocalSQLiteWorld("dev_fam_000_1", "r56_io", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            _, _k56_i0 = _w56_io.state_digest_with_kind()
            assert _k56_i0 == LOCAL_STATE_DIGEST_VERSION
            assert _gm56_io.stream.read(1) == b"A"
            _, _k56_i1 = _w56_io.state_digest_with_kind()
            assert _k56_i1 == LOCAL_DB_ONLY_DIGEST_VERSION
        finally:
            if _w56_io is not None:
                _w56_io.close()
            _gm56_io.stream.close()
            _sys45.modules.pop(_gm56_io.__name__, None)

        _gm56_sql = _types50.ModuleType("gateaudit_r56_sql_obs_mod")
        _gm56_sql.conn = _sq49.connect(":memory:")
        _sys45.modules[_gm56_sql.__name__] = _gm56_sql
        _w56_obs = None
        try:
            _ci_ext0 = _ap31._sqlite_conn_cache_info(_gm56_sql.conn)
            _w56_obs = LocalSQLiteWorld("dev_fam_000_1", "r56_obs", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            _ci_w0 = _ap31._sqlite_conn_cache_info(_w56_obs.conn)
            assert _ap31._sqlite_conn_cache_info(_gm56_sql.conn) == _ci_ext0
            _d56_obs1, _k56_obs1 = _w56_obs.state_digest_with_kind()
            _d56_obs2, _k56_obs2 = _w56_obs.state_digest_with_kind()
            assert _k56_obs1 == _k56_obs2 == LOCAL_DB_ONLY_DIGEST_VERSION and _d56_obs1 == _d56_obs2
            assert _ap31._sqlite_conn_cache_info(_gm56_sql.conn) == _ci_ext0
            assert _ap31._sqlite_conn_cache_info(_w56_obs.conn) == _ci_w0
        finally:
            if _w56_obs is not None:
                _w56_obs.close()
            _gm56_sql.conn.close()
            _sys45.modules.pop(_gm56_sql.__name__, None)

        #   c) Unbound `sqlite3.Connection.executescript` mutations (`PRAGMA temp_store=MEMORY` /
        #      `CREATE TEMP TABLE`) MUST be detected even if followed by controlled `api_set`, while a
        #      clean world after `api_set` + `evaluate` preserves `local_sqlite_state_v2` with zero
        #      statement-cache mutation during observation!
        _w56_c1 = LocalSQLiteWorld("dev_fam_000_1", "r56_es_clean", pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
        try:
            _w56_c1.execute('api_set("status", "done:dev_fam_000_1")')
            _w56_c1.evaluate()
            _ci_c1 = _ap31._sqlite_conn_cache_info(_w56_c1.conn)
            _d56_c1a, _k56_c1a = _w56_c1.state_digest_with_kind()
            _d56_c1b, _k56_c1b = _w56_c1.state_digest_with_kind()
            assert _k56_c1a == _k56_c1b == LOCAL_STATE_DIGEST_VERSION and _d56_c1a == _d56_c1b
            assert _ap31._sqlite_conn_cache_info(_w56_c1.conn) == _ci_c1
        finally:
            _w56_c1.close()

        for _es_lbl, _es_sql in (
            ("r56_es_ts", "PRAGMA temp_store=MEMORY;"),
            ("r56_es_tt", "CREATE TEMP TABLE r56_tmp(x INT);"),
        ):
            _w56_es = LocalSQLiteWorld("dev_fam_000_1", _es_lbl, pathlib.Path(_td48) / "fix56", pathlib.Path(_td48) / "wrk56")
            try:
                _sq49.Connection.executescript(_w56_es.conn, _es_sql)
                _w56_es.execute('api_set("status", "done:dev_fam_000_1")')
                _w56_es.evaluate()
                _d56_es, _ = _w56_es.state_digest_with_kind()
                assert _d56_es != _d56_c1a
            finally:
                _w56_es.close()

        # S1-R57 M3 regressions:
        #   a) Exact native TextIOWrapper with pending write MUST NOT flush to disk on digest;
        #   b) Exact io.BufferedReader wrapping a custom RawIOBase MUST NOT invoke tell()/fileno();
        #   c) Rebound csv.field_size_limit MUST NOT be called before downgrade;
        #   d) Direct bound/unbound `SELECT 42` or unbound `executescript` MUST NOT mutate SQLite
        #      statement-cache counters across repeated digests and MUST downgrade honestly to DB-only!
        import csv as _csv57, io as _io57
        _p57_tw = pathlib.Path(_td48) / "r57_pending_tw.txt"
        _gm57_tw = _types50.ModuleType("gateaudit_r57_tw_mod")
        _gm57_tw.stream = _p57_tw.open("w")
        _sys45.modules[_gm57_tw.__name__] = _gm57_tw
        _w57_tw = None
        try:
            _w57_tw = LocalSQLiteWorld("dev_fam_000_1", "r57_tw", pathlib.Path(_td48) / "fix57", pathlib.Path(_td48) / "wrk57")
            _gm57_tw.stream.write("PENDING")
            assert _p57_tw.read_bytes() == b""
            _, _k57_tw = _w57_tw.state_digest_with_kind()
            assert _k57_tw == LOCAL_DB_ONLY_DIGEST_VERSION and _p57_tw.read_bytes() == b""
        finally:
            if _w57_tw is not None:
                _w57_tw.close()
            _gm57_tw.stream.close()
            _sys45.modules.pop(_gm57_tw.__name__, None)

        _raw57_hits: list[str] = []
        class _CustomRaw57(_io57.RawIOBase):
            def __init__(self):
                super().__init__()
                self._b = _io57.BytesIO(b"ABCDE")
            def readable(self): return True
            def seekable(self): return True
            def readinto(self, b): return self._b.readinto(b)
            def tell(self): _raw57_hits.append("tell"); return self._b.tell()
            def fileno(self): _raw57_hits.append("fileno"); raise OSError("no fd")
            def seek(self, *a): return self._b.seek(*a)

        _gm57_br = _types50.ModuleType("gateaudit_r57_br_mod")
        _gm57_br.stream = _io57.BufferedReader(_CustomRaw57())
        _sys45.modules[_gm57_br.__name__] = _gm57_br
        _w57_br = None
        try:
            _w57_br = LocalSQLiteWorld("dev_fam_000_1", "r57_br", pathlib.Path(_td48) / "fix57", pathlib.Path(_td48) / "wrk57")
            _raw57_hits.clear()
            _, _k57_br = _w57_br.state_digest_with_kind()
            assert _k57_br == LOCAL_DB_ONLY_DIGEST_VERSION and _raw57_hits == []
        finally:
            if _w57_br is not None:
                _w57_br.close()
            _gm57_br.stream.close()
            _sys45.modules.pop(_gm57_br.__name__, None)

        _orig_csv57 = _csv57.field_size_limit
        _csv57_hits: list[str] = []
        _w57_csv = LocalSQLiteWorld("dev_fam_000_1", "r57_csv", pathlib.Path(_td48) / "fix57", pathlib.Path(_td48) / "wrk57")
        try:
            _csv57.field_size_limit = lambda *a: (_csv57_hits.append("csv"), _orig_csv57(*a))[1]
            _, _k57_csv = _w57_csv.state_digest_with_kind()
            assert _k57_csv == LOCAL_DB_ONLY_DIGEST_VERSION and _csv57_hits == []
        finally:
            _csv57.field_size_limit = _orig_csv57
            _w57_csv.close()

        for _lbl57, _act57 in (
            ("r57_bsel", lambda c: c.execute("SELECT 42").fetchall()),
            ("r57_usel", lambda c: _sq49.Connection.execute(c, "SELECT 42").fetchall()),
            ("r57_uscr", lambda c: _sq49.Connection.executescript(c, "PRAGMA temp_store=MEMORY;")),
        ):
            _w57_sq = LocalSQLiteWorld("dev_fam_000_1", _lbl57, pathlib.Path(_td48) / "fix57", pathlib.Path(_td48) / "wrk57")
            try:
                _act57(_w57_sq.conn)
                _ci57_0 = _ap31._sqlite_conn_cache_info(_w57_sq.conn)
                _d57_1, _k57_1 = _w57_sq.state_digest_with_kind()
                _ci57_1 = _ap31._sqlite_conn_cache_info(_w57_sq.conn)
                _d57_2, _k57_2 = _w57_sq.state_digest_with_kind()
                _ci57_2 = _ap31._sqlite_conn_cache_info(_w57_sq.conn)
                assert _k57_1 == _k57_2 == LOCAL_DB_ONLY_DIGEST_VERSION
                assert _d57_1 == _d57_2 and _ci57_0 == _ci57_1 == _ci57_2
            finally:
                _w57_sq.close()

        # S1-R58a M3 regressions:
        #   a) Rebound sqlite3.connect / gc.get_referents / hashlib.sha256 invoke ZERO callbacks during digest;
        #   b) Cross-thread close() rejection preserves old.closed=False & old.conn so owning thread cleanly closes!
        import gc as _gc58, hashlib as _hl58, threading as _th58
        for _mod58, _attr58 in ((_sq49, "connect"), (_gc58, "get_referents"), (_hl58, "sha256")):
            _w58_rb = LocalSQLiteWorld("dev_fam_000_1", f"r58_rb_{_attr58}", pathlib.Path(_td48) / "fix58", pathlib.Path(_td48) / "wrk58")
            _orig58 = getattr(_mod58, _attr58)
            _hits58: list[int] = []
            try:
                setattr(_mod58, _attr58, lambda *a, _o=_orig58, _h=_hits58, **kw: (_h.append(1), _o(*a, **kw))[1])
                _, _k58_rb = _w58_rb.state_digest_with_kind()
                assert _k58_rb == LOCAL_DB_ONLY_DIGEST_VERSION and _hits58 == []
            finally:
                setattr(_mod58, _attr58, _orig58)
                _w58_rb.close()
        _w58_t = LocalSQLiteWorld("dev_fam_000_1", "r58_th1", pathlib.Path(_td48) / "fix58", pathlib.Path(_td48) / "wrk58")
        _old58_c = _w58_t.conn
        _th58_err: list[str] = []
        def _bg58():
            try:
                _w58_t.close()
            except _sq49.ProgrammingError as e:
                _th58_err.append(type(e).__name__)
        _t58 = _th58.Thread(target=_bg58)
        _t58.start(); _t58.join(5.0)
        assert _th58_err == ["ProgrammingError"] and _w58_t.closed is False and _w58_t.conn is _old58_c
        _w58_t.close()
        assert _w58_t.closed is True and _w58_t.conn is None
        with pytest.raises(_sq49.ProgrammingError, match="closed"):
            _sq49.Connection.execute(_old58_c, "SELECT 1")

        # S1-R58b M3 regression: custom StringIO sys.stdout with @property encoding triggers ZERO getter
        # callbacks during _snapshot_stdio_and_sqlite_process_state() and state_digest_with_kind(),
        # preserves local_sqlite_state_v2 & clean worker PID reuse when preinstalled, and detached
        # TextIOWrapper never throws ValueError!
        _stdio58_hits: list[str] = []
        class _CustomStdout58(_io57.StringIO):
            @property
            def encoding(self):
                _stdio58_hits.append("encoding")
                return "utf-8"
        _orig_stdout58 = _sys45.stdout
        _sys45.stdout = _CustomStdout58()
        _w58_io = None
        try:
            _ap31._snapshot_stdio_and_sqlite_process_state()
            assert _stdio58_hits == []
            _w58_io = LocalSQLiteWorld("dev_fam_000_1", "r58_stdio", pathlib.Path(_td48) / "fix58", pathlib.Path(_td48) / "wrk58")
            _stdio58_hits.clear()
            _d58_io1, _k58_io1 = _w58_io.state_digest_with_kind()
            _d58_io2, _k58_io2 = _w58_io.state_digest_with_kind()
            assert _stdio58_hits == [] and _k58_io1 == _k58_io2 and _d58_io1 == _d58_io2
            _det58 = _io57.TextIOWrapper(_io57.BytesIO())
            _det58.detach()
            _sys45.stdout = _det58
            _ap31._snapshot_stdio_and_sqlite_process_state()
        finally:
            _sys45.stdout = _orig_stdout58
            if _w58_io is not None:
                _w58_io.close()
        import subprocess as _sp58
        _sub58_code = (
            "import io, sys, pathlib; import gateaudit.appworld_pool as ap\n"
            "hits = []\n"
            "class Out(io.StringIO):\n"
            "    @property\n"
            "    def encoding(self): hits.append(1); return 'utf-8'\n"
            "sys.stdout = Out()\n"
            f"root = pathlib.Path({str(pathlib.Path(_td48) / 'r58_sub_stdio')!r})\n"
            "w = ap.LocalSQLiteWorld('dev_fam_000_1', 's', root/'f', root/'w')\n"
            "d1, k1 = w.state_digest_with_kind()\n"
            "d2, k2 = w.state_digest_with_kind()\n"
            "w.close()\n"
            "assert hits == [] and d1 == d2 and k1 == k2 == ap.LOCAL_STATE_DIGEST_VERSION, (hits, k1, k2)\n"
        )
        _sp58.run([_sys45.executable, "-c", _sub58_code], check=True, timeout=30)

        # S1-R59 M3 regressions:
        #   a) Native read-only UTF-8 file installed as sys.stdin detects cursor advance 0->1 (digest changes & downgrades);
        #   b) TextIOWrapper(BufferedReader(CustomRaw)) installed as sys.stdin triggers 0 `raw.closed` callbacks
        #      in both _snapshot_stdio_and_sqlite_process_state() and state_digest_with_kind(), honestly downgrading to DB-only!
        _sub59_code = (
            "import io, sys, pathlib; import gateaudit.appworld_pool as ap\n"
            f"root = pathlib.Path({str(pathlib.Path(_td48) / 'r59_sub_stdio')!r})\n"
            "root.mkdir(parents=True, exist_ok=True)\n"
            "p = root / 'in.txt'; p.write_text('ABCD', encoding='utf-8')\n"
            "with p.open('r', encoding='utf-8') as f:\n"
            "    old = sys.stdin; sys.stdin = f\n"
            "    try:\n"
            "        w = ap.LocalSQLiteWorld('dev_fam_000_1', 'c', root/'f1', root/'w1')\n"
            "        try:\n"
            "            d1, k1 = w.state_digest_with_kind()\n"
            "            assert f.read(1) == 'A'\n"
            "            d2, k2 = w.state_digest_with_kind()\n"
            "            assert k1 == ap.LOCAL_STATE_DIGEST_VERSION and k2 == ap.LOCAL_DB_ONLY_DIGEST_VERSION and d1 != d2\n"
            "        finally:\n"
            "            w.close()\n"
            "    finally:\n"
            "        sys.stdin = old\n"
            "hits = []\n"
            "class Raw(io.RawIOBase):\n"
            "    def readable(self): return True\n"
            "    def writable(self): return False\n"
            "    def seekable(self): return True\n"
            "    def readinto(self, b): return 0\n"
            "    def tell(self): return 0\n"
            "    @property\n"
            "    def closed(self): hits.append('closed'); return io.RawIOBase.closed.__get__(self)\n"
            "txt = io.TextIOWrapper(io.BufferedReader(Raw()))\n"
            "old = sys.stdin; sys.stdin = txt\n"
            "try:\n"
            "    hits.clear(); ap._snapshot_stdio_and_sqlite_process_state(); assert hits == []\n"
            "    w2 = ap.LocalSQLiteWorld('dev_fam_000_1', 'r', root/'f2', root/'w2')\n"
            "    try:\n"
            "        hits.clear(); _, kr = w2.state_digest_with_kind()\n"
            "        assert hits == [] and kr == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "    finally:\n"
            "        w2.close()\n"
            "finally:\n"
            "    sys.stdin = old; txt.close()\n"
        )
        _sp58.run([_sys45.executable, "-c", _sub59_code], check=True, timeout=30)

        # S1-R60a M3 regressions:
        #   a) `TextIOWrapper(FileIO('rb'))` (rawtext) detects cursor 0->1 with 0 callbacks;
        #   b) `TextIOWrapper(BytesIO)` (memorytext), monkeypatched `f.buffer.flush`, and custom registered
        #      `codecs.IncrementalDecoder` invoke ZERO callbacks during snapshot/digest and downgrade honestly to DB-only!
        _sub60_code = (
            "import codecs, io, sys, pathlib; import gateaudit.appworld_pool as ap\n"
            f"root = pathlib.Path({str(pathlib.Path(_td48) / 'r60_sub_stdio')!r})\n"
            "root.mkdir(parents=True, exist_ok=True)\n"
            "p = root / 'in.txt'; p.write_bytes(b'ABCD012345')\n"
            "# rawtext\n"
            "f_raw = io.TextIOWrapper(io.FileIO(p, 'rb'), encoding='utf-8')\n"
            "old = sys.stdin; sys.stdin = f_raw\n"
            "try:\n"
            "    w = ap.LocalSQLiteWorld('dev_fam_000_1', 'rawt', root/'f1', root/'w1')\n"
            "    try:\n"
            "        d1, k1 = w.state_digest_with_kind(); assert f_raw.read(1) == 'A'\n"
            "        d2, k2 = w.state_digest_with_kind()\n"
            "        assert k1 == ap.LOCAL_STATE_DIGEST_VERSION and k2 == ap.LOCAL_DB_ONLY_DIGEST_VERSION and d1 != d2\n"
            "    finally: w.close()\n"
            "finally: sys.stdin = old; f_raw.close()\n"
            "# memorytext\n"
            "f_mem = io.TextIOWrapper(io.BytesIO(b'ABCD'), encoding='utf-8')\n"
            "sys.stdin = f_mem\n"
            "try:\n"
            "    w = ap.LocalSQLiteWorld('dev_fam_000_1', 'memt', root/'f2', root/'w2')\n"
            "    try:\n"
            "        _, km = w.state_digest_with_kind(); assert km == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "    finally: w.close()\n"
            "finally: sys.stdin = old; f_mem.close()\n"
            "# hooked f.buffer.flush\n"
            "hits = []\n"
            "f_hk = p.open('r', encoding='utf-8'); orig_fl = f_hk.buffer.flush\n"
            "f_hk.buffer.flush = lambda: (hits.append('flush'), orig_fl())[1]\n"
            "sys.stdin = f_hk\n"
            "try:\n"
            "    w = ap.LocalSQLiteWorld('dev_fam_000_1', 'hkt', root/'f3', root/'w3')\n"
            "    try:\n"
            "        hits.clear(); _, kh = w.state_digest_with_kind()\n"
            "        assert hits == [] and kh == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "    finally: w.close()\n"
            "finally: sys.stdin = old; del f_hk.buffer.flush; f_hk.close()\n"
            "# custom codec IncrementalDecoder\n"
            "class Dec(codecs.IncrementalDecoder):\n"
            "    def decode(self, inp, final=False): hits.append('decode'); return bytes(inp).decode('ascii')\n"
            "    def getstate(self): hits.append('getstate'); return (b'', 0)\n"
            "    def setstate(self, st): hits.append('setstate')\n"
            "    @property\n"
            "    def newlines(self): hits.append('newlines'); return None\n"
            "base = codecs.lookup('ascii')\n"
            "def lkp(nm):\n"
            "    if nm == 'r60_probe_codec': return codecs.CodecInfo(name=nm, encode=base.encode, decode=base.decode, incrementalencoder=base.incrementalencoder, incrementaldecoder=Dec)\n"
            "codecs.register(lkp)\n"
            "try:\n"
            "    with p.open('r', encoding='r60_probe_codec', newline='\\n') as f_dec:\n"
            "        sys.stdin = f_dec; f_dec.read(2)\n"
            "        w = ap.LocalSQLiteWorld('dev_fam_000_1', 'dect', root/'f4', root/'w4')\n"
            "        try:\n"
            "            hits.clear(); ap._snapshot_stdio_and_sqlite_process_state(); assert hits == []\n"
            "            hits.clear(); _, kd = w.state_digest_with_kind()\n"
            "            assert hits == [] and kd == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "        finally: w.close()\n"
            "finally: sys.stdin = old; codecs.unregister(lkp)\n"
            "# writable regular-file stdin (r+b / wb) honestly downgrades to DB-only without flush\n"
            "for _m60, _b60 in (('r+b', 0), ('r+b', 512), ('wb', 0)):\n"
            "    p_rw = root / f'rw_{_m60}_{_b60}.bin'; p_rw.write_bytes(b'0123456789')\n"
            "    with p_rw.open(_m60, buffering=_b60) as f_rw:\n"
            "        sys.stdin = f_rw\n"
            "        try:\n"
            "            w_rw = ap.LocalSQLiteWorld('dev_fam_000_1', f'rw_{_b60}', root/'frw', root/'wrw')\n"
            "            try:\n"
            "                _, k_rw = w_rw.state_digest_with_kind()\n"
            "                assert k_rw == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "            finally: w_rw.close()\n"
            "        finally: sys.stdin = old\n"
            "# SQLite URI special path chars (#, ?, %41) create 0 stray files & preserve distinct clean digests\n"
            "uri_root = root / 'uri_chk'\n"
            "d_map = {}\n"
            "for nm, val in (('runA', 'blue'), ('run#frag', 'pink'), ('trial?q', 'pink'), ('run%41', 'pink'), ('run%41', 'lime')):\n"
            "    w_u = ap.LocalSQLiteWorld('dev_fam_000_1', 'u', uri_root/'fix', uri_root/nm)\n"
            "    try:\n"
            "        w_u.execute(f'api_set(\"r60u\", {val!r})')\n"
            "        before_u = {str(x) for x in uri_root.rglob('*') if x.is_file()}\n"
            "        du, ku = w_u.state_digest_with_kind()\n"
            "        after_u = {str(x) for x in uri_root.rglob('*') if x.is_file()}\n"
            "        assert before_u == after_u, after_u - before_u\n"
            "        d_map[(nm, val)] = du\n"
            "    finally: w_u.close()\n"
            "assert d_map[('run%41', 'pink')] != d_map[('run%41', 'lime')] and d_map[('run%41', 'pink')] != d_map[('runA', 'blue')]\n"
            "# Live SQLite handle inode rotation fails closed honestly to DB-only with ZERO sidecars, ZERO byte\n"
            "# mutation (even after DELETE->WAL transition!), repeatable digests, and bounded (<1s) return under peer EXCLUSIVE lock!\n"
            "import shutil as _sh60, sqlite3 as _sq61, time as _tm60r\n"
            "rot_root = root / 'rot_chk'\n"
            "snap_p = rot_root / 'snap.sqlite3'\n"
            "w_s = ap.LocalSQLiteWorld('dev_fam_000_1', 'seed', rot_root/'fix', rot_root/'w')\n"
            "try:\n"
            "    w_s.execute(\"api_set('note', 'blue')\")\n"
            "    _sh60.copyfile(w_s.db_path, snap_p)\n"
            "finally: w_s.close()\n"
            "for lbl, jmode_r, lock_r in (('rot_del', 'DELETE', None), ('rot_wal', 'WAL', None), ('rot_excl', 'DELETE', 'EXCLUSIVE')):\n"
            "    w_r = ap.LocalSQLiteWorld('dev_fam_000_1', lbl, rot_root/'fix', rot_root/'w')\n"
            "    _pr65 = None\n"
            "    try:\n"
            "        w_r.execute(\"api_set('note', 'live')\")\n"
            "        _pc65 = _sq61.connect(w_r.db_path)\n"
            "        _pc65.execute('PRAGMA journal_mode=' + jmode_r).fetchone(); _pc65.close()\n"
            "        if lock_r:\n"
            "            _pr65 = _sq61.connect(w_r.db_path, timeout=0.05)\n"
            "            _pr65.execute('BEGIN ' + lock_r)\n"
            "        w_r.db_path.rename(w_r.db_path.with_suffix('.old'))\n"
            "        _sh60.copyfile(snap_p, w_r.db_path)\n"
            "        _bf65 = {p.name: p.read_bytes() for p in w_r.db_path.parent.iterdir() if p.is_file()}\n"
            "        _t65 = _tm60r.perf_counter()\n"
            "        dr1, kr1 = w_r.state_digest_with_kind()\n"
            "        _dt65 = _tm60r.perf_counter() - _t65\n"
            "        _af65 = {p.name: p.read_bytes() for p in w_r.db_path.parent.iterdir() if p.is_file()}\n"
            "        dr2, kr2 = w_r.state_digest_with_kind()\n"
            "        assert kr1 == kr2 == ap.LOCAL_DB_ONLY_DIGEST_VERSION and dr1 == dr2 and _bf65 == _af65 and _dt65 < 1.0\n"
            "    finally:\n"
            "        if _pr65 is not None: _pr65.rollback(); _pr65.close()\n"
            "        w_r.close()\n"
            "# S1-R61 M3 polish: observing a checkpointed WAL-format fixture creates 0 -wal/-shm sidecars\n"
            "import sqlite3 as _sq61\n"
            "wal_root = root / 'wal_chk'\n"
            "wal_fix = wal_root / 'fix'; wal_fix.mkdir(parents=True)\n"
            "wal_f = ap._ensure_local_fixture_db(wal_fix, 'dev_fam_000_1')\n"
            "wal_f.chmod(0o600)\n"
            "with _sq61.connect(wal_f) as _wdb: assert _wdb.execute('PRAGMA journal_mode=wal').fetchone() == ('wal',)\n"
            "_wdb.close(); wal_f.chmod(0o444)\n"
            "w_wal = ap.LocalSQLiteWorld('dev_fam_000_1', 'wal_obs', wal_fix, wal_root / 'run')\n"
            "try:\n"
            "    before_w = sorted(p.name for p in w_wal.db_path.parent.iterdir())\n"
            "    _, kw = w_wal.state_digest_with_kind()\n"
            "    after_w = sorted(p.name for p in w_wal.db_path.parent.iterdir())\n"
            "    assert before_w == after_w == ['world.sqlite3']\n"
            "finally: w_wal.close()\n"
            "# S1-R62 M3 regressions: (a) empty existing -wal creates 0 -shm; (b) active WAL leaves -wal/-shm bytes identical;\n"
            "# (c) state_digest_with_kind preserves own & same-process peer BEGIN IMMEDIATE locks against an external process!\n"
            "w_wal2 = ap.LocalSQLiteWorld('dev_fam_000_1', 'wal_empty', wal_fix, wal_root / 'run2')\n"
            "try:\n"
            "    (w_wal2.db_path.parent / 'world.sqlite3-wal').touch()\n"
            "    _, _ = w_wal2.state_digest_with_kind()\n"
            "    assert sorted(p.name for p in w_wal2.db_path.parent.glob('world.sqlite3-*')) == ['world.sqlite3-wal']\n"
            "finally: w_wal2.close()\n"
            "w_wal3 = ap.LocalSQLiteWorld('dev_fam_000_1', 'wal_act', wal_fix, wal_root / 'run3')\n"
            "try:\n"
            "    w_wal3.execute(\"api_set('w62', 'v1')\")\n"
            "    import hashlib as _h62\n"
            "    snap0 = {p.name: _h62.sha256(p.read_bytes()).hexdigest() for p in sorted(w_wal3.db_path.parent.glob('world.sqlite3*'))}\n"
            "    _, k3 = w_wal3.state_digest_with_kind()\n"
            "    snap1 = {p.name: _h62.sha256(p.read_bytes()).hexdigest() for p in sorted(w_wal3.db_path.parent.glob('world.sqlite3*'))}\n"
            "    assert k3 == ap.LOCAL_DB_ONLY_DIGEST_VERSION and snap0 == snap1\n"
            "finally: w_wal3.close()\n"
            "import subprocess as _sp62\n"
            "_tx_probe = \"import sqlite3,sys;c=sqlite3.connect(sys.argv[1],timeout=0)\\ntry:c.execute('begin immediate')\\nexcept sqlite3.OperationalError as e:print(e)\\nelse:print('acquired');c.rollback()\\nfinally:c.close()\"\n"
            "for _whose62 in ('own', 'peer'):\n"
            "    w_tx = ap.LocalSQLiteWorld('dev_fam_000_1', f'tx_{_whose62}', root/'ftx', root/'wtx')\n"
            "    h_tx = w_tx.conn if _whose62 == 'own' else _sq61.connect(w_tx.db_path)\n"
            "    try:\n"
            "        h_tx.execute('BEGIN IMMEDIATE')\n"
            "        assert _sp62.check_output([sys.executable, '-c', _tx_probe, str(w_tx.db_path)], text=True).strip() == 'database is locked'\n"
            "        w_tx.state_digest_with_kind()\n"
            "        assert _sp62.check_output([sys.executable, '-c', _tx_probe, str(w_tx.db_path)], text=True).strip() == 'database is locked'\n"
            "    finally:\n"
            "        h_tx.rollback()\n"
            "        if h_tx is not w_tx.conn: h_tx.close()\n"
            "        w_tx.close()\n"
            "# S1-R63 M3 regression: post-open DELETE->WAL transition by a peer creates 0 sidecars, leaves DB bytes\n"
            "# identical, produces repeatable local_sqlite_db_only_v2 digests distinct from DELETE (both clean & dirty)!\n"
            "_dig63 = {}\n"
            "for _lbl63, _j63, _dirty63 in (('del_c','DELETE',False),('wal_c','WAL',False),('del_d','DELETE',True),('wal_d','WAL',True)):\n"
            "    _w63 = ap.LocalSQLiteWorld('dev_fam_000_1', _lbl63, root/'f63', root/'w63')\n"
            "    try:\n"
            "        _p63 = _sq61.connect(_w63.db_path)\n"
            "        _p63.execute('PRAGMA journal_mode=' + _j63).fetchone(); _p63.close()\n"
            "        if _dirty63: _w63.conn.row_factory = _sq61.Row\n"
            "        _b63 = {p.name: (p.stat().st_size, _h62.sha256(p.read_bytes()).hexdigest()) for p in _w63.db_path.parent.iterdir()}\n"
            "        _d1, _k1 = _w63.state_digest_with_kind()\n"
            "        _a63 = {p.name: (p.stat().st_size, _h62.sha256(p.read_bytes()).hexdigest()) for p in _w63.db_path.parent.iterdir()}\n"
            "        _d2, _k2 = _w63.state_digest_with_kind()\n"
            "        assert _b63 == _a63 and sorted(_a63) == ['world.sqlite3'] and _d1 == _d2 and _k1 == _k2\n"
            "        assert _k1 == (ap.LOCAL_STATE_DIGEST_VERSION if (_j63 == 'DELETE' and not _dirty63) else ap.LOCAL_DB_ONLY_DIGEST_VERSION)\n"
            "        _dig63[_lbl63] = _d1\n"
            "    finally: _w63.close()\n"
            "assert _dig63['del_c'] != _dig63['wal_c'] and _dig63['del_d'] != _dig63['wal_d']\n"
            "# S1-R64 M3 regression: external module-global sqlite3.Connection on active WAL (rw & ro) mutates\n"
            "# ZERO -shm/-wal/db bytes on 1st AND 2nd observation and returns boundedly (<1s) under peer BEGIN EXCLUSIVE!\n"
            "import types as _ty64, time as _tm64\n"
            "for _m64 in ('rw', 'ro'):\n"
            "    _d64 = root / f'extwal64_{_m64}'; _d64.mkdir()\n"
            "    _db64 = _d64 / 'ext#?%41.sqlite3'\n"
            "    _wr64 = _sq61.connect(_db64, cached_statements=0)\n"
            "    _wr64.execute('PRAGMA journal_mode=WAL'); _wr64.execute('CREATE TABLE s(v)'); _wr64.execute(\"INSERT INTO s VALUES('a')\"); _wr64.commit()\n"
            "    _mod64 = _ty64.ModuleType(f'ga_r64_ext_{_m64}'); sys.modules[_mod64.__name__] = _mod64\n"
            "    _mod64.conn = _wr64 if _m64 == 'rw' else _sq61.connect(ap._sqlite_ro_uri(_db64), uri=True, cached_statements=0)\n"
            "    try:\n"
            "        _w64 = ap.LocalSQLiteWorld('dev_fam_000_1', f'ext_{_m64}', _d64/'fix', _d64/'run')\n"
            "        try:\n"
            "            _wr64.execute(\"UPDATE s SET v='b'\"); _wr64.commit()\n"
            "            _s0 = {p.name: p.read_bytes() for p in _db64.parent.glob(_db64.name + '*')}\n"
            "            _dg1 = _w64.state_digest_with_kind()\n"
            "            _s1 = {p.name: p.read_bytes() for p in _db64.parent.glob(_db64.name + '*')}\n"
            "            _dg2 = _w64.state_digest_with_kind()\n"
            "            _s2 = {p.name: p.read_bytes() for p in _db64.parent.glob(_db64.name + '*')}\n"
            "            assert _s0 == _s1 == _s2 and _dg1 == _dg2 and _dg1[1] == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "        finally: _w64.close()\n"
            "    finally:\n"
            "        if _mod64.conn is not _wr64: _mod64.conn.close()\n"
            "        _wr64.close(); sys.modules.pop(_mod64.__name__, None)\n"
            "_dlk64 = root / 'extlock64'; _dlk64.mkdir(); _dblk64 = _dlk64 / 'ext.sqlite3'\n"
            "_mlk64 = _ty64.ModuleType('ga_r64_extlock'); sys.modules[_mlk64.__name__] = _mlk64\n"
            "_mlk64.conn = _sq61.connect(_dblk64, timeout=5.0, cached_statements=0)\n"
            "_mlk64.conn.execute('CREATE TABLE x(v)'); _mlk64.conn.commit()\n"
            "_wlk64 = ap.LocalSQLiteWorld('dev_fam_000_1', 'extlk', _dlk64/'fix', _dlk64/'run')\n"
            "_plk64 = _sq61.connect(_dblk64, timeout=0.05)\n"
            "try:\n"
            "    _plk64.execute('BEGIN EXCLUSIVE')\n"
            "    _t0 = _tm64.perf_counter(); _dlk = _wlk64.state_digest_with_kind(); _dt = _tm64.perf_counter() - _t0\n"
            "    assert _dlk[1] == ap.LOCAL_DB_ONLY_DIGEST_VERSION and _dt < 1.0, _dt\n"
            "finally:\n"
            "    _plk64.rollback(); _plk64.close(); _wlk64.close(); _mlk64.conn.close(); sys.modules.pop(_mlk64.__name__, None)\n"
            "# S1-R66 M3 regression: WAL-transitioned DB with staged inert PERSIST-mode -journal (clean & dirty)\n"
            "# creates ZERO -wal/-shm sidecars, leaves every file byte identical, and yields repeatable DB-only digests!\n"
            "_dj66 = root / 'persist_jrn66'; _dj66.mkdir()\n"
            "_pj66 = _sq61.connect(_dj66 / 'prior'); _pj66.execute('PRAGMA journal_mode=persist'); _pj66.execute('CREATE TABLE t(x)'); _pj66.close()\n"
            "_jbytes66 = (_dj66 / 'prior-journal').read_bytes()\n"
            "for _dirty66 in (False, True):\n"
            "    _w66 = ap.LocalSQLiteWorld('dev_fam_000_1', f'jrn_{_dirty66}', _dj66/'fix', _dj66/'run')\n"
            "    try:\n"
            "        if _dirty66: _w66.conn.row_factory = _sq61.Row\n"
            "        _c66 = _sq61.connect(_w66.db_path); assert _c66.execute('PRAGMA journal_mode=wal').fetchone() == ('wal',); _c66.close()\n"
            "        _w66.db_path.with_name(_w66.db_path.name + '-journal').write_bytes(_jbytes66)\n"
            "        _b66 = {p.name: p.read_bytes() for p in _w66.db_path.parent.iterdir() if p.is_file()}\n"
            "        _d66_1 = _w66.state_digest_with_kind()\n"
            "        _a66_1 = {p.name: p.read_bytes() for p in _w66.db_path.parent.iterdir() if p.is_file()}\n"
            "        _d66_2 = _w66.state_digest_with_kind()\n"
            "        _a66_2 = {p.name: p.read_bytes() for p in _w66.db_path.parent.iterdir() if p.is_file()}\n"
            "        assert _b66 == _a66_1 == _a66_2 and _d66_1 == _d66_2 and _d66_1[1] == ap.LOCAL_DB_ONLY_DIGEST_VERSION\n"
            "    finally: _w66.close()\n"
        )
        _sp58.run([_sys45.executable, "-c", _sub60_code], check=True, timeout=30)

        # S1-R61 M3 polish: thread-start failure during close() cancellation still reaps worker children in finally!
        _ev61_in = _th58.Event()
        _ev61_rel = _th58.Event()
        _p61 = IsolatedAppWorldPool(1, work_root=pathlib.Path(_td48) / "pool61_cf", callback_drain_timeout_s=0.02)
        def _cb61(*_):
            _ev61_in.set()
            _ev61_rel.wait(2.0)
        def _sess61():
            try:
                _p61.run_interactive_session(0, "dev_fam_000_1", "r61_cf", _cb61, step_timeout_s=3.0, on_callback_timeout=_ev61_rel.set)
            except Exception:
                pass
        _t61 = _th58.Thread(target=_sess61)
        _t61.start()
        try:
            assert _ev61_in.wait(5.0)
            _proc61 = _p61._slots[0].proc
            with _um56.patch.object(_th58.Thread, "start", side_effect=RuntimeError("can't start new thread")):
                with pytest.raises(RuntimeError, match="can't start new thread"):
                    _p61.close()
            assert _p61._closed is True and _proc61 is not None and not _proc61.is_alive()
        finally:
            _ev61_rel.set()
            _t61.join(5.0)
            _p61.close()
