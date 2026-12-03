"""placement.py: each job goes to the live host that would finish it soonest, measured, not ranked."""
import importlib

import pytest

MODEL, OTHER = "big-model", "small-model"


@pytest.fixture
def p(q):
    import placement
    importlib.reload(placement)
    h = placement.History()
    # fast runs the big model 1.6x the slow host; both alike on the small one
    h.speeds = {("fast", MODEL): (160.0, 16.0), ("slow", MODEL): (100.0, 10.0),
                ("fast", OTHER): (500.0, 50.0), ("slow", OTHER): (500.0, 50.0)}
    h.model_speeds = {MODEL: (130.0, 13.0), OTHER: (500.0, 50.0)}
    h.out_tokens = {}
    return placement, h


def job(i, model=MODEL, chars=38000, age=0.0, now=10000.0, priority=0):
    import time
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - age))
    return {"id": f"2026010{i}T000000Z-aaaa", "model": model, "input_chars": chars, "project": "p",
            "purpose": "x", "created_at": created, "priority": priority}


def running(host, model, started_iso):
    return {"id": "R", "model": model, "input_chars": 38000, "project": "p", "purpose": "x",
            "lease": {"host": host, "started_at": started_iso}}


NOW = 10000.0
SEEN = {"fast": NOW - 5, "slow": NOW - 5}


def test_both_idle_the_faster_host_wins(p):
    placement, h = p
    out = placement.plan([job(1)], "slow", SEEN, {"fast": MODEL, "slow": MODEL}, [], NOW, h)
    assert out["fast"] == [job(1)["id"]] and out["slow"] == []


def test_equal_speed_the_host_with_the_model_loaded_wins(p):
    placement, h = p
    out = placement.plan([job(1, OTHER)], "fast", SEEN, {"fast": MODEL, "slow": OTHER}, [], NOW, h)
    assert out["slow"] == [job(1, OTHER)["id"]]


def test_a_job_waits_for_a_busy_faster_host_when_that_still_finishes_sooner(p):
    placement, h = p
    import time
    # fast started its job ~ just now: free in about its estimated length (~162 s); slow would take ~250 s
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - 150))
    out = placement.plan([job(1)], "slow", SEEN, {"fast": MODEL, "slow": MODEL}, [running("fast", MODEL, started)], NOW, h)
    assert out["slow"] == [] and out["fast"] == [job(1)["id"]]
    # fast only just started: slow finishes first, so slow runs it now
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW))
    out = placement.plan([job(1)], "slow", SEEN, {"fast": MODEL, "slow": MODEL}, [running("fast", MODEL, started)], NOW, h)
    assert out["slow"] == [job(1)["id"]]


def test_a_queue_is_shared_out_by_finish_time(p):
    placement, h = p
    jobs = [job(i) for i in range(1, 6)]
    out = placement.plan(jobs, "fast", SEEN, {"fast": MODEL, "slow": MODEL}, [], NOW, h)
    assert len(out["fast"]) == 3 and len(out["slow"]) == 2 and out["fast"][0] == jobs[0]["id"]


def test_a_lost_host_and_a_long_hold_let_others_take_the_job(p):
    placement, h = p
    stale = {"fast": NOW - 1000, "slow": NOW - 5}
    assert placement.plan([job(1)], "slow", stale, {}, [], NOW, h)["slow"] == [job(1)["id"]]
    old = job(1, age=placement.HOLD_MAX_S + 1, now=NOW)
    assert placement.plan([old], "slow", SEEN, {"fast": MODEL, "slow": MODEL}, [], NOW, h)["slow"] == [old["id"]]


def test_history_reads_speeds_and_output_sizes_from_finished_jobs(q):
    lib, _ = q
    import os
    import placement
    importlib.reload(placement)
    for i, (host, gen_s) in enumerate([("fast", 10.0), ("fast", 10.0), ("slow", 16.0)]):
        d = os.path.join(lib.QUEUE_ROOT, "done", f"2026010{i}T000000Z-aaaa")
        os.makedirs(d)
        lib.atomic_write_json(d, "job.json", {"id": os.path.basename(d), "ran_on": host, "model": MODEL,
                                              "project": "p", "purpose": "x"})
        lib.atomic_write_json(d, "output.json", {"prompt_eval_count": 1600, "prompt_eval_duration_ns": 10e9,
                                                 "eval_count": 160, "eval_duration_ns": gen_s * 1e9})
    h = placement.History()
    h.refresh(1e9)
    assert h.speeds[("fast", MODEL)] == (160.0, 16.0) and h.speeds[("slow", MODEL)] == (160.0, 10.0)
    assert h.out_tokens[("p", "x", MODEL)] == 160
    assert h.seconds({"model": MODEL, "input_chars": 3800, "project": "p", "purpose": "x"}, "fast") == pytest.approx(1000 / 160 + 10)
