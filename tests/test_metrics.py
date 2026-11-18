from __future__ import annotations

import json
import os

import metrics


def test_record_and_render(tmp_path):
    q = tmp_path / "queue"
    for st in ("queued", "running", "done", "failed"):
        (q / st).mkdir(parents=True)
    (q / "queued" / "j1").mkdir()
    (q / "queued" / "j1" / "job.json").write_text(json.dumps({"lane": "backlog"}))
    (q / "done" / "j0").mkdir()
    stats = str(tmp_path / "run" / "stats.jsonl")
    job = {"project": "demo", "model": "m:1", "lane": "standard"}
    metrics.record_outcome(job, "done", 12.5, {"prompt_eval_count": 100, "eval_count": 50,
                                               "prompt_eval_duration_ns": 2e9, "eval_duration_ns": 10e9}, path=stats)
    metrics.record_outcome(job, "failed", 1.0, path=stats)
    metrics._totals.reset()
    text = metrics.render(str(q), stats)
    assert 'llocket_jobs{state="queued"} 1' in text
    assert 'llocket_jobs{state="done"} 1' in text
    assert 'llocket_queued_jobs{lane="backlog"} 1' in text
    assert 'llocket_jobs_finished_total{project="demo",model="m:1",outcome="done"} 1' in text
    assert 'llocket_jobs_finished_total{project="demo",model="m:1",outcome="failed"} 1' in text
    assert 'llocket_eval_tokens_total{project="demo",model="m:1"} 50.0' in text
    assert 'llocket_eval_seconds_total{project="demo",model="m:1"} 10.0' in text
    # incremental: a second scrape doesn't double count
    text = metrics.render(str(q), stats)
    assert 'outcome="done"} 1' in text
    metrics.record_outcome(job, "done", 1.0, {"eval_count": 5}, path=stats)
    assert 'llocket_eval_tokens_total{project="demo",model="m:1"} 55.0' in metrics.render(str(q), stats)


def test_missing_state_dir(tmp_path):
    metrics._totals.reset()
    text = metrics.render(str(tmp_path / "nope"), str(tmp_path / "none.jsonl"))
    assert 'llocket_jobs{state="queued"} -1' in text


def test_record_never_raises(tmp_path):
    metrics.record_outcome({}, "done", 0, path=str(tmp_path / "f" / "x") + "/\0bad")
