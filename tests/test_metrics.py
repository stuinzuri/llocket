from __future__ import annotations

import json
import os

import metrics


def _no_ollama(monkeypatch):
    monkeypatch.setattr(metrics, "model_sizes", lambda: [("m:1", 1000, False), ("x:moe", 50, True)])


def test_record_and_render(tmp_path, monkeypatch):
    _no_ollama(monkeypatch)
    q = tmp_path / "queue"
    for st in ("queued", "running", "done", "failed"):
        (q / st).mkdir(parents=True)
    (q / "queued" / "j1").mkdir()
    (q / "queued" / "j1" / "job.json").write_text(json.dumps({"lane": "backlog"}))
    (q / "done" / "j0").mkdir()
    stats = str(tmp_path / "run" / "stats.jsonl")
    job = {"project": "demo", "model": "m:1", "lane": "standard"}
    metrics.record_outcome(job, "done", 12.5, {"prompt_eval_count": 100, "eval_count": 50, "draft_n_accepted": 20,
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
    assert 'llocket_eval_passes_total{project="demo",model="m:1"} 30.0' in text
    assert 'llocket_model_bytes{model="m:1",moe="false"} 1000' in text
    assert 'llocket_model_bytes{model="x:moe",moe="true"} 50' in text
    # incremental: a second scrape doesn't double count
    text = metrics.render(str(q), stats)
    assert 'outcome="done"} 1' in text
    metrics.record_outcome(job, "done", 1.0, {"eval_count": 5}, path=stats)
    assert 'llocket_eval_tokens_total{project="demo",model="m:1"} 55.0' in metrics.render(str(q), stats)


def test_missing_state_dir(tmp_path, monkeypatch):
    _no_ollama(monkeypatch)
    metrics._totals.reset()
    text = metrics.render(str(tmp_path / "nope"), str(tmp_path / "none.jsonl"))
    assert 'llocket_jobs{state="queued"} -1' in text


def test_record_never_raises(tmp_path):
    metrics.record_outcome({}, "done", 0, path=str(tmp_path / "f" / "x") + "/\0bad")


def test_model_sizes_keep_last_good_list(monkeypatch):
    metrics._models.update(at=-1e9, rows=[("a", 1, False)])
    assert metrics.model_sizes(host="http://127.0.0.1:9", now=1e9) == [("a", 1, False)]


def test_queue_wait_is_summed_by_lane(tmp_path, monkeypatch):
    _no_ollama(monkeypatch)
    q = tmp_path / "queue"
    for st in ("queued", "running", "done", "failed"):
        (q / st).mkdir(parents=True)
    stats = str(tmp_path / "run" / "stats.jsonl")
    waited = {"project": "demo", "model": "m:1", "lane": "backlog",
              "created_at": "2026-01-01T00:00:00Z", "started_at": "2026-01-01T00:10:00Z"}
    metrics.record_outcome(waited, "done", 5.0, path=stats)
    metrics.record_outcome({**waited, "started_at": "2026-01-01T00:20:00Z"}, "done", 5.0, path=stats)
    metrics.record_outcome({"project": "demo", "model": "m:1"}, "done", 5.0, path=stats)    # no times: not counted
    metrics._totals.reset()
    text = metrics.render(str(q), stats)
    assert 'llocket_job_wait_seconds_total{lane="backlog"} 1800' in text
    assert 'llocket_job_wait_jobs_total{lane="backlog"} 2' in text and 'lane="standard"' not in text.split("wait_jobs")[1]
