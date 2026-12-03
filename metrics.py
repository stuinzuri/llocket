"""Prometheus metrics for Llocket (GET /metrics).

Two sources, both cheap to read on every scrape:

- the queue: how many jobs sit in each state directory (a directory count,
  no files read), and the queued jobs per lane;
- the stats file: one JSON line per finished attempt, appended by the
  worker (record_outcome), summed into counters. Labels are the job's project,
  model and lane only; never purposes or content.

The stats file lives on local disk (LLOCKET_STATS_PATH, default
~/llocket/run/stats.jsonl), not on the queue's share. Totals are read
incrementally, from where the last scrape stopped.
"""
from __future__ import annotations

import json
import os
import urllib.request
import threading
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple

from lib import LANES, OLLAMA_HOST, QUEUE_ROOT, STATES

STATS_PATH = os.environ.get("LLOCKET_STATS_PATH", os.path.expanduser("~/llocket/run/stats.jsonl"))

COUNTERS = (  # (metric, stats field, help)
    ("llocket_job_runtime_seconds_total", "runtime_s", "Wall time of finished attempts"),
    ("llocket_prompt_tokens_total", "prompt_tokens", "Prompt tokens evaluated"),
    ("llocket_prompt_eval_seconds_total", "prompt_s", "Time spent evaluating prompts"),
    ("llocket_eval_tokens_total", "eval_tokens", "Tokens generated"),
    ("llocket_eval_seconds_total", "eval_s", "Time spent generating"),
    ("llocket_eval_passes_total", "passes", "Forward passes over the weights while generating: "
     "tokens less accepted speculative drafts"),
)
MODELS_TTL_S = 600.0
# More metric lines from other parts of the same process (e.g. cluster.runner_metrics): callables -> [lines].
EXTRA = []


def _wait_s(job: dict) -> Optional[float]:
    """Seconds the job waited in the queue (created to started), None when either time is unknown."""
    from datetime import datetime
    try:
        made = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00")).timestamp()
        began = datetime.fromisoformat(job["started_at"].replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError, AttributeError):
        return None
    return max(0.0, began - made)


def record_outcome(job: dict, outcome: str, runtime_s: float, output: Optional[dict] = None,
                   path: str = None) -> None:
    """Append one attempt's outcome (done, failed or requeued): counts and
    timings only. Never raises: metrics must not fail a job."""
    out = output or {}
    ns = lambda k: (out.get(k) or 0) / 1e9  # noqa: E731
    line = {"t": round(time.time(), 3), "project": job.get("project") or "", "model": job.get("model") or "",
            "lane": job.get("lane") or "standard", "outcome": outcome, "runtime_s": round(runtime_s, 3),
            "prompt_tokens": out.get("prompt_eval_count") or 0, "prompt_s": round(ns("prompt_eval_duration_ns"), 3),
            "eval_tokens": out.get("eval_count") or 0, "eval_s": round(ns("eval_duration_ns"), 3),
            "passes": max(0, (out.get("eval_count") or 0) - (out.get("draft_n_accepted") or 0)),
            "backend": out.get("backend") or ""}
    wait = _wait_s(job)
    if wait is not None:
        line["wait_s"] = round(wait, 3)
    try:
        path = path or STATS_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")
    except (OSError, ValueError):
        pass


class _Totals:
    """Running sums over the stats file, read from where the last call stopped."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.offset, self.ino = 0, None
        self.finished: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self.sums: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.waits: Dict[str, list] = defaultdict(lambda: [0.0, 0])      # lane -> [seconds waited, jobs]

    def update(self, path: str) -> None:
        try:
            st = os.stat(path)
        except OSError:
            return
        if st.st_ino != self.ino or st.st_size < self.offset:   # replaced or truncated: start over
            self.reset()
            self.ino = st.st_ino
        with open(path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n") + 1                              # a half-written last line waits
        for raw in data[:end].splitlines():
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            self.finished[(r.get("project", ""), r.get("model", ""), r.get("outcome", ""))] += 1
            if r.get("outcome") == "done":
                s = self.sums[(r.get("project", ""), r.get("model", ""))]
                for _m, field, _h in COUNTERS:
                    s[field] += float(r.get(field) or 0)
                if r.get("wait_s") is not None:
                    w = self.waits[r.get("lane") or "standard"]
                    w[0] += float(r["wait_s"])
                    w[1] += 1
        self.offset += end


_totals = _Totals()
_models = {"at": -1e9, "rows": []}


def model_sizes(host: str = None, now: float = None) -> list:
    """(model, bytes, moe) for each installed model, from Ollama's /api/tags,
    cached MODELS_TTL_S. A mixture-of-experts model reads only some of its
    weights per token, so bytes x passes overstates its memory traffic."""
    now = time.time() if now is None else now
    if now - _models["at"] < MODELS_TTL_S:
        return _models["rows"]
    rows = []
    try:
        with urllib.request.urlopen(f"{host or OLLAMA_HOST}/api/tags", timeout=2) as r:
            for m in json.load(r).get("models", []):
                fams = " ".join([(m.get("details") or {}).get("family") or ""] + ((m.get("details") or {}).get("families") or []))
                rows.append((m.get("name", ""), int(m.get("size") or 0), "moe" in fams.lower()))
    except (OSError, ValueError):
        rows = _models["rows"]                                     # keep the last good list
    _models.update(at=now, rows=rows)
    return rows


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _labels(**kv) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in kv.items()) + "}"


def _count(path: str) -> int:
    try:
        with os.scandir(path) as it:
            return sum(1 for e in it if e.is_dir(follow_symlinks=False))
    except OSError:
        return -1


def render(queue_root: str = None, stats_path: str = None, power_state: str = None) -> str:
    queue_root = queue_root or QUEUE_ROOT
    out = ["# HELP llocket_jobs Jobs in each queue state (-1: the state directory can't be read)",
           "# TYPE llocket_jobs gauge"]
    for state in STATES:
        out.append(f"llocket_jobs{_labels(state=state)} {_count(os.path.join(queue_root, state))}")
    lanes = {lane: 0 for lane in LANES}
    try:
        with os.scandir(os.path.join(queue_root, "queued")) as it:
            for e in it:
                try:
                    with open(os.path.join(e.path, "job.json")) as f:
                        lane = json.load(f).get("lane") or "standard"
                except (OSError, ValueError):
                    continue
                lanes[lane] = lanes.get(lane, 0) + 1
    except OSError:
        pass
    out += ["# HELP llocket_queued_jobs Queued jobs per lane", "# TYPE llocket_queued_jobs gauge"]
    out += [f"llocket_queued_jobs{_labels(lane=lane)} {n}" for lane, n in sorted(lanes.items())]

    with _totals.lock:
        _totals.update(stats_path or STATS_PATH)
        out += ["# HELP llocket_jobs_finished_total Finished attempts by outcome (done, failed, requeued)",
                "# TYPE llocket_jobs_finished_total counter"]
        out += [f"llocket_jobs_finished_total{_labels(project=p, model=m, outcome=o)} {n}"
                for (p, m, o), n in sorted(_totals.finished.items())]
        for metric, field, help_ in COUNTERS:
            out += [f"# HELP {metric} {help_} (done attempts)", f"# TYPE {metric} counter"]
            out += [f"{metric}{_labels(project=p, model=m)} {round(s[field], 3)}"
                    for (p, m), s in sorted(_totals.sums.items())]
        out += ["# HELP llocket_job_wait_seconds_total Time done jobs waited in the queue before starting, by lane "
                "(divide by llocket_job_wait_jobs_total for the average)", "# TYPE llocket_job_wait_seconds_total counter"]
        out += [f"llocket_job_wait_seconds_total{_labels(lane=lane)} {round(w[0], 3)}" for lane, w in sorted(_totals.waits.items())]
        out += ["# HELP llocket_job_wait_jobs_total Done jobs counted in llocket_job_wait_seconds_total",
                "# TYPE llocket_job_wait_jobs_total counter"]
        out += [f"llocket_job_wait_jobs_total{_labels(lane=lane)} {w[1]}" for lane, w in sorted(_totals.waits.items())]
    import power_guard
    power = power_guard.read_state(path=power_state or power_guard.STATE_PATH)
    if power and power.get("enabled"):
        out += ["# HELP llocket_power_on_battery 1 while the watched UPS reports it is on battery", "# TYPE llocket_power_on_battery gauge",
                f"llocket_power_on_battery {int(bool(power.get('on_battery')))}",
                "# HELP llocket_power_paused 1 while the worker is holding off new jobs for power", "# TYPE llocket_power_paused gauge",
                f"llocket_power_paused {int(bool(power.get('paused')))}"]
    sizes = model_sizes()
    out += ["# HELP llocket_model_bytes Installed model size; with llocket_eval_passes_total, an estimate of "
            "memory read while generating (an upper bound when moe=\"true\")", "# TYPE llocket_model_bytes gauge"]
    out += [f"llocket_model_bytes{_labels(model=m, moe=str(moe).lower())} {b}" for m, b, moe in sizes]
    for extra in EXTRA:
        out += extra()
    return "\n".join(out) + "\n"
