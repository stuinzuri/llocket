"""Placement by estimated finish time: which queued jobs a runner's host should
take (cluster.claim's `pick`).

Every host is described only by measurements: how fast it read prompts and
generated tokens, per model, on the jobs it finished here. No host is primary,
and any host can be lost. When a runner claims, the runnable queue is walked
in its order (standard before backlog, priority, oldest first) and each job is
given, greedily, to the live host that would finish it soonest: when that
host is next free (now for the host asking; after its running job's estimated
end for a busy one), plus a model swap if it holds another model, plus the
job's estimated length there. The asking host gets the jobs it won, in order.
So a job waits for a busy faster host when that host would still finish it
sooner, and runs at once otherwise.

A held job is anyone's once it has waited HOLD_MAX_S, and a host that hasn't
been heard from for LIVE_S is left out, so its jobs go elsewhere.

Estimates: prompt tokens from the job's characters; output tokens the median
of finished jobs with the same project, purpose and model (else
DEFAULT_OUT_TOKENS); speeds the median of the host's finished jobs on that
model (else the median of every host's, else all hosts the same).
"""
from __future__ import annotations

import os
import statistics
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from lib import QUEUE_ROOT, job_state, read_json

CHARS_PER_TOKEN = 3.8
DEFAULT_OUT_TOKENS = float(os.environ.get("LLOCKET_PLACE_DEFAULT_OUT_TOKENS", "1500"))
SWAP_S = float(os.environ.get("LLOCKET_PLACE_SWAP_S", "15"))
HOLD_MAX_S = float(os.environ.get("LLOCKET_PLACE_HOLD_MAX_S", "1800"))
LIVE_S = float(os.environ.get("LLOCKET_PLACE_LIVE_S", "90"))
HISTORY_TTL_S = 300.0
HISTORY_PER_KEY = 50


def _epoch(iso: Optional[str]) -> Optional[float]:
    try:
        return datetime.fromisoformat((iso or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class History:
    """Speeds per (host, model) and output sizes per (project, purpose, model),
    from finished jobs (their counts survive a content purge). Rebuilt every
    HISTORY_TTL_S."""

    def __init__(self):
        self.built = 0.0
        self.speeds: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self.model_speeds: Dict[str, Tuple[float, float]] = {}
        self.out_tokens: Dict[Tuple[str, str, str], float] = {}

    def refresh(self, now: float) -> None:
        if now - self.built < HISTORY_TTL_S:
            return
        self.built = now
        prompt, gen = defaultdict(list), defaultdict(list)
        outs = defaultdict(list)
        root = os.path.join(QUEUE_ROOT, "done")
        try:
            names = sorted(os.listdir(root), reverse=True)
        except OSError:
            names = []
        for job_id in names:
            path = os.path.join(root, job_id)
            try:
                job, out = read_json(path, "job.json"), read_json(path, "output.json")
            except (OSError, ValueError):
                continue
            host, model = job.get("ran_on"), job.get("model")
            if not host or not model:
                continue
            pc, pd = out.get("prompt_eval_count") or 0, (out.get("prompt_eval_duration_ns") or 0) / 1e9
            ec, ed = out.get("eval_count") or 0, (out.get("eval_duration_ns") or 0) / 1e9
            if pc > 200 and pd > 0 and len(prompt[(host, model)]) < HISTORY_PER_KEY:
                prompt[(host, model)].append(pc / pd)
            if ec > 50 and ed > 0 and len(gen[(host, model)]) < HISTORY_PER_KEY:
                gen[(host, model)].append(ec / ed)
            key = (job.get("project"), job.get("purpose"), model)
            if ec and len(outs[key]) < HISTORY_PER_KEY:
                outs[key].append(ec)
        self.speeds = {k: (statistics.median(prompt[k]) if prompt[k] else 0.0,
                           statistics.median(gen[k]) if gen[k] else 0.0) for k in set(prompt) | set(gen)}
        by_model = defaultdict(lambda: ([], []))
        for (h, m), (p, g) in self.speeds.items():
            if p:
                by_model[m][0].append(p)
            if g:
                by_model[m][1].append(g)
        self.model_speeds = {m: (statistics.median(ps) if ps else 0.0, statistics.median(gs) if gs else 0.0)
                             for m, (ps, gs) in by_model.items()}
        self.out_tokens = {k: statistics.median(v) for k, v in outs.items() if v}

    def seconds(self, job: dict, host: str) -> float:
        """Estimated seconds for this job on this host, without a model swap."""
        model = job.get("model")
        p_tok = (job.get("input_chars") or 0) / CHARS_PER_TOKEN
        o_tok = self.out_tokens.get((job.get("project"), job.get("purpose"), model), DEFAULT_OUT_TOKENS)
        p_tps, g_tps = self.speeds.get((host, model), (0.0, 0.0))
        mp, mg = self.model_speeds.get(model, (0.0, 0.0))
        p_tps, g_tps = p_tps or mp, g_tps or mg
        if not p_tps or not g_tps:        # nothing measured for this model anywhere: all hosts alike
            return p_tok / 150.0 + o_tok / 15.0
        return p_tok / p_tps + o_tok / g_tps


HISTORY = History()


def _runnable(job: dict) -> bool:
    return all(job_state(d)[0] == "done" for d in job.get("depends_on") or [])


def plan(order: List[dict], asking: str, last_seen: Dict[str, float], last_model: Dict[str, str],
         running: List[dict], now: float, history: Optional[History] = None) -> Dict[str, List[str]]:
    """{host: [job ids, in the order that host should run them]} for the runnable
    queued jobs, by earliest estimated finish."""
    h = history or HISTORY
    hosts = sorted({asking} | {x for x, t in last_seen.items() if now - t <= LIVE_S})
    free = {x: now for x in hosts}
    model = {x: last_model.get(x) for x in hosts}
    for job in running:                         # busy hosts: free after their job's estimated end
        x = (job.get("lease") or {}).get("host")
        if x in free and x != asking:
            started = _epoch((job.get("lease") or {}).get("started_at")) or now
            free[x] = max(now + 30.0, started + h.seconds(job, x))
            model[x] = job.get("model")
    out: Dict[str, List[str]] = {x: [] for x in hosts}
    for job in order:
        if not _runnable(job):
            continue
        waited = now - (_epoch(job.get("created_at")) or now)
        if waited >= HOLD_MAX_S:                # held long enough: whoever asks takes it
            out[asking].append(job["id"])
            continue

        def finish(x: str) -> Tuple[float, int, int]:
            swap = SWAP_S if model[x] != job.get("model") else 0.0
            return (free[x] + swap + h.seconds(job, x), 0 if swap == 0 else 1, 0 if x == asking else 1)
        best = min(hosts, key=finish)
        out[best].append(job["id"])
        free[best] = finish(best)[0]
        model[best] = job.get("model")
    return out


def pick_for(last_seen: Dict[str, float], last_model: Dict[str, str]):
    """A cluster.claim `pick` using these live tables (cluster.LAST_SEEN, cluster.LAST_MODEL)."""
    def pick(order: List[dict], host: str) -> List[str]:
        now = time.time()
        HISTORY.refresh(now)
        running = []
        root = os.path.join(QUEUE_ROOT, "running")
        for job_id in os.listdir(root):
            try:
                running.append(read_json(os.path.join(root, job_id), "job.json"))
            except (OSError, ValueError):
                continue
        return plan(order, host, last_seen, last_model, running, now)[host]
    return pick
