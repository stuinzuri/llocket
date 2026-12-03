"""Remote runners: hosts that take jobs from this queue over HTTP and run them
elsewhere, so one queue can feed several model hosts.

A runner takes a job with a lease (claim() for the next one, or start() for a
named one) and gets its input with any {{output:<id>}} placeholders already
filled. It keeps the lease alive with heartbeat() while the job runs, and
ends it with finish() or fail(). A lease that isn't renewed in time expires:
reap_expired() puts the job back in queued/ (the attempt is counted, as for
an orphan after a worker restart) and any runner may take it again.

**The first result wins.** A runner that lost its lease (its host dropped off
the network but kept working) may still finish. The first finish() for a job
is kept, whichever runner sends it. A later one is dropped and recorded in
job.json as a late result, never written over the kept output. That is the
fence against a job that runs twice.

State still lives in the directory tree, and each transition is one rename,
as everywhere in Llocket. The mutations here hold one lock, so a single API
process serves the runners.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from typing import Callable, List, Optional, Tuple

from lib import (QUEUE_ROOT, atomic_write_json, job_state, now_iso, read_json, resolve_dependencies)

LEASE_S = float(os.environ.get("LLOCKET_LEASE_S", "60"))
_lock = threading.Lock()
# Since this process started, per host: what runners did, and when each was last heard from.
COUNTS: dict = {}          # (event, host) -> n; events: claimed, kept, dropped, failed, expired
LAST_SEEN: dict = {}       # host -> epoch seconds
LAST_MODEL: dict = {}      # host -> the model of the last job it took (what it most likely holds loaded)


def _count(event: str, host: str) -> None:
    COUNTS[(event, host)] = COUNTS.get((event, host), 0) + 1


def _seen(host: str, now: Optional[float] = None) -> None:
    LAST_SEEN[host] = time.time() if now is None else now


class LeaseError(Exception):
    """The job can't be taken or changed this way; str() says why."""


def _record(job: dict) -> dict:
    """The job as a runner sees it: no lease token of another runner."""
    out = {k: v for k, v in job.items() if k != "lease"}
    if job.get("lease"):
        out["lease"] = {k: v for k, v in job["lease"].items() if k != "token"}
    return out


def _end_lease(job: dict, how: str) -> None:
    lease = job.pop("lease", None)
    if lease:
        job.setdefault("leases", []).append({"host": lease["host"], "started_at": lease["started_at"],
                                             "ended_at": now_iso(), "ended": how})


def _requeue_or_fail(job_dir: str, job: dict, reason: str) -> str:
    """One attempt didn't finish: back to queued/, or failed/ past max_attempts."""
    job["attempts"] = int(job.get("attempts") or 0) + 1
    job["error"] = reason
    job["updated_at"] = now_iso()
    if job["attempts"] >= int(job.get("max_attempts") or 1):
        job["status"] = "failed"
        job["error"] = f"exceeded retry cap ({job['max_attempts']} attempts): {reason}"
    else:
        job["status"] = "queued"
    atomic_write_json(job_dir, "job.json", job)
    os.rename(job_dir, os.path.join(QUEUE_ROOT, job["status"], job["id"]))
    return job["status"]


def _fail(job_dir: str, job: dict, reason: str) -> None:
    job.update(status="failed", error=reason, updated_at=now_iso())
    atomic_write_json(job_dir, "job.json", job)
    os.rename(job_dir, os.path.join(QUEUE_ROOT, "failed", job["id"]))


def _deps(job: dict) -> Tuple[List[str], bool]:
    """(dependencies failed or missing, all done)."""
    states = {d: job_state(d)[0] for d in job.get("depends_on") or []}
    bad = [f"{d} ({st or 'missing'})" for d, st in states.items() if st in (None, "failed")]
    return bad, all(st == "done" for st in states.values())


def _take(job_id: str, host: str, now: float) -> Optional[Tuple[dict, dict, str]]:
    """Queued job -> running under a new lease for host. None if it isn't
    runnable now (gone, claimed, waiting on a dependency)."""
    src = os.path.join(QUEUE_ROOT, "queued", job_id)
    try:
        job = read_json(src, "job.json")
    except (FileNotFoundError, ValueError):
        return None
    bad, ready = _deps(job)
    if bad:
        try:
            _fail(src, job, "dependency failed or missing: " + ", ".join(bad))
        except (FileNotFoundError, OSError):
            pass
        return None
    if not ready:
        return None
    dst = os.path.join(QUEUE_ROOT, "running", job_id)
    try:
        os.rename(src, dst)
    except (FileNotFoundError, OSError):
        return None
    token = secrets.token_hex(16)
    LAST_MODEL[host] = job.get("model")
    job["lease"] = {"host": host, "token": token, "started_at": now_iso(), "expires": now + LEASE_S}
    job["started_at"] = now_iso()
    job["status"] = "running"
    doc = read_json(dst, "input.json")
    try:
        messages = resolve_dependencies(job, doc["messages"])
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        _end_lease(job, "failed")
        _fail(dst, job, f"could not resolve dependencies: {e}")
        return None
    atomic_write_json(dst, "job.json", job)
    return job, {"messages": messages, "think": doc.get("think", False),
                 "sampling_options": doc.get("sampling_options") or {}}, token


def queue_order() -> List[dict]:
    """Queued jobs, standard lane before backlog, highest priority first, then
    oldest first (ids start with their creation time)."""
    root = os.path.join(QUEUE_ROOT, "queued")
    jobs = []
    for job_id in os.listdir(root):
        try:
            jobs.append(read_json(os.path.join(root, job_id), "job.json"))
        except (FileNotFoundError, ValueError):
            continue
    return sorted(jobs, key=lambda j: (j.get("lane") == "backlog", -int(j.get("priority") or 0), j["id"]))


def claim(host: str, pick: Optional[Callable[[List[dict], str], List[str]]] = None,
          now: Optional[float] = None) -> Optional[dict]:
    """The next job for this host, leased to it: {"job", "input", "token"},
    or None when nothing is runnable for it. `pick(queued jobs in order,
    host)` returns the ids this host should try, best first (a placement
    policy may hold a job back for another host); default: every job, in
    queue order."""
    now = time.time() if now is None else now
    with _lock:
        _seen(host, now)
        _reap(now)
        order = queue_order()
        ids = pick(order, host) if pick else [j["id"] for j in order]
        for job_id in ids:
            got = _take(job_id, host, now)
            if got:
                job, doc, token = got
                _count("claimed", host)
                return {"job": _record(job), "input": doc, "token": token}
    return None


def start(job_id: str, host: str, now: Optional[float] = None) -> dict:
    """Lease one named queued job to host (a scheduler handed it to this host)."""
    now = time.time() if now is None else now
    with _lock:
        _reap(now)
        state, _ = job_state(job_id)
        if state != "queued":
            raise LeaseError(f"job is {state or 'missing'}, not queued")
        got = _take(job_id, host, now)
        if not got:
            raise LeaseError("job is not runnable now (waiting on a dependency, or just taken)")
        job, doc, token = got
        _seen(host, now)
        _count("claimed", host)
        return {"job": _record(job), "input": doc, "token": token}


def heartbeat(job_id: str, token: str, now: Optional[float] = None) -> bool:
    """Renew a lease. False when the job is no longer this runner's (its lease
    expired and the job was put back or taken, or it already finished): the
    runner may still finish(), and its result counts if it is the first."""
    now = time.time() if now is None else now
    with _lock:
        state, path = job_state(job_id)
        if state != "running":
            return False
        job = read_json(path, "job.json")
        lease = job.get("lease") or {}
        if lease.get("token") != token or lease.get("expires", 0) < now:
            return False
        lease["expires"] = now + LEASE_S
        _seen(lease["host"], now)
        atomic_write_json(path, "job.json", job)
        return True


def finish(job_id: str, token: str, host: str, output: dict) -> dict:
    """A runner's result. The first one for the job is kept and the job is
    done; a later one is dropped and noted. Returns {"accepted": bool, ...}."""
    with _lock:
        state, path = job_state(job_id)
        if state is None:
            raise LeaseError("job not found")
        job = read_json(path, "job.json")
        _seen(host)
        if state in ("done", "failed"):
            _count("dropped", host)
            job.setdefault("late_results", []).append({"host": host, "at": now_iso(), "kept": False})
            atomic_write_json(path, "job.json", job)
            return {"accepted": False, "status": state, "why": f"the job is already {state}"}
        if not any(h.get("host") for h in (job.get("leases") or [])) and not job.get("lease"):
            raise LeaseError("job was never started")
        lease = job.get("lease") or {}
        if lease.get("token") != token:            # a runner whose lease was lost, first back
            job.setdefault("late_results", []).append({"host": host, "at": now_iso(), "kept": True})
        _count("kept", host)
        _end_lease(job, "finished" if lease.get("token") == token else "superseded")
        atomic_write_json(path, "output.json", output)
        job.update(status="done", ran_on=host, error=None, updated_at=now_iso())
        atomic_write_json(path, "job.json", job)
        os.rename(path, os.path.join(QUEUE_ROOT, "done", job_id))
        return {"accepted": True, "status": "done"}


def fail(job_id: str, token: str, error: str, retry: bool = True) -> dict:
    """This attempt failed. Only the current lease holder can fail a job:
    a stale runner's failure is ignored (another attempt is under way)."""
    with _lock:
        state, path = job_state(job_id)
        if state != "running":
            return {"accepted": False, "status": state, "why": f"the job is {state or 'missing'}"}
        job = read_json(path, "job.json")
        if (job.get("lease") or {}).get("token") != token:
            return {"accepted": False, "status": state, "why": "lease no longer held"}
        _count("failed", job["lease"]["host"])
        _end_lease(job, "failed")
        if retry:
            return {"accepted": True, "status": _requeue_or_fail(path, job, error)}
        _fail(path, job, error)
        return {"accepted": True, "status": "failed"}


def _reap(now: float) -> List[str]:
    """Expired leases: the job goes back to queued/ (attempt counted) or to failed/."""
    root = os.path.join(QUEUE_ROOT, "running")
    moved = []
    for job_id in sorted(os.listdir(root)):
        path = os.path.join(root, job_id)
        try:
            job = read_json(path, "job.json")
        except (FileNotFoundError, ValueError):
            continue
        lease = job.get("lease")
        if not lease or lease.get("expires", 0) >= now:
            continue
        host = lease["host"]
        _count("expired", host)
        _end_lease(job, "expired")
        _requeue_or_fail(path, job, f"lease expired: runner on {host} stopped renewing it")
        moved.append(job_id)
    return moved


def reap_expired(now: Optional[float] = None) -> List[str]:
    with _lock:
        return _reap(time.time() if now is None else now)


def runner_metrics() -> List[str]:
    """Prometheus lines: runner events and how long since each host was heard from."""
    out = ["# HELP llocket_runner_events_total Runner events since the API started, by host "
           "(claimed, kept, dropped, failed, expired)", "# TYPE llocket_runner_events_total counter"]
    out += [f'llocket_runner_events_total{{event="{e}",host="{h}"}} {n}' for (e, h), n in sorted(COUNTS.items())]
    out += ["# HELP llocket_runner_last_seen_seconds Seconds since the runner on this host last claimed, "
            "renewed or reported", "# TYPE llocket_runner_last_seen_seconds gauge"]
    now = time.time()
    out += [f'llocket_runner_last_seen_seconds{{host="{h}"}} {round(now - t, 1)}' for h, t in sorted(LAST_SEEN.items())]
    return out


def health() -> dict:
    """Whether the queue can be written, and when each runner was last heard from."""
    import tempfile
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.join(QUEUE_ROOT, ".incoming")):
            writable = True
    except OSError:
        writable = False
    now = time.time()
    return {"ok": writable, "queue_writable": writable,
            "runners": {h: {"last_seen_s": round(now - t, 1)} for h, t in sorted(LAST_SEEN.items())}}
