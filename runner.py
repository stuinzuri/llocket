#!/usr/bin/env python3
"""A remote runner: takes jobs from a shared queue (cluster_api.py on another
host) and runs them on this host's own Llocket, one at a time.

    LLOCKET_CLUSTER_API=http://QUEUE-HOST:8000 LLOCKET_RUNNER_TOKEN_FILE=~/llocket/run/runner-token \\
        python3 -u runner.py

For each job: claim it (a lease), submit it to the local Llocket
(LLOCKET_API, default http://localhost:8000) with max_attempts 1, renew the
lease while it runs, then send the result or the failure back and purge the
local copy. Retries are the shared queue's: it counts attempts across hosts.

The job in hand is written to a state file (LLOCKET_RUNNER_STATE), so a
restarted runner picks up watching it instead of losing it; if the lease ran
out meanwhile the result still counts when it is the first (cluster.py).
Standard library only, like llocketclient.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

from llocketclient import Llocket, LlocketError

CLUSTER_API = os.environ.get("LLOCKET_CLUSTER_API", "").rstrip("/")
TOKEN_FILE = os.path.expanduser(os.environ.get("LLOCKET_RUNNER_TOKEN_FILE", "~/llocket/run/runner-token"))
STATE_FILE = os.path.expanduser(os.environ.get("LLOCKET_RUNNER_STATE", "~/llocket/run/runner-state.json"))
HOST = os.environ.get("LLOCKET_RUNNER_HOST") or socket.gethostname().split(".")[0]
IDLE_POLL_S = float(os.environ.get("LLOCKET_RUNNER_IDLE_POLL_S", "5"))
HEARTBEAT_S = float(os.environ.get("LLOCKET_RUNNER_HEARTBEAT_S", "20"))
# A failure that another attempt can't fix: reported without a retry.
NO_RETRY = ("exceeded max runtime", "could not resolve dependencies")


class Cluster:
    """The shared queue's /runner/ routes."""

    def __init__(self, api: str, token: str, timeout: float = 30.0):
        self.api, self.token, self.timeout = api, token, timeout

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(self.api + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            raise LlocketError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", e.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LlocketError(f"cannot reach the shared queue at {self.api}: {e}") from None

    def claim(self, host: str) -> Optional[dict]:
        return self._post("/runner/claim", {"host": host})

    def heartbeat(self, job_id: str, token: str) -> bool:
        return bool((self._post(f"/runner/jobs/{job_id}/heartbeat", {"token": token}) or {}).get("held"))

    def result(self, job_id: str, token: str, host: str, output: dict) -> dict:
        return self._post(f"/runner/jobs/{job_id}/result", {"token": token, "host": host, "output": output})

    def fail(self, job_id: str, token: str, error: str, retry: bool) -> dict:
        return self._post(f"/runner/jobs/{job_id}/fail", {"token": token, "error": error, "retry": retry})


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def save_state(state: Optional[dict]) -> None:
    if state is None:
        try:
            os.remove(STATE_FILE)
        except FileNotFoundError:
            pass
        return
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o600)
    os.rename(tmp, STATE_FILE)


def load_state() -> Optional[dict]:
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return None


def until_sent(what: str, call, stop_after_s: float = 6 * 3600):
    """Keep trying a call to the shared queue while it is unreachable (its
    host restarting): a finished result is worth waiting for."""
    started, delay = time.monotonic(), 5.0
    while True:
        try:
            return call()
        except LlocketError as e:
            if e.status and e.status < 500 or time.monotonic() - started > stop_after_s:
                raise
            log(f"{what}: {e}; trying again in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 120.0)


def submit_local(local: Llocket, got: dict) -> str:
    job, doc = got["job"], got["input"]
    return local.submit(job["project"], doc["messages"], model=job.get("model"), purpose=job.get("purpose"),
                        think=bool(doc.get("think")), sampling_options=doc.get("sampling_options") or {},
                        max_attempts=1, priority=int(job.get("priority") or 0),
                        lane=job.get("lane") or "standard", max_runtime_s=job.get("max_runtime_s"),
                        tags=job.get("tags") or [])


def watch(cluster: Cluster, local: Llocket, state: dict) -> None:
    """Wait for the local job, renewing the lease, then report back and purge it."""
    job_id, token, local_id = state["job_id"], state["token"], state["local_id"]
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_S):
            try:
                if not cluster.heartbeat(job_id, token):
                    log(f"[{job_id}] lease lost; finishing anyway (the first result counts)")
            except LlocketError as e:
                log(f"[{job_id}] heartbeat: {e}")

    t = threading.Thread(target=beat, daemon=True)
    t.start()
    try:
        final = local.wait(local_id, poll=30)
    finally:
        stop.set()
    if final["status"] == "done":
        out = until_sent(f"[{job_id}] result", lambda: cluster.result(job_id, token, HOST, final.get("output") or {}))
        log(f"[{job_id}] done on {local_id}: {'kept' if out.get('accepted') else 'dropped, ' + str(out.get('why'))}")
    else:
        error = final.get("error") or "failed on the runner's host"
        retry = not any(s in error for s in NO_RETRY)
        out = until_sent(f"[{job_id}] failure", lambda: cluster.fail(job_id, token, f"on {HOST}: {error}", retry))
        log(f"[{job_id}] failed on {local_id}: {error} ({'-> ' + str(out.get('status')) if out.get('accepted') else 'ignored'})")
    try:
        local.purge(local_id)
    except LlocketError as e:
        log(f"[{job_id}] local purge of {local_id}: {e}")
    save_state(None)


def run_one(cluster: Cluster, local: Llocket, got: dict) -> None:
    job_id, token = got["job"]["id"], got["token"]
    try:
        local_id = submit_local(local, got)
    except LlocketError as e:
        log(f"[{job_id}] local Llocket refused it: {e}")
        until_sent(f"[{job_id}] failure", lambda: cluster.fail(job_id, token, f"on {HOST}: local submit: {e}", True))
        return
    state = {"job_id": job_id, "token": token, "local_id": local_id}
    save_state(state)
    log(f"[{job_id}] claimed, running locally as {local_id} ({got['job'].get('model')})")
    watch(cluster, local, state)


def main() -> int:
    if not CLUSTER_API:
        print("LLOCKET_CLUSTER_API is not set", file=sys.stderr)
        return 2
    try:
        with open(TOKEN_FILE) as f:
            token = f.read().strip()
    except OSError as e:
        print(f"runner token unreadable ({TOKEN_FILE}): {e}", file=sys.stderr)
        return 2
    cluster, local = Cluster(CLUSTER_API, token), Llocket()
    log(f"runner {HOST}: shared queue {CLUSTER_API}, local Llocket {local.api}")
    state = load_state()
    if state:
        log(f"[{state['job_id']}] resuming: still watching local job {state['local_id']}")
        try:
            watch(cluster, local, state)
        except LlocketError as e:
            log(f"[{state['job_id']}] could not resume ({e}); its lease will expire and it runs again")
            save_state(None)
    while True:
        try:
            got = cluster.claim(HOST)
        except LlocketError as e:
            log(f"claim: {e}")
            time.sleep(max(IDLE_POLL_S, 15))
            continue
        if not got:
            time.sleep(IDLE_POLL_S)
            continue
        try:
            run_one(cluster, local, got)
        except LlocketError as e:
            log(f"[{got['job']['id']}] {e}; its lease will expire and it runs again")
            save_state(None)


if __name__ == "__main__":
    sys.exit(main())
