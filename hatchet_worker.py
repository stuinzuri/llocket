"""A Hatchet worker for a model host: runs chat requests on the host's
llama-server (or Ollama, for models the backends file doesn't list) as the
task `llm-generate`, one at a time.

Callers trigger `llm-generate` (directly, or as a child run of their own
workflows) and get the reply back as the run's output. Hatchet does the
queueing: which host, in what order (the run's priority), and when (a free
worker pulls the next run). This module only runs the model.

Needs Python 3.11+ and hatchet-sdk (requirements-hatchet.txt), in its own
environment; the rest of llocket stays stdlib-only.

Settings (environment):

    HATCHET_CLIENT_TOKEN_FILE   file holding the worker's API token (0600)
    HATCHET_CLIENT_HOST_PORT    the engine's gRPC address, host:port
    HATCHET_CLIENT_SERVER_URL   the engine's REST address (pausing on battery)
    HATCHET_CLIENT_TLS_STRATEGY none on a trusted LAN
    LLOCKET_WORKER_NAME         this worker's name (default: the hostname)
    LLOCKET_WORKER_LABELS       extra labels as JSON, e.g. {"memory_gb": 64}
    LLOCKET_MAX_RUN_S           longest one run may take (default 6 h)
    LLOCKET_STALL_S             how soon a run whose worker stopped working on it
                                (died, or its result never reached the engine)
                                times out and is retried (default 15 min); while
                                the call runs its timeout is kept this far ahead
    LLOCKET_MAX_WAIT_S          longest a run may wait for a host (default 47 h;
                                keep it under the engine's retention)
    LLOCKET_KEEP_DIR            where finished results are kept for a retry of
                                the same run (default ~/llocket/run/keep)
    LLOCKET_KEEP_S              how long a finished result is kept (default 24 h;
                                0 turns keeping off)
    LLOCKET_KEEP_MAX            most results kept, newest first (default 200)
    LLOCKET_NUT_SERVER, LLOCKET_NUT_UPS, LLOCKET_PAUSE_ON_BATTERY
                                as for worker.py: pause while on battery
    HATCHET_CLIENT_WORKER_HEALTHCHECK_ENABLED, _PORT
                                the SDK's health endpoint: on by default here,
                                port 8001. GET /health (200 while connected)
                                and /metrics (Prometheus:
                                hatchet_worker_listener_health, used slots)

Labels: `host` (the worker name), every model the backends file serves as
`model:<name>` = 1, and LLOCKET_WORKER_LABELS. A caller steers a run with
desired_worker_labels (a preference unless marked required).

Input (GenerateInput): model, messages (Ollama /api/chat shape), think,
options (Ollama options: temperature, num_ctx, num_predict, ...),
max_runtime_s, and project (an optional label for the metrics). Output: the reply in Ollama's /api/chat shape (message,
done_reason, token counts, durations in ns) plus backend, engine_version and
worker. Content lives in Hatchet only as long as its retention allows.

A cancelled run stops generating on either backend: the connection to
llama-server or Ollama is closed, also while the model is still loading or
reading the prompt (on Ollama, within STOP_POLL_S), and the slot is free for
the next run.

A finished result is kept on disk (result_keep.py) before it is returned,
filed by the task run's id and a hash of its input: if the result never
reaches the engine and the engine retries the run, the retry is answered
from the keep without calling the model. A new run with the same input
always calls the model.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from datetime import timedelta
from typing import Any, Optional

from hatchet_sdk import Context, Hatchet
from hatchet_sdk.types.labels import WorkerLabel
from pydantic import BaseModel, Field

import engines
import keepalive
import llama_server
import metrics
import power_guard
import result_keep
from lib import OLLAMA_HOST, call_ollama

TASK_NAME = "llm-generate"
WORKER_NAME = os.environ.get("LLOCKET_WORKER_NAME") or socket.gethostname().split(".")[0]
MAX_RUN_S = float(os.environ.get("LLOCKET_MAX_RUN_S", 6 * 3600))
MAX_WAIT_S = float(os.environ.get("LLOCKET_MAX_WAIT_S", 47 * 3600))
STALL_S = float(os.environ.get("LLOCKET_STALL_S", 15 * 60))
KEEPALIVE_EVERY_S = 60
IDLE_CHECK_S = 30
POWER_CHECK_S = 15


class GenerateInput(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    think: bool = False
    options: dict[str, Any] = Field(default_factory=dict)
    max_runtime_s: Optional[float] = None
    project: str = ""


def _token_from_file() -> None:
    path = os.environ.get("HATCHET_CLIENT_TOKEN_FILE")
    if path and not os.environ.get("HATCHET_CLIENT_TOKEN"):
        with open(os.path.expanduser(path)) as f:
            os.environ["HATCHET_CLIENT_TOKEN"] = f.read().strip()


_token_from_file()
# A model host is watched from outside: serve /health and /metrics unless told not to.
os.environ.setdefault("HATCHET_CLIENT_WORKER_HEALTHCHECK_ENABLED", "true")
hatchet = Hatchet()

keep = result_keep.Keep()
_lock = threading.Lock()          # one model call at a time, and the idle check
_manager: Optional[llama_server.Manager] = None
_backends_mtime = -1.0


def manager() -> Optional[llama_server.Manager]:
    """The llama-server manager, re-read when the backends file changes."""
    global _manager, _backends_mtime
    try:
        mtime = os.stat(llama_server.BACKENDS_FILE).st_mtime
    except OSError:
        mtime = 0.0
    if mtime != _backends_mtime:
        if _manager:
            _manager.stop()
        cfg = llama_server.load_config() if mtime else {}
        _manager = llama_server.Manager(cfg, OLLAMA_HOST) if cfg.get("models") else None
        _backends_mtime = mtime
    return _manager


def run_model(inp: GenerateInput, should_stop) -> dict:
    """The chat on llama-server when the backends file lists the model (text
    only), else on Ollama; llama-server failing to start falls back to Ollama."""
    mgr = manager()
    max_runtime = inp.max_runtime_s or None
    if mgr and mgr.handles(inp.model) and llama_server.supports(inp.messages):
        try:
            mgr.ensure(inp.model, inp.options.get("num_ctx") or 0)
        except (llama_server.BackendUnavailable, OSError, ValueError) as e:
            print(f"llama-server unavailable ({e}); using ollama", flush=True)
            mgr.stop()
        else:
            mc = mgr.model_config(inp.model)
            body, _ = llama_server.build_request(inp.messages, inp.think, inp.options, mc.get("defaults"),
                                                 mc.get("chat_template_kwargs"))
            try:
                result = llama_server.call(mgr.port, body, max_runtime=max_runtime, should_stop=should_stop)
            finally:
                mgr.touch()
            result["backend"] = "llama-server"
            result["engine_version"] = engines.engine_version("llama-server", OLLAMA_HOST, mgr.config.get("binary"))
            return result
    if mgr:
        mgr.stop()  # free its memory before Ollama loads a model
    result = call_ollama(OLLAMA_HOST, inp.model, inp.messages, think=inp.think, options=inp.options or None,
                         should_stop=should_stop, **({"max_runtime": max_runtime} if max_runtime else {}))
    result["backend"] = "ollama"
    result["engine_version"] = engines.engine_version("ollama", OLLAMA_HOST)
    return result


@hatchet.task(
    name=TASK_NAME,
    input_validator=GenerateInput,
    # Short, and kept STALL_S ahead while the call runs (keepalive.py): a run this worker
    # stopped working on times out within STALL_S and is retried, not held for MAX_RUN_S.
    execution_timeout=timedelta(seconds=keepalive.first_timeout(STALL_S, MAX_RUN_S)),
    schedule_timeout=timedelta(seconds=MAX_WAIT_S),
    retries=1,
)
def llm_generate(inp: GenerateInput, ctx: Context) -> dict:
    t0 = time.monotonic()
    # The task run's external id is the same on every retry of this run (only
    # retry_count changes), so only a retry of this same run can hit the keep.
    run_id = ctx.task_run_id or ctx.workflow_run_id
    request = inp.model_dump(mode="json")
    kept = keep.get(run_id, request)
    if kept is not None:
        print(f"{ctx.workflow_run_id}: attempt {ctx.attempt_number} answered from the result kept "
              f"for {run_id} ({inp.model})", flush=True)
        return kept
    job = {"project": inp.project, "model": inp.model, "lane": "hatchet"}
    alive = keepalive.Keepalive(lambda s: ctx.refresh_timeout(timedelta(seconds=s)), STALL_S, MAX_RUN_S,
                                every_s=KEEPALIVE_EVERY_S)
    try:
        with alive, _lock:
            result = run_model(inp, should_stop=lambda: ctx.is_cancelled)
    except BaseException:
        metrics.record_outcome(job, "failed", time.monotonic() - t0)
        raise
    result["worker"] = WORKER_NAME
    # Counts and timings into Llocket's stats file, so the host's Llocket API
    # serves them at /metrics as for its own jobs (tokens, speeds, busy time).
    metrics.record_outcome(job, "done", time.monotonic() - t0, {
        "prompt_eval_count": result.get("prompt_eval_count"), "eval_count": result.get("eval_count"),
        "prompt_eval_duration_ns": result.get("prompt_eval_duration"), "eval_duration_ns": result.get("eval_duration"),
        "draft_n_accepted": result.get("draft_n_accepted"), "backend": result.get("backend")})
    # Kept before it is returned, so a retry of this run finds it if delivery fails.
    if not ctx.is_cancelled:
        keep.put(run_id, request, result)
    # Metadata only: never the messages or the reply.
    print(f"{ctx.workflow_run_id}: {inp.model} on {result['backend']}, "
          f"{result.get('prompt_eval_count')}+{result.get('eval_count')} tokens, "
          f"{time.monotonic() - t0:.0f}s", flush=True)
    return result


def labels() -> list[WorkerLabel]:
    out = {"host": WORKER_NAME}
    mgr = manager()
    for model in sorted((mgr.config.get("models") or {}) if mgr else {}):
        out[f"model:{model}"] = 1
    out.update(json.loads(os.environ.get("LLOCKET_WORKER_LABELS") or "{}"))
    return [WorkerLabel(key=k, value=v) for k, v in out.items()]


def idle_loop() -> None:
    """Stop an idle llama-server, so its memory is free between bursts."""
    while True:
        time.sleep(IDLE_CHECK_S)
        if _lock.acquire(blocking=False):
            try:
                mgr = manager()
                if mgr and mgr.idle_tick():
                    print("llama-server idle, stopped", flush=True)
            finally:
                _lock.release()


def _my_worker_ids() -> list:
    """This worker's id in the engine: by name, ignoring past (inactive) ones."""
    return [w.metadata.id for w in hatchet.workers.list()
            if w.name == WORKER_NAME and not str(w.status).upper().endswith("INACTIVE")]


def power_loop(guard: power_guard.Guard) -> None:
    """Pause the worker in Hatchet while the UPS is on battery: a running
    call finishes, no new one starts."""
    paused = False
    while True:
        power = guard.check()
        power_guard.write_state(power)
        if power["paused"] != paused:
            try:
                for wid in _my_worker_ids():
                    (hatchet.workers.pause if power["paused"] else hatchet.workers.unpause)(wid)
                paused = power["paused"]
                print(("UPS on battery: worker paused" if paused else "mains is back: worker resumed"), flush=True)
            except Exception as e:  # the engine may be unreachable; try again next round
                print(f"could not {'pause' if power['paused'] else 'resume'} the worker: {e}", flush=True)
        time.sleep(POWER_CHECK_S)


def main() -> None:
    keep.prune()
    mgr = manager()
    if mgr and mgr.reap_stale():
        print("stopped a llama-server left running by a previous worker", flush=True)
    threading.Thread(target=idle_loop, daemon=True).start()
    guard = power_guard.Guard.from_env()
    if guard.enabled:
        threading.Thread(target=power_loop, args=(guard,), daemon=True).start()
    worker = hatchet.worker(WORKER_NAME, slots=1, labels=labels(), workflows=[llm_generate])
    print(f"hatchet worker {WORKER_NAME}: {TASK_NAME}, 1 slot, models: "
          f"{', '.join(sorted(mgr.config['models'])) if mgr else 'ollama only'}", flush=True)
    worker.start()


if __name__ == "__main__":
    sys.exit(main())
