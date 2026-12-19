"""Shared primitives for Llocket's filesystem-as-queue mechanism.

Every individual file write goes through write-to-temp-then-rename (never
an in-place overwrite); every job-state transition is one whole-directory
rename (never separate renames of sibling files). See README.md for the
design rationale (NFS rename atomicity, sync-mode NFS export, why SQLite
isn't the source of truth here).
"""

import json
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request

# Both overridable via env var so worker.py/api.py can run fully offline
# against a local directory + local Ollama for development (e.g. away
# from the production host/queue) without touching the real queue. The
# defaults are the production paths -- nothing changes for a real
# deployment, which sets neither var.
QUEUE_ROOT = os.environ.get("LLOCKET_QUEUE_ROOT", os.path.expanduser("~/llocket/nas/queue"))
OLLAMA_HOST = os.environ.get("LLOCKET_OLLAMA_HOST", "http://localhost:11437")
# Local (never on the queue's network share) Unix datagram socket the worker
# listens on: the API pings it after publishing a job so the worker claims it
# at once instead of at its next poll. Empty disables it (poll only).
WAKE_SOCKET = os.environ.get("LLOCKET_WAKE_SOCKET", os.path.expanduser("~/llocket/run/worker-wake.sock"))
# Finished jobs (done/ and failed/) are transient: removed this many days
# after their last update. 0 disables pruning.
RETENTION_DAYS = float(os.environ.get("LLOCKET_RETENTION_DAYS", "14"))

# A job may reference the output of jobs it depends on:
#   "{{output:<job_id>}}" anywhere in a message's content is replaced, when
#   the job is claimed, by that dependency's output content (the reply text;
#   native thinking is a separate field and never substituted).
PLACEHOLDER = re.compile(r"\{\{output:([0-9A-Za-z_-]+)\}\}")
STATES = ("queued", "running", "done", "failed")

# Lanes (see README "Lanes"): "standard" jobs run in priority order; a
# "backlog" job runs only when no standard job is runnable, and is cut off
# after BACKLOG_DEFAULT_RUNTIME_S (or what it asked for, up to
# BACKLOG_MAX_RUNTIME_S) so the work it holds up waits at most that long.
LANES = ("standard", "backlog")
BACKLOG_DEFAULT_RUNTIME_S = float(os.environ.get("LLOCKET_BACKLOG_DEFAULT_RUNTIME_S", "600"))
BACKLOG_MAX_RUNTIME_S = float(os.environ.get("LLOCKET_BACKLOG_MAX_RUNTIME_S", "1800"))


class RuntimeLimitExceeded(Exception):
    """A call ran past its job's max_runtime_s and was cut off."""


def effective_max_runtime(lane: str, requested=None):
    """Seconds a job may run, or None for no limit. Backlog jobs always have
    one: what it asked for, at most BACKLOG_MAX_RUNTIME_S, else
    BACKLOG_DEFAULT_RUNTIME_S. A standard job has one only if it asked."""
    if lane == "backlog":
        return min(float(requested), BACKLOG_MAX_RUNTIME_S) if requested else BACKLOG_DEFAULT_RUNTIME_S
    return float(requested) if requested else None


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_queue_dirs() -> None:
    for sub in (".incoming", "queued", "running", "done", "failed"):
        os.makedirs(os.path.join(QUEUE_ROOT, sub), exist_ok=True)


def atomic_write_json(dir_path: str, filename: str, data: dict) -> None:
    """Write JSON to `filename` in `dir_path` via temp-file-then-rename --
    a reader never sees a partial/torn file under the real name."""
    real_path = os.path.join(dir_path, filename)
    tmp_path = real_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp_path, real_path)  # atomic, same filesystem


def read_json(dir_path: str, filename: str) -> dict:
    with open(os.path.join(dir_path, filename)) as f:
        return json.load(f)


def call_ollama(
    host: str,
    model: str,
    messages: list,
    think: bool = False,
    options: dict = None,
    stall_timeout: float = 600.0,
    max_runtime: float = None,
    should_stop=None,
) -> dict:
    """Streaming chat call -- NOT the non-streaming form this started as.
    A real job can run tens of minutes to over an hour; a single
    non-streaming urlopen(timeout=N) is a hard cap on *total* call
    duration, which would kill every real production job outright.
    Streaming with urllib's per-read socket timeout gives a "stall
    detector, re-armed per chunk" semantics instead -- generation can run
    indefinitely as long as *some* byte arrives at least every
    stall_timeout seconds.

    `think=False` by default -- leaving this unset lets a thinking-
    capable model burn its whole num_predict budget on reasoning tokens
    and emit content="" with done_reason="length" on a small test
    budget, which looks like a silent failure but isn't one. Production
    callers with a real (large) num_ctx/num_predict budget should pass
    think=True if they want native thinking captured separately
    (message.thinking) rather than disabled.

    `options` is passed through to Ollama verbatim (num_predict,
    temperature, top_p, repeat_penalty, num_ctx, whatever) -- stays a
    generic pass-through rather than named parameters so a job's
    input.json can carry any sampling_options dict without this function
    needing to know every possible key in advance.

    Returns a dict shaped like Ollama's own non-streaming response
    (aggregated message.content/message.thinking, done_reason, and the
    usual stats fields) so callers don't need to know streaming was used
    internally.

    `max_runtime` (seconds, None = no limit) caps the whole call, model
    load included: past it the stream is closed (Ollama stops generating)
    and RuntimeLimitExceeded is raised.

    `should_stop` (a zero-argument callable, None = never) is asked every
    STOP_POLL_S from the moment the request is sent, so also while the
    model loads and reads the prompt with nothing streamed yet. When it
    returns True the connection is shut down (Ollama stops generating) and
    llama_server.Stopped is raised, as llama_server.call does."""
    payload = {"model": model, "messages": messages, "stream": True, "think": think}
    if options:
        payload["options"] = options

    req = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )

    started = time.monotonic()
    timeout = min(stall_timeout, max_runtime) if max_runtime else stall_timeout
    if should_stop is not None:
        return _stoppable(req, timeout, started, max_runtime, should_stop)
    try:
        return _stream_chat(req, timeout, started, max_runtime)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        # a read that timed out because the runtime cap ran out (not a stall)
        if max_runtime and time.monotonic() - started >= max_runtime - 1:
            raise RuntimeLimitExceeded(f"stopped after {max_runtime:.0f}s (the job's max_runtime_s)") from e
        raise


# How often should_stop is asked while a call runs.
STOP_POLL_S = 0.5


class StopWatch:
    """Lets a streaming HTTP call be stopped at any moment, waiting for the
    first byte included. Open the request with .open (urllib's own handling:
    proxies, errors, responses), inside `with` the watch: a thread asks
    should_stop() every STOP_POLL_S and, when it returns True, shuts the
    call's socket down. Unlike close(), shutdown wakes a recv() blocked in
    another thread (it returns end-of-stream) on Linux and macOS alike, and
    the server sees the connection end at once. The read then ends or
    raises; the caller checks .stopped and raises llama_server.Stopped."""

    def __init__(self, should_stop):
        self.should_stop = should_stop
        self.stopped = False
        self._sock = None
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = None
        import http.client

        watch = self

        class Conn(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                watch._attach(self.sock)

        class Handler(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(Conn, req)

        self.open = urllib.request.build_opener(Handler).open

    def __enter__(self):
        self._thread = threading.Thread(target=self._watch, name="llocket-stop-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        self._thread.join()
        return False

    def _watch(self) -> None:
        while not self._done.wait(STOP_POLL_S):
            try:
                stop = self.should_stop()
            except Exception:  # noqa: BLE001 -- a broken check never stops a call
                stop = False
            if stop:
                with self._lock:
                    self.stopped = True
                    self._shut()
                return

    def _attach(self, sock) -> None:
        with self._lock:
            self._sock = sock
            if self.stopped:
                self._shut()

    def _shut(self) -> None:
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already closed


def _stoppable(req, timeout: float, started: float, max_runtime, should_stop) -> dict:
    from llama_server import Stopped
    try:
        with StopWatch(should_stop) as watch:
            try:
                result = _stream_chat(req, timeout, started, max_runtime, watch.open, should_stop)
            except Exception as e:  # noqa: BLE001 -- whatever the shut-down socket made the read raise
                if watch.stopped:
                    raise Stopped("stopped by the caller") from e
                raise
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        if max_runtime and time.monotonic() - started >= max_runtime - 1:
            raise RuntimeLimitExceeded(f"stopped after {max_runtime:.0f}s (the job's max_runtime_s)") from e
        raise
    if watch.stopped:  # stopped as the stream ended: the reply may be cut short
        raise Stopped("stopped by the caller")
    return result


def _stream_chat(req, timeout: float, started: float, max_runtime, open_url=None, should_stop=None) -> dict:
    content_parts = []
    thinking_parts = []
    final: dict = {}
    if open_url is None:
        open_url = urllib.request.urlopen
    with open_url(req, timeout=timeout) as resp:
        for line in resp:
            if max_runtime and time.monotonic() - started > max_runtime:
                raise RuntimeLimitExceeded(f"stopped after {max_runtime:.0f}s (the job's max_runtime_s)")
            if should_stop is not None and should_stop():
                from llama_server import Stopped
                raise Stopped("stopped by the caller")
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "error" in obj:
                raise OSError(f"Ollama stream error: {obj['error']}")
            message = obj.get("message", {}) or {}
            content_parts.append(message.get("content") or "")
            thinking_parts.append(message.get("thinking") or "")
            if obj.get("done"):
                final = obj

    return {
        "message": {"content": "".join(content_parts), "thinking": "".join(thinking_parts) or None},
        "done_reason": final.get("done_reason"),
        "prompt_eval_count": final.get("prompt_eval_count"),
        "eval_count": final.get("eval_count"),
        "total_duration": final.get("total_duration"),
        "load_duration": final.get("load_duration"),
        "prompt_eval_duration": final.get("prompt_eval_duration"),
        "eval_duration": final.get("eval_duration"),
    }


# Fields of job.json and input.json that make two jobs "identical": everything
# the caller asked for. Ids, times, status and counters are left out.
FINGERPRINT_JOB_FIELDS = ("project", "purpose", "model", "host", "priority", "lane", "max_runtime_s",
                          "dedupe_key", "depends_on", "max_attempts")
FINGERPRINT_INPUT_FIELDS = ("messages", "think", "sampling_options")


def fingerprint(job: dict, input_doc: dict) -> str:
    """SHA-256 over a job's full request: its input and every setting the
    caller chose. Two jobs with the same fingerprint would make the same call."""
    import hashlib
    doc = {**{k: job.get(k) for k in FINGERPRINT_JOB_FIELDS},
           **{k: input_doc.get(k) for k in FINGERPRINT_INPUT_FIELDS}}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def job_fingerprint(job_dir: str) -> str:
    """A stored job's fingerprint: from job.json, or computed for a job
    queued before fingerprints were recorded. "" if its files can't be read."""
    try:
        job = read_json(job_dir, "job.json")
        return job.get("fingerprint") or fingerprint(job, read_json(job_dir, "input.json"))
    except (FileNotFoundError, ValueError):
        return ""


def find_identical(project: str, fp: str):
    """(state, job id) of a queued or running job of this project with this
    fingerprint, oldest first, or (None, None)."""
    for state in ("running", "queued"):
        root = os.path.join(QUEUE_ROOT, state)
        if not os.path.isdir(root):
            continue
        for job_id in sorted(os.listdir(root)):
            path = os.path.join(root, job_id)
            try:
                if read_json(path, "job.json").get("project") != project:
                    continue
            except (FileNotFoundError, ValueError):
                continue
            if job_fingerprint(path) == fp:
                return state, job_id
    return None, None


def job_state(job_id: str):
    """(state, path) of a job by id, or (None, None) if it doesn't exist."""
    for state in STATES:
        path = os.path.join(QUEUE_ROOT, state, job_id)
        if os.path.isdir(path):
            return state, path
    return None, None


def placeholders_in(messages: list) -> set:
    found = set()
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            found.update(PLACEHOLDER.findall(content))
    return found


def input_chars(messages: list) -> int:
    """Characters of message text as submitted, not counting {{output:<id>}}
    placeholders (their size isn't known until the dependency finishes)."""
    total = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            total += len(PLACEHOLDER.sub("", content))
    return total


def substitute_outputs(messages: list, outputs: dict) -> list:
    """Copy of messages with every {{output:<id>}} replaced by outputs[id]."""
    def repl(m):
        return outputs[m.group(1)]
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), str):
            m["content"] = PLACEHOLDER.sub(repl, m["content"])
        out.append(m)
    return out


def resolve_dependencies(job: dict, messages: list) -> list:
    """Substitute {{output:<id>}} placeholders with the dependencies' output
    content. Records what was substituted in job['resolved_dependencies']."""
    deps = job.get("depends_on") or []
    if not deps:
        return messages
    outputs = {}
    for d in deps:
        state, path = job_state(d)
        if state != "done":
            raise RuntimeError(f"dependency {d} is {state or 'missing'} at claim time")
        out = read_json(path, "output.json")
        if out.get("content_purged"):
            purged_at = read_json(path, "job.json").get("content_purged_at", "?")
            raise RuntimeError(f"dependency {d}'s output was purged (at {purged_at}) before this job "
                               "ran -- its client purged it too early; resubmit the dependency")
        outputs[d] = out.get("content", "")
    job["resolved_dependencies"] = {d: len(v) for d, v in outputs.items()}
    return substitute_outputs(messages, outputs)


def prune_finished(retention_days: float = RETENTION_DAYS, now: float = None) -> list:
    """Remove done/ and failed/ jobs whose last update is older than
    retention_days. Returns the removed job ids."""
    if retention_days <= 0:
        return []
    cutoff = (now if now is not None else time.time()) - retention_days * 86400
    removed = []
    for state in ("done", "failed"):
        root = os.path.join(QUEUE_ROOT, state)
        if not os.path.isdir(root):
            continue
        for job_id in os.listdir(root):
            path = os.path.join(root, job_id)
            try:
                updated = read_json(path, "job.json").get("updated_at")
                ts = time.mktime(time.strptime(updated, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
            except (OSError, ValueError, TypeError):
                ts = os.path.getmtime(path)
            if ts < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                removed.append(job_id)
    return removed


def dependents_pending(job_id: str) -> list:
    """Queued/running jobs that depend on job_id (and so still need its output)."""
    pending = []
    for state in ("queued", "running"):
        root = os.path.join(QUEUE_ROOT, state)
        if not os.path.isdir(root):
            continue
        for other in os.listdir(root):
            try:
                deps = read_json(os.path.join(root, other), "job.json").get("depends_on") or []
            except (OSError, ValueError):
                continue
            if job_id in deps:
                pending.append(other)
    return sorted(pending)


def _scrub(path: str) -> int:
    """Best effort: overwrite a file's bytes in place with zeros and fsync
    before it's replaced or removed. On copy-on-write or snapshotting
    storage the old blocks may still survive; this narrows, not closes, the
    window. Returns the number of bytes overwritten."""
    size = os.path.getsize(path)
    with open(path, "r+b") as f:
        f.write(b"\0" * size)
        f.flush()
        os.fsync(f.fileno())
    return size


def purge_content(job_dir: str) -> dict:
    """Drop a finished job's content -- prompt messages, output text,
    thinking -- keeping its metadata (job.json, stats). Each content file is
    scrubbed (zero-overwritten, fsynced) and then replaced by a copy without
    the content, or removed. job.json records when and what was purged."""
    purged = []
    for name, keys in (("input.json", {"messages": []}),
                       ("output.json", {"content": "", "thinking": None})):
        path = os.path.join(job_dir, name)
        if not os.path.isfile(path):
            continue
        doc = read_json(job_dir, name)
        doc.update(keys)
        doc["content_purged"] = True
        nbytes = _scrub(path)
        atomic_write_json(job_dir, name, doc)
        purged.append({"file": name, "bytes_scrubbed": nbytes})
    for name in ("response.raw.jsonl",):
        path = os.path.join(job_dir, name)
        if os.path.isfile(path):
            nbytes = _scrub(path)
            os.remove(path)
            purged.append({"file": name, "bytes_scrubbed": nbytes, "removed": True})
    job = read_json(job_dir, "job.json")
    job["content_purged_at"] = now_iso()
    job["content_purged_files"] = purged
    atomic_write_json(job_dir, "job.json", job)
    return job


def wake_worker() -> bool:
    """Tell an idle worker a job was just queued. Best-effort and safe from
    any thread or process (each ping is one datagram); False when no worker
    is listening, which only means the job waits for the next poll."""
    import socket
    if not WAKE_SOCKET:
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.setblocking(False)
            s.sendto(b"1", WAKE_SOCKET)
        return True
    except OSError:
        return False


class WakeListener:
    """The worker's side of wake_worker(): wait(t) sleeps up to t seconds and
    returns early when pinged. Falls back to a plain sleep if the socket
    can't be bound."""

    def __init__(self, path: str = None):
        import socket
        self.path = WAKE_SOCKET if path is None else path
        self.sock = None
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            try:
                os.unlink(self.path)   # left by a previous worker
            except FileNotFoundError:
                pass
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(self.path)
            sock.setblocking(False)
            self.sock = sock
        except OSError as e:
            print(f"wake socket unavailable ({e}); polling only")

    def wait(self, seconds: float) -> bool:
        """True when woken by a ping, False on timeout."""
        if self.sock is None:
            time.sleep(seconds)
            return False
        import select
        ready, _, _ = select.select([self.sock], [], [], seconds)
        if not ready:
            return False
        try:
            while True:   # drain: several pings mean the same thing
                self.sock.recv(16)
        except (BlockingIOError, OSError):
            pass
        return True
