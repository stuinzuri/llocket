"""Keep each finished result on disk for a while, so a retry of the same run
is answered at once instead of running the model again.

A run's result can finish here and still be lost on the way to the engine
(the engine unreachable while it is reported). The engine then times the run
out and retries it, and the host would make the whole answer again. Instead,
a finished result is written here before it is returned, filed by the run it
belongs to and the request it answers; when a retry of that run arrives with
the same request, the kept result is returned without calling the model.

The key is the run's own id (stable across its retries) plus a hash of the
request, so only a retry of the same run hits: a new run asking the same
thing again (for a fresh answer) always calls the model.

Settings (environment):

    LLOCKET_KEEP_DIR    where results are kept (default ~/llocket/run/keep)
    LLOCKET_KEEP_S      how long a result is kept, in seconds (default 24 h;
                        0 turns keeping off)
    LLOCKET_KEEP_MAX    most results kept, newest first (default 200)

One file per result, written to a temp file and renamed, mode 0600 in a
0700 directory. Expired files, and the oldest past the cap, are pruned on
each write and at start. A file that can't be read or parsed is a miss; a
write that fails is logged and never fails the run. Logs carry ids and hashes
only, never content. Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Callable, Mapping, Optional

DEFAULT_DIR = os.path.expanduser("~/llocket/run/keep")
DEFAULT_KEEP_S = 24 * 3600.0
DEFAULT_MAX = 200
SUFFIX = ".json"


def request_hash(request: Mapping[str, Any]) -> str:
    """sha256 over a canonical JSON of the whole request (every field)."""
    blob = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def key(run_id: str, request: Mapping[str, Any]) -> str:
    """The file name stem for this run and request."""
    return hashlib.sha256(f"{run_id}\n{request_hash(request)}".encode("utf-8")).hexdigest()


def _log(msg: str) -> None:
    print(msg, flush=True)


class Keep:
    def __init__(self, directory: Optional[str] = None, keep_s: Optional[float] = None,
                 max_count: Optional[int] = None, clock: Callable[[], float] = time.time,
                 log: Callable[[str], None] = _log):
        env = os.environ
        self.dir = os.path.expanduser(directory or env.get("LLOCKET_KEEP_DIR") or DEFAULT_DIR)
        self.keep_s = float(keep_s if keep_s is not None else env.get("LLOCKET_KEEP_S", DEFAULT_KEEP_S))
        self.max_count = int(max_count if max_count is not None else env.get("LLOCKET_KEEP_MAX", DEFAULT_MAX))
        self.clock, self.log = clock, log

    @property
    def enabled(self) -> bool:
        return self.keep_s > 0 and self.max_count > 0

    def _path(self, run_id: str, request: Mapping[str, Any]) -> str:
        return os.path.join(self.dir, key(run_id, request) + SUFFIX)

    def get(self, run_id: str, request: Mapping[str, Any]) -> Optional[dict]:
        """The kept result of this run for this request, or None. Never raises."""
        if not self.enabled or not run_id:
            return None
        path = self._path(run_id, request)
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
            if not isinstance(doc, dict) or not isinstance(doc.get("result"), dict):
                return None
            if self.clock() - float(doc.get("kept_at", 0)) > self.keep_s:
                return None
            if doc.get("run_id") != run_id or doc.get("request_hash") != request_hash(request):
                return None
            return doc["result"]
        except (OSError, ValueError, TypeError):
            return None

    def put(self, run_id: str, request: Mapping[str, Any], result: Mapping[str, Any]) -> bool:
        """Keep a finished result. Returns whether it was written. Never raises."""
        if not self.enabled or not run_id:
            return False
        tmp = ""
        try:
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            os.chmod(self.dir, 0o700)
            path = self._path(run_id, request)
            tmp = f"{path}.{os.getpid()}.tmp"
            now = self.clock()
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"run_id": run_id, "request_hash": request_hash(request), "kept_at": now,
                           "result": result}, f, ensure_ascii=False, default=str)
            os.chmod(tmp, 0o600)
            os.utime(tmp, (now, now))  # the file's age is the result's, for pruning
            os.replace(tmp, path)
        except (OSError, ValueError, TypeError) as e:
            self.log(f"could not keep the result of {run_id}: {e}")
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            return False
        self.prune(keep_path=path)
        return True

    def prune(self, keep_path: str = "") -> int:
        """Remove expired results, then the oldest past the cap (never `keep_path`, the one
        just written). Returns how many went. Never raises."""
        try:
            names = os.listdir(self.dir)
        except OSError:
            return 0
        now, entries, removed = self.clock(), [], 0
        for name in names:
            path = os.path.join(self.dir, name)
            try:
                mtime = os.stat(path).st_mtime
            except OSError:
                continue
            stale_tmp = name.endswith(".tmp") and now - mtime > 3600
            if name.endswith(SUFFIX) and (not self.enabled or now - mtime > self.keep_s) or stale_tmp:
                removed += self._remove(path)
            elif name.endswith(SUFFIX):
                entries.append((path == keep_path, mtime, path))
        entries.sort(reverse=True)
        for _, _, path in entries[max(self.max_count, 0):]:
            removed += self._remove(path)
        return removed

    @staticmethod
    def _remove(path: str) -> int:
        try:
            os.remove(path)
            return 1
        except OSError:
            return 0
