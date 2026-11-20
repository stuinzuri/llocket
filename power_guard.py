"""Optional power awareness: don't start new jobs while a UPS runs on battery.

Off unless LLOCKET_NUT_SERVER (host or host:port of a NUT server) and
LLOCKET_NUT_UPS (the UPS's name there) are set and LLOCKET_PAUSE_ON_BATTERY is
"1". The worker asks the NUT server for `ups.status` over NUT's plain-text
protocol (no NUT software needed here). While the status has OB (on battery),
the worker starts nothing; a job already running finishes. After mains returns
the pause holds for LLOCKET_POWER_RESUME_DELAY_S (default 120), so flickering
power doesn't toggle it. An unreachable NUT server never pauses the queue: a
monitoring fault mustn't stop work.

The worker writes its state to LLOCKET_POWER_STATE (default
~/llocket/run/power.json) for the metrics (llocket_power_*).
"""
from __future__ import annotations

import json
import os
import socket
import time
from typing import Optional

DEFAULT_PORT = 3493
STATE_PATH = os.environ.get("LLOCKET_POWER_STATE", os.path.expanduser("~/llocket/run/power.json"))


def ups_status(server: str, ups: str, timeout: float = 3.0) -> Optional[str]:
    """The UPS's `ups.status` ("OL", "OB DISCHRG", ...) from a NUT server, None when it can't be read."""
    host, _, port = server.partition(":")
    try:
        with socket.create_connection((host, int(port or DEFAULT_PORT)), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(f"GET VAR {ups} ups.status\n".encode())
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(256)
                if not chunk:
                    break
                data += chunk
            s.sendall(b"LOGOUT\n")
    except (OSError, ValueError):
        return None
    parts = data.decode(errors="replace").strip().split('"')
    if data.startswith(b"VAR ") and len(parts) >= 2:
        return parts[1]
    return None


class Guard:
    """Whether the worker should hold off starting jobs. check() is cheap: it asks NUT at most every ttl_s."""

    def __init__(self, server: str = "", ups: str = "", enabled: bool = False, resume_delay_s: float = 120.0,
                 ttl_s: float = 10.0, read=ups_status):
        self.server, self.ups, self.resume_delay_s, self.ttl_s, self.read = server, ups, resume_delay_s, ttl_s, read
        self.enabled = bool(enabled and server and ups)
        self.status: Optional[str] = None
        self.last_read = -1e9
        self.on_battery_until = -1e9          # paused while now < this
        self.since: Optional[float] = None    # when the current pause began

    @classmethod
    def from_env(cls) -> "Guard":
        return cls(os.environ.get("LLOCKET_NUT_SERVER", ""), os.environ.get("LLOCKET_NUT_UPS", ""),
                   os.environ.get("LLOCKET_PAUSE_ON_BATTERY") == "1",
                   float(os.environ.get("LLOCKET_POWER_RESUME_DELAY_S", "120")))

    def check(self, now: Optional[float] = None) -> dict:
        """{"enabled", "paused", "on_battery", "status", "since"}: paused is True from the first OB reading until
        resume_delay_s after the last one."""
        now = time.time() if now is None else now
        if not self.enabled:
            return {"enabled": False, "paused": False, "on_battery": False, "status": None, "since": None}
        if now - self.last_read >= self.ttl_s:
            self.last_read = now
            self.status = self.read(self.server, self.ups)
        on_battery = bool(self.status) and "OB" in self.status.split()
        if on_battery:
            self.on_battery_until = now + self.resume_delay_s
        paused = on_battery or now < self.on_battery_until
        if paused and self.since is None:
            self.since = now
        elif not paused:
            self.since = None
        return {"enabled": True, "paused": paused, "on_battery": on_battery, "status": self.status, "since": self.since}


def write_state(state: dict, path: Optional[str] = None, now: Optional[float] = None) -> None:
    """Keep the worker's view for the metrics. Never raises."""
    try:
        path = path or STATE_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({**state, "at": round(time.time() if now is None else now, 3)}, f)
        os.replace(tmp, path)
    except (OSError, ValueError):
        pass


def read_state(path: Optional[str] = None, now: Optional[float] = None, max_age_s: float = 300.0) -> Optional[dict]:
    """The worker's last written state, None when absent or stale (the worker isn't running)."""
    try:
        with open(path or STATE_PATH) as f:
            state = json.load(f)
    except (OSError, ValueError):
        return None
    if (time.time() if now is None else now) - float(state.get("at") or 0) > max_age_s:
        return None
    return state
