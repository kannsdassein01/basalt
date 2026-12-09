"""Supervised CPU engine: Basalt owns the llama-server lifecycle (v4/v5).

Lifecycle via the lifeline pattern (lifeline.popen: PR_SET_PDEATHSIG=SIGKILL +
process group — a Basalt crash kills the child kernel-side; reap covers the clean
stop). ONE supervisor thread (started once, never from the watch loop — review
V4-4), restart with backoff + engine_restarts counter, state machine under a lock
(V4-5). CPU controls: start values via preexec_fn (composed by lifeline:144 — all
threads inherit), runtime changes via a TID sweep over /proc/<pid>/task/* (review
V4-1: sched_setaffinity(pid) would hit ONLY the main thread). threads = controlled
restart (-t N; llama-server has no runtime knob). Engine start is wired AFTER
serve() in a daemon thread and never raises into the main path (V4-6/V4-20).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request

from serve.engine import lifeline


class CpuEngine:
    RESTART_BACKOFF_S = 5.0        # between restart attempts (V4-4: no hot loop)
    MAX_START_TRIES = 3            # then state=failed (not failed-forever: V4-19 → manually restartable)

    def __init__(self, backend, process: dict, health_poll_s: float = 2.0, restart_grace_s: float = 10.0):
        self.be = backend                     # CpuBackend (attach_engine wired in server.py)
        self.p = process
        self.health_poll_s = health_poll_s
        self.restart_grace_s = restart_grace_s    # health deadline = *3 (decider scale; != ENGINE_READY_S 900)
        self.state = "stopped"                # starting | running | restarting | stopped | failed (V4-22: fixed)
        self.engine_restarts = 0              # BS7: restart storms visible in /metrics
        self._child: subprocess.Popen | None = None
        self._lock = threading.RLock()        # V4-5: around start/stop/restart/sweep
        self._stop = threading.Event()        # set ONLY on a real shutdown (V4-5)
        self._supervisor: threading.Thread | None = None   # ONE thread, started once (V4-4)

    # ---- start values: preexec composed by lifeline._child_setup (lifeline.py:144) ----
    def _preexec(self):
        def setup():
            if self.p.get("nice") is not None:
                try:
                    os.setpriority(os.PRIO_PROCESS, 0, int(self.p["nice"]))
                except PermissionError:
                    pass                      # 0.1d finding respected; the snapshot shows the actual state
            if self.p.get("cores"):
                try:
                    os.sched_setaffinity(0, set(int(c) for c in self.p["cores"]))
                except OSError:
                    pass
        return setup

    def argv(self, threads: int | None = None) -> list[str]:
        p = self.p
        return [p["binary"], "-m", p["model"],
                "--port", str(p.get("port", 8093)), "--host", p.get("host", "127.0.0.1"),
                "-ngl", "0", "-t", str(threads or p.get("threads", 16)),
                "-c", str(p.get("ctx", 32768)), "-np", str(p.get("np", 4)),
                "-b", str(p.get("batch", 8192)), "-ub", str(p.get("ubatch", 8192)),
                "--no-webui"]

    def _env(self) -> dict | None:
        env = self.p.get("env")               # V4-14: optional dict, merged over os.environ
        if not env:
            return None
        merged = dict(os.environ)
        merged.update({str(k): str(v) for k, v in env.items()})
        return merged

    def _health_url(self) -> str:
        # V4-16: health URL from the process block, NOT from urls[0]
        host = self.p.get("host", "127.0.0.1")
        if host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        return f"http://{host}:{self.p.get('port', 8093)}/health"

    def _spawn(self, threads: int | None = None) -> None:
        """Start the child + wait for health. Does NOT raise — sets state=failed instead."""
        self.state = "starting"
        try:
            self._child = lifeline.popen(self.argv(threads), preexec_fn=self._preexec(),
                                         env=self._env())
            self._wait_health()
        except (OSError, RuntimeError) as e:   # V4-6: one sidecar dying never kills the server
            self.state = "failed"
            print(f"[cpu-engine] {self.be.name}: start failed: {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
            self._child = None
            return
        self.state = "running"
        self._sweep_threads()                  # V4-1: llama-server spawns threads while loading

    def _wait_health(self) -> None:
        deadline = time.monotonic() + self.restart_grace_s * 3
        url = self._health_url()
        while time.monotonic() < deadline:
            if self._stop.is_set():
                return
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(self.health_poll_s)
        raise RuntimeError(f"engine {self.be.name!r}: /health never ok")

    def _supervise(self) -> None:
        """THE only supervisor thread (V4-4): crash/unhealthy → restart with backoff."""
        while not self._stop.wait(self.health_poll_s):
            with self._lock:
                child = self._child
                if child is None:
                    continue
                if child.poll() is not None:               # crash
                    self.engine_restarts += 1
                    self.state = "restarting"              # V4-22: observable during backoff
                elif not self._healthy_now():              # V4-19: alive but unhealthy
                    self.engine_restarts += 1
                    self.state = "restarting"
                else:
                    continue
            self._stop.wait(self.RESTART_BACKOFF_S)
            with self._lock:
                if not self._stop.is_set():
                    self._terminate_child()
                    self._spawn()

    def _healthy_now(self) -> bool:
        try:
            with urllib.request.urlopen(self._health_url(), timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def start_engine(self, threads: int | None = None) -> None:
        """One-time entry point (server.py, AFTER serve(), daemon thread — V4-6/V4-20)."""
        with self._lock:
            if self._supervisor is not None and self._supervisor.is_alive():
                return                                  # V4-4: never a second supervisor
            self._stop.clear()                         # V4-5
            self._spawn(threads)
            self._supervisor = threading.Thread(target=self._supervise, daemon=True,
                                                name=f"cpu-engine-{self.be.name}")
            self._supervisor.start()

    def restart(self, threads: int | None = None) -> None:
        """Controlled restart (threads change, V4-5): supervision is KEPT."""
        with self._lock:
            self._stop.clear()
            self._terminate_child()
            self._spawn(threads)

    def stop(self) -> None:
        """Real shutdown (server stop path): end the supervisor, child terminate→kill→wait."""
        with self._lock:
            self._stop.set()
            self._terminate_child()
            self.state = "stopped"

    def _terminate_child(self) -> None:
        child, self._child = self._child, None
        if child is None:
            return
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)                      # V4-5: kill is ALWAYS followed by wait (no zombie)

    def _tids(self) -> list[int]:
        if self._child is None:
            return []
        try:
            return [int(t) for t in os.listdir(f"/proc/{self._child.pid}/task")]
        except OSError:
            return []

    def _sweep_threads(self) -> None:
        """V4-1: runtime changes hit ALL threads (main thread + compute threads)."""
        with self._lock:
            tids = self._tids()
            if self.p.get("nice") is not None:
                for t in tids:
                    try:
                        os.setpriority(os.PRIO_PROCESS, t, int(self.p["nice"]))
                    except (PermissionError, ProcessLookupError):
                        pass
            if self.p.get("cores"):
                mask = set(int(c) for c in self.p["cores"])
                for t in tids:
                    try:
                        os.sched_setaffinity(t, mask)
                    except (OSError, ProcessLookupError):
                        pass

    def set_cores(self, cores: list[int]) -> None:     # immediate, ALL TIDs (V4-1)
        with self._lock:
            self.p["cores"] = [int(c) for c in cores]
            self._sweep_threads()

    def set_nice(self, nice: int) -> None:             # immediate, ALL TIDs; lowering needs CAP_SYS_NICE
        with self._lock:
            self.p["nice"] = int(nice)
            self._sweep_threads()

    def set_threads(self, threads: int) -> None:       # controlled restart WITH supervision (V4-5)
        self.p["threads"] = int(threads)
        self.restart(threads=threads)

    def engine_snapshot(self) -> dict:                 # V4-7: ONE authority for state/pid
        with self._lock:
            child = self._child
            return {"state": self.state,
                    "pid": child.pid if child is not None and child.poll() is None else None,
                    "engine_restarts": self.engine_restarts}   # V4-15: no dead PID