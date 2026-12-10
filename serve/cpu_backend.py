"""CPU sidecar backends: relay Basalt routes to OpenAI-compatible CPU servers.

A backend entry (config key "backends") is {name, urls, routes, models, timeout_s,
body_limit?, process?}. The handler matches a request's route — or, on /v1/chat/completions,
its model name — against the registry BEFORE model resolution and relays the request
verbatim: the body is read ONCE by the handler and handed here as raw bytes (review F1).
A relayed request takes no Turn, holds no slot and touches no VRAM state. Non-streaming
bodies only; a streaming request gets a 501 in Basalt's error taxonomy.

body_limit is the RESPONSE cap (review V4-8): the request cap is Basalt's global
ceiling (shared.max_payload, 256 MiB) plus a post-match per-backend check in the
handler — a per-backend REQUEST cap is structurally impossible before the match,
because the model name lives in the body.

With a "process" block (v4, supervised), serve/cpu_engine.py owns the llama-server
lifecycle; it attaches itself here (attach_engine) so snapshot() can report state/pid
from ONE authority (review V4-7). Without it, the entry is a pure relay (v3 behavior).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque

# Allowlist (review F6): ONLY these client headers are forwarded upstream.
_FWD_HEADERS = frozenset(("content-type", "accept", "anthropic-version", "anthropic-beta"))


class BackendError(Exception):
    """Every url failed: the last status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class CpuBackend:
    def __init__(self, entry: dict, shared_max_payload: int):
        self.name = entry["name"]
        self.urls = [u.rstrip("/") for u in entry["urls"]]
        self.routes = frozenset(entry.get("routes", ()))
        self.models = frozenset(entry.get("models", ()))
        self.timeout_s = float(entry.get("timeout_s", 30.0))
        # RESPONSE cap (V4-8). Request cap: global shared.max_payload + post-match check in the hook.
        self.body_limit = int(entry.get("body_limit", shared_max_payload))
        self._engine = None                    # CpuEngine or None (attach_engine — V4-7, ONE authority)
        self._lock = threading.Lock()          # F9: += is not atomic
        self.relayed = 0
        self.errors = 0
        self.latencies = deque(maxlen=1000)

    def attach_engine(self, engine) -> None:
        """Supervised mode: the CpuEngine becomes the single source for state/pid in snapshots."""
        self._engine = engine

    def handles_path(self, path: str) -> bool:
        return path in self.routes

    def handles_model(self, model: str | None) -> bool:
        return bool(model) and model in self.models

    def relay(self, method: str, raw_target: str, body: bytes, headers) -> tuple[int, str, bytes]:
        """Send raw_target (WITH query string, F7) + body to the first reachable url.

        `body` = raw bytes the handler read ONCE (F1). 4xx passes through verbatim
        (llama-server shape); 5xx/connect errors try the next url; all fail → last
        status (or 502) in Basalt's error shape. NO retry (BS8).
        """
        if not self.urls:
            raise BackendError(503, f"backend {self.name!r} has no urls")
        last_status, last_body = 502, self._err_body(f"backend {self.name!r}: no reachable url")
        for url in self.urls:
            req = urllib.request.Request(url + raw_target, data=body if method != "GET" else None, method=method)
            for k in _FWD_HEADERS:                     # allowlist only (F6)
                if k in headers:
                    req.add_header(k, headers[k])
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = resp.read(self.body_limit + 1)   # RESPONSE cap (V4-8)
                    if len(data) > self.body_limit:
                        raise BackendError(413, f"backend {self.name!r}: response exceeds body_limit")
                    self._account(t0)
                    return resp.status, resp.headers.get("Content-Type", "application/json"), data
            except urllib.error.HTTPError as e:
                data = e.read(self.body_limit + 1)
                if e.code < 500:
                    self._account(t0)
                    return e.code, e.headers.get("Content-Type", "application/json"), data
                last_status, last_body = e.code, data
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_status = 502
                last_body = self._err_body(f"backend {self.name!r}: {url} unreachable: {e}")
        with self._lock:
            self.errors += 1
        return last_status, "application/json", last_body

    def _account(self, t0: float) -> None:
        with self._lock:                              # F9
            self.relayed += 1
            self.latencies.append((time.monotonic() - t0) * 1000)

    @staticmethod
    def _err_body(message: str) -> bytes:
        return json.dumps({"error": {"type": "server_error", "message": message}}).encode()

    def snapshot(self) -> dict:
        with self._lock:
            s = sorted(self.latencies)
            relayed, errors = self.relayed, self.errors

        def pct(p: float):
            return round(s[min(len(s) - 1, int(len(s) * p))], 1) if s else None

        out = {"name": self.name, "relayed": relayed, "errors": errors,
               "latency_p50_ms": pct(0.5), "latency_p95_ms": pct(0.95), "urls": list(self.urls),
               "routes": sorted(self.routes), "models": sorted(self.models)}
        if self._engine is not None:                  # V4-7: ONE authority for state/pid
            out.update(self._engine.engine_snapshot())   # state, pid, engine_restarts
        return out