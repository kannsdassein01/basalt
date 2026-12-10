"""The supervised CPU engine: lifecycle, crash recovery, CPU controls, the control route, server-start wiring."""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.cpu_backend import CpuBackend  # noqa: E402
from serve.cpu_engine import CpuEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.startup import Shared  # noqa: E402

TMP = tempfile.TemporaryDirectory()
FAKE_DIR = Path(TMP.name)

# A stand-in for llama-server: serves /health, keeps one idle thread alive (a second TID for
# the V4-1 sweep), ignores every flag. Single-threaded HTTPServer: no per-request threads, so
# the TID list stays stable while the supervisor polls /health.
FAKE_MODULE = '''\
"""Fake llama-server for the engine lifecycle tests."""
import http.server
import sys
import threading


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path == "/health"
            body = b\'{"status": "ok"}\' if ok else b\'{}\'
            self.send_response(200 if ok else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    threading.Thread(target=threading.Event().wait, daemon=True).start()
    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
'''
(FAKE_DIR / "fake_llama_server.py").write_text(FAKE_MODULE)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def backend(name="decider", routes=(), models=()):
    return CpuBackend({"name": name, "urls": ["http://127.0.0.1:1"],
                       "routes": list(routes), "models": list(models)}, 256 * 1024 * 1024)


def process_block(port, **extra):
    """A valid supervised process block; the fake module runs via PYTHONPATH."""
    p = {"binary": sys.executable, "model": "fake_llama_server", "port": port,
         "host": "0.0.0.0", "env": {"PYTHONPATH": str(FAKE_DIR)}}
    p.update(extra)
    return p


def make_engine(be, port, **extra):
    eng = CpuEngine(be, process_block(port, **extra), health_poll_s=0.2, restart_grace_s=5.0)
    eng.RESTART_BACKOFF_S = 0.3          # instance shadow: tests must not wait the 5 s backoff
    be.attach_engine(eng)                # what the server wiring does (V4-7: ONE authority)
    return eng


def wait_until(pred, timeout=15.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def tids(pid):
    return [int(t) for t in os.listdir(f"/proc/{pid}/task")]


def cpus_allowed(tid):
    with open(f"/proc/{tid}/status") as f:
        for line in f:
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    return None


def nice_of(tid):
    with open(f"/proc/{tid}/stat") as f:
        rest = f.read()
    fields = rest[rest.rindex(")") + 2:].split()   # field 3 (state) onward; nice is field 19
    return int(fields[16])


def snap(eng):
    return eng.engine_snapshot()


def supervisor_threads(name):
    return [t for t in threading.enumerate() if t.name == f"cpu-engine-{name}"]


CONTROL_KEY = "***"   # fixture key for the auth tests, never a credential


def cmdline(pid):
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read().decode().split("\0")


def control_server(backends, **shared_attrs):
    """A running Basalt whose router holds `backends`; (httpd, port)."""
    shared = Shared(None)
    for key, value in shared_attrs.items():
        setattr(shared, key, value)
    router = Router([], shared=shared, registry=None, backends=backends)
    httpd = serve(router, port=0)
    return httpd, httpd.server_address[1]


def stop_server(httpd):
    httpd.shutdown()
    httpd.server_close()


def call(port, method, target, body=None, headers=None):
    """(status, parsed JSON) of a request to a running Basalt on `port`."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            hdrs.setdefault("Content-Type", "application/json")
        c.request(method, target, body=data, headers=hdrs)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


class Lifecycle(unittest.TestCase):
    def test_cpu_engine_starts_and_healths(self):
        be = backend("start")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        s = snap(eng)
        self.assertEqual(s["state"], "running")           # V4-22: the state vocabulary is fixed
        self.assertIsNotNone(s["pid"])
        self.assertEqual(s["engine_restarts"], 0)
        # V4-7: the backend reports state/pid from the ONE authority
        report = be.snapshot()
        self.assertEqual(report["state"], "running")
        self.assertEqual(report["pid"], s["pid"])
        self.assertEqual(report["engine_restarts"], 0)

    def test_cpu_engine_restarts_on_crash(self):
        be = backend("crash")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        first = snap(eng)["pid"]
        os.kill(first, signal.SIGKILL)
        wait_until(lambda: snap(eng)["engine_restarts"] >= 1 and snap(eng)["state"] == "running"
                   and snap(eng)["pid"] is not None, what="the supervisor restart")
        second = snap(eng)["pid"]
        self.assertNotEqual(first, second)
        self.assertEqual(be.snapshot()["pid"], second)   # the relay view follows the ONE authority

    def test_cpu_engine_stop_reaps(self):
        be = backend("stop")
        eng = make_engine(be, free_port())
        eng.start_engine()
        pid = snap(eng)["pid"]
        eng.stop()
        # V4-17: the engine's own stop reaps the child — no lifeline.reap in the test, no orphan
        self.assertEqual(snap(eng)["state"], "stopped")
        self.assertIsNone(snap(eng)["pid"])
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual(eng.engine_restarts, 0)

    def test_cpu_engine_single_supervisor_thread(self):
        be = backend("single")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        for seen in (1, 2):
            old = snap(eng)["pid"]
            os.kill(old, signal.SIGKILL)
            wait_until(lambda s=seen, o=old: (lambda x: x["engine_restarts"] >= s
                                              and x["state"] == "running" and x["pid"] not in (None, o))(snap(eng)),
                       what=f"restart {seen}")
        # V4-4: n crashes, exactly ONE supervisor thread — never a second from the watch loop
        self.assertEqual(len(supervisor_threads("single")), 1)

    def test_cpu_engine_restart_keeps_supervision(self):
        be = backend("restart")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        first = snap(eng)["pid"]
        eng.restart()                                    # controlled restart keeps supervision (V4-5)
        self.assertEqual(snap(eng)["state"], "running")
        self.assertNotEqual(snap(eng)["pid"], first)
        os.kill(snap(eng)["pid"], signal.SIGKILL)
        wait_until(lambda: snap(eng)["engine_restarts"] >= 1, what="crash recovery after restart")
        self.assertEqual(len(supervisor_threads("restart")), 1)

    def test_cpu_engine_snapshot_pid_none_when_dead(self):
        be = backend("dead")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        eng.RESTART_BACKOFF_S = 60.0                     # hold the supervisor in backoff: stay observable
        os.kill(snap(eng)["pid"], signal.SIGKILL)
        wait_until(lambda: snap(eng)["pid"] is None, what="the dead child to report no pid")
        s = snap(eng)
        self.assertIsNone(s["pid"])                      # V4-15: a dead child never reports a stale pid
        self.assertIn(s["state"], ("restarting", "running"))


@unittest.skipUnless(Path("/proc/self/task").is_dir() and (os.cpu_count() or 0) >= 2, "needs /proc and 2 CPUs")
class Controls(unittest.TestCase):
    def test_cpu_engine_controls_per_tid(self):
        be = backend("controls")
        eng = make_engine(be, free_port())
        eng.start_engine()
        self.addCleanup(eng.stop)
        pid = snap(eng)["pid"]
        self.assertGreaterEqual(len(tids(pid)), 2, "the fake must keep a second thread alive")
        # V4-1: a runtime change hits EVERY thread, not just the main one
        eng.set_cores([0])
        for t in tids(pid):
            self.assertEqual(cpus_allowed(t), "0", f"tid {t} missed the affinity sweep")
        eng.set_cores([0, 1])
        for t in tids(pid):
            self.assertEqual(cpus_allowed(t), "0-1")
        # nice raises need no CAP_SYS_NICE (0.1d); the sweep applies them per TID
        eng.set_nice(10)
        for t in tids(pid):
            self.assertEqual(nice_of(t), 10, f"tid {t} missed the nice sweep")
        # threads = controlled restart (V4-5); the controls survive it (the point of interactive steering)
        first = pid
        eng.set_threads(4)
        wait_until(lambda: snap(eng)["pid"] not in (None, first) and snap(eng)["state"] == "running",
                   what="the threads restart")
        new = snap(eng)["pid"]
        self.assertEqual(eng.argv()[eng.argv().index("-t") + 1], "4")
        for t in tids(new):
            self.assertEqual(cpus_allowed(t), "0-1", f"tid {t} lost the cores across the restart")
            self.assertEqual(nice_of(t), 10, f"tid {t} lost the nice across the restart")


@unittest.skipUnless(Path("/proc/self/task").is_dir() and (os.cpu_count() or 0) >= 2, "needs /proc and 2 CPUs")
class ControlRoute(unittest.TestCase):
    """POST/GET /cpu-engine: steering a supervised engine through the handler — the effect lands (V4-3),
    the GET branch checks the key itself (V4-9), the own-page pattern guards the body (V4-18)."""

    def setUp(self):
        self.be = backend("decider")
        self.eng = make_engine(self.be, free_port())
        self.eng.start_engine()
        self.addCleanup(self.eng.stop)
        wait_until(lambda: snap(self.eng)["state"] == "running", what="the engine to run")
        self.httpd, self.port = control_server([self.be])
        self.addCleanup(stop_server, self.httpd)

    def post(self, body, headers=None):
        return call(self.port, "POST", "/cpu-engine", body, headers)

    def test_cpu_engine_route_cores(self):
        # V4-1: the route's cores land on EVERY thread. [0] is the provably restrictive mask: the
        # machine's default already covers every CPU here, and a wider ask is clamped by the kernel.
        status, reply = self.post({"backend": "decider", "cores": [0]})
        self.assertEqual(status, 200)
        self.assertEqual(reply["state"], "running")            # the reply is the engine_snapshot
        for t in tids(snap(self.eng)["pid"]):
            self.assertEqual(cpus_allowed(t), "0", f"tid {t} missed the affinity sweep")

    def test_cpu_engine_route_nice(self):
        status, _ = self.post({"backend": "decider", "nice": 10})
        self.assertEqual(status, 200)
        for t in tids(snap(self.eng)["pid"]):
            self.assertEqual(nice_of(t), 10, f"tid {t} missed the nice sweep")

    def test_cpu_engine_route_threads_restart(self):
        first = snap(self.eng)["pid"]
        status, _ = self.post({"backend": "decider", "threads": 4})
        self.assertEqual(status, 200)
        pid = snap(self.eng)["pid"]
        self.assertNotEqual(pid, first)                        # the threads change restarts the child (V4-5)
        argv = cmdline(pid)
        self.assertEqual(argv[argv.index("-t") + 1], "4")      # -t N reaches the new command line
        os.kill(pid, signal.SIGKILL)                           # supervision kept: the crash is still recovered
        wait_until(lambda: snap(self.eng)["engine_restarts"] >= 1 and snap(self.eng)["state"] == "running",
                   what="crash recovery after the threads restart")
        self.assertEqual(len(supervisor_threads("decider")), 1)

    def test_cpu_engine_route_auth_post(self):
        # the route inherits the global do_POST gate — both key states (BS10)
        httpd, port = control_server([self.be], api_key=CONTROL_KEY)
        self.addCleanup(stop_server, httpd)
        status, _ = call(port, "POST", "/cpu-engine", {"backend": "decider", "nice": 5})
        self.assertEqual(status, 401)                          # no key: the gate answers before the route
        status, _ = call(port, "POST", "/cpu-engine", {"backend": "decider", "nice": 5},
                         headers={"Authorization": "Bearer " + CONTROL_KEY})
        self.assertEqual(status, 200)
        status, _ = self.post({"backend": "decider", "nice": 5})
        self.assertEqual(status, 200)                          # no key configured: the gate is inert

    def test_cpu_engine_get_requires_key(self):
        # V4-9: do_GET has no global gate; this branch checks _authorized itself
        httpd, port = control_server([self.be], api_key=CONTROL_KEY)
        self.addCleanup(stop_server, httpd)
        status, _ = call(port, "GET", "/cpu-engine")
        self.assertEqual(status, 401)
        status, body = call(port, "GET", "/cpu-engine", headers={"Authorization": "Bearer " + CONTROL_KEY})
        self.assertEqual(status, 200)
        self.assertEqual([b["name"] for b in body["backends"]], ["decider"])
        self.assertEqual(body["backends"][0]["state"], "running")
        status, _ = call(self.port, "GET", "/cpu-engine")      # no key configured: the same check, inert
        self.assertEqual(status, 200)

    def test_cpu_engine_route_body_takes_effect(self):
        # V4-3: the route parses the body — a bad value is a 400, a good one lands on every TID
        status, _ = self.post({"backend": "decider", "nice": "10"})
        self.assertEqual(status, 400)
        status, reply = self.post({"backend": "decider", "nice": 7})
        self.assertEqual(status, 200)
        self.assertEqual(set(reply), {"state", "pid", "engine_restarts"})
        for t in tids(snap(self.eng)["pid"]):
            self.assertEqual(nice_of(t), 7)

    def test_cpu_engine_route_rejects_unknown_backend(self):
        status, body = self.post({"backend": "nope", "nice": 5})
        self.assertEqual(status, 404)
        self.assertIn("nope", body["error"]["message"])
        status, _ = self.post({"nice": 5})
        self.assertEqual(status, 400)                          # backend names the engine to steer

    def test_cpu_engine_route_needs_json_content_type(self):
        # V4-18: the own-page pattern — JSON content type or 415, foreign Origin or 403
        status, _ = self.post({"backend": "decider", "nice": 5}, headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _ = self.post({"backend": "decider", "nice": 5}, headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)

    def test_snapshot_names_routes_and_models(self):
        # Plan P1 Task 1.1: the snapshot names the routes and models the backend answers for
        be = backend("decider", routes=["/v1/systemone"],
                     models=["pplx-decider-flash-v1.3"])
        httpd, port = control_server([be])
        self.addCleanup(stop_server, httpd)
        status, body = call(port, "GET", "/cpu-engine")
        self.assertEqual(status, 200)
        snap = body["backends"][0]
        self.assertEqual(snap["routes"], ["/v1/systemone"])
        self.assertEqual(snap["models"], ["pplx-decider-flash-v1.3"])


class WiringGuard(unittest.TestCase):
    """The unit analogue of the Phase-4.3b box test: a broken sidecar never takes the server down (V4-6)."""

    def test_broken_binary_does_not_raise_into_start(self):
        be = backend("broken")
        eng = CpuEngine(be, process_block(free_port(), binary="/nonexistent/llama-server"),
                        health_poll_s=0.2)
        be.attach_engine(eng)
        eng.start_engine()                              # must not raise — the start path stays intact
        self.addCleanup(eng.stop)
        s = snap(eng)
        self.assertEqual(s["state"], "failed")
        self.assertIsNone(s["pid"])
        self.assertEqual(be.snapshot()["state"], "failed")   # the relay view still answers (V4-7)
        eng.restart()                                   # "manuell restartbar" (V4-19): a later try may fail again
        self.assertEqual(snap(eng)["state"], "failed")
        self.assertEqual(eng.engine_restarts, 0)

    def test_server_wires_engines_after_it_listens(self):
        source = (Path(__file__).resolve().parents[1] / "server.py").read_text()
        # V4-20: the server listens first; engine start runs after, in daemon threads, never raising (V4-6)
        self.assertLess(source.index("httpd = serve("), source.index("engine.start_engine"))
        self.assertIn("be.attach_engine(engine)", source)
        # the stop path ends the engines before the lifeline reap
        self.assertIn("[eng.stop for eng in cpu_engines]", source)
        self.assertLess(source.index("httpd.shutdown"), source.index("eng.stop for eng in cpu_engines"))


if __name__ == "__main__":
    unittest.main()