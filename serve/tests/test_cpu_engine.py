"""The supervised CPU engine: lifecycle, crash recovery, CPU controls, server-start wiring."""
from __future__ import annotations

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


def backend(name="decider"):
    return CpuBackend({"name": name, "urls": ["http://127.0.0.1:1"]}, 256 * 1024 * 1024)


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