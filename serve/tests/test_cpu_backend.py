"""CPU sidecar backends: the config's "backends" key, the CpuBackend relay class, the handler's relay hook."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import build_parser, cpu_backends_from, load_config_file  # noqa: E402
from serve.cpu_backend import BackendError, CpuBackend  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.startup import Shared  # noqa: E402

TMP = tempfile.TemporaryDirectory()
SHARED_MAX_PAYLOAD = 256 * 1024 * 1024
RELAY_KEY = "relay-test-key"      # fixture key for the auth tests, never a credential


def conf(obj) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=TMP.name)
    f.write(json.dumps(obj))
    f.close()
    return f.name


def backends_cfg(backends) -> str:
    return conf({"version": 2, "models": [{"model": "m.basalt"}], "backends": backends})


def entry(**extra) -> dict:
    """A valid backend entry; `extra` overrides or adds keys."""
    e = {"name": "decider", "urls": ["http://127.0.0.1:8093"], "routes": ["/v1/systemone"],
         "models": ["pplx-decider"], "timeout_s": 30}
    e.update(extra)
    return e


class ConfigBackends(unittest.TestCase):
    def test_config_parses_backends(self):
        e = entry(body_limit=4096)
        cfg = load_config_file(backends_cfg([e]), build_parser())
        self.assertEqual(cfg.backends, [e])

    def test_config_backends_optional(self):
        cfg = load_config_file(conf({"version": 2, "models": [{"model": "m.basalt"}]}), build_parser())
        self.assertEqual(cfg.backends, [])

    def rejects(self, entries, needle):
        if not isinstance(entries, list):
            entries = [entries]
        with self.assertRaises(ValueError) as cm:
            load_config_file(backends_cfg(entries), build_parser())
        self.assertIn("backends[", str(cm.exception))
        self.assertIn(needle, str(cm.exception))

    def test_config_rejects_missing_name(self):
        e = entry()
        del e["name"]
        self.rejects(e, '"name"')

    def test_config_rejects_duplicate_name(self):
        self.rejects([entry(), entry()], "duplicate")

    def test_config_rejects_empty_urls(self):
        self.rejects(entry(urls=[]), "urls")

    def test_config_rejects_non_http_url(self):
        self.rejects(entry(urls=["ftp://127.0.0.1:8093"]), "urls")

    def test_config_rejects_route_without_slash(self):
        self.rejects(entry(routes=["v1/systemone"]), 'routes')

    def test_config_rejects_nonpositive_timeout_s(self):
        self.rejects(entry(timeout_s=0), "timeout_s")
        self.rejects(entry(timeout_s=-1), "timeout_s")
        self.rejects(entry(timeout_s=True), "timeout_s")

    def test_config_rejects_nonpositive_body_limit(self):
        self.rejects(entry(body_limit=0), "body_limit")
        self.rejects(entry(body_limit=-5), "body_limit")


class ProcessConfig(unittest.TestCase):
    """The optional "process" block: Basalt supervises the child it describes (task 2.12)."""

    def process(self, **extra):
        p = {"binary": "/usr/local/bin/llama-server", "model": "/models/pplx-decider.gguf",
             "port": 8093, "host": "0.0.0.0", "threads": 16, "ctx": 32768, "np": 4,
             "nice": 10, "env": {}}
        p.update(extra)
        return p

    def rejects(self, process, needle=".process", urls=None):
        e = entry(process=process)
        if urls is not None:
            e["urls"] = urls
        with self.assertRaises(ValueError) as cm:
            load_config_file(backends_cfg([e]), build_parser())
        self.assertIn("backends[", str(cm.exception))
        self.assertIn(needle, str(cm.exception))

    def test_config_parses_process(self):
        e = entry(process=self.process())
        cfg = load_config_file(backends_cfg([e]), build_parser())
        self.assertEqual(cfg.backends, [e])
        # only binary and model are required; the rest takes the engine's defaults
        minimal = entry(process={"binary": "/usr/bin/true", "model": "/m.gguf"})
        self.assertEqual(load_config_file(backends_cfg([minimal]), build_parser()).backends, [minimal])
        # the bounds are inclusive: nice -20..19, port 1..65535, cores 0..
        bounds = entry(process=self.process(nice=-20, cores=[0, 27], port=65535),
                       urls=["http://127.0.0.1:65535"])
        self.assertEqual(load_config_file(backends_cfg([bounds]), build_parser()).backends, [bounds])

    def test_config_rejects_process_not_object(self):
        self.rejects("llama-server")
        self.rejects([])
        self.rejects(42)

    def test_config_rejects_process_unknown_key(self):
        self.rejects(self.process(bogus=1))

    def test_config_rejects_process_binary(self):
        p = self.process()
        del p["binary"]
        self.rejects(p, needle="binary")
        self.rejects(self.process(binary=""), "binary")
        self.rejects(self.process(binary="   "), "binary")
        self.rejects(self.process(binary=42), "binary")

    def test_config_rejects_process_model(self):
        p = self.process()
        del p["model"]
        self.rejects(p, needle="model")
        self.rejects(self.process(model=""), "model")
        self.rejects(self.process(model=None), "model")

    def test_config_rejects_process_host(self):
        self.rejects(self.process(host=42), "host")
        self.rejects(self.process(host=""), "host")

    def test_config_rejects_process_port(self):
        for bad in (0, 65536, -1, "8093", True, 8093.5):
            self.rejects(self.process(port=bad), "port")

    def test_config_rejects_process_sizes(self):
        for key in ("threads", "ctx", "np", "batch", "ubatch"):
            for bad in (0, -4, "16", True):
                self.rejects(self.process(**{key: bad}), key)

    def test_config_rejects_process_nice(self):
        for bad in (20, -21, "10", True):
            self.rejects(self.process(nice=bad), "nice")

    def test_config_rejects_process_cores(self):
        for bad in ([], [-1], [0, -2], ["0", 1], [1.5], "0,1", [True]):
            self.rejects(self.process(cores=bad), "cores")

    def test_config_rejects_process_env(self):
        for bad in ([], "CUDA_VISIBLE_DEVICES=", {"K": 5}, {"K": None}):
            self.rejects(self.process(env=bad), "env")

    def test_config_rejects_process_urls_mismatch(self):
        # V4-16: the health URL is derived from the process block, so urls[0] must reach it
        self.rejects(self.process(port=9999), urls=["http://127.0.0.1:8093"], needle="urls[0]")
        self.rejects(self.process(host="127.0.0.1"), urls=["http://10.0.0.5:8093"], needle="urls[0]")
        self.rejects(self.process(), urls=["http://127.0.0.1"], needle="urls[0]")


class BackendMatch(unittest.TestCase):
    def test_backend_match(self):
        be = CpuBackend(entry(), shared_max_payload=256 * 1024 * 1024)
        self.assertTrue(be.handles_path("/v1/systemone"))
        self.assertFalse(be.handles_path("/v1/chat/completions"))
        self.assertTrue(be.handles_model("pplx-decider"))
        self.assertFalse(be.handles_model("qwen4"))
        self.assertFalse(be.handles_model(None))
        self.assertFalse(be.handles_model(""))
        self.assertEqual(be.timeout_s, 30.0)
        # routes/models optional; body_limit defaults to the shared request ceiling
        bare = CpuBackend({"name": "x", "urls": ["http://127.0.0.1:1"]}, 1024)
        self.assertFalse(bare.handles_path("/v1/systemone"))
        self.assertFalse(bare.handles_model("m"))
        self.assertEqual(bare.body_limit, 1024)
        capped = CpuBackend(entry(body_limit=4096), shared_max_payload=1024)
        self.assertEqual(capped.body_limit, 4096)


class MockUpstream:
    """An http.server on a free port that records every request and answers with `respond(path, method, body)`."""

    def __init__(self, respond):
        self.seen = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self, method):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.seen.append({"method": method, "path": self.path, "body": body,
                                   "headers": {k.lower(): v for k, v in self.headers.items()}})
                status, ctype, payload = respond(self.path, method, body)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                self._answer("POST")

            def do_GET(self):
                self._answer("GET")

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def dead_url() -> str:
    """A bound-then-released localhost port: connecting to it is refused."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


class RelayPassthrough(unittest.TestCase):
    PAYLOAD = b'{"noul": 0.5}'

    def test_relay_passthrough(self):
        up = MockUpstream(lambda path, method, body: (200, "application/json", self.PAYLOAD))
        self.addCleanup(up.close)
        be = CpuBackend(entry(urls=[up.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        headers = {"content-type": "application/json", "accept": "*/*", "x-api-key": "***"}
        status, ctype, data = be.relay("POST", "/v1/systemone?x=1&y=2", b'{"state": "s"}', headers)
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        self.assertEqual(data, self.PAYLOAD)
        seen = up.seen[0]
        self.assertEqual(seen["path"], "/v1/systemone?x=1&y=2")        # F7: the query string survives
        self.assertEqual(seen["body"], b'{"state": "s"}')              # F1: the body arrives as the handler read it
        self.assertEqual(seen["headers"]["content-type"], "application/json")
        self.assertEqual(seen["headers"]["accept"], "*/*")
        self.assertNotIn("x-api-key", seen["headers"])                 # F6: allowlist only
        self.assertEqual(be.relayed, 1)
        self.assertEqual(be.errors, 0)

    def test_relay_response_cap_413(self):
        up = MockUpstream(lambda path, method, body: (200, "application/json", b"x" * 4096))
        self.addCleanup(up.close)
        be = CpuBackend(entry(urls=[up.url], body_limit=1024), shared_max_payload=SHARED_MAX_PAYLOAD)
        with self.assertRaises(BackendError) as cm:                    # V4-8: body_limit caps the RESPONSE
            be.relay("POST", "/v1/systemone", b"{}", {})
        self.assertEqual(cm.exception.status, 413)


class RelayFailover(unittest.TestCase):
    def test_relay_failover_5xx(self):
        bad = MockUpstream(lambda path, method, body: (503, "application/json", b'{"error": "down"}'))
        good = MockUpstream(lambda path, method, body: (200, "application/json", b'{"noul": 0.5}'))
        self.addCleanup(bad.close)
        self.addCleanup(good.close)
        be = CpuBackend(entry(urls=[bad.url, good.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        status, ctype, data = be.relay("POST", "/v1/systemone", b"{}", {})
        self.assertEqual(status, 200)
        self.assertEqual(data, b'{"noul": 0.5}')
        self.assertEqual(len(bad.seen), 1)                             # one try per url, no retry (BS8)
        self.assertEqual(len(good.seen), 1)
        self.assertEqual(be.errors, 0)
        self.assertEqual(be.relayed, 1)

    def test_relay_failover_connect(self):
        good = MockUpstream(lambda path, method, body: (200, "application/json", b'{"noul": 0.5}'))
        self.addCleanup(good.close)
        be = CpuBackend(entry(urls=[dead_url(), good.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        status, ctype, data = be.relay("POST", "/v1/systemone", b"{}", {})
        self.assertEqual(status, 200)
        self.assertEqual(data, b'{"noul": 0.5}')
        self.assertEqual(len(good.seen), 1)

    def test_relay_all_down(self):
        be = CpuBackend(entry(urls=[dead_url()]), shared_max_payload=SHARED_MAX_PAYLOAD)
        status, ctype, data = be.relay("POST", "/v1/systemone", b"{}", {})
        self.assertEqual(status, 502)
        self.assertEqual(ctype, "application/json")
        shape = json.loads(data)                                       # Basalt's error taxonomy
        self.assertEqual(shape["error"]["type"], "server_error")
        self.assertIn("unreachable", shape["error"]["message"])
        self.assertEqual(be.errors, 1)
        self.assertEqual(be.relayed, 0)

    def test_relay_no_retry(self):
        up = MockUpstream(lambda path, method, body: (503, "application/json", b'{"error": "overloaded"}'))
        self.addCleanup(up.close)
        be = CpuBackend(entry(urls=[up.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        status, ctype, data = be.relay("POST", "/v1/systemone", b"{}", {})
        self.assertEqual(status, 503)                                  # the last status, not a fresh 502
        self.assertEqual(data, b'{"error": "overloaded"}')             # the upstream body passes through
        self.assertEqual(len(up.seen), 1)                              # exactly one request: no retry (BS8)
        self.assertEqual(be.errors, 1)


def relay_server(backends, **shared_attrs):
    """A running Basalt whose router holds `backends`; (httpd, port, router)."""
    shared = Shared(None)
    for key, value in shared_attrs.items():
        setattr(shared, key, value)
    router = Router([], shared=shared, registry=None, backends=backends)
    httpd = serve(router, port=0)
    return httpd, httpd.server_address[1], router


def stop(httpd):
    httpd.shutdown()
    httpd.server_close()


def post_to(port, target, body=b"{}", headers=None):
    """(status, body) of a POST to a running Basalt on `port`."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request("POST", target, body=body, headers=headers or {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


class HandlerRelay(unittest.TestCase):
    """The handler's fork hook: a backend's route or model relays to the backend; Basalt serves nothing."""

    PAYLOAD = b'{"noul": 0.5}'

    def setUp(self):
        self.up = MockUpstream(lambda path, method, body: (200, "application/json", self.PAYLOAD))
        self.addCleanup(self.up.close)

    def backend(self, **extra):
        return CpuBackend(entry(urls=[self.up.url], **extra), shared_max_payload=SHARED_MAX_PAYLOAD)

    def post(self, port, target, body=b"{}", headers=None):
        return post_to(port, target, body, headers)

    def test_handler_relays_route(self):
        be = self.backend()
        httpd, port, router = relay_server([be])
        self.addCleanup(stop, httpd)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        status, data = self.post(port, "/v1/systemone?x=1", body)
        self.assertEqual(status, 200)
        self.assertEqual(data, self.PAYLOAD)
        seen = self.up.seen[0]
        self.assertEqual(seen["path"], "/v1/systemone?x=1")       # F7: the raw target, query and all
        self.assertEqual(seen["body"], body)                     # F1: the body the handler read once
        self.assertEqual(be.relayed, 1)
        self.assertEqual(router.running, 0)                      # no turn taken, no slot held
        self.assertEqual(len(router.queue), 0)

    def test_handler_relay_header_order(self):
        # V4-2: the reply starts with the status line, not a header
        be = self.backend()
        httpd, port, _ = relay_server([be])
        self.addCleanup(stop, httpd)
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall((f"POST /v1/systemone HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
                       "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n").encode() + b"{}")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1."), raw[:80])
        self.assertIn(self.PAYLOAD, raw)

    def test_handler_relay_request_413(self):
        be = self.backend(body_limit=1024)
        httpd, port, _ = relay_server([be])
        self.addCleanup(stop, httpd)
        body = json.dumps({"model": "pplx-decider", "pad": "x" * 2048}).encode()
        status, data = self.post(port, "/v1/systemone", body)
        self.assertEqual(status, 413)                            # V4-8: the per-backend request cap, post-match
        error = json.loads(data)["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("decider", error["message"])
        self.assertEqual(self.up.seen, [])                       # never reached the backend
        self.assertEqual(be.relayed, 0)


class RelayAuthPrecedence(unittest.TestCase):
    """F5/BS9/BS10: the global API-key gate runs before the relay; the first match in config order wins,
    and matching happens before model resolution."""

    PAYLOAD = b'{"noul": 0.5}'

    def setUp(self):
        self.up = MockUpstream(lambda path, method, body: (200, "application/json", self.PAYLOAD))
        self.addCleanup(self.up.close)

    def test_relay_requires_key(self):
        be = CpuBackend(entry(urls=[self.up.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        httpd, port, _ = relay_server([be], api_key=RELAY_KEY)
        self.addCleanup(stop, httpd)
        status, data = post_to(port, "/v1/systemone")                      # no key: the gate, before the hook
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(data)["error"]["type"], "authentication_error")
        self.assertEqual(self.up.seen, [])                                 # the backend was not reached
        status, data = post_to(port, "/v1/systemone", headers={"Authorization": "Bearer " + RELAY_KEY})
        self.assertEqual(status, 200)
        self.assertEqual(data, self.PAYLOAD)
        status, data = post_to(port, "/v1/systemone", headers={"x-api-key": RELAY_KEY})
        self.assertEqual(status, 200)
        self.assertEqual(data, self.PAYLOAD)
        self.assertEqual(len(self.up.seen), 2)

    def test_relay_key_state_off(self):
        be = CpuBackend(entry(urls=[self.up.url]), shared_max_payload=SHARED_MAX_PAYLOAD)
        httpd, port, _ = relay_server([be])                                # BS10: no --api-key, the gate is inert
        self.addCleanup(stop, httpd)
        status, data = post_to(port, "/v1/systemone")
        self.assertEqual(status, 200)
        self.assertEqual(data, self.PAYLOAD)
        self.assertEqual(len(self.up.seen), 1)

    def test_match_precedence(self):
        first = MockUpstream(lambda path, method, body: (200, "application/json", b'{"who": "first"}'))
        second = MockUpstream(lambda path, method, body: (200, "application/json", b'{"who": "second"}'))
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        one = CpuBackend(entry(name="one", urls=[first.url], routes=["/v1/systemone"], models=[]),
                         shared_max_payload=SHARED_MAX_PAYLOAD)
        two = CpuBackend(entry(name="two", urls=[second.url], routes=[], models=["pplx-decider"]),
                         shared_max_payload=SHARED_MAX_PAYLOAD)
        httpd, port, _ = relay_server([one, two])
        self.addCleanup(stop, httpd)
        # BS9: two backends claim the route, the first in config order answers
        status, data = post_to(port, "/v1/systemone", json.dumps({"model": "pplx-decider"}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(data, b'{"who": "first"}')
        # the match happens before model resolution: no model named pplx-decider is registered here
        status, data = post_to(port, "/v1/chat/completions", json.dumps({"model": "pplx-decider"}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(data, b'{"who": "second"}')
        # nothing matches: Basalt serves it itself (503: the empty server is still starting)
        status, _ = post_to(port, "/v1/chat/completions", json.dumps({"model": "other"}).encode())
        self.assertEqual(status, 503)
        self.assertEqual(len(first.seen), 1)
        self.assertEqual(len(second.seen), 1)


class Wiring(unittest.TestCase):
    """F2/F4/BS8: the router exposes its backends; the config seam feeds them."""

    def test_router_exposes_backends(self):
        be = CpuBackend(entry(), shared_max_payload=SHARED_MAX_PAYLOAD)
        router = Router([], shared=Shared(None), backends=[be])
        self.assertEqual(router.cpu_backends, [be])

    def test_router_backends_default_empty(self):
        router = Router([], shared=Shared(None))
        self.assertEqual(router.cpu_backends, [])

    def test_cpu_backends_from_cli_path_empty(self):
        ap = build_parser()
        self.assertEqual(cpu_backends_from(ap, []), [])
        self.assertEqual(cpu_backends_from(ap, ["--mock-engine"]), [])

    def test_cpu_backends_from_config_file(self):
        e = entry()
        self.assertEqual(cpu_backends_from(build_parser(), ["--config", backends_cfg([e])]), [e])


if __name__ == "__main__":
    unittest.main()
