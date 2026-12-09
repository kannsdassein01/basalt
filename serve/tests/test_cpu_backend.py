"""CPU sidecar backends: the config's "backends" key and the CpuBackend relay class."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import build_parser, load_config_file  # noqa: E402

TMP = tempfile.TemporaryDirectory()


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


if __name__ == "__main__":
    unittest.main()