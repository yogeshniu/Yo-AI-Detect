import json
import threading
import unittest
import urllib.error
import urllib.request

from tests import common
from yodetect.bert import BertEngine
from yodetect.serve import make_server

OK_ORIGIN = "https://yogeshsn.com.np"


class ServeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server("127.0.0.1", 0, bert=BertEngine(predictor=lambda texts: [0.9] * len(texts)))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, body=None, origin=None, method=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method or ("POST" if data is not None else "GET"))
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if origin:
            req.add_header("Origin", origin)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, dict(r.headers), json.loads(r.read().decode("utf-8") or "null")
        except urllib.error.HTTPError as e:
            try:
                return e.code, dict(e.headers), json.loads(e.read().decode("utf-8") or "null")
            finally:
                e.close()

    def test_health_for_an_allowed_page(self):
        code, headers, data = self.call("/health", origin=OK_ORIGIN)
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(headers["Access-Control-Allow-Origin"], OK_ORIGIN)
        self.assertEqual(headers["Access-Control-Allow-Private-Network"], "true")

    def test_a_page_that_is_not_allowed_is_refused(self):
        code, headers, data = self.call("/health", origin="https://evil.example")
        self.assertEqual(code, 403)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        code, _, _ = self.call("/analyze", {"text": "x " * 100}, origin="https://evil.example")
        self.assertEqual(code, 403)

    def test_preflight(self):
        code, headers, _ = self.call("/analyze", origin=OK_ORIGIN, method="OPTIONS")
        self.assertEqual(code, 204)
        self.assertIn("POST", headers["Access-Control-Allow-Methods"])

    def test_bert_analysis(self):
        code, _, data = self.call("/analyze", {"text": common.all_of("human"), "engine": "bert"}, origin=OK_ORIGIN)
        self.assertEqual(code, 200)
        self.assertEqual(data["bert"]["leaning"], "leans_ai")
        self.assertIsNone(data["signals"])
        _, _, health = self.call("/health", origin=OK_ORIGIN)
        self.assertTrue(health["bert_ready"])

    def test_both_engines(self):
        code, _, data = self.call("/analyze", {"text": common.long_ai(), "engine": "both"})
        self.assertEqual(code, 200)
        self.assertIn("same way", data["agreement"])

    def test_bad_requests(self):
        self.assertEqual(self.call("/analyze", raw=b"not json")[0], 400)
        self.assertEqual(self.call("/analyze", {"text": 5})[0], 400)
        self.assertEqual(self.call("/analyze", {"text": "x", "engine": "magic"})[0], 400)
        self.assertEqual(self.call("/nope")[0], 404)

    def test_too_large(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/analyze", data=b"{}", method="POST")
        req.add_header("Content-Length", str(3 * 1024 * 1024))
        with self.assertRaises((urllib.error.HTTPError, ConnectionError, urllib.error.URLError)) as ctx:
            urllib.request.urlopen(req)
        if hasattr(ctx.exception, "close"):
            ctx.exception.close()


if __name__ == "__main__":
    unittest.main()
