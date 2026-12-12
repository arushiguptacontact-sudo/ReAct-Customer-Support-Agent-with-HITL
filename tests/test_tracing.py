import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from langchain_core.runnables import RunnableLambda

from support_agent.tracing import setup_tracing, shutdown_tracing


def test_disabled_tracing_is_a_no_op(make_settings):
    assert setup_tracing(make_settings(tracing_enabled=False)) is None


def test_spans_reach_the_collector(make_settings):
    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings = make_settings(
            phoenix_collector_endpoint=f"http://127.0.0.1:{server.server_port}/"
        )
        assert setup_tracing(settings) is setup_tracing(settings)
        RunnableLambda(lambda x: f"hello {x}", name="greet").invoke("ann@example.com")
        shutdown_tracing()
    finally:
        shutdown_tracing()
        server.shutdown()

    assert received and received[0][0] == "/v1/traces"
    body = b"".join(chunk for _, chunk in received)
    if body.startswith(b"\x1f\x8b"):
        body = gzip.decompress(body)
    assert b"hello [email]" in body
    assert b"ann@example.com" not in body
