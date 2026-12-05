import json
import subprocess
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


class ChatTest(unittest.TestCase):
    def test_chat_streams_replies_and_keeps_history_until_reset(self):
        requests = []

        class LlamaServer(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta in [{"reasoning_content": "thinking aloud"}, {"content": "the answer"}]:
                    chunk = {"choices": [{"delta": delta}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), LlamaServer) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                result = subprocess.run(
                    ["qwen4-chat", "--port", str(server.server_port),
                     "--system", "test system", "--max-tokens", "32"],
                    input="/effort low\nfirst\n/think off\nsecond\n/reset\nthird\n/quit\n",
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=10,
                )
            finally:
                server.shutdown()
                thread.join()

        self.assertIn("\033[2mthinking aloud\033[0mthe answer", result.stdout)
        self.assertIn("Conversation cleared.", result.stdout)
        first, second, third = requests
        self.assertEqual(first["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertEqual(second["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})
        self.assertEqual(first["max_tokens"], 32)
        self.assertEqual(second["messages"], [
            {"role": "system", "content": "test system"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "second"},
        ])
        self.assertEqual(third["messages"], [
            {"role": "system", "content": "test system"},
            {"role": "user", "content": "third"},
        ])
