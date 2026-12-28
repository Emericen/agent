"""Offline protocol tests. Only temporary history files, no API key or charges."""

import io
import json
import os
import ssl
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import main


def message(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def call(name, **arguments):
    return {
        "type": "function_call",
        "id": "fc_" + name,
        "call_id": "call_" + name,
        "name": name,
        "arguments": json.dumps(arguments),
    }


class TrustTests(unittest.TestCase):
    def test_without_certifi(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict("sys.modules", {"certifi": None}):
            context = main.tls_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_certifi_supplements_defaults(self):
        certifi = Mock()
        certifi.where.return_value = "roots.pem"
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            "sys.modules", {"certifi": certifi}
        ):
            with patch.object(ssl, "create_default_context") as factory:
                self.assertIs(main.tls_context(), factory.return_value)
                factory.return_value.load_verify_locations.assert_called_once_with(
                    cafile="roots.pem"
                )

    def test_explicit_ca_wins(self):
        for key in ("SSL_CERT_DIR", "SSL_CERT_FILE"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "custom"}, clear=True):
                with patch.object(ssl, "create_default_context") as factory:
                    self.assertIs(main.tls_context(), factory.return_value)
                    factory.return_value.load_verify_locations.assert_not_called()


class AgentTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.first = self.root / "history-first.json"
        self.second = self.root / "history-next.json"
        self.replace(main, "new_history", side_effect=[self.first, self.second])
        self.replace(main, "URL", "https://api.openai.com/v1/responses")
        self.replace(main, "MODEL", "gpt-6.3-astra")
        self.replace(main, "API_KEY", "test-key")
        self.requests = []
        self.replies = []
        self.replace(main.urllib.request, "urlopen", side_effect=self.respond)
        stream = redirect_stdout(io.StringIO())
        self.log = stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def replace(self, target, name, *args, **kwargs):
        p = patch.object(target, name, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def respond(self, request, **options):
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(request.full_url, main.URL)
        if request.full_url.startswith("https:"):
            self.assertTrue(options["context"].check_hostname)
            self.assertEqual(options["context"].verify_mode, ssl.CERT_REQUIRED)
        self.requests.append(json.loads(request.data))
        reply = self.replies.pop(0)
        if isinstance(reply, list):
            reply = {"output": reply, "usage": {"total_tokens": 135}}
        return io.BytesIO(json.dumps(reply).encode())

    def test_responses_round_trip(self):
        agent = main.Agent()
        png = self.root / "a.png"
        png.write_bytes(b"example")
        reasoning = {"type": "reasoning", "encrypted_content": "opaque", "summary": []}
        output = [reasoning, call("bash", command="pwd"), call("view", path=str(png))]
        run = self.replace(agent, "_execute", return_value="result")
        self.replies = [output, [message("done")]]
        agent.turn("look")
        first, second = self.requests
        self.assertEqual(first["model"], "gpt-6.3-astra")
        self.assertNotIn("messages", first)
        self.assertFalse(first["store"])
        self.assertEqual(first["include"], ["reasoning.encrypted_content"])
        self.assertEqual([t["name"] for t in first["tools"]], ["bash", "view"])
        self.assertFalse(any("function" in t for t in first["tools"]))
        run.assert_called_once_with("pwd")
        replay = second["input"]
        self.assertEqual(replay[:5], first["input"] + output)
        self.assertEqual(
            replay[5],
            {
                "type": "function_call_output",
                "call_id": "call_bash",
                "output": "result",
            },
        )
        self.assertEqual(replay[6]["call_id"], "call_view")
        self.assertEqual(
            replay[7]["content"],
            [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,ZXhhbXBsZQ==",
                }
            ],
        )
        self.assertEqual(agent.tokens, 135)
        self.assertIn("done", self.log.getvalue())
        self.assertNotIn("opaque", self.log.getvalue())
        resumed = main.Agent()
        resumed.resume(self.first)
        self.assertEqual(resumed.messages, agent.messages)
        self.replies = [[message("again")]]
        resumed.turn("continue")
        self.assertEqual(self.requests[2]["input"][:-1], agent.messages)

    def test_chat_completions_and_old_history_import(self):
        png = self.root / "photo.jpg"
        png.write_bytes(b"example")
        details = {"name": "view", "arguments": json.dumps({"path": str(png)})}
        tool_call = {"type": "function", "id": "call_1", "function": details}
        replies = [
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "assistant", "content": "photo"},
        ]
        self.replies = [
            {"choices": [{"message": r}], "usage": {"total_tokens": 77}} for r in replies
        ]
        with patch.object(main, "URL", "https://provider.example/v1/chat/completions"):
            agent = main.Agent()
            agent.turn("describe")
        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "bash")
        self.assertNotIn("input", self.requests[0])
        saved = self.requests[1]["messages"]
        self.assertEqual(saved[-2]["tool_call_id"], "call_1")
        self.assertEqual(saved[-1]["content"][0]["type"], "image_url")
        resumed = main.Agent()
        resumed.resume(self.first)
        self.replies = [[message("described")]]
        resumed.turn("again")
        items = self.requests[-1]["input"]
        self.assertEqual(items[2], {"type": "function_call", "call_id": "call_1", **details})
        self.assertEqual(items[3]["call_id"], "call_1")
        self.assertEqual(items[4]["content"][0]["type"], "input_image")
        self.assertEqual(items[5]["content"], "photo")

    def test_interrupted_calls_are_closed_once(self):
        agent = main.Agent()
        self.replies = [[call("bash", command="one"), call("view", path="two.png")]]
        self.replace(agent, "_execute", return_value="already finished")
        self.replace(agent, "_view", side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            agent.turn("two calls")
        resumed = main.Agent()
        resumed.resume(self.first)
        resumed.interrupt()
        results = [i for i in resumed.messages if i.get("type") == "function_call_output"]
        self.assertEqual([i["call_id"] for i in results], ["call_bash", "call_view"])
        self.assertEqual(results[0]["output"], "already finished")
        self.assertIn("interrupted", results[1]["output"])

    def test_summary_has_no_tools_and_preserves_original(self):
        agent = main.Agent()
        self.replies = [[message("answer")], [message("summary")]]
        with patch.object(main, "COMPACT_AT", 120):
            agent.turn("hello")
        self.assertNotIn("tools", self.requests[-1])
        self.assertEqual(json.loads(self.first.read_text())[-1], message("answer"))
        self.assertEqual(agent.history, self.second)
        self.assertIn("summary", agent.messages[1]["content"])

    def test_incomplete_output_never_runs_commands(self):
        agent = main.Agent()
        run = self.replace(agent, "_execute")
        self.replies = [
            {
                "status": "incomplete",
                "usage": None,
                "output": [call("bash", command="echo no")],
            }
        ]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            agent.turn("test")
        run.assert_not_called()

    def test_api_keys_are_not_passed_to_shell(self):
        with patch.dict(os.environ, OPENAI_API_KEY="one", AGENT_API_KEY="two"):
            with patch.object(main.subprocess, "run") as run:
                run.return_value.stdout = run.return_value.stderr = ""
                main.Agent()._execute("echo ok")
                env = run.call_args.kwargs["env"]
                self.assertNotIn("OPENAI_API_KEY", env)
                self.assertNotIn("AGENT_API_KEY", env)

    def test_chat_only_disables_both_tools(self):
        agent = main.Agent(chat_only=True)
        shell = self.replace(agent, "_execute")
        view = self.replace(agent, "_view")
        self.replies = [
            [message("hello")],
            [call("bash", command="pwd"), call("view", path="icon.png")],
        ]
        agent.turn("hi")
        self.assertNotIn("tools", self.requests[0])
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            agent.turn("hello")
        shell.assert_not_called()
        view.assert_not_called()

    def test_hidden_key_prompt_does_not_write_to_history(self):
        self.replies = [[message("hi")]]
        with patch.object(main, "API_KEY", ""), patch.object(
            main.sys, "argv", ["main.py", "--chat-only"]
        ), patch.object(main.sys.stdin, "isatty", return_value=True), patch.object(
            main.getpass, "getpass", return_value="test-key"
        ) as prompt, patch(
            "builtins.input", side_effect=["hello", EOFError]
        ):
            main.main()
        prompt.assert_called_once()
        self.assertNotIn("test-key", self.first.read_text())
        self.assertNotIn("test-key", self.log.getvalue())

    def test_multiple_content_parts_do_not_show_reasoning(self):
        m = message("first")
        m["content"].append({"type": "output_text", "text": "second"})
        self.assertEqual(
            main.reply_text(
                [
                    {"type": "reasoning", "encrypted_content": "opaque"},
                    m,
                    message("last"),
                ]
            ),
            "first\nsecond\nlast",
        )

    def test_old_history_stays_intact_after_chat_resume_error(self):
        self.first.write_text(
            json.dumps([{"role": "system", "content": "instructions"}, message("hello")])
        )
        before = self.first.read_bytes()
        with patch.object(main, "URL", "https://provider.example/v1/chat/completions"):
            with self.assertRaisesRegex(ValueError, "/responses"):
                main.Agent().resume(self.first)
        self.assertEqual(self.first.read_bytes(), before)
