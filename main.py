import argparse
import base64
import getpass
import json
import os
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

URL = os.getenv("AGENT_URL", "https://api.openai.com/v1/responses")
MODEL = os.getenv("AGENT_MODEL", "gpt-6.3-astra")
API_KEY = os.getenv("AGENT_API_KEY", "")
if not API_KEY and URL.startswith("https://api.openai.com/"):
    API_KEY = os.getenv("OPENAI_API_KEY", "")

# Past this many tokens, the conversation is replaced by a summary of itself.
COMPACT_AT = 500_000

SUMMARIZE = (
    "Stop here and write a summary of this whole conversation. The summary will "
    "replace the conversation and you will continue from it alone, so include "
    "what the user wants, their latest request word for word, what you did and "
    "found (exact paths, commands and values that matter), and what is left to do."
)


def tls_context():
    # Some Python builds on older Macs have no usable root certificates.
    # Keep the system roots and respect any explicitly configured trust store.
    context = ssl.create_default_context()
    if "SSL_CERT_FILE" in os.environ or "SSL_CERT_DIR" in os.environ:
        return context
    try:
        import certifi
    except ModuleNotFoundError:
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def function(name, description, argument):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {argument: {"type": "string"}},
            "required": [argument],
        },
    }


def response_items(messages):
    # Old history files and Chat Completions bundle calls inside an assistant
    # message. Responses keeps them in order alongside text and reasoning.
    for item in messages:
        if "type" in item:
            yield item
        elif item["role"] == "assistant":
            text = item.get("content") or item.get("refusal")
            if text:
                yield {"role": "assistant", "content": text}
            for call in item.get("tool_calls") or []:
                yield {
                    "type": "function_call",
                    "call_id": call["id"],
                    **call["function"],
                }
        elif item["role"] == "tool":
            yield {
                "type": "function_call_output",
                "call_id": item["tool_call_id"],
                "output": item["content"],
            }
        elif isinstance(item.get("content"), list):
            parts = []
            for part in item["content"]:
                if part["type"] == "image_url":
                    parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
                elif part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                else:
                    parts.append(part)
            yield {**item, "content": parts}
        else:
            yield item


def reply_text(items):
    lines = []
    for item in items:
        if item.get("role") != "assistant":
            continue
        content = item.get("content") or item.get("refusal")
        if isinstance(content, str):
            lines.append(content)
        else:
            for part in content or []:
                lines.append(part.get("text") or part.get("refusal", ""))
    return "\n".join(lines)


class Agent:
    def __init__(self, chat_only=False):
        self.api_key = API_KEY
        self.tls = tls_context() if urlsplit(URL).scheme == "https" else None
        self.responses = urlsplit(URL).path.rstrip("/").endswith("/responses")
        self.history = new_history()
        self.tokens = 0  # size of the conversation, as the model last counted it
        self.tools = []
        prompt = "You are a helpful assistant. Respond in concise plain text."
        if not chat_only:
            prompt += (
                " You have access to a shell. Each command runs in a fresh subprocess."
                " You can also view PNG and JPEG files."
            )
            self.tools = [
                function("bash", "Run a shell command on this machine.", "command"),
                function("view", "Look at a PNG or JPEG file on this machine.", "path"),
            ]
        self.messages = [{"role": "system", "content": prompt}]

    def resume(self, history):
        # Continue the conversation saved in an old file, and keep saving to it.
        self.history = Path(history)
        self.messages = json.loads(self.history.read_text(encoding="utf-8"))
        if (
            not isinstance(self.messages, list)
            or not self.messages
            or not all(isinstance(m, dict) for m in self.messages)
            or self.messages[0].get("role") != "system"
        ):
            raise ValueError("Expected a history file created by this agent.")

        if not self.responses and any("type" in item for item in self.messages):
            raise ValueError("Resume this Responses history with a /responses URL.")
        self.interrupt()  # a previous process may have stopped during a tool call

    def turn(self, text):
        self._add({"role": "user", "content": text})
        while True:
            output = self._send_request(self.messages)
            # Replay the entire output, including encrypted reasoning, before any results.
            self._add(*output)
            answer = reply_text(output)
            if answer:
                print(answer)
                print()
            calls = [item for item in response_items(output) if item.get("type") == "function_call"]
            if calls and not self.tools:
                self.interrupt()
                raise RuntimeError("Tools are disabled in chat-only mode.")
            images = []
            for call in calls:
                try:
                    arguments = json.loads(call["arguments"])
                except (ValueError, TypeError, KeyError):
                    arguments = None
                if not isinstance(arguments, dict) or any(
                    isinstance(v, str) and "\x00" in v for v in arguments.values()
                ):
                    result = "Expected JSON tool arguments."
                elif call["name"] == "view" and isinstance(arguments.get("path"), str):
                    result, image = self._view(arguments["path"])
                    if image:
                        images.append(image)
                    print_tool_call(f"view {arguments['path']}", result)
                elif call["name"] == "bash" and isinstance(arguments.get("command"), str):
                    result = self._execute(arguments["command"])
                    print_tool_call(f"$ {arguments['command']}", result)
                else:
                    result = "Unknown tool or invalid arguments."
                self._result(call["call_id"], result)
            if images:
                self._add({"role": "user", "content": images})
            print_size(self.tokens)
            self._compact()
            if not calls:
                return

    def _result(self, call_id, output):
        if self.responses:
            self._add({"type": "function_call_output", "call_id": call_id, "output": output})
        else:
            self._add({"role": "tool", "tool_call_id": call_id, "content": output})

    def interrupt(self):
        # Close only unanswered calls. Never rerun a command on resume.
        pending = {}
        for item in response_items(self.messages):
            if item.get("type") == "function_call":
                pending[item["call_id"]] = None
            elif item.get("type") == "function_call_output":
                pending.pop(item["call_id"], None)
        for call_id in pending:
            self._result(call_id, "[interrupted; outcome unknown]")

    def _add(self, *items):
        self.messages.extend(items)
        self._save()

    def _save(self):
        # Write a whole new file, then swap it in, so stopping mid-write
        # never leaves half a file.
        draft = self.history.with_suffix(".tmp")
        text = json.dumps(self.messages, indent=2, ensure_ascii=False)
        draft.write_text(text, encoding="utf-8")
        draft.replace(self.history)

    def _compact(self):
        # Once the conversation is past COMPACT_AT tokens, the model summarizes
        # it and carries on from the summary. The full conversation stays in
        # its history file, and the summary starts a new one.
        if self.tokens < COMPACT_AT:
            return
        print("\033[2mcompacting...\033[0m")  # dim
        ask = {"role": "user", "content": SUMMARIZE}
        summary = reply_text(self._send_request(self.messages + [ask], tools=False))
        if not summary:
            print("\033[2mno summary came back, nothing changed\033[0m")  # dim
            print()
            return
        old = self.history
        self.history = new_history()
        note = (
            "This conversation got long, so its earlier part was replaced by the "
            f"summary below. The full record is the JSON file {old}. Search it if "
            "you need an exact detail, do not read it whole."
        )
        summary = {"role": "user", "content": f"{note}\n\n{summary}"}
        self.messages = [self.messages[0], summary]
        self._save()
        print(f"\033[2mcompacted {old.name} into {self.history.name}\033[0m")  # dim
        print()

    def _send_request(self, messages, tools=True):
        if not self.tools:
            # A resumed shell conversation may describe tools we no longer expose.
            messages = [
                messages[0],
                {"role": "system", "content": "Chat only. No tools are available."},
                *messages[1:],
            ]
        if self.responses:
            body = {
                "model": MODEL,
                "input": list(response_items(messages)),
                "store": False,
                "include": ["reasoning.encrypted_content"],
            }
            if tools and self.tools:
                body["tools"] = [{"type": "function", **t} for t in self.tools]
        else:
            body = {"model": MODEL, "messages": messages}
            if tools and self.tools:
                body["tools"] = [{"type": "function", "function": t} for t in self.tools]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=300, context=self.tls) as response:
            reply = json.load(response)
        if self.responses and reply.get("status", "completed") != "completed":
            details = reply.get("incomplete_details") or reply.get("error")
            raise RuntimeError(f"Response {reply['status']}: {details}")
        self.tokens = (reply.get("usage") or {}).get("total_tokens", 0)
        if self.responses:
            return reply["output"]
        return [reply["choices"][0]["message"]]

    def _execute(self, command):
        try:
            result = subprocess.run(
                command,
                shell=True,
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k not in ("OPENAI_API_KEY", "AGENT_API_KEY")
                },
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return "[timed out after 120s]"
        return result.stdout + result.stderr + f"[exit {result.returncode}]"

    def _view(self, path):
        if Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png"):
            return "View expects a PNG or JPEG file.", None
        try:
            with open(path, "rb") as file:
                data = base64.b64encode(file.read()).decode()
        except OSError as error:
            return str(error), None
        kind = "png" if Path(path).suffix.lower() == ".png" else "jpeg"
        url = f"data:image/{kind};base64,{data}"
        if self.responses:
            return "[image attached below]", {"type": "input_image", "image_url": url}
        return "[image attached below]", {
            "type": "image_url",
            "image_url": {"url": url},
        }


def new_history():
    # A new file next to this script, named by the time. Never an existing one.
    while True:
        name = time.strftime("history-%Y-%m-%d-%H%M%S.json")
        path = Path(__file__).with_name(name)
        if not path.exists():
            return path
        time.sleep(1)


def print_size(tokens):
    # How full the conversation is, against the point where it gets compacted.
    percent = 100 * tokens // COMPACT_AT
    size = f"{tokens / 1000:.1f}k/{COMPACT_AT // 1000}k ({percent}%)"
    print(f"\033[2m{size}\033[0m")  # dim
    print()


def print_tool_call(label, output):
    lines = output.splitlines()
    if len(lines) > 8:
        hidden = len(lines) - 8
        lines = lines[:8] + [f"... {hidden} more lines"]
    print(f"\033[2m{label}")  # dim
    print("\n".join(lines) + "\033[0m")  # reset
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Chat with an optional local shell and image viewer."
    )
    parser.add_argument("history", nargs="?", help="resume a saved conversation")
    parser.add_argument("--chat-only", action="store_true", help="disable shell and image tools")
    args = parser.parse_args()
    agent = Agent(chat_only=args.chat_only)
    if not agent.api_key and URL.startswith("https://api.openai.com/"):
        if not sys.stdin.isatty():
            sys.exit("Set OPENAI_API_KEY before running the agent.")
        agent.api_key = getpass.getpass("OpenAI API key (hidden): ").strip()
        if not agent.api_key:
            sys.exit("No API key provided.")
    if args.history:
        try:
            agent.resume(args.history)
        except (ValueError, OSError) as error:
            sys.exit(str(error))
        count = len(agent.messages)
        print(f"\033[2mcontinuing {args.history}, {count} messages\033[0m")  # dim
    print()
    while True:
        try:
            text = input("\033[33m> \033[0m\033[3m")  # italic, yellow arrow, white text
        except (EOFError, KeyboardInterrupt):
            print("\033[0m")  # reset
            break
        print("\033[0m")  # reset
        try:
            agent.turn(text)
        except KeyboardInterrupt:
            print("\n(interrupted)\n")
            agent.interrupt()
        except urllib.error.HTTPError as error:
            problem = error.reason
            try:
                problem = json.load(error)["error"]["message"]
            except (ValueError, TypeError, KeyError):
                pass
            if agent.api_key:
                problem = str(problem).replace(agent.api_key, "[redacted]")
            print(f"HTTP {error.code}: {problem}", file=sys.stderr)
            if error.code == 400 and not agent.responses and MODEL == "gpt-6.3-astra":
                print(
                    "For Astra tools, use https://api.openai.com/v1/responses.",
                    file=sys.stderr,
                )
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            print(error, file=sys.stderr)
            reason = getattr(error, "reason", None)
            if isinstance(reason, ssl.SSLCertVerificationError) and getattr(
                reason, "verify_code", None
            ) in (2, 20, 21):
                print(
                    "Python could not verify the certificate issuer. "
                    "Try restarting with uv run --with certifi main.py"
                    + (" --chat-only" if args.chat_only else "")
                    + " or check the certificate settings in the README.",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
