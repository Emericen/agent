# agent

A shell agent in one file. The model gets two tools: `bash`, where every call runs in a fresh subprocess, and `view`, which shows it a PNG or JPEG from disk. Nothing else.

## Run

With Python 3 installed, [download main.py](https://github.com/Emericen/agent/raw/refs/heads/main/main.py) and run it from a writable folder. For a plain conversation without shell or image access:

```sh
python3 main.py --chat-only
```

For the full agent, run `python3 main.py`. The agent runs commands with your user permissions and sends their output and any viewed images to the configured provider. Only run it in an environment you trust.

The default is `gpt-6.3-astra` via the [Responses API](https://developers.openai.com/api/docs/guides/function-calling). Set `OPENAI_API_KEY` in your environment, or paste it at the hidden key prompt in Terminal. The prompt does not save the key. Never paste it into the chat. API usage is billed to the key's account.

## Run with uv

If you prefer uv, it can supply Python:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Emericen/agent && cd agent
uv run main.py
```

Ctrl-C stops a running turn. Ctrl-D exits at the prompt.

### Certificate errors

If Python reports `CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate`, try:

```sh
uv run --with certifi main.py --chat-only
```

This makes [certifi](https://pypi.org/project/certifi/)'s public roots available alongside [Python's default trusted certificates](https://docs.python.org/3/library/ssl.html#ssl.create_default_context). Omit `--chat-only` to enable the tools. An explicit `SSL_CERT_FILE` or `SSL_CERT_DIR` takes precedence and disables the extra bundle.

If that fails too, check your clock and any VPN or proxy that inspects HTTPS. Ask the network administrator for the correct CA bundle on a managed network. Keep certificate verification enabled.

## Other endpoints

Set `AGENT_MODEL` to change the model and `AGENT_URL` to override the full endpoint URL. Paths ending in `/responses` select Responses. Other paths use the existing Chat Completions format. Use `AGENT_API_KEY` for a custom endpoint. The agent only picks up `OPENAI_API_KEY` automatically for `https://api.openai.com/`.

## History

Each run saves its conversation next to `main.py` as `history-<start time>.json`, rewritten after every message, so quitting or a crash loses nothing. A new run starts a new file. Pictures the model viewed are stored inside the file, so it can get large. These files are ignored by git.

To continue an old conversation, name its file:

```
uv run main.py history-2026-11-11-113348.json
```

Responses requests use `store: false`. The local file keeps the entire output, including encrypted reasoning items, so follow-ups can replay tool calls with their matching results. If a command was interrupted, the agent marks its outcome unknown instead of running it again.

You can continue a Chat Completions file with Responses. After Responses items are added, keep using a Responses endpoint for that file. Copy the file first if you want to keep a Chat Completions version. Treat history files as private.

## Long conversations

The whole conversation is sent to the model on every call. Once it passes `COMPACT_AT` tokens (500,000 unless you change it at the top of `main.py`), the model writes a summary of it and carries on from the summary, in a new history file. The old file keeps the full conversation, and the summary tells the model where that file is.

After each step (a round of tool calls, or the answer) a dim line such as `123.4k/500k (24%)` shows how large the conversation is, as the model last counted it, against that limit.

## Tests

Run `python3 -m unittest -v` offline. The tests use temporary histories and make no API calls.
