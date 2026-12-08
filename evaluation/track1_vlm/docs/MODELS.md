# Models: one config file per model

Every model is evaluated from a file in `configs/models/<slug>.json`. The episodes and the post-episode probes
read the same file. Adding a model needs neither code changes nor a branch.

## File format (`e2rua.model.v1`)

```json
{
  "schema": "e2rua.model.v1",
  "slug": "my-vlm",
  "display": "My VLM (high)",
  "profile": { "...": "engine profile, see below" },
  "endpoints": [ {"name": "my-vlm", "base_url": "http://host-a:8000/v1"},
                 {"name": "my-vlm", "base_url": "http://host-b:8000/v1"} ],
  "secrets_env": null,
  "max_lanes": 6
}
```

| Field | Meaning |
|---|---|
| `slug` | identity; names the results directory `results/models/<slug>/` |
| `display` | label on boards |
| `profile` | the engine profile written into every run (below) |
| `endpoints` | optional: overrides spread over the lanes (lane *i* uses entry *i* mod *n*), e.g. several replicas of one self-hosted model |
| `secrets_env` | optional: a `KEY=VALUE` file (mode 600) that holds `profile.key_env` |
| `max_lanes` | upper bound of parallel episodes the provider tolerates |

## Engine profile (`profile`)

| Field | Default | Meaning |
|---|---|---|
| `name` | — | profile identifier recorded with every episode |
| `provider` | `openai-compatible` | `openai-compatible`, `openai-responses`, `codex-app-server`, `python`, `scripted` |
| `model` | — | model id sent to the endpoint |
| `base_url` | — | endpoint root (…`/v1`); required for HTTP providers |
| `key_env` | — | name of the environment variable that holds the API key |
| `transport` | `sse` | `sse` (streaming) or `json` |
| `max_output_tokens` | — | always sent explicitly (proxy defaults are often small) |
| `output_token_field` | `max_tokens` | or `max_completion_tokens` |
| `reasoning_effort` | null | `none` … `max`; sent only when set |
| `temperature` | null | sent only when set |
| `extra_body` | null | provider fields merged into each request (thinking switches, sampling, `chat_template_kwargs`) |
| `replay_reasoning` | true | return the model's reasoning content in later turns |
| `image_quality` | 90 | JPEG quality of the camera images (90 or 95) |
| `timeout_seconds` / `retries` | 900 / 3 | per request |
| `fallback_key_env` | null | a second key used when the first key's quota or balance is exhausted |
| `quota_wait_max_seconds` | 8 days | quota/balance errors (HTTP 429 plan limits, 402) wait and re-check instead of failing; null = no limit |
| `assistant_content_null_as_empty` | false | send `""` instead of `null` content on reasoning-only assistant turns (some gateways require it) |
| `codex` | — | `codex-app-server` only: `home`, `catalog`, `proxy`, `binary` |
| `python` | — | `python` only: `class`, `kwargs` |

`extra_body` cannot override fields the client owns (`model`, `messages`, `tools`, `tool_choice`, `stream`,
output length, `temperature`, `reasoning_effort`).

## Keys

Configs never contain keys. `key_env` is resolved from:

1. the file named by `secrets_env` in the model config, if set;
2. otherwise `~/.config/e2rua/providers.env` (or `$E2RUA_PROVIDERS_ENV`), a `KEY=VALUE` file that must be mode 600;
3. otherwise the process environment (`export MY_API_KEY=...`).

Keys are redacted from every log and error message.

## Checking a model before a run

```bash
e2rua models                         # catalog and key status
e2rua models check --model my-vlm    # one text request, one image request, one forced tool call
```

The harness needs **image input** and **tool calls** (function calling). A model that fails the tool-call check
cannot control the robot.

## Self-hosted open-source VLMs

Serve the model behind an OpenAI-compatible server with tool calling enabled, for example:

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes \
     --max-model-len 131072
```

Then copy `configs/models/example-vllm-local.json` and set `model`, `base_url` and `max_output_tokens`. To run
several replicas, list them under `endpoints`. Thinking switches of reasoning models go into `extra_body`, for
example `{"chat_template_kwargs": {"enable_thinking": true}}`.

## Python adapters (anything else)

`provider: "python"` wraps one class. Start from `examples/custom_model/my_vlm.py`:

```python
class MyVLM:
    def __init__(self, *, model, api_key, **kwargs): ...
    def complete(self, messages, tools=None, tool_choice=None) -> dict:
        return {"content": None,
                "tool_calls": [{"id": "call_0", "type": "function",
                                "function": {"name": "robodojo_act", "arguments": "{...}"}}],
                "finish_reason": "tool_calls", "usage": {}}
```

`messages` and `tools` use the OpenAI Chat Completions format. Camera images arrive as JPEG data URLs, encoded
exactly as they are for API models. The engine keeps retries, request accounting and the evidence archive, so
adapter episodes are recorded like API episodes.

## The five paper models

| Config | Route used in the paper |
|---|---|
| `gpt-6.1-sol-xhigh`, `gpt-6-luna-xhigh` | Codex login (`codex-app-server`, pinned catalogs in `configs/models/codex-catalogs/`) |
| `deepseek-v4.1-flash-high` | OpenAI-compatible, thinking enabled, 65,536 output tokens |
| `glm-5.3-flash-high` | OpenAI-compatible gateway, thinking enabled, 131,072 output tokens |
| `minimax-m3.1-flash-high` | OpenAI-compatible, adaptive thinking, 524,288 output tokens |

Some paper episodes reached a model through an OpenAI-compatible gateway rather than the vendor endpoint. The
configs list the vendor endpoints with the paper's settings; check `base_url` and `model` against your provider
before you run.
