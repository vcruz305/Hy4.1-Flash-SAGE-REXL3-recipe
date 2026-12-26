#!/usr/bin/env bash
# End-to-end checks against the running Hy4.1-Flash server:
#   1. greedy t=0 chat (no_think): HTTP 200, finish_reason=stop, answer contains Paris, no leaked markers
#   2. sampled t=0.9, top_p=1.0, seed=1 (no_think): HTTP 200, non-empty reply
#   3. thinking split (high): reasoning_content and content are separate channels, answer contains 391
#   4. tool_calls: the get_weather tool call is parsed into tool_calls with Tokyo
#   5. /metrics: DFly2.1 speculative acceptance per decode round > 1.0
#   bash scripts/smoke.sh    prints SMOKE PASS or SMOKE FAIL; exit status 0 or 1
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

python3 - "$HOST" "$PORT" "$PACK_NAME" <<'PY'
import json
import os
import sys
import urllib.error
import urllib.request

host, port, model = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://{host}:{port}"
api_key = os.environ.get("REXL3_API_KEY")
LEAKED = (
    "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>",
    "<｜reasoning_mode:opensource｜>",
    "<think:opensource>", "</think:opensource>",
    "<tool_call:opensource>", "</tool_call:opensource>",
    "<tool_calls:opensource>", "</tool_calls:opensource>",
    "<arg_key:opensource>", "</arg_key:opensource>",
    "<arg_value:opensource>", "</arg_value:opensource>",
    "<think>", "</think>",
    "<|im_start|>", "<|im_end|>", "<|eos|>",
)
fails = []


def req_headers():
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def resolve_model(requested):
    try:
        req = urllib.request.Request(base + "/v1/models", headers=req_headers())
        with urllib.request.urlopen(req, timeout=10) as r:
            ids = [m.get("id") for m in (json.loads(r.read().decode()).get("data") or [])
                   if m.get("id")]
    except Exception:
        return requested
    if requested in ids:
        return requested
    if len(ids) == 1:
        print(f"  NOTE: server advertises model id {ids[0]!r} (pack {requested!r}); using it")
        return ids[0]
    return requested


model = resolve_model(model)


def post(path, body, timeout=900):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), req_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:500]
    except Exception as e:
        return 0, repr(e)


def fail(msg):
    fails.append(msg)
    print(f"  FAIL: {msg}")


def check_chat(name, body):
    code, resp = post("/v1/chat/completions", body)
    if code != 200 or not isinstance(resp, dict):
        fail(f"{name}: HTTP {code}: {resp!r}")
        return None
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    # hy_v4.rs strips inner <tool_call:opensource>...</tool_call:opensource> blocks into tool_calls
    # and can leave an empty <tool_calls:opensource></tool_calls:opensource> wrapper in content.
    check_content = content
    if ch.get("finish_reason") == "tool_calls" and check_content == "<tool_calls:opensource></tool_calls:opensource>":
        check_content = ""
    leaked = [m for m in LEAKED if m in check_content or m in reasoning]
    print(f"  {name}: http=200 finish={ch.get('finish_reason')!r} content={content[:70]!r} "
          f"reasoning_len={len(reasoning)} leaked={leaked}")
    if leaked:
        fail(f"{name}: leaked markers {leaked}")
    return {"resp": resp, "choice": ch, "msg": msg, "content": content,
            "reasoning": reasoning, "finish": ch.get("finish_reason")}


print("check 1: greedy t=0 (no_think)")
r = check_chat("greedy", {
    "model": model,
    "messages": [{"role": "user", "content": "What is the capital of France? Answer with the city name only."}],
    "temperature": 0, "max_tokens": 128, "reasoning_effort": "no_think",
})
if r:
    if "Paris" not in r["content"]:
        fail(f"greedy: 'Paris' not in content: {r['content'][:200]!r}")
    if r["finish"] != "stop":
        fail(f"greedy: finish_reason={r['finish']!r}, expected 'stop'")

print("check 2: sampled t=0.9, top_p=1.0, seed=1 (no_think)")
r = check_chat("sampled", {
    "model": model,
    "messages": [{"role": "user", "content": "Explain why the sky is blue in one short sentence."}],
    "temperature": 0.9, "top_p": 1.0, "seed": 1,
    "max_tokens": 256, "reasoning_effort": "no_think",
})
if r:
    if not (r["content"] or r["reasoning"]):
        fail("sampled: empty reply")
    if r["finish"] not in ("stop", "length"):
        fail(f"sampled: finish_reason={r['finish']!r}")

print("check 3: thinking split (reasoning_effort=high)")
r = check_chat("thinking", {
    "model": model,
    "messages": [{"role": "user", "content": "Compute 17 * 23 and explain briefly."}],
    "temperature": 0, "max_tokens": 700, "reasoning_effort": "high",
})
if r:
    if not r["reasoning"]:
        fail("thinking: reasoning_content is empty (expected a reasoning block)")
    if not r["content"]:
        fail("thinking: content is empty (expected a final answer after reasoning)")
    if "391" not in r["content"]:
        fail(f"thinking: answer does not contain 391: {r['content'][:200]!r}")

print("check 4: tool_calls")
r = check_chat("tool_calls", {
    "model": model,
    "messages": [{"role": "user", "content": "Check the current weather in Tokyo using the get_weather tool."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
    "tool_choice": "auto",
    "temperature": 0, "max_tokens": 400, "reasoning_effort": "no_think",
})
if r:
    calls = r["msg"].get("tool_calls") or []
    if not calls:
        fail(f"tool_calls: no parsed tool_calls in message: {r['msg']}")
    else:
        fn = (calls[0].get("function") or {})
        args = fn.get("arguments") or ""
        print(f"  tool_calls: name={fn.get('name')!r} arguments={args!r}")
        if fn.get("name") != "get_weather":
            fail(f"tool_calls: function name {fn.get('name')!r}, expected 'get_weather'")
        if "Tokyo" not in args:
            fail(f"tool_calls: arguments do not name Tokyo: {args!r}")

print("check 5: /metrics DFly2.1 speculative acceptance")
try:
    req = urllib.request.Request(base + "/metrics", headers=req_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        metrics = resp.read().decode("utf-8", "replace")
except Exception as e:
    metrics = ""
    fail(f"metrics: {e!r}")

accepted = rounds = 0.0
for line in metrics.splitlines():
    if line.startswith("#") or not line.strip():
        continue
    key, _, val = line.partition(" ")
    try:
        v = float(val.strip())
    except ValueError:
        continue
    if key.startswith("rexl3_spec_position_accepted_total"):
        accepted += v
    elif key.startswith("rexl3_spec_seq_rounds_total"):
        rounds += v
if rounds <= 0:
    fail("metrics: no rexl3_spec_seq_rounds_total counter (DFly2.1 drafting off or no traffic?)")
else:
    acc_per_round = accepted / rounds
    print(f"  metrics: accepted_positions={accepted:.0f} seq_rounds={rounds:.0f} "
          f"accepted_per_round={acc_per_round:.2f} tokens_per_round={1 + acc_per_round:.2f}")
    if acc_per_round <= 1.0:
        fail(f"metrics: speculative acceptance {acc_per_round:.2f} <= 1.0 (DFly2.1 not effective?)")

if fails:
    print(f"SMOKE FAIL: {len(fails)} check(s) failed")
    sys.exit(1)
print(f"SMOKE PASS: model={model} greedy+sampled+thinking+tool_calls+metrics ok")
PY
