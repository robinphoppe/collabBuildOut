# Call the Colab vLLM API

## Where the client runs

**Inside the same Colab runtime.** Use `http://127.0.0.1:8000/v1`, then `POST /chat/completions`. The served model ID is exactly `openai/gpt-oss-120b`. The owner checks `GET http://127.0.0.1:8000/health` and `GET http://127.0.0.1:8000/v1/models`. These checks establish HTTP readiness and which model is offered. Confirm the pinned revision and worker ownership through the [startup prompt](STARTUP_PROMPT.md).

**From an external application.** No approved external inference ingress was tested. The loopback address belongs to the Colab runtime. For a separate deployment permitted by the provider and explicitly approved by the operator, use a private or restricted network path to an authenticated endpoint, Transport Layer Security (TLS) with certificate verification, client authorization and rate and concurrency limits. Keep model and broker credentials in approved secret storage. Limit the routes and callers, enforce request and data limits, and audit requests without saving credentials, private inputs or hidden reasoning. Keep tool execution and authorization at the application or broker boundary. Confirm the deployment and test it from the real client before using it. No external endpoint is provided here.

## Verified G4 profile

| Item | Setting or observation |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, measured 97,887 MiB, compute capability 12.0, driver 580.82.07 |
| Model | `openai/gpt-oss-120b` at `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, 22 files and 65,276,839,171 bytes |
| Packages | Python 3.13, CUDA 12.9 build, `vllm==0.32.0+cu129`, `torch==2.13.0+cu129`, `transformers==5.19.0`, `smolagents==1.26.0`, `openai==3.59.0`, `httpx==0.28.1`. The [notebook](GeminiColab_Workstation.ipynb) embeds the exact 224-entry G4 lock. |
| Template and parser | The pinned snapshot provides `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` and `chat_template.jinja`. The launch supplied no tokenizer or template override. Stock vLLM used its native `openai` tool-call parser. |
| Limits | 8,192 total context tokens, 1,024 reserved maximum completion tokens, one concurrent sequence, configured GPU memory utilization 0.94. Retrieval ran on the CPU. The G4 measured KV cache was 22.03 GiB and 320,487 tokens, with 312,295 over the 8,192-token request limit. |
| Local auth | The recovered server command uses `--api-key` and the successful client supplies `Authorization: Bearer <LOCAL_BEARER>`. Use the bearer supplied privately by the runtime owner. The pilot used a fixed loopback fixture value. That value does not establish any external identity or authorization. Google `drive.file` consent is a separate broker grant. |

The reviewed stock launch used the following arguments. The Section 9 runtime audit projects a subset of the arguments. The staging helper recovers the explicit `--moe-backend`, `--api-key` and logging switches, while the audit confirms the effective Marlin backend. The working notebook uses the same command shape with the local bearer supplied at runtime. Use the notebook's verified ownership and duplicate-start checks before a launch.

```bash
vllm serve "$APPROVED_SNAPSHOT" \
  --host 127.0.0.1 --port 8000 --served-model-name openai/gpt-oss-120b \
  --dtype bfloat16 --attention-backend TRITON_ATTN --moe-backend marlin \
  --enforce-eager --no-enable-prefix-caching --max-model-len 8192 \
  --max-num-seqs 1 --gpu-memory-utilization 0.94 \
  --enable-auto-tool-choice --tool-call-parser openai \
  --api-key "$GEMINICOLAB_LOOPBACK_BEARER" --no-enable-log-requests --no-enable-log-outputs
```

## Request and response contract

- Use `model`, `messages`, `temperature: 0`, `max_tokens: 1024` and `stream: false` for the examples. A plain chat response delivers text in `choices[0].message.content` with a normal `finish_reason: "stop"`. A plain request without tools differs from forcing `tool_choice: "none"` on a tool transcript.
- A native tool request adds `tools`, `parallel_tool_calls: false` and a `tool_choice`. The accepted first turn used `"auto"` while advertising `add` and `final_answer`. The response finished with `"tool_calls"` and returned one structured `choices[0].message.tool_calls[0]` with an `id`, `type: "function"`, `function.name` and JSON-encoded `function.arguments`. Null content is normal while a valid tool call is pending.
- Validate the function, unique identifier, exact arguments and allowed operation before executing it. Append the assistant tool call to history, then append a `role: "tool"` message with content `"42"` and the original ID as `tool_call_id`. Keep the assistant's original function arguments as JSON text.
- On the terminal request advertise only `final_answer` and explicitly select it with `{"type":"function","function":{"name":"final_answer"}}`. Read its required nonempty string `answer` from its native arguments and verify that it matches the executor result. The observed G4 terminal response finished with `"stop"` and empty message text, while the structured call returned `"42"`. A complete native terminal call can finish with `"stop"` or `"tool_calls"` under the reviewed validator. A missing, blank or malformed terminal call, an answer mismatch or `"length"` fails completion. HTTP 200 or completion tokens alone carry no final-answer credit. Ignore reasoning fields.
- The G4 receipt qualifies the pinned agent request and broker path. The examples below are application-owned illustrations of that wire contract. The complete historical HTTP body is unavailable. The working notebook uses the recovered agent adapter, with the pinned library supplying its normal system messages and stop settings. The plain smoke derives from the historical WS-08 style. The bundle has static verification only. For general assignments, count the actual messages and tool schemas via the pinned server’s root `POST /tokenize` using `model`, `messages`, `tools` when present and `add_generation_prompt: true`. Block if the returned `count` plus output reserve is over 8,192, or if counting fails. The examples use small fixed synthetic inputs.

## curl examples inside Colab

Run in Bash with `curl`, `jq` and Python 3. The runtime owner supplies `GEMINICOLAB_LOOPBACK_BEARER` out of band. The example sends the bearer only to the named loopback route, bypasses environment proxies and follows no redirects.

```bash
set -euo pipefail
test -n "$GEMINICOLAB_LOOPBACK_BEARER"
base=http://127.0.0.1:8000/v1

post_chat() {
  curl -fsS --noproxy '*' --max-time 90 \
    -H "Authorization: Bearer $GEMINICOLAB_LOOPBACK_BEARER" \
    -H 'Content-Type: application/json' \
    --data-binary @- "$base/chat/completions"
}

post_chat <<'JSON' | jq -er '
  .choices | select(length == 1) | .[0] | select(.finish_reason == "stop")
  | .message.content | strings | select(test("\\S"))'
{
  "model": "openai/gpt-oss-120b",
  "messages": [{"role": "user", "content": "What is 6 times 7? Reply with the number only."}],
  "temperature": 0, "max_tokens": 1024, "stream": false
}
JSON
```

With the same shell and `post_chat` function, send the native two-turn request.

```bash
add='{"type":"function","function":{"name":"add","description":"Add two integers using the deterministic executor.","parameters":{"type":"object","properties":{"a":{"type":"integer","description":"First integer"},"b":{"type":"integer","description":"Second integer"}},"required":["a","b"]}}}'
final='{"type":"function","function":{"name":"final_answer","description":"Return the exact verified tool result as a string.","parameters":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}}}'
common='{"model":"openai/gpt-oss-120b","temperature":0,"max_tokens":1024,"stream":false,"parallel_tool_calls":false}'
history='[{"role":"user","content":"Call add exactly once with a=17 and b=25. Then call final_answer with the exact tool result as a string."}]'

first=$(
  jq -cn --argjson base "$common" --argjson history "$history" --argjson add "$add" --argjson final "$final" \
    '$base + {messages:$history,tools:[$add,$final],tool_choice:"auto"}' | post_chat
)
assistant=$(
  jq -ce '
    .choices | select(length == 1) | .[0] | select(.finish_reason == "tool_calls")
    | .message | select(.role == "assistant" and (.tool_calls | length) == 1)
    | .tool_calls[0] as $call
    | select($call.type == "function" and $call.function.name == "add"
             and ($call.id | type == "string" and length > 0))
    | {role,content,tool_calls}' <<<"$first"
)
call_id=$(jq -er '.tool_calls[0].id' <<<"$assistant")
args=$(jq -er '.tool_calls[0].function.arguments | strings' <<<"$assistant")

# The application runs the only allowed executor after validating the arguments.
result=$(python3 - "$args" <<'PY'
import json
import sys

def fields(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate argument")
    return out

args = json.loads(sys.argv[1], object_pairs_hook=fields)
if (type(args) is not dict or args.keys() != {"a", "b"}
        or any(type(value) is not int for value in args.values())
        or args != {"a": 17, "b": 25}):
    raise SystemExit("Unexpected add arguments")
print(args["a"] + args["b"])
PY
)
reply=$(
  jq -cn --argjson base "$common" --argjson history "$history" --argjson assistant "$assistant" \
    --arg id "$call_id" --arg answer "$result" --argjson final "$final" '
    $base + {messages:($history + [$assistant,{role:"tool",tool_call_id:$id,content:$answer}]),
             tools:[$final],tool_choice:{type:"function",function:{name:"final_answer"}}}' | post_chat
)
final_args=$(jq -er --arg old "$call_id" '
  .choices | select(length == 1) | .[0]
  | select(.finish_reason == "stop" or .finish_reason == "tool_calls")
  | .message | select(.role == "assistant" and (.tool_calls | length) == 1)
  | .tool_calls[0] | select(.type == "function" and .function.name == "final_answer"
                            and (.id | type == "string" and length > 0) and .id != $old)
  | .function.arguments | strings' <<<"$reply")
python3 - "$final_args" "$result" <<'PY'
import json
import sys

pairs = json.loads(sys.argv[1], object_pairs_hook=lambda pairs: tuple(pairs))
if pairs != (("answer", sys.argv[2]),) or not sys.argv[2].strip():
    raise SystemExit("Missing or mismatched final_answer")
print(sys.argv[2])
PY
```

## Python example inside Colab

This example uses the pinned `httpx` dependency. It shows both the plain request and the two-turn native round trip. The only callable action is the synthetic addition and the terminal call returns its value to the application.

```python
import json
import os

import httpx

BASE = "http://127.0.0.1:8000/v1"
MODEL = "openai/gpt-oss-120b"
ADD = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers using the deterministic executor.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "First integer"},
                "b": {"type": "integer", "description": "Second integer"},
            },
            "required": ["a", "b"],
        },
    },
}
FINAL = {
    "type": "function",
    "function": {
        "name": "final_answer",
        "description": "Return the exact verified tool result as a string.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}


def strict_arguments(raw):
    def fields(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError("Duplicate tool argument")
        return out

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    if type(raw) is not str:
        raise ValueError("Expected native JSON argument text")
    result = json.loads(raw, object_pairs_hook=fields, parse_constant=reject_constant)
    if type(result) is not dict:
        raise ValueError("Expected a native argument object")
    return result


def complete(client, messages, **options):
    response = client.post(
        f"{BASE}/chat/completions",
        json={"model": MODEL, "messages": messages, "temperature": 0,
              "max_tokens": 1024, "stream": False, **options},
    )
    response.raise_for_status()
    choices = response.json().get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected one complete choice")
    return choices[0]


def native_call(choice, expected, finish_reasons):
    message = choice["message"]
    calls = message.get("tool_calls")
    if (choice.get("finish_reason") not in finish_reasons
            or message.get("role") != "assistant" or not isinstance(calls, list) or len(calls) != 1):
        raise ValueError(f"Missing or incomplete native {expected}")
    call = calls[0]
    if (not isinstance(call.get("id"), str) or not call["id"] or call.get("type") != "function"
            or call.get("function", {}).get("name") != expected):
        raise ValueError("Unexpected native tool call")
    return message, call, strict_arguments(call["function"]["arguments"])


def plain_chat(client):
    choice = complete(client, [{"role": "user", "content": "What is 6 times 7? Reply with the number only."}])
    text = choice["message"].get("content")
    if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("No usable plain answer")
    return text.strip()


def native_round_trip(client):
    messages = [{
        "role": "user",
        "content": "Call add exactly once with a=17 and b=25. Then call final_answer with the exact tool result as a string.",
    }]
    first = complete(client, messages, tools=[ADD, FINAL], tool_choice="auto", parallel_tool_calls=False)
    assistant, call, args = native_call(first, "add", {"tool_calls"})

    # The application owns validation and executor dispatch.
    if (args.keys() != {"a", "b"} or any(type(value) is not int for value in args.values())
            or args != {"a": 17, "b": 25}):
        raise ValueError("Unexpected add arguments")
    result = str(args["a"] + args["b"])
    messages += [
        {"role": "assistant", "content": assistant.get("content"), "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": result},
    ]

    terminal = complete(
        client, messages, tools=[FINAL], parallel_tool_calls=False,
        tool_choice={"type": "function", "function": {"name": "final_answer"}},
    )
    _, final_call, final_args = native_call(terminal, "final_answer", {"stop", "tool_calls"})
    if final_call["id"] == call["id"] or final_args != {"answer": result}:
        raise ValueError("Missing or mismatched final_answer")
    return final_args["answer"]


if __name__ == "__main__":
    bearer = os.environ["GEMINICOLAB_LOOPBACK_BEARER"]
    if not bearer.strip():
        raise ValueError("A runtime-local bearer is required")
    with httpx.Client(
        headers={"Authorization": f"Bearer {bearer}"},
        timeout=90, follow_redirects=False, trust_env=False,
    ) as client:
        print("plain", plain_chat(client))
        print("native", native_round_trip(client))
```

## Handle refusals, empty answers and retries

The live G4 returned HTTP 400 for a named choice missing its function name and for a choice naming an unadvertised tool. The refused-loopback test recorded one refusal and zero hosted requests. Fail closed on transport refusal, scope failure or invalid tool proposals. Keep retryable model requests separate from tool execution.

A failed or empty final response can follow a successful write. Record the original call ID, validated argument fingerprint, authorized target and outcome in private application state as the tool executes. On a missing response, check that state and independently reconcile the destination or provider receipt. A completion retry should use the verified result with the original call ID and expose only the terminal function. For a stale revision, refresh metadata and recheck the exact file and permission before proceeding. For a timeout or uncertain write, resolve delivery before sending another write. Use app-level idempotency or conditional writes where supported. The WS-12 pilot reused verified partial outputs and finished only the remaining work.

The [startup prompt](STARTUP_PROMPT.md) lists the G4 receipts that support this contract. The [daily guide](DAILY_OPERATOR_GUIDE.md) covers scoped operator approval and locating output files.
