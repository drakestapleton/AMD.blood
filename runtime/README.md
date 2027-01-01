# AMD.blood runtime: chat with Qwen 3.8 27B on an MI300X or MI325X

`amd-blood-serve` is an OpenAI style chat server for [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8). It takes `messages`, applies the model's chat template and tokenizer, keeps the weights resident in GPU memory and streams each token as the GPU produces it. Everything that runs is Omega source in this folder, compiled by one pinned compiler.

## Status

| Part | State |
|---|---|
| Build | Runs on x86-64 Linux, checked by `sh check.sh` |
| GPU planner and the 39 kernel files | Kernel files identical to builds of the receipts' sources; planner code unchanged since them |
| This server driving a real GPU | **Waiting for its first MI300X or MI325X run.** `check-gpu.sh` is that test |

The receipts cover the same kernels, planner and dispatch code under the earlier server: [MI300X, 2026-12-12](https://github.com/drakestapleton/omega-mv/blob/main/evidence/amd-session-e-mi300x-20261212/README.md) ran 35 of the 39 kernels, and [MI325X, 2026-12-13](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-m9-mi325x-resident-128k/SUMMARY.md) ran resident serving, which adds the other four. Resident serving on an MI300X is a first run too.

New here: the launcher's request loop (`src/worker.om` and four hooks in `src/plan.om`), which reports every token, stops at the end token and can be cancelled. It issues the same GPU work in the same order as the MI325X resident run.

## Run it

You need x86-64 Linux 5.9 or newer, an MI300X or MI325X with the `amdgpu` driver loaded, read and write access to `/dev/kfd` and `/dev/dri/renderD*` (usually the `render` and `video` groups), and about 30 GB of disk.

```sh
git clone https://github.com/drakestapleton/AMD.blood && cd AMD.blood
runtime/build.sh                       # about 2 seconds, plus a 10 MB compiler download
runtime/get-model.sh ~/qwen3.8-27b-fp8 # about 30 GB, every file checked by SHA-256
runtime/out/bin/amd-blood-serve --model-dir ~/qwen3.8-27b-fp8
```

When it prints `listening on port 18099`, check the card against the receipts and then chat:

```sh
runtime/check-gpu.sh
curl -N http://127.0.0.1:18099/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"stream":true}'
```

Any OpenAI client works with the base URL `http://127.0.0.1:18099/v1` and temperature 0.

### GPU memory

Buffer sizes from the planner:

| `--context` | GPU memory |
|---:|---:|
| 4,096 (default, the receipt's setting) | 30.1 GB |
| 32,768 | 32.0 GB |
| 131,072 | 38.5 GB |

The prompt goes through the card one token at a time, about 10 ms each on the MI325X receipt, so a 1,000-token prompt waits about 10 seconds for its first token.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | IPv4 address to listen on. Anyone who can reach it can use the server |
| `--port` | `18099` | TCP port, 0 picks a free one |
| `--node` | first supported GPU | KFD node number. On a shared machine, name yours |
| `--context` | `4096` | Prompt plus reply, 64 to 131072 tokens |
| `--max-slots` | `4` | Requests admitted at once, 1 to 16. One generates, the rest wait; more get a 503 with `Retry-After` |
| `--bin-dir`, `--kernel-dir` | beside the program | Where the planner, launcher and kernels are |
| `--tokenizer-sha256` | the pinned file | Accept another `tokenizer.json` with the same layout |
| `--encode` | | Read one request on standard input, print its prompt token ids, and exit. Runs on any CPU |

## The API

`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`.

- **Messages:** `system` (first only), `user` and `assistant`, with string content or `text` parts, ending with a `user` message. Thinking is off.
- **Honoured:** `max_tokens` or `max_completion_tokens` (default: the rest of the context), `stream`, `stream_options.include_usage`.
- **Accepted at the value a greedy text server already has:** `temperature` 0, `top_p` 1, `n` 1, penalties 0, `logprobs` false, empty `tools`, `response_format` text, any `seed`.
- **Everything else gets a 400** that names the field and says what to send: other temperatures, stop sequences, tools, images, unknown fields, a request larger than the context, or control tokens such as `<|im_end|>` inside a message.

Whole replies carry an extra `amd_blood` object with the token ids and the GPU timings.

## What is in here

| Path | What it is |
|---|---|
| `src/serve.om`, `chat.om`, `reply.om` | The server, request to prompt ids, token ids to JSON |
| `src/worker.om` | The line protocol between the server and the GPU launcher |
| `src/plan.om`, `src/model.om` | From omega-mv, adapted: the plan runner and the tokenizer loader |
| `vendor/` | From omega-mv at `46ba4cbbb`, byte for byte: HTTP, JSON, SHA-256 and the tokenizer |
| `../omega/gpu/amd/` | The launcher, planner, kernel packer and kernel tables this server shares with the rest of the repo |
| `kernels.sha256`, `model.sha256` | Expected digests of the built kernels and the model files |
