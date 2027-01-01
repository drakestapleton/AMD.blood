<p align="center">
  <img src="media/brand/banner.webp" alt="AMD.blood: an electrified blood drop with a blue Omega core. LLMs served on AMD GPUs, compiled by Omega." width="100%">
</p>
<p align="center">
  <img src="media/brand/badge-license.png" alt="License: MIT" height="28">
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#what-it-serves"><img src="media/brand/badge-gpu.png" alt="AMD: MI300X and MI325X" height="28"></a>
  <a href="#serve-it"><img src="media/brand/badge-api.png" alt="API: OpenAI style" height="28"></a>
  <a href="#the-scoreboard"><img src="media/brand/badge-coldstart.png" alt="Cold start: 7.2 s on MI325X" height="28"></a>
  <a href="#the-scoreboard"><img src="media/brand/badge-decode.png" alt="Decode: 108.4 tok/s on MI325X" height="28"></a>
</p>

# AMD.blood: LLM serving on AMD GPUs, compiled by Omega

One compiler, `omc`, builds the server from Omegese source: the OpenAI-style HTTP endpoint and the code that drives the GPU straight through the Linux `/dev/kfd` interface. The GPU kernels are instruction tables that Omega packs into AMD code objects.

<p align="center">
  <img src="media/brand/race.webp" alt="Cold start to first tokens on AMD MI325X: Omega 7.2 seconds, vLLM 240.5 seconds, SGLang 309.7 seconds." width="100%">
</p>

<img src="media/brand/header-serve.png" alt="" width="100%">

## Serve it

A 754B model, GLM 5.4 Compact IQ1M, on one MI300X. You need Linux on x86-64, an MI300X with 192 GB, and the model's 19 shards (162.5 GiB on disk, 183.9 GB of GPU memory).

```sh
git clone https://github.com/drakestapleton/AMD.blood && cd AMD.blood
sh build.sh    # fetches the Omega compiler once, then builds everything into out/
sh check.sh    # self-tests, no GPU needed
out/glm54-serve --model-dir /path/to/GLM-5.4-Compact-IQ1M --port 18099 --max-tokens 512
```

Then ask it something:

```sh
curl http://127.0.0.1:18099/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

> [!CAUTION]
> Run it on a trusted network: anyone who can reach port 18099 can use it.

### Or build the Qwen 3.8 27B server from this repo

[runtime/](runtime/) holds the whole server as Omegese source: chat `messages` in, tokens streamed as they are made, on one MI300X or MI325X with about 30 GB of GPU memory in use.

```sh
git clone https://github.com/drakestapleton/AMD.blood && cd AMD.blood
runtime/build.sh
runtime/get-model.sh ~/qwen3.8-27b-fp8      # about 30 GB, checked by SHA-256
runtime/out/bin/amd-blood-serve --model-dir ~/qwen3.8-27b-fp8
```

It builds on x86-64 Linux. The kernels, planner and dispatch code are the ones in the receipts below; this newer server is waiting for its first GPU run, and `runtime/check-gpu.sh` compares it with those receipts. [Details](runtime/README.md)

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The scoreboard

### MI325X: Qwen 3.8 27B FP8, same machine

<p align="center">
  <img src="media/brand/scoreboard.png" alt="MI325X scoreboard, Omega, vLLM, SGLang. Cold start: 7.2, 240.5, 309.7 seconds. Decode: 108.4, 39.5, 93.2 tokens a second. 24-token prompt time: 43.5, 38.6, 64.9 ms. 256-token prompt time: 185.9, 55.8, 279.8 ms." width="100%">
</p>

<details>
<summary>The numbers as a table</summary>

| One request at a time | Omega | vLLM | SGLang |
|---|---:|---:|---:|
| Cold start | **7.15 s** | 240.47 s | 309.73 s |
| Decode, 24 tokens | **108.4 tok/s** | 39.5 tok/s | 93.2 tok/s |
| Decode, 256 tokens, median of 3 | **104.7 tok/s** | 39.2 tok/s | 92.7 tok/s |
| Prompt time, 24 tokens | 43.5 ms | 38.6 ms | 64.9 ms |
| Prompt time, 256 tokens | 185.9 ms | 55.8 ms | 279.8 ms |
| What you ship | **1.01 MB** program and 35 kernel files | 23.0 GB container | 25.5 GB container |

</details>

Measured 2026-12-13 on an earlier Omega build, with all three returning the same 24 output tokens. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-h2h-mi325x-vllm-sglang/SUMMARY.md)

### More on the same card

| Omega on MI325X, Qwen 3.8 27B FP8 | Measured |
|---|---:|
| 1 request, decode | 107.0 tok/s |
| 8 requests together, decode in total | **158.7 tok/s** |
| Longest prompt run | 131,072 tokens, then 25.0 tok/s |

Measured 2026-12-13. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-m9-mi325x-resident-128k/SUMMARY.md)

<img src="media/brand/header-models.png" alt="" width="100%">

## What it serves

| Model | GPU | Program | Measured |
|---|---|---|---|
| GLM 5.4 Compact IQ1M, 754B | MI300X | `glm54-serve` | [12.4 to 13.7 tok/s, live HTTP](https://github.com/drakestapleton/omega-mv/blob/main/om/gpu/glm54/README.md), 2026-12-31 |
| Qwen 3.8 27B FP8 | MI325X | `omega-serve-amd` | [104.4 tok/s, server checked live](https://github.com/drakestapleton/omega-mv/blob/main/evidence/amd-session-e-mi325x-20261212/README.md), 2026-12-12 |
| Qwen 3.8 27B FP8 | MI300X | `omega-serve-amd` | [87.5 tok/s, server checked live](https://github.com/drakestapleton/omega-mv/blob/main/evidence/amd-session-e-mi300x-20261212/README.md), 2026-12-12 |

`sh build.sh` makes both servers, the launcher and 66 GPU kernels from the source in this repo. Checked 2026-12-31 with Omega 2.1.7 on an x86 machine, CPU only: `check.sh` passes 10 of 10. Both servers pass their self-tests, and 22 kernels match the MI300X hardware receipts byte for byte.

<img src="media/brand/header-how.png" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["Your app"] -->|"OpenAI API"| B["HTTP server"]
  B --> C["GPU kernels<br/>packed by Omega"]
  C -->|"/dev/kfd"| D["AMD GPU"]
  O(["omc<br/>Omega compiler"]) -.builds.-> B
  O -.builds.-> C
```

- **Direct to the card:** the launcher queues work through `/dev/kfd`.
- **Small to ship:** a program of about 1 MB, plus kernel files.
- **Next chips:** the MI355X gets bit-identical GLM kernels and the Radeon AI PRO R9700 has its own [RDNA 4 path](https://github.com/drakestapleton/omega-mv/tree/main/gpu/amd/gfx1201) that passes replay checks. First runs on both cards are up next.

<img src="media/brand/header-more.png" alt="" width="100%">

## More

- [omega/](omega/): the full source, copied from omega-mv by [sync.sh](sync.sh) and listed in [SOURCES.sha256](SOURCES.sha256).
- [om/gpu/glm54](https://github.com/drakestapleton/omega-mv/tree/main/om/gpu/glm54): the GLM 5.4 server.
- [gpu/amd](https://github.com/drakestapleton/omega-mv/tree/main/gpu/amd): kernels, launcher and the Qwen 3.8 server.
- [media/brand/](media/brand/): this page's art, drawn in Omegese ([build.sh](media/brand/src/build.sh)).

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights keep their own licenses. AMD, Instinct and Radeon are trademarks of Advanced Micro Devices, Inc. AMD.blood is an independent project by Drake Stapleton.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/hub/head-amd-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/hub/head-amd.webp"><img src="media/hub/head-amd.webp" width="100%" alt="AMD.blood: LLM serving on AMD GPUs, compiled by Omega. Its drop hops on a chip."></picture></p>

<p align="center"><a href="https://github.com/drakestapleton/cuda.blood">CUDA</a> &nbsp;·&nbsp; <b>AMD</b> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Intel.blood">Intel</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Apple.blood">Apple</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/ARM.blood">ARM</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/x86.blood">x86</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/SPIR.blood">SPIR</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/WebGPU.blood">WebGPU</a><br><a href="https://github.com/drakestapleton">All my projects</a></p>
