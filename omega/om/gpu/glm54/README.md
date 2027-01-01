<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# GLM-5.4 Pure-Omega Serving Stack and GGUF Tokenizer (`om/gpu/glm54`)

This package builds two standalone native executables directly out of the `omc` compiler:

- **`gguf-tok`**: A cross-platform GGUF v3 GPT-2/GLM byte-level BPE tokenizer CLI (`a64linux`, `x86linux`, `a64macos`).
- **`glm54-serve`**: A direct `/dev/kfd` AQL inference engine and OpenAI-compatible HTTP/1.1 + SSE server for 754B `GLM-5.4-Compact-IQ1M` (`glm-loop`) on AMD Instinct `gfx942` (MI300X, MI325X) and `gfx950` (MI355X) GPUs (`a64linux`, `x86linux`).

## Build directly from `omc`

```sh
# Cross-platform GGUF v3 BPE tokenizer CLI
seed/out/omc --build-app gguf-tok --out ./gguf-tok
./gguf-tok --self-test

# Direct /dev/kfd GLM-5.4 engine + OpenAI HTTP/1.1 + SSE server
seed/out/omc --build-app glm54-serve --target x86linux --out ./glm54-serve
./glm54-serve --self-test
```

## Serving GLM-5.4 on AMD Instinct MI300X

```sh
./glm54-serve \
  --model-dir /path/to/GLM-5.4-Compact-IQ1M \
  --port 18099 \
  --max-tokens 512
```

Endpoints exposed:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (JSON and `stream: true` SSE, with `reasoning_content` and `content` split on `</think>`)
- `POST /v1/completions` (JSON and `stream: true` SSE)
- CLI modes: `--ask "<prompt>"`, `--self-test`

## Hot Aisle GPU Qualification Matrix (Verified on 2026-12-31 UTC)

Catalog source: `https://hotaisle.xyz/will-it-fit#models` (MI300X, MI325X, MI355X).
Kernel bundle: 27 hand-written AMDGPU CDNA3/CDNA4 kernels (`glm54.s`, 16,848 bytes, bit-identical for `gfx942` and `gfx950`, `sha256=f2fd24def90f941c6a627bfde20615d5201c45ced319a17321c08a2371cd6cce`).

| GPU Model | Arch | HBM Capacity | GLM-5.4-Compact-IQ1M Fit (183.9 GB) | ISA / ELF Assembly | Physical Kernel Suite (27 kernels, 18 suites) | Mutation Self-Check |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AMD Instinct MI300X | `gfx942` | 192 GB (191.69 GiB) | Fits (57 x 3 GiB slabs) | `PASS` | `PHYSICAL=PASS` (2026-12-31 UTC, `enc1-gpuvm015`) | `5/5 CAUGHT (100%)` |
| AMD Instinct MI325X | `gfx942` | 256 GB | Fits | `PASS` (shared `gfx942` binary) | `PHYSICAL=NOT_RUN` (no MI325X attached) | `NOT_RUN` |
| AMD Instinct MI355X | `gfx950` | 288 GB | Fits | `PASS` (bit-identical to `gfx942`) | `PHYSICAL=NOT_RUN` (no MI355X attached) | `NOT_RUN` |

Live physical MI300X serving measurements (`enc1-gpuvm015`, 2026-12-31 UTC, `GLM-5.4-Compact-IQ1M` 19 shards `162.51 GiB` SHA-256 verified):

- Decode throughput: `12.85 tok/s` (`--ask`), `12.89 tok/s` (`POST /v1/chat/completions`), `13.72 tok/s` (`POST /v1/completions`).
- Mutation self-check on physical MI300X (`qualify_hotaisle_gpus.sh`): 5 of 5 deliberate kernel bugs caught (`iq1m_delta_sign_flip`, `iq2xxs_scale_wrong`, `q6k_offset_31`, `mla_skip_swa`, `rope_sin_sign`).
