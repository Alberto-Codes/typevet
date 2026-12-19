---
status: draft
---

# Serve Nemotron Decision on vLLM

Kind: how-to.

Use one idle NVIDIA GPU to serve text questions on demand.
Connect judgevet directly to [vLLM System One](https://github.com/vllm-project/vllm/blob/28813522cd95f1b49abcffa2d9a47616b507893e/docs/models/structured_decisions_models.md#nemotronfordecision).
The server reads the options and returns probabilities at `/v1/systemone`.
Use the [typevet provider bridge](use-typevet-as-a-judgevet-provider.md) for chat models such as Gemma.
The bridge scores tokens from chat completions.
Keep the [Gemma configuration](serve-typevet-on-vllm.md) separate.

## Choose a host

Use Linux x86-64, Bash, curl, jq, uv 0.13.6, a C compiler, C library headers and an NVIDIA driver for
[CUDA 13](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
The [original 4090 run](https://github.com/Alberto-Codes/judgevet/issues/375#issuecomment-7860067762) used driver 620.85.02.
Allow space for four BF16 shards, the Python environment and the package cache.
Check both filesystems with `df -h`.

| GPU | Shell setting | Initial limit | Evidence |
|---|---|---|---|
| RTX 4090, 24 GB | `FRACTION=0.87` | 2,048 tokens | [Local validation](https://github.com/Alberto-Codes/typevet/issues/472) |
| A40, 48 GB | `FRACTION=0.65` | 2,048 tokens | [RunPod test](https://github.com/Alberto-Codes/typevet/issues/472) |
| H100, 80 GB | `FRACTION=0.40` | 2,048 tokens | [RunPod test](https://github.com/Alberto-Codes/typevet/issues/473#issuecomment-7861557020) |

The H100 test used one SXM card. The setting budgets about 32 GB.
[NVIDIA's H100 recipe](https://docs.nvidia.com/dynamo/dev/recipes/nemotron-3-5-decision) uses another revision and packed questions.
Get approval for rental cost and duration before you rent a GPU.
Use a dedicated GPU with SSH access.
Keep the listener on loopback.
Forward the port through SSH if you run the client elsewhere.

## Check the pins

The [NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/cb83b363e8cbef0b2345a5f656eee0c5fc820146)
needs [native support](https://github.com/vllm-project/vllm/pull/69723) that landed after [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0).
Use the [locked wheels](nemotron/requirements.txt) with the [shared configuration](nemotron/serve.yaml).
The lock selects the official vLLM development wheel at [28813522](https://github.com/vllm-project/vllm/commit/28813522cd95f1b49abcffa2d9a47616b507893e).
It replaces the original build at `ca0459e0` and raises Transformers from 5.23.0 to 5.27.1.
The wheel [requires PyTorch 2.14.0](https://github.com/vllm-project/vllm/blob/28813522cd95f1b49abcffa2d9a47616b507893e/requirements/cuda.txt).
The lock keeps CUDA runtime 13.0.96.
Do not upgrade these packages separately.

The local procedure uses no container.
For the rented A40 and H100, use the same lock in a disposable container.
Use `docker.io/library/python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64`
with GPU access, a 70 GB container disk and no public inference port.
The slim image needs GCC and the C library headers for Triton.
The test used Debian bookworm packages `gcc=4:12.2.0-3`,
`gcc-12=12.2.0-14+deb12u1` and `libc6-dev=2.36-9+deb12u15`.
Install the shell tools and uv before starting the recipe.
Use writable paths on the container disk for both roots.
Delete the container disk with the pod.
For comparison, [NVIDIA's example](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/blob/cb83b363e8cbef0b2345a5f656eee0c5fc820146/README.md#vllm-serving)
names the [model image](https://hub.docker.com/r/vllm/vllm-openai/tags?name=nemotron-3.5-decision-8b).
Its index was `vllm/vllm-openai@sha256:5a518e6015c5a32d379bb63d1c6ec8786ff9f540199c9da49ef7660ec0ffc2cc` on 2026-12-18.
The measurements here do not cover that image.

## Prepare the runtime

Start a dedicated Bash shell in the typevet checkout.
Run each block in that shell with tracing off.
Choose a persistent model directory and a separate temporary filesystem.
The shell removes its temporary directory on exit.
Keep the checkpoint for the next run.

```bash
set -euo pipefail
umask 077
MODEL_ROOT=/mnt/storage/models
TEMP_ROOT=/mnt/storage
R=cb83b363e8cbef0b2345a5f656eee0c5fc820146
NAME=NVIDIA-Nemotron-3.5-Decision-8B-BF16
M="$MODEL_ROOT/$NAME/$R"
CFG=docs/how-to/nemotron
D=$(mktemp -d "$TEMP_ROOT/nemotron.XXXXXXXX")
readonly D
trap 'rm -r -- "$D"' EXIT
export UV_CACHE_DIR="$D/uv" HF_HOME="$D/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
uv venv --python 3.12.16 "$D/server"
uv pip sync --python "$D/server/bin/python" --require-hashes --only-binary :all: \
  "$CFG/requirements.txt"
BIN="$D/server/bin"
"$BIN/hf" download "nvidia/$NAME" --revision "$R" --local-dir "$M"
"$BIN/hf" cache verify "nvidia/$NAME" --revision "$R" --local-dir "$M" \
  --fail-on-missing-files --fail-on-extra-files
jq -e '.architectures == ["NemotronForDecision"] and
       .torch_dtype == "bfloat16" and .quantization_config == null' "$M/config.json"
```

The Hub checks the cache online.
Stop if any checksum fails.
The server uses the local files offline.
Do not substitute quantized weights or enable remote code.

## Start, verify and stop

Reserve GPU 0 through the host workload manager.
Run `nvidia-smi` before each launch.
Stop if another workload uses the GPU or holds a reservation.
Leave existing processes alone.
A desktop compositor can use some display memory.
The checks below cannot reserve the GPU or port.

The block generates a temporary key for the [guarded routes](https://github.com/vllm-project/vllm/blob/28813522cd95f1b49abcffa2d9a47616b507893e/vllm/entrypoints/serve/middleware/authenticate.py).
The health route needs no key.
Keep the key out of arguments, logs and source files.
For a remote client, supply a shared secret through your secret manager instead.
Set the fraction for your GPU before you run the block.

```bash
FRACTION=${FRACTION:-0.87}
L=${L:-2048}
PORT=${PORT:-8375}
BASE="http://127.0.0.1:$PORT"
VLLM_API_KEY=$("$BIN/python" -c 'import secrets; print(secrets.token_hex(32))')
printf '%s' "$VLLM_API_KEY" > "$D/client-key"
printf 'Private key file for the client shell: %s/client-key\n' "$D"
export VLLM_API_KEY HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$D/cache" VLLM_CONFIG_ROOT="$D/config" CUDA_VISIBLE_DEVICES=0

"$BIN/python" -c 'import socket, sys
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", int(sys.argv[1])))' "$PORT"
jobs_on_gpu=$(nvidia-smi -i 0 --query-compute-apps=process_name --format=csv,noheader)
if [[ -n "$jobs_on_gpu" && "$jobs_on_gpu" != /usr/bin/kwin_wayland ]]; then
  echo 'GPU in use' >&2
  exit 1
fi

(
  "$BIN/vllm" serve "$M" --config "$CFG/serve.yaml" --port "$PORT" \
    --max-model-len "$L" --max-num-batched-tokens "$L" \
    --gpu-memory-utilization "$FRACTION" &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
  trap 'exit 1' HUP INT TERM
  curl -qfsS --noproxy '*' --retry 90 --retry-connrefused --retry-delay 2 \
    --max-time 3 --retry-max-time 180 "$BASE/health"
  kill -0 "$pid"
  code=$(curl -qsS --noproxy '*' -o /dev/null -w '%{http_code}' "$BASE/v1/models")
  test "$code" = 401
  decision_request() {
    printf 'Authorization: Bearer %s\n' "$VLLM_API_KEY" |
      curl -qfsS --noproxy '*' --max-time 60 --header @- "$@"
  }
  decision_request "$BASE/v1/models" | jq -e 'any(.data[]; .id == "nemotron")'
  decision_request "$BASE/v1/systemone" --json '{
    "model":"nemotron", "state":{"ticket":"The service is down."},
    "questions":{"urgent":{"type":"noul","instructions":"Is the service down?"}}
  }' | jq -e 'select(.model == "nemotron") | .answers.urgent.noul |
              select(type == "number" and . >= 0 and . <= 1)'
  read -r -p 'Press Enter to stop this server. ' </dev/tty
)
nvidia-smi
```

Check the startup log for `NemotronForDecision`, `torch.bfloat16` and no quantization.
Check that vLLM applies `state_sees_own_question`.
The final number is the probability of yes.
The test checks the response shape.
It does not measure model quality.

While the prompt waits, connect judgevet to `http://127.0.0.1:8375` with model `nemotron`.
In a second local shell, set `JUDGEVET_NEMOTRON_KEY` with
`export JUDGEVET_NEMOTRON_KEY="$(cat /path/to/client-key)"`.
Use the path from the first shell.
Follow [the client checks](https://github.com/Alberto-Codes/judgevet/issues/396).
Run `unset JUDGEVET_NEMOTRON_KEY` after the checks.
For SSH, use `ssh -N -L 127.0.0.1:8375:127.0.0.1:8375 user@host`.
Press Enter to stop only this server.
Verify that its processes released the GPU.
Repeat the launch block to reuse the same cached weights without a download.
Run `exit` to release the temporary environment.
On rented infrastructure, delete the instance and disposable disks.
Check the provider inventory and final charges.

## Size the workload

On the RTX 4090, the BF16 weights took 15.94 GiB to load.
Each row shows one launch with cached weights and the same value for both token limits.
The first launch followed an interrupted warm-up.
A [fresh runtime](https://github.com/Alberto-Codes/typevet/issues/472) took 49.88 s to reach health and 24.43 s on restart.
Both runs used the weights on disk.
Memory includes the desktop. A sample every 100 ms can miss a short peak.

| Token limit | Seconds to health | Peak MiB | Last accepted input | Time for that read |
|---|---:|---:|---:|---:|
| 2,048 | 19.13 | 17,247 | 2,047 | 215 ms |
| 16,384 | 23.95 | 19,493 | 16,383 | 2.45 s |
| 32,768 | 25.28 | 21,933 | 32,767 | 6.70 s |

The next token caused HTTP 400 in each case.
The server reads each question separately with the default layout.
Total input usage can exceed the limit for one read.
With three questions, the unpacked request took 66.51 ms and the packed request took 44.49 ms.
Each median covers 20 warm calls at the smallest limit.
Packing changed the most likely Score level from concerned to angry.
Use the [measurements and controls](https://github.com/Alberto-Codes/typevet/issues/472) to compare a new run.

## Compare GPUs for short decisions

The [A40 run](https://github.com/Alberto-Codes/typevet/issues/472#issuecomment-7861525532) and
[H100 run](https://github.com/Alberto-Codes/typevet/issues/473#issuecomment-7861557020)
used the same [client probe](https://github.com/Alberto-Codes/typevet/issues/472#issuecomment-7861493078).
Each client ran on the server host.
The table shows one unpacked request with a Noul, a Choice and a Score.
Each read used the 2,048-token configuration.
The median covers 20 sequential requests after one warm-up.
The last two columns cover 40 requests with eight concurrent clients.

| GPU | Peak MiB | Mixed median | Requests per second | 95th percentile |
|---|---:|---:|---:|---:|
| RTX 4090 | 17,247 | 66.42 ms | 21.04 | 387 ms |
| A40 | 16,993 | 124.86 ms | 13.28 | 623 ms |
| H100 SXM | 17,503 | 21.53 ms | 73.12 | 127 ms |

All three GPUs served the BF16 model on one card.
The A40 cost less per request at the tested load and rental rates.
The H100 gave the lowest latency at eight clients.
For capacity planning, measure your input lengths and arrival rate.
Include time in the queue and any network delay.
These short runs exclude idle time and do not establish sustained capacity.
All three GPUs changed the most likely Score level when the client packed questions.

## Diagnose a failed run

- **Address in use.** Choose another free port. Leave the current listener running.
- **Failed to find C compiler.** Install GCC and the C library headers before launch.
- **No health response.** Read the startup log. Check the driver, memory and wheel pins.
- **HTTP 401.** Check the bearer key. A successful health check does not establish access to the model.
- **Wrong model.** Check the local revision and served alias. The alias alone cannot prove the checkpoint.
- **HTTP 400.** Check the rendered prompt length. Reserve one token for the answer.
  A 2,048-token server accepts at most 2,047 input tokens per read.
  Set `L` to 16384 or 32768 before launch for the [original boundary probes](https://github.com/Alberto-Codes/judgevet/issues/375#issuecomment-7860067762).
  Both token limits must change together. Check free memory again.
  A successful read does not establish accuracy at that length.

Keep the default layout for comparisons.
Test packed reads separately with the top-level request field
`"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}`.
Packed questions share a state and can change the winning answer.
Keep the model, question order and context limit fixed.
