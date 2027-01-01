## SHAInet - A neural network in pure [Crystal](https://crystal-lang.org/)

SHAInet (Super Human Artificial Intelligence Network) is a neural network library written in pure [Crystal](https://crystal-lang.org/). Originally created for biologically inspired neural network research, it has evolved into a general-purpose library for training and running neural networks, with a focus on simplicity and ease of use.

---

## Features

- CPU and GPU (CUDA) support
- Multiple layer types and activation functions
- Various training algorithms (SGD, Adam, iRprop+, etc.)
- Streaming data support for large datasets
- HuggingFace model import via SafeTensors (no Python required)
- LLM inference: LLaMA, Mistral, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5 and Qwen4-35B-A3B
  (Qwen3.5's Gated DeltaNet hybrid stack runs on the GPU; a 27B k-quant GGUF fits
  a 16 GB card with the trunk placed automatically; Qwen4's 15 GB of experts run
  from a per-layer device cache -- see below)
- Direct GGUF loading (Ollama blobs or `.gguf` files) with weights dequantized
  inside the GEMV/GEMM kernels, and automatic layer placement -- no environment
  variables required. Q4_K/Q6_K plus the i-quants IQ4_XS, IQ3_S and IQ3_XXS run on
  dedicated kernels; the lower-bit types (IQ2_S/XS/XXS, Q2_K, IQ1_M) load too, so
  mixed-precision files like ISTA-DASLab's GSQ-RCO builds work as shipped
- KV-cache decoding, Q8/Q4 weight quantization, and MoE expert offload
  (run large Mixture-of-Experts models on small GPUs)
- Text to speech with Qwen3-TTS: built-in speakers, voices designed from a text
  description, and voice cloning from a short clip, plus an OpenAI-compatible
  `/v1/audio/speech` endpoint

---

## Installation

Add to your `shard.yml`:

```yaml
dependencies:
  shainet:
    github: BrightSec/shainet
```

### GPU Acceleration (Optional)

- Install the CUDA Toolkit and ensure `libcudart.so` and `libcublas.so` are in your `LD_LIBRARY_PATH`.
- SHAInet will auto-detect CUDA and use GPU acceleration if available.
- For cuDNN support, ensure `libcudnn.so` is also in your `LD_LIBRARY_PATH`.
- Compile the project with `-Denable_cuda`

Check CUDA availability:

```crystal
require "shainet"
puts "CUDA available: #{SHAInet::CUDA.available?}"
puts "CUDA version: #{SHAInet::CUDA.version || "unknown"}"
```

#### Optimized GPU Setup

For best performance (especially with transformers):

```bash
git clone https://github.com/BrightSec/shainet.git
cd shainet
make install
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(pwd)
make test
```

To build kernels manually:

```bash
./build_cuda_kernels.sh
```

#### RTX 30/40 Series (Ampere/Ada) Note

These GPUs use TF32 tensor cores by default for FP32 matrix multiply, which
reduces mantissa precision from 23 to 10 bits. For LLM inference this can cause
non-deterministic token generation. SHAInet sets
`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` automatically, but for full
FP32 precision also set:

```bash
export NVIDIA_TF32_OVERRIDE=0
```

### Device management

Layers such as `LayerNorm` allocate workspace matrices on the first forward pass
and reuse them across iterations. Call `to_gpu!` or `to_cpu!` only when
switching devices. Repeated calls without a device change keep the existing
workspaces to avoid unnecessary allocations.

---

## Usage

See `examples/` for more.

### XOR Example

```crystal
require "shainet"

data = [
  [[0.0, 0.0], [0.0]],
  [[1.0, 0.0], [1.0]],
  [[0.0, 1.0], [1.0]],
  [[1.0, 1.0], [0.0]],
]

net = SHAInet::Network.new
net.add_layer(:input, 2)
net.add_layer(:hidden, 2)
net.add_layer(:output, 1)
net.fully_connect

net.train(data: data,
  training_type: :sgdm,
  cost_function: :mse,
  epochs: 5000,
  log_each: 1000)

puts net.run([0, 1])
```

For multiclass training with raw logits, use an identity output and
`cost_function: :c_ent_sm`; targets can be one-hot vectors or single class indices.
`:mse` and `:c_ent` remain elementwise losses. TransformerBlock training currently
supports SGD only (its internal sublayers use plain SGD; momentum applies to
dense projections). Embeddings and output projections are also updated; inference-only
LLaMA, Gated DeltaNet and quantized blocks cannot be trained through `Network#train`.
Transformer dropout is applied only during training.

`save_as_string` / `load_from_string` preserve topology, weights and supported
activations for **plain dense networks only**. Loading requires an empty network.
Legacy files containing a `Proc` address instead of an activation name cannot
be restored safely; embedding, transformer and quantized models need their
dedicated model loaders rather than this dense JSON format.

### Load a GGUF model (Ollama blob or `.gguf` file)

Point `HFLoader.load` at an Ollama model name, a blob, or a `.gguf` file. Q4_K and
Q6_K weights are kept quantized and dequantized inside the GEMV/GEMM kernels, and
layer placement is automatic — **no environment variables are needed**:

```crystal
net = SHAInet::HFLoader.load("qwen3.5:27b")          # Ollama model name
net = SHAInet::HFLoader.load("/path/to/model.gguf")  # or a file
net.use_kv_cache = true
tokenizer = SHAInet::GGUF.extract_tokenizer("qwen3.5:27b")
```

**CPU only:** Build without `-Denable_cuda`, for example
`crystal build --release examples/agent.cr -o agent`. Qwen3.5 and Qwen4 GGUF
inference uses native Crystal kernels; no CUDA toolkit, OpenMP runtime or
separate CPU kernel library is required. Set `OMP_NUM_THREADS` to cap CPU
workers. The KV cache uses FP32, and MTP and DFlash2 drafting are disabled.
Use `SHAINET_MAX_CONTEXT` to limit cache memory.

Dense **Qwen2 and Qwen2.5** GGUFs use CPU inference, including in CUDA builds.
Pass a single `.gguf` file. The loader supports tied or separate output
weights, Q/K/V biases and full-width RoPE with optional YaRN. The OpenAI
example uses ChatML without a thinking primer and recognizes the Hammer 2.1
template embedded in the GGUF. It returns structured calls to the client;
it does not execute them. With tools declared, Qwen2 replies are buffered
until the server can distinguish plain text from a JSON call.

```sh
crystal build --release examples/openai_server.cr -o openai_server
OMP_NUM_THREADS=8 SHAINET_SERVER_CONTEXT=8192 ./openai_server /path/to/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

With CUDA, the Qwen3.5 loader sums the real GGUF tensor sizes, measures free VRAM, and places as many
layers on the card as fit, leaving the rest resident in host RAM. On a 16 GB card a
27B Q4_K/Q6_K model places 52 of 64 layers plus `lm_head`.

A mixed-precision i-quant build of the same 27B model fits **entirely** on the same
card -- ISTA-DASLab's `Qwen3.8-27B-GSQ-RCO-IQ3_S` (11.8 GB) places all 64 layers with
nothing left on the host. That matters more than the file size suggests: eliminating
host-resident layers removes the per-token PCIe streaming that otherwise dominates
decode. Measured on one 16 GB card, same prompt and same greedy output: **85 ms/token
all-resident against 127 ms** for the Q4_K build at 52 of 64 layers.

Files like these assign a quantization type per tensor rather than one type for the
whole model, so a single file mixes eight of them. Those carrying most of the weight
(IQ4_XS, IQ3_S, IQ3_XXS) have dedicated GEMV kernels; the low-bit tail is converted
once at load time.

Weights left on the host are handled differently depending on batch size, because
the two regimes are bound by different resources. Generating one token is
memory-bound — the CPU streams those weights at full DDR5 bandwidth, so it keeps
up. Prefill at hundreds of rows is compute-bound instead, where a CPU is about two
orders of magnitude off the GPU, so past 32 rows the quantized weight is uploaded
to the card and the matmul runs there. This mirrors llama.cpp's `offload_op`
scheduler hook and uses its 32-row threshold; override with
`SHAINET_HOST_OFFLOAD_MIN_ROWS`, or disable with `SHAINET_HOST_OFFLOAD_OP=0`.

For full fp32 determinism SHAInet sets `CUBLAS_PEDANTIC_MATH` on its cuBLAS
handles, so TF32 tensor cores are not used for SGEMM and `NVIDIA_TF32_OVERRIDE=0`
is not required. Set `SHAINET_CUBLAS_TF32=1` to allow TF32 back.

### NVIDIA Nemotron Labs Dory2.0 4B (GGUF `dory2`)

`HFLoader.load` accepts the official [NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4-GGUF)
and [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
GGUF files. Both use native CPU inference and memory-mapped weights by
default. No separate model runtime or conversion is needed.

On CPU you can also load the [robit Q4_K_M (2.69 GB) and Q8_0 (4.39 GB) GGUFs](https://ollama.com/robit/nemotron-labs-dory2.0-4b/tags).
Pass the local GGUF model file, not an Ollama tag or manifest. Q4_K_M mixes
Q4_K and Q6_K tensors. These are **weight** formats, independent of the
`SHAINET_DORY_KV_DTYPE` cache setting. Use NVIDIA's NVFP4 or BF16 for CUDA.

```sh
crystal build --release examples/openai_server.cr -o openai_server
SHAINET_DORY_LOOPS=2 SHAINET_DORY_KV=last_loop SHAINET_DORY_KV_DTYPE=q8 \
  SHAINET_SERVER_CONTEXT=8192 ./openai_server /path/to/Dory2.0-4B-NVFP4.gguf
```

The settings below are read at load time. The examples use the embedded
tokenizer. The server accepts `chat_template_kwargs.enable_thinking: false`
for a direct answer; this does not change the number of recurrent passes.

| Setting | Values | Default |
|---|---|---|
| `SHAINET_DORY_LOOPS` | `1` through `4` | GGUF `dory2.num_loops` (4) |
| `SHAINET_DORY_KV` | `per_loop` or `last_loop` | GGUF cache mode (`per_loop`) |
| `SHAINET_DORY_KV_DTYPE` | `f32` or `q8` | `f32` |
| `SHAINET_DORY_DEVICE` | `1` to use CUDA for cached inference | `0` |

CPU projections, independent GDP groups and cached attention heads share a pool of workers.
Set `OMP_NUM_THREADS` before starting the process; the count includes the
calling thread. Start with one worker per physical core and compare with
fewer workers on hybrid CPUs. `OMP_NUM_THREADS=1` runs serially. On supported
x86-64 systems SHAInet detects AVX2 at runtime for NVFP4 and Q8_0 decode,
batched projections, Q4_K/Q6_K integer products and Q8 value sums.
Set `SHAINET_CPU_AVX2=0` to compare with the portable kernels.

`last_loop` retains the final pass's keys and values for the next chunk or
decode step. It reduces memory, not the number of attention passes.
Each pass still has its own convolution and Gated DeltaProduct
state. Compared with `per_loop`, outputs can change across chunk boundaries.
Q8 uses one FP32 scale per key or value head per token and is lossy.
At four loops the attention cache payload falls from 120 KiB/token (per-loop
FP32) to 48 KiB/token (last-loop FP32) or 12.375 KiB/token (last-loop Q8).
`net.dory.not_nil!.kv_bytes_per_token` excludes weights, recurrent state,
allocator capacity, snapshots and temporary buffers. The 256K model limit
is not a guarantee that a given context fits in RAM.

For CUDA, rebuild both the kernels and the executable. For example:

```sh
./build_cuda_kernels.sh
crystal build --release -Denable_cuda examples/openai_server.cr -o openai_server
LD_LIBRARY_PATH=".:$LD_LIBRARY_PATH" SHAINET_DORY_DEVICE=1 \
  SHAINET_DORY_LOOPS=2 SHAINET_DORY_KV=last_loop SHAINET_KV_DTYPE=f16 \
  SHAINET_SERVER_CONTEXT=16384 ./openai_server /path/to/Dory2.0-4B-NVFP4.gguf
```

The CUDA path requires the packed projections, workspaces and KV cache
to fit on one GPU. It decodes NVFP4 directly on the device, including on
GPUs without FP4 tensor cores. Bulk prefill uses a shared 32 MiB unpack
buffer and FP32 cuBLAS. Use `net.use_kv_cache = true` in library code.
Device attention uses `SHAINET_KV_DTYPE`; unset the CPU-only
`SHAINET_DORY_KV_DTYPE=q8` before enabling CUDA. An explicit CUDA request
fails at load time if the required kernels are missing. Self-speculative
decoding is not implemented.

To run the optional checkpoint tests, point `DORY_BF16_GGUF`, `DORY_NVFP4_GGUF`,
`DORY_Q4_K_M_GGUF` or `DORY_Q8_0_GGUF` at the corresponding local files and
run `crystal spec --release spec/gguf_spec.cr`.

### Qwen4-35B-A3B (GGUF `qwen4exp`)

The same `HFLoader.load` call takes Qwen4-35B-A3B GGUFs, split files included (pass
the first shard). Verified against llama.cpp on unsloth's `UD-IQ3_S` build: the same
greedy tokens, and llama.cpp's own chat template reproduced token for token.

```crystal
net = SHAInet::HFLoader.load("~/models/qwen4/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
```

With CUDA, everything except the routed experts goes to the GPU, about 2 GB. The experts
(14.8 GB at IQ3_S) do not fit next to it on a 16 GB card. Instead, each layer gets
a device cache over the mmap holding the same share of the free VRAM, about 190 of
its 256 experts. A miss copies one expert (1-2 MB) and replaces the least recently
used one. After warm-up about 95% of decode lookups hit. Prefill misses are staged
for that one product rather than entering the cache, so a long prompt does not evict
what decode needs. For up to 8 tokens, the routed experts run as one GEMV launch per
projection over every (token, expert) pair rather than three launches per expert.

After the initial upload, SHAInet switches the GGUF mappings from sequential to
normal paging. To trade more host RAM and load time for fewer disk reads during
decode, there are two independent, **opt-in** settings:

- `SHAINET_QWEN4_EXPERT_RAM_MB` caps page-locked copies of the routed experts
  in MiB, shared across layers. High expert IDs are copied first because the
  initial VRAM fill holds the low ones. These copies support asynchronous
  uploads on a miss. An evicted expert outside the budget still uses the mmap.
- `SHAINET_QWEN4_PLE_RAM=1` pins the entire n-gram table **in addition** to
  the expert budget. Its size depends on the GGUF and can exceed 10 GiB.

Leave headroom for the OS and other applications: pinned RAM cannot be paged
out. The loader logs actual allocations and falls back to mmap on allocation
failure. Run `SHAINET_SPEC_STATS=1 ./agent /path/to/model.gguf` to see decode
speed, draft acceptance and expert cache hits after prefill.

With all experts in VRAM or a complete pinned copy of the layer's experts, CUDA
can select the top eight, update the LRU and fetch missing weights without
returning router logits to the CPU. The loader reports how many layers qualify.
For example, with the 15,232 MiB UD-IQ3_S experts and enough free system RAM:

```sh
LD_LIBRARY_PATH=. SHAINET_QWEN4_EXPERT_RAM_MB=15360 SHAINET_SPEC_STATS=1 \
  ./agent /path/to/model.gguf
```

The budget covers **all** experts, not just the ones initially outside VRAM:
any expert can be evicted later. Partial pinning, older kernels and unsupported
layouts keep the host router. `SHAINET_QWEN4_DEVICE_ROUTING=0` forces that path
for comparison without changing the RAM or VRAM budget.

During prefill, device routing returns just the eight selected logits and IDs
per token. The host still normalizes them and groups tokens by expert. Grouped
MoE uploads uncached pinned weights directly; mmap weights still use staging
buffers. `SHAINET_MOE_DIRECT_PREFILL=0` restores packed host copies.
For groups of 2–32 experts, CUDA unpacks each projection's weights in one
launch. `SHAINET_MOE_BATCH_DECODE=0` restores per-expert unpacking, also
used for larger groups and older kernel libraries. This affects prefill,
not token generation.

Qwen4 prefill also shares Q8 weights and activations across four input rows
and four output columns in the hyper-connection projections. Set
`SHAINET_QWEN4_HC_PREFILL=0` to use the previous kernels. Rebuild with
`./build_cuda_kernels.sh` and recompile the agent or server for both changes.

Text-only sparse prefill selects attention blocks on the GPU for up to 4096
query rows at a time. `SHAINET_QWEN4_QSA_PREFILL=0` forces host selection.
Older CUDA libraries fall back to host selection for both operations.

With DFlash 2, device routing and a complete pinned mirror, the first
prefill slice seeds each layer's GPU slots with its most frequently routed
experts instead of the lowest IDs. Decode protects every expert needed by
the current window, gives recent hits priority over one-off draft accesses
and overlaps cache fills with the shared expert. The RAM and VRAM budgets
do not change. `SHAINET_QWEN4_EXPERT_REUSE=0` restores the original LRU
path. `SHAINET_SPEC_STATS=1` reports the MiB of expert weights loaded by
decode misses, excluding initial seeding, prefill and PCIe protocol overhead.

Grouped prefill can retain up to 32 already-staged experts per layer and
slice without another host transfer. Only experts used by at least two
tokens qualify. Later slices of the initial prompt can replace less-used
experts after their last read. Once decoding starts, only tails of at most
64 tokens can replace cold slots unused by that tail. This uses the same
VRAM budget and requires the DFlash 2 reuse path above. Set
`SHAINET_QWEN4_PREFILL_REUSE=0` to keep prefill misses temporary.

After the first 64 verification rows (including rejected drafts), DFlash 2
redistributes expert slots once per loaded model. Layers that used fewer
distinct experts lend up to 32 cold slots to busier layers with identical
weight layouts. Each donor keeps at least 64 slots, enough for a full verify
window. The expert weight budget stays fixed; the router stores three extra
pointers per reassigned layer's slot. `SHAINET_QWEN4_EXPERT_BALANCE=0`
keeps the initial per-layer split, as do older CUDA libraries.

Four- and eight-row verification uses specialized Q6_K kernels at Qwen4's
projection sizes. `SHAINET_QWEN4_Q6K_VERIFY=0` selects the generic kernel.
On Qwen4 layers with Q5_K inputs, decode and verification project Q, K, V
and the output gate in one CUDA launch per recurrent layer. Set
`SHAINET_QWEN4_GDN_Q5=0` to restore separate launches, including in graphs.

For eight or more routed pairs, CUDA uses specialized IQ3_S, IQ3_XXS and
IQ4_XS kernels for the 2048-to-512 and 512-to-2048 expert projections.
Each warp reuses its FP32 activation loads for two outputs without
changing the order of either sum.
Set `SHAINET_QWEN4_IQ_PAIRS=0` to compare with the generic 16-warp launch.

Rebuild with `./build_cuda_kernels.sh` and recompile the agent with
`--release -Denable_cuda` for device-side sparse block selection and draft
argmax. Older kernel libraries fall back to host selection. For comparison,
`SHAINET_QWEN4_QSA_DECODE=0` keeps host block selection.

By default, `SHAINET_QWEN4_PLE_DECODE=ordered` keeps short-window n-gram gating,
convolution and accepted history on CUDA with the host's ordered FP64 sums
and FP32 rounding points. For IQ4_NL, the GPU decodes the compressed rows.
With `SHAINET_QWEN4_PLE_RAM=1` and mapped host memory, it also computes the
n-gram indices and reads the pinned table directly. Otherwise the CPU stages
only the selected rows from the mmap. No extra pinning is required.
Set `SHAINET_QWEN4_PLE_DECODE=0` for host reductions, also the fallback
with older libraries.
`SHAINET_QWEN4_PLE_DECODE=1` retains the previous FP32 CUDA path, whose
different rounding can change sampled text.

The file's MTP block drafts one token per step for speculative decoding, the agent's
and server's default for this model (`SHAINET_SPEC_K` overrides; later drafts are
kept far less often). Measured on an RTX 4090 Laptop at a 16K context over 256 tokens
of a chat answer: 52 tok/s without MTP and 63 tok/s with it, 85% of drafts kept. A
1500-token prefill takes about 6.5 s.

**Optional DFlash 2 block drafting:** for Qwen4-35B-A3B GGUF on Ampere or
newer, the agent and OpenAI server can use the BF16
[RadixArk sidecar](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
instead of MTP. Download `config.json` and `model.safetensors` into one directory.
No Python or second target model is needed at runtime. For example, with the
Hugging Face CLI:

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 \
  --local-dir "$HOME/models/qwen4/dflash2"
./build_cuda_kernels.sh
crystal build --release -Denable_cuda examples/agent.cr -o agent
LD_LIBRARY_PATH=. SHAINET_DFLASH2="$HOME/models/qwen4/dflash2" \
  SHAINET_SPEC_STATS=1 ./agent /path/to/model.gguf
```

The sidecar takes about 0.9 GiB of VRAM including scratch and a separate
2,048-position sliding cache. It is allocated before sizing the expert cache.
It predicts seven proposals in parallel; `SHAINET_SPEC_K` controls how many
the target verifies (1-7, default 3 with DFlash 2). Wider windows cost more
when the target rejects early. Try 7 on predictable output and compare
**decode tok/s**, not just drafts kept. An explicit `SHAINET_SPEC_K=0` disables
both drafters. Unset `SHAINET_DFLASH2` to return to MTP; do not set both
`SHAINET_MTP` and `SHAINET_DFLASH2`.

For repeated text such as code edits, the agent and server first look for
the current suffix (including the newly sampled token) in the last 4,096
committed tokens. A match of 12–64 tokens with a complete continuation
supplies the proposals without running the DFlash 2 draft model. The target
still verifies every proposal and commits only the accepted prefix.
`SHAINET_SPEC_STATS=1` reports lookup hits in the agent. Set
`SHAINET_DFLASH2_LOOKUP=0` to disable lookup. `Network#draft_tokens` only
uses it when passed `lookup: true`.

At the default DFlash 2 width (`SHAINET_SPEC_K=3`), the agent and server
verify just the first proposal when lookup misses and the draft selector is unsure.
The selector estimates confidence from its top 16 transition-adjusted scores
at each of the first two positions. If the product of the two winning
probabilities is below 0.5, the target skips the last two proposals.
The target still samples every emitted token. `SHAINET_DFLASH2_ADAPTIVE=0`
restores fixed-width verification, as used with other draft widths and older
CUDA libraries. Programmatic `Network#draft_tokens` calls
remain fixed-width unless passed `adaptive: true`.

CUDA Graphs replay the draft backbone beyond 1,016 cached tokens and Qwen4's
Q5_K recurrent mixer on two-, four- and eight-row verification passes by default.
Adaptive verification keeps separate graphs for two and four rows.
`SHAINET_QWEN4_GRAPHS=0` restores ordinary launches. Unsupported shapes,
older kernel libraries and failed captures also use ordinary launches.
Rebuild the CUDA library and the agent or server to pick up the new defaults.

`SHAINET_QWEN4_BLOCKING_WAIT=1` remains opt-in. It lets the CPU sleep
instead of spinning before reading draft IDs, verified hidden rows and
shortlisted scores. It works independently of graphs and can add a little
wake-up latency.

By default the selector proposes a greedy path through 16 candidates per
position. The target samples each row using its own settings and accepts
only matching tokens, not the selector's probabilities. This is not the sampling
algorithm or the NVFP4 target used for the model card benchmarks. The
sidecar is experimental; it can be slower than MTP. For a greedy comparison,
set `SHAINET_AGENT_GREEDY=1` (top-k 1) or use `temperature: 0` on the server.
The agent's normal sampling settings are unchanged unless you opt in.

**Experimental probability-based acceptance:** rebuild the kernels and
agent or server, then set `SHAINET_DFLASH2_SAMPLING=1`. For top-k 2–20
the host samples a draft from the 16 transition-adjusted candidates at
each position, conditioned on the preceding sampled token. The proposal
uses the client's top-k and top-p and 0.75 times its temperature. The
target distribution `p` keeps the original settings. Given a proposal `x`
drawn from `q`, the verifier accepts with probability `min(1, p(x)/q(x))`.
On rejection it samples from normalized `max(p - q, 0)` and ends the block.
The extra row after a fully accepted block is sampled from the target.

This preserves the target distribution, **not the same text for a given
seed**. Speed depends on the workload. Greedy decoding, larger top-k,
presence/frequency penalties, MTP, history matches and older CUDA libraries
keep the previous path. `Network#draft_tokens` remains deterministic; for
sampled proposals pass the result of `Network#draft_for_sampling` to
`VerifyScores#sample` along with the sampler and row.

During verification the agent and server transfer only the target's top-k
scores and token IDs for k up to 20. Larger k and server presence/frequency
penalties use the full vocabulary. Temperature, top-p and random draws stay
on the host. `Network#verify` still returns all logits. Rebuild the kernels
to enable the shortlist and device-side QSA key pooling.

The attention layers use QSA: past 2051 tokens, each token attends only to the
top 512 blocks of 4 keys chosen by the indexer, plus its own unfinished block.
Shorter contexts are dense, which is exact. The agent and the OpenAI server switch
to Qwen4's chat template on their own. That template states the reasoning effort,
uses a `tool` role, and its `<think>`/`<tool_call>` are control tokens.

Settings: `SHAINET_MAX_CONTEXT` (default 32768) sizes the KV reserve.
`SHAINET_QWEN4_RESERVE_MB` and `SHAINET_QWEN4_EXPERT_CACHE_MB` override how VRAM is
split between the reserve and the experts. `SHAINET_PREFILL_CHUNK` sets the prefill
slice (Qwen4 default 2048).

**Images in `examples/agent.cr`:** rebuild with `./build_cuda_kernels.sh` and build
the agent with `-Denable_cuda`. Install ImageMagick 7 (`magick`) for local image
decoding. Put the matching `mmproj-F16.gguf` from `unsloth/Qwen4-35B-A3B-GGUF`
beside the model shards or one directory above them, or set `SHAINET_MMPROJ`
to its path. No second text model or Ollama server is needed.

```text
/image "screenshots/build error.png" What failed here?
```

The agent can also call `view_image` on a local PNG, JPEG or WebP using the same
workspace approvals as `read_file`. The projector runs on demand, up to 1024
image tokens per file. Follow-up turns reuse the image without reopening the file.

### Load a HuggingFace Model (SafeTensors)

Load models directly from HuggingFace SafeTensors — no Python, no PyTorch, just
pure Crystal binary parsing. `HFLoader.load` auto-detects the architecture from
the model's `config.json`:

```crystal
require "shainet"

# Auto-detects the architecture from config.json.
net = SHAInet::HFLoader.load("/path/to/model-dir")

# Optionally quantize weights to int8 at load time (Q8):
net = SHAInet::HFLoader.load("/path/to/model-dir", quantize: true, bits: 8)
```

Supported architectures: **LLaMA, Mistral, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5, Ouro, Huginn**.
Supported tensor dtypes: F16, BF16, F32, F64.

For a full chat loop (tokenizer, KV-cache decoding, sampling) see
`examples/llama_chat.cr`; for a tool-using coding agent built on `Network#run`
see `examples/agent.cr`.

### Looped language models

Load the Hugging Face SafeTensors directory, not a GGUF conversion. For
[Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), for example:

```crystal
dir = "/path/to/Ouro-1.4B"
net = SHAInet::HFLoader.load(dir, quantize: SHAInet::CUDA.fully_available?, bits: 8)
net.use_kv_cache = true
tok = SHAInet::BPETokenizer.from_hf(File.join(dir, "tokenizer.json"))
ids = tok.encode("The capital of France is")
scores = net.run(ids, return_matrix: true, stealth: true).as(SHAInet::SimpleMatrix)
puts tok.decode([SHAInet::Sampler.greedy(scores)])
```

Ouro runs `total_ut_steps` passes. It applies RMSNorm after every pass and
uses `early_exit_step` (zero-based) or `early_exit_threshold` to select the
output per token. Selection does **not** skip computation: later passes still
fill their own KV histories. [Huginn](https://huggingface.co/tomg-group-umd/huginn-0125)
runs its prelude and coda once and reinjects the prelude through the adapter
on each of `mean_recurrence` passes. Initial latents use position-seeded
truncated normal samples for repeatable cache rewinds, not PyTorch's RNG.

Weights are shared; KV is not. Ouro-1.4B has 24 physical layers and 96
logical caches. At 8,192 tokens the caches alone need 12 GiB in CPU FP32,
6 GiB in FP16 or 1.875 GiB in CUDA Q4. Huginn's 96-wide heads cannot use
Q4 KV and fall back to FP16 when available. `net.recurrent_stack.not_nil!.kv_bytes_per_token`
reports the cache payload per position. Set `SHAINET_MAX_CONTEXT` to limit
the sequence length; `SHAINET_KV_MAX_CONTEXT` also reserves cache capacity.
Use `net.clear_cache!` between independent sequences. The OpenAI server
formats Ouro chat as ChatML and Huginn chat with its native headers and
end-of-turn tokens. Neither gets a Qwen reasoning prompt. For Ouro-Thinking,
keep `tokenizer_config.json` beside `tokenizer.json` and opt in with
`chat_template_kwargs.enable_thinking: true` or a non-`none` reasoning effort.
These templates do not give base checkpoints instruction or tool-use training.

### Text to speech (Qwen3-TTS)

[Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) 12 Hz checkpoints
(Apache 2.0) load from their HuggingFace directory. Output is 24 kHz mono. Three
kinds of checkpoint are supported, and they differ in where the voice comes from:

| Checkpoint | Voice |
|---|---|
| `Qwen3-TTS-12Hz-0.6B/1.7B-CustomVoice` | One of 9 built-in speakers (`ryan`, `vivian`, ...). The 1.7B also follows style instructions. |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | A text description: "an old man with a deep, raspy, gravelly voice" |
| `Qwen3-TTS-12Hz-1.7B-Base` | Cloned from a 3-10 s reference clip |

```crystal
require "shainet"

# Built-in speaker
tts = SHAInet::Qwen3TTS.load("~/models/Qwen3-TTS-12Hz-0.6B-CustomVoice")
wav = tts.synthesize("Hello from Crystal.", "ryan", "english")
SHAInet::WAV.write("hello.wav", wav, tts.sample_rate)

# Voice from a description
designer = SHAInet::Qwen3TTS.load("~/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
wav = designer.synthesize("Turn back, traveler.", nil, "english",
  instruct: "An old man in his eighties, deep raspy gravelly voice, slow and weary.")
SHAInet::WAV.write("hermit.wav", wav, designer.sample_rate)
```

A designed voice is sampled afresh on every call, so the same description sounds
a little different from line to line. For a character that must sound the same in
every line, design the voice once, then clone that clip with the Base model and
save the result:

```crystal
base = SHAInet::Qwen3TTS.load("~/models/Qwen3-TTS-12Hz-1.7B-Base")
clip, rate = SHAInet::WAV.read("hermit.wav")
clip = SHAInet::WAV.resample(clip, rate, base.sample_rate)

# With the clip's transcript the clone is in-context (ICL): the talker continues from the
# clip's own codes, which keeps accent and pacing. Without it, only the speaker embedding is used.
voice = base.clone_voice(clip, "Turn back, traveler.")
File.write("hermit.voice.json", voice.to_json)

voice = SHAInet::Qwen3TTS::Voice.from_json(File.read("hermit.voice.json"))
wav = base.synthesize_clone("The well ran dry three summers ago.", voice, "english")
SHAInet::WAV.write("line1.wav", wav, base.sample_rate)
```

Every stage was checked against the official `qwen-tts` package in fp32: the
vocoder matches within 3.5e-6 per sample, the speaker embedding to a relative
1e-6, the speech-encoder codes exactly, and with the reference's codes fed back in
the talker picks the same code for 99.8% of positions. Weights stay fp32 on the
GPU by default (`talker_bits: 8` for Q8 halves the VRAM but costs about 6
points of that agreement). The vocoder runs on the CPU.

#### Speech over the OpenAI-compatible server

`examples/openai_server.cr` serves `POST /v1/audio/speech` when given a Qwen3-TTS
directory, either as its only model or beside a chat model:

```sh
crystal build --release -Denable_cuda examples/openai_server.cr -o openai_server
./openai_server ~/models/Qwen3-TTS-12Hz-0.6B-CustomVoice 8080          # speech only
SHAINET_TTS_MODEL=~/models/Qwen3-TTS-12Hz-0.6B-CustomVoice ./openai_server qwen3.8:27b

curl localhost:8080/v1/audio/speech -d '{"input":"Hello there.","voice":"vivian"}' -o hello.wav
curl localhost:8080/v1/audio/voices                                  # voices and languages
```

The request follows OpenAI's: `input`, `voice`, `response_format` (`wav`, the
default here, or `pcm`: raw 16-bit little-endian at 24 kHz), and `instructions`.
It adds `language` (`auto` by default). A VoiceDesign model takes the description
in `instructions`, or in `voice` for clients that only expose that field:

```sh
curl localhost:8080/v1/audio/speech -o guard.wav \
  -d '{"input":"Halt. Show me your papers.","instructions":"A tired old city guard with a hoarse, smoky voice"}'
```

A Base model speaks in voices saved with `POST /v1/audio/voices`. The request body
holds a name, the clip as base64 WAV (any sample rate, up to 30 s), and its
transcript. Leave the transcript out for an x-vector-only voice. Voices are stored
as JSON under `~/.local/share/shainet/voices` (`SHAINET_TTS_VOICES` overrides) and
survive restarts.

```sh
./openai_server ~/models/Qwen3-TTS-12Hz-1.7B-Base 8080
printf '{"name":"hermit","text":"Turn back, traveler.","audio":"%s"}' "$(base64 -w0 hermit.wav)" > voice.json
curl localhost:8080/v1/audio/voices --data-binary @voice.json
curl localhost:8080/v1/audio/speech -d '{"input":"The well ran dry.","voice":"hermit"}' -o line1.wav
```

Several speech models can be served together: list their directories,
comma-separated, as the model (or in `SHAINET_TTS_MODEL`). VoiceDesign and Base
together give the whole character workflow over HTTP. Describe a character once,
the designer speaks a sample line, and the Base model clones that clip into a
saved voice that sounds the same in every later line:

```sh
./openai_server ~/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign,~/models/Qwen3-TTS-12Hz-1.7B-Base 8080

# Design and save. `text` is the sample line (a neutral default is used if omitted), `seed` makes
# the design repeatable, and the response names the designed clip, saved as <name>.wav.
curl localhost:8080/v1/audio/voices -d '{"name":"hermit","seed":3,"language":"english",
  "description":"An old man in his eighties, with a deep, raspy, gravelly voice, speaking slowly and wearily."}'

curl localhost:8080/v1/audio/speech -d '{"input":"The well ran dry.","voice":"hermit"}' -o line1.wav
```

Each request goes to the model that can serve it. A `model` naming a loaded model
or a kind (`base`, `voice_design`, `custom_voice`) picks that model. Otherwise a
known `voice` goes to the model that has it, and a description goes to the
designer. A one-word `voice` is always read as a name, so a typo gets an error
listing the voices instead of being taken as a description. Models with the same
speech tokenizer (every 12 Hz checkpoint) share one vocoder. Both 1.7B models
together take about 11.5 GB of VRAM in fp32.

`SHAINET_TTS_BITS=8` loads the speech models' weights as Q8 (about a quarter of
the fp32 VRAM).

### Text to speech with vocal events (Breeze TTS 2)

[Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) loads the same
way and adds inline vocal events: `(sigh)`, `(laugh)`, `(cough)` and
`(clears throat)` in English text (`[叹气]`, `[笑]` in Chinese). It speaks
English and Chinese. One model covers four uses:

| Use | Input |
|---|---|
| Default voice | text only |
| Voice design | an instruction describing the voice |
| Voice clone | a reference clip's codes and its exact transcript |
| Voice direction | a clone plus an instruction steering tone and pace |

Its weights and the audio it generates are licensed for research and
non-commercial use only (BreezeBlue Research and Non-Commercial License).

```crystal
breeze = SHAInet::BreezeTTS.load("~/models/Breeze-TTS-2")
wav = breeze.synthesize("(sigh) Turn back, traveler. (cough) Nothing waits in those hills.",
  "An old man in his eighties, with a deep, raspy, gravelly voice.", cfg_scale: 4.0)
SHAInet::WAV.write("hermit.wav", wav, breeze.sample_rate)

# Clone that clip and direct it.
codes = breeze.speech_encoder.encode(wav)
wav = breeze.synthesize("(clears throat) Listen to me. You will die out there.",
  "Angry and urgent.", "Turn back, traveler. Nothing waits in those hills.", codes, cfg_scale: 4.0)
```

An instruction is applied by classifier-free guidance: a second pass over the
prompt without it, mixed as `uncond + cfg_scale * (cond - uncond)`. Breeze
recommends `cfg_scale` 4; at 1 the instruction is only a hint. Checked against the
reference implementation in fp32: the tokenizer, text encoder and prompt match,
and teacher-forced the port picks the same code at 99.6-99.9% of positions (plain,
designed with guidance, and cloned). It needs about 7 GB of VRAM in fp32 and runs
at 10-11 frames/s on a laptop RTX 4090, or 4-5 with guidance (12.5 is real
time).

On the server it routes like the Qwen models (it lists as kind `breeze`): no
`voice` uses its default voice, `instructions` designs one, and a saved voice
clones it. Voices saved by a Qwen Base model work too, since both keep the
clip's codes and transcript. Without a Qwen designer, `POST /v1/audio/voices`
with a `description` designs the voice with Breeze itself:

```sh
./openai_server ~/models/Breeze-TTS-2 8080
curl localhost:8080/v1/audio/voices -d '{"name":"warlord","seed":9,
  "description":"A middle-aged warlord with a booming, harsh, commanding voice",
  "text":"You dare come to my camp empty handed?"}'
curl localhost:8080/v1/audio/speech -o line.wav \
  -d '{"input":"(laugh) The desert takes the weak. It will not take me.","voice":"warlord"}'
curl localhost:8080/v1/audio/speech -o whisper.wav \
  -d '{"input":"We ride at dawn.","voice":"warlord","instructions":"Quietly, almost whispering."}'
```

Requests also take `seed` (a repeatable take) and `cfg_scale` (default 4 with an
instruction, else 1).

### Iris Classification

```crystal
data = SHAInet::Data.new_with_csv_input_target("iris.csv", 0..3, 4)
train, test = data.split(0.67)

iris = SHAInet::Network.new
iris.add_layer(:input, 4)
iris.add_layer(:hidden, 5)
iris.add_layer(:output, 3)
iris.fully_connect

iris.train_batch(
  data: train,
  training_type: :adam,
  cost_function: :mse,
  epochs: 2000,
  log_each: 100)

puts iris.test(test)
```

### Streaming Data

Efficiently train on large datasets:

```crystal
stream = SHAInet::StreamingData.new(
  "data.txt",
  shuffle: true,
  chunk_size: 1024,
  gpu_batches: true)

net = SHAInet::Network.new
net.add_layer(:input, 2, :memory, SHAInet.sigmoid)
net.add_layer(:hidden, 3, :memory, SHAInet.sigmoid)
net.add_layer(:output, 1, :memory, SHAInet.sigmoid)
net.fully_connect

net.train(
  data: stream,
  training_type: :sgdm,
  epochs: 5000,
  mini_batch_size: 2,
  log_each: 1000)
```

---

## Advanced

- Run a real LLaMA model: `crystal run examples/llama_chat.cr -Denable_cuda`
  (auto-downloads Llama-3.2-1B-Instruct, chats with KV cache + GPU).
- Quantized inference (Q8_0): call `net.quantize!` after loading to run with
  int8 weights + per-32-block fp32 scales (dequant-in-kernel GEMV). Cuts weight
  VRAM ~4x (1B model: ~5GB fp32 → ~1.3GB) and speeds up memory-bound decode.
  `llama_chat.cr` quantizes by default on GPU; set `SHAINET_FP32=1` to keep fp32.
  Benchmark/eval both paths with `examples/q8_eval.cr`.
- 4-bit quantization (Q4) + MoE expert offload: run large Mixture-of-Experts
  models on small GPUs by keeping experts in host RAM (pinned) and streaming
  them to the GPU on demand, backed by a hot-expert LRU cache. Controlled via
  environment variables:
  - `SHAINET_Q4=1` — 4-bit weight quantization
  - `SHAINET_MOE_OFFLOAD=1` — offload MoE experts to host RAM
  - `SHAINET_DENSE_OFFLOAD=1` — offload the **dense** weights too (attention
    projections, dense FFN, lm_head). Requires `SHAINET_Q4=1`. This is what takes
    dense models off the VRAM budget, so a far larger dense model fits. Unlike
    experts, dense weights are touched on every token, so there is no sparsity to
    amortize the transfer: expect slower decode. **Pair it with
    `SHAINET_EXPERT_CACHE_MB`** — left unbounded the hot cache promotes the dense
    weights straight back onto the card and you can end up using more VRAM than
    not offloading (measured on Qwen3-0.6B: 586 MB with the default budget vs
    483 MB not offloading vs 228 MB with the cache disabled, at 51 ms/step
    resident and 80 ms/step streamed, with identical greedy output throughout).
  - `SHAINET_EXPERT_CACHE_MB=<N>` — VRAM budget for the hot-weight cache (`0` disables)

  For example, Qwen3-Coder-30B-A3B (30B params, ~3B active) runs on a 16 GB GPU.
- Tool-using coding agent: `examples/agent.cr` is a small CLI coding agent
  (file tools + shell, context management, streaming UI) built entirely on
  `Network#run`. Run it against a local instruct model, e.g.
  `SHAINET_Q4=1 SHAINET_MOE_OFFLOAD=1 crystal run examples/agent.cr -Denable_cuda -- /path/to/model-dir`.
  The agent warms complete prefill chunks of the system prompt while you
  type the first message. Any partial chunk stays with the user message to
  preserve quantized batch boundaries. Piped input warms on the first turn.
  One system-only snapshot stays in host RAM across `/clear` (about 107 MiB
  for a 2,048-token Qwen4 DFlash 2 prefix with Q4 KV). Changing workspace
  invalidates it. Nothing is written to disk by this cache. Set
  `SHAINET_AGENT_SYSTEM_CACHE=0` to disable warmup and snapshot reuse.
  The terminal decodes new byte-level tokens incrementally, holding back
  incomplete UTF-8 characters until the next token.
- OpenAI-compatible API server: `examples/openai_server.cr` serves a loaded
  model over a subset of the OpenAI REST API (`POST /v1/chat/completions` with
  streaming SSE, `GET /v1/models`), so existing OpenAI clients (the `openai`
  Python package, `curl`, LangChain, …) can use it as a drop-in local endpoint.
  Built entirely on `Network#run`. Example:
  `crystal run examples/openai_server.cr -Denable_cuda -- /path/to/model-dir 8080`.
  Binds to `127.0.0.1` with no authentication by default — set `SHAINET_API_KEY`
  to require an `Authorization: Bearer <key>` header before exposing it.
- See `examples/babylm_transformer.cr` for training a transformer language model.
- Use `SHAInet::SafeTensors::File` to read any `.safetensors` file directly.

### SafeTensors API

```crystal
# Low-level tensor access
sf = SHAInet::SafeTensors::File.new("model.safetensors")
sf.tensor_names          # => ["transformer.wte.weight", ...]
info = sf.tensors["transformer.wte.weight"]
info.dtype               # => F32
info.shape               # => [50257, 768]

matrix = sf.read_matrix("transformer.wte.weight")  # => SimpleMatrix
data = sf.read_f64("transformer.h.0.ln_1.weight")  # => Array(Float64)
sf.close
```

### Autograd

```crystal
a = SHAInet::SimpleMatrix.tensor(1, 2)
a[0, 0] = SHAInet::Autograd::Tensor.new(2.0)
a[0, 1] = SHAInet::Autograd::Tensor.new(3.0)

w = SHAInet::SimpleMatrix.tensor(2, 1)
w[0, 0] = SHAInet::Autograd::Tensor.new(4.0)
w[1, 0] = SHAInet::Autograd::Tensor.new(5.0)

out = a * w
out[0, 0].as(SHAInet::Autograd::Tensor).backward
```

## Contributing

1. Fork [https://github.com/BrightSec/shainet](https://github.com/BrightSec/shainet)
2. Create a feature branch
3. Commit and push your changes
4. Open a Pull Request

---

## Contributors

- [ArtLinkov](https://github.com/ArtLinkov) - creator, maintainer
- [bararchy](https://github.com/bararchy) - creator, maintainer
- [drujensen](https://github.com/drujensen) - contributor
- [hugoabonizio](https://github.com/hugoabonizio) - contributor
- [Rémy Marronnier](https://github.com/rmarronnier) - contributor
- [psikoz](https://github.com/psikoz) - logo design

---
