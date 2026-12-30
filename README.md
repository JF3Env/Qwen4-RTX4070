# Nano Inference

**Minimal, zero-bloat, maximum-cohesion LLM inference engine (fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml)) engineered specifically for `Qwen4-35B-A3B` + `DFlash2` at 200k context on a single 12 GiB RTX 4070 (`sm_89`) and Intel Core `i5-12600K` (64 GiB DDR5-4800, PCIe 4.0 x8).**

Nano Inference strips away multi-vendor backends, unused model families, vision pipelines, LoRA/cvec adapters, dead GGML ops/quants, backward/autodiff scaffolding, non-DFlash2 drafters, single-implementation class hierarchies, and non-target platform branches (`-427,665` cumulative net LOC from `8be5294`, `73 -> 30.5 MiB` binaries, `0` strict unused warnings, `0` layer violations in [DEF-057](docs/defects/DEF-057.md) and [DEF-058](docs/defects/DEF-058.md)) so every layer of the stack -- from Linux `io_uring` and x86-64 `AVX2/AVX-VNNI` inline assembly to `sm_89` PTX Tensor Core kernels, 12 GiB VRAM allocation, and static CUDA graph capture -- operates as one cohesive, roofline-driven pipeline.

| Metric (190k Active Context, `-c 204800`) | Pre-`DEF-031` Base | `DEF-031` Baseline | **Nano Inference (`DEF-058`)** |
|---|---:|---:|---:|
| Real un-taped `--tools` throughput (quiet 3-block) | -- | -- | **`206.7 tok/s`** (`17.749 ms/r`, cat mean **`225.7 tok/s`**, `-0.4%` ms/r vs `nano-058` `206.0`) |
| Fixed 190k text-tape throughput (`8/8` exact text) | `123.7 tok/s` (`30.99 ms/r`) | `134.2 tok/s` (`26.65 ms/r`) | **`206.0 tok/s`** (`17.806 ms/r`, cat mean **`225.2 tok/s`**, `-0.1%` ms/r vs `nano-058` `205.6`) |
| Effective MoE cache in 12 GiB VRAM | `5,400 MiB` (fixed-7) | `4,995 MiB` | **`~8,083 MiB`** (`7,530` dedicated + `~553` borrowed) |
| Server Host RAM (`VmRSS` / `RssAnon`) | `35.0 GiB` / `11.05 GiB` | `35.0 GiB` / `11.05 GiB` | **`24.20 GiB` / `1.21 GiB`** (`VmSwap = 0`, `-16.4 / -10.7 MiB` vs `nano-058`, `11.28-11.49 s` startup) |
| Binary footprint & code surface (`8be5294 -> eadc088`) | `73 MiB` / `1,238` files | `73 MiB` / `101` ops | **`30.5 MiB` (`-58.2%`)**, **`-427,665` LOC**, **`539` files**, **`47` ops**, **`0` warnings** |
| Weight & numerical fidelity (`UD-Q4_K_XL` untouched) | Reference | Reference | **`Mean KLD = 0.000000`**, **`100.000%` top-1**, **`12,496/12,502` CUDA ops (0 new fails)**, **`16/16` ctest** |

> Deep-dive engineering reference:
> - [docs/ARCHITECTURE_FLOWS.md](docs/ARCHITECTURE_FLOWS.md) -- Story-telling directory architecture, `DEF-057`/`DEF-058` footprint charts, complete execution flows, 200k 3-tier memory architecture, MoE hybrid GPU/CPU pipeline, DFlash2 speculative sequence, two-phase assembly methodology, and hardware ceiling analysis.
> - [docs/DEFECTS.md](docs/DEFECTS.md) -- Full measured defect, constraint, refactoring, and negative-experiment ledger (`DEF-001` through `DEF-058`).

---

## Performance Progression at 190k Context

Every step from `DEF-031` through `DEF-058` was validated via 3-block interleaved A/B runs on `Qwen4-35B-A3B-UD-Q4_K_XL` + `DFlash v9 Q4_K` (`-c 204800`, `Q8_0` KV, `F32` GDN state, 8 active routed experts). In `DEF-058`, paired idle-host verification against golden `nano-058` confirmed **no regression** (and a slight speedup): `206.7 vs 206.0 tok/s` (`17.749 vs 17.812 ms/r`, `-0.4%`, 95% CI `-0.4% to -0.3%`) on real un-taped `--tools` and `206.0 vs 205.6 tok/s` (`17.806 vs 17.839 ms/r`, `-0.1%`, 95% CI `-0.8% to +0.1%`) on the fixed text tape.

```mermaid
xychart-beta
    title "Nano Inference 190k Context Throughput Progression (tok/s)"
    x-axis ["Base", "D031", "D032", "D033", "D035", "D038", "D039", "D040", "D043", "D045", "D046", "D047", "D048", "D051", "D055", "D056", "D057", "D058"]
    y-axis "Throughput (tok/s)" 110 --> 220
    bar [123.7, 134.2, 140.0, 149.1, 161.1, 164.0, 174.3, 184.2, 188.2, 192.1, 193.8, 195.6, 197.4, 200.4, 202.7, 202.2, 205.6, 206.7]
    line [123.7, 134.2, 140.0, 149.1, 161.1, 164.0, 174.3, 184.2, 188.2, 192.1, 193.8, 195.6, 197.4, 200.4, 202.7, 202.2, 205.6, 206.7]
```

### Final Real 190k Throughput by Workload Category (`DEF-058`, Paired `nano-059w6` vs `nano-058`)

```mermaid
xychart-beta
    title "Final Real Un-Taped 190k Throughput by Category (DEF-058, tok/s)"
    x-axis ["Prose", "Tool Calls", "Math", "Code", "Total Pool", "Cat Mean"]
    y-axis "Throughput (tok/s)" 0 --> 285
    bar [141.4, 214.9, 264.6, 271.2, 206.7, 225.7]
```

---

## Zero-Bloat Codebase Architecture & Footprint (`DEF-057` + `DEF-058`)

Across `DEF-057` and `DEF-058` (`8be5294 -> eadc088`, [DEF-057](docs/defects/DEF-057.md), [DEF-058](docs/defects/DEF-058.md)), Nano Inference eliminated **`-427,665` cumulative net LOC** (`-44,162` in `DEF-058`), shrank tracked files from **`1,238 -> 539` (`-56.5%`)**, cut **`GGML_OP_COUNT` from `101 -> 47`** (`8` unary ops, `1` GLU op: `SWIGLU`), collapsed single-implementation hierarchies (`nano_model_base`, `llm_build_delta_net_base`, `nano_memory_hybrid_idx`, `common_chat_dialect`), established a strict single-direction DAG (**`0` layer violations, `0` duplicate header basenames, `0` include cycles**), and reached **`0` strict `-Wunused-* -Wunused-macros` warnings**.

### Binary Footprint Reduction: `q4-056` (Bar) vs `nano-059w6` (Line)

```mermaid
xychart-beta
    title "Cumulative Binary Footprint: q4-056 (Bar) vs nano-059w6 (Line) (MiB)"
    x-axis ["Total", "ggml-cuda", "common", "libnano", "ggml-cpu", "libmtmd", "ggml-base"]
    y-axis "Size (MiB)" 0 --> 80
    bar [73.0, 58.0, 6.0, 3.7, 1.5, 0.9, 0.8]
    line [30.5, 21.8, 3.2, 2.3, 0.5, 0.0, 0.4]
```

| Refactor Metric (`DEF-058`: `7a0dbc5 -> eadc088`) | `nano-058` | `nano-059w6` | Delta |
|---|---:|---:|---:|
| Total Binary Footprint (9 real artifacts, `libggml-cuda.so` `23.2 -> 21.8 MiB`) | `33.86 MiB` | **`30.48 MiB`** | **`-10.0%`** (`-58.2%` vs pre-`DEF-057` `73 MiB`) |
| Tracked Files / Non-vendor C/C++/CUDA LOC | `558` / `241,015` | **`539` / `198,119`** (`382` files) | **`-19` files**, **`-42,896` non-vendor LOC** (`-44,162` diff) |
| Core IR & Strict Hygiene (`-Wunused-* -Wunused-macros`) | `51` ops / `33` warn | **`47` ops / `0` warn** | `8` unary, `1` GLU (`SWIGLU`), `0/0/0` DAG/dup/cycle |
| 190k Real / Fixed-Tape Throughput (`8/8` exact text) | `206.0` / `205.6 tok/s` | **`206.7` / `206.0 tok/s`** | **`-0.4% / -0.1%` ms/r** (`+0.3%` tok/s) |

### Cohesive Story-Telling Directory Map

Every top-level directory maps cleanly to one runtime layer and execution stage -- from HTTP/CLI entrypoints through DFlash2 speculation and hybrid MoE orchestration down to `sm_89` PTX and `AVX2/AVX-VNNI` assembly kernels:

```mermaid
flowchart LR
    subgraph L1 ["1. Entrypoints (tools/)"]
        T1["tools/server/: server.cpp, server-routes.cpp, server-loop.cpp, server-context.cpp, server-slot.h, server-spec.h"]
        T2["tools/perplexity/: perplexity.cpp (KLD & PPL Gate)"]
    end

    subgraph L2 ["2. Control & Protocols (common/)"]
        C1["common/cli/: arg.cpp, common.cpp, log.cpp"]
        C2["common/chat/: jinja/, parsers/qwen3-coder.cpp, peg-parser.cpp, utf8.cpp"]
        C3["common/sampling/: sampling.cpp, reasoning-budget.cpp"]
        C4["common/speculative/: speculative.cpp (DFlash2 p_path=0.4)"]
    end

    subgraph L3 ["3. Engine Orchestration (include/ + src/)"]
        S0["include/: nano.h, nano-ext.h (public layer boundary)"]
        S1["src/runtime/: nano-context.cpp, nano-graph.cpp, nano-batch.cpp"]
        S2["src/model/: nano-model-loader.cpp, nano-mmap.cpp (O_DIRECT + io_uring PLE)"]
        S3["src/models/: qwen4exp-{model,ple,qsa,gdn,graph}.cpp, dflash2.cpp"]
        S4["src/memory/: nano-kv-cache.cpp, nano-kv-cells.h (AVX2), nano-memory-hybrid.cpp, recurrent"]
        S5["src/moe/: moe-cache.cpp, moe-cache-{borrow,copy,host}.cpp, moe-cache-lru.h"]
    end

    subgraph L4 ["4. Tensor IR & Hardware Backends (ggml/src/)"]
        G1["ggml/src/core/: 47-Op Forward IR, Allocator, ggml-quants.c, gguf.cpp"]
        G2["ggml/src/ggml-cuda/: runtime/ (common.cuh), attention/, matmul/, moe/, recurrent/, speculative/, elementwise/"]
        G3["ggml/src/ggml-cpu/: moe-fast/ (Q4K/Q5K/Q6K/Reduce ASM), quants/ (AVX2/VNNI q8_K), runtime/ (cpu-common.h), ops/, tiled/"]
    end

    T1 --> C1
    T1 --> C2
    T1 --> C3
    T1 --> C4
    T2 --> C1
    C4 --> S0
    C1 --> S0
    S0 --> S1
    S1 --> S2
    S1 --> S3
    S1 --> S4
    S1 --> S5
    S2 --> G1
    S3 --> G1
    S4 --> G1
    S5 --> G2
    S5 --> G3
    G1 --> G2
    G1 --> G3
```

---

## System Execution Architecture

A single speculative round verifies `2..8` tokens inside **1 unbroken `CUDA0` captured graph** while overlapping three hardware engines simultaneously: (1) Linux `io_uring` gathering lazy `IQ4_NL` Per-Layer Embeddings behind Layer 0, (2) 6 `i5-12600K` P-cores running zero-spill `AVX2/AVX-VNNI` assembly on 70% of MoE cache misses concurrently with GPU cached experts and `ffn_shexp`, and (3) CUDA side streams refilling 30% of misses behind the graph.

```mermaid
flowchart TD
    subgraph host ["Host Control & Storage (i5-12600K + 64 GiB DDR5-4800 + NVMe)"]
        H1["DFlash2 Draft (p_path=0.4, 2..8 tokens) + AVX2 190k KV Mask (18 us, DEF-031/050)"]
        H2["Async io_uring PLE Read (10.73 GiB MAP_SHARED IQ4_NL -> 2x32 KiB Ping-Pong, DEF-052/056)"]
        H3["6 P-Core MoE Miss Pool: 64 KiB Chunks + AVX2/VNNI ASM Dots & q8_K & Reduce (54-59 GB/s, DEF-032/041/053/055)"]
    end

    subgraph gpu ["RTX 4070 sm_89 Captured CUDA Graph (12 GiB VRAM, 46 SMs, 36 MiB L2)"]
        G1["Layer 0 Runs While PLE io_uring Is In-Flight -> Layer 1 ple_sync_dequant_iq4_nl_ptx (7.3 us)"]
        G2["30x GDN F32 Recurrent (77 MiB) + 10x QSA Sparse Attn: Indexer PTX (16.7 us) -> Top-K PTX (12.0 us)"]
        G3["362 MiB VRAM KV Window (Host Q8_0 KV 2,125 MiB) -> GQA-8 Tensor Core FlashAttn PTX (29.1 us, DEF-035/045)"]
        G4["40x Hybrid MoE: cache_assign_ptx -> ~8,083 MiB VRAM Cache + ffn_shexp + Small-K PTX (DEF-040/047/051)"]
        G5["Merge CPU Misses (<= 64 KiB PCIe via host_add_ptx 4.7 us) + Fused dsv4_hc_post (DEF-053)"]
        G6["LM Head (248,320 vocab) -> argmax_f32_split_ptx (20.4 us, DEF-049) -> Verify & Next Draft"]
        GS["Side Streams (Non-Blocking): cache_fill (3x2 CTAs, PCIe 12.7 GB/s) + cache_book (DEF-003/030)"]
    end

    H1 -->|"launch cached graph (<= 16 graphs, 0 reallocs)"| G1
    H2 -->|"100% of 549 us I/O hidden behind L0"| G1
    G1 --> G2 --> G3 --> G4
    G4 -->|"host_call_store_ptx (70% misses)"| H3
    H3 -->|"<= 64 KiB reduced (n_tok x 2048) over PCIe"| G5
    G4 --> G5
    G4 -.->|"30% misses behind graph"| GS
    G5 --> G6
    G6 -->|"accepted tokens + layer_inp features"| H1
```

---

## Measured Subsystem Latency Reductions

Before optimization (bars) vs active PTX `sm_89` / x86-64 `AVX2-VNNI` implementation (line) in microseconds per round at 190k context (`n_tokens = 8`):

```mermaid
xychart-beta
    title "Subsystem Latency per Round: Before (Bar) vs After (Line) (us/round)"
    x-axis ["Indexer", "FlashAttn", "SmallK Q8", "HostAdd", "PLE I/O", "Top-K", "DFlash2", "Host KV", "Argmax"]
    y-axis "Latency (us/round)" 0 --> 1650
    bar [1540, 1250, 1230, 680, 549, 419, 167, 104, 69]
    line [167, 291, 799, 189, 7, 143, 29, 18, 20]
```

---

## Adopted Optimization Strategies

Nano Inference applies a disciplined two-phase optimization workflow (Phase 1 high-level C++/CUDA redesign followed by Phase 2 hand-scheduled `sm_89` PTX or x86-64 `AVX2/AVX-VNNI` inline assembly, gated on bit-exact/KLD parity plus 3-block interleaved 190k server wins):

| Strategy Pillar | Key Techniques Implemented | Measured Impact | Ledger Entries |
|---|---|---|---|
| **12 GiB VRAM Reclamation** | Host-resident Q8_0 KV with `362 MiB` 4-cell VRAM window (`42.8 -> 3.63 MiB/r` host read); host-map cold lookup tables (`token_embd`, raw `indexer_k`, DFlash2 selector tables); borrow `~553 MiB` idle prefill compute buffer for 252 `q6_K` slots; shrink DFlash2 reserve (`507.5 -> 15.9 MiB`); cap graph cache at 16 | Effective MoE cache **`4,995 -> ~8,083 MiB` (`+61.8%`)**; **`+35 tok/s`** cumulative | [DEF-034](docs/defects/DEF-034.md), [DEF-035](docs/defects/DEF-035.md), [DEF-040](docs/defects/DEF-040.md), [DEF-043](docs/defects/DEF-043.md) |
| **Adaptive Speculation & Warm Cache** | Retain variable-length decode CUDA graphs (`<= 16`) with `p_path = 0.4` draft early-stop; learn CRF/LRU expert statistics during large prompt ubatches and populate cache via deferred D2D copies | **`123.7 -> 134.2 tok/s`** (`DEF-031`) and **`164.8 -> 174.3 tok/s`** (`DEF-039`, `-7.0%` clean ms/r) | [DEF-031](docs/defects/DEF-031.md), [DEF-039](docs/defects/DEF-039.md) |
| **`sm_89` PTX Tensor Core & Fusion Kernels** | Zero-spill PTX kernels for GQA-8 `Q8_0` FlashAttn (`4.25x`), FP16 TC `lightning_indexer` (`3.11x`), INT8 TC small-K `Q8_0` (`2.22x/1.53x`), 3-launch 11-bit radix `top_k` (`2.90x`), split `argmax` (`3.52x`), fused `dflash2_conv`/`selector` (`5.3x/7.9x`), `cache_assign_ptx` + zero-miss fence skip, and restored `dsv4_hc_post` fusion | Cuts `> 3.5 ms/round` of critical-path GPU latency; crosses `>= 200 tok/s` | [DEF-042](docs/defects/DEF-042.md), [DEF-045](docs/defects/DEF-045.md) - [DEF-049](docs/defects/DEF-049.md), [DEF-051](docs/defects/DEF-051.md), [DEF-053](docs/defects/DEF-053.md) |
| **x86-64 `AVX2/AVX-VNNI` CPU Critical Path** | 6-P-core dynamic 64 KiB work-stealing pool; zero-spill `AVX2/AVX-VNNI` ASM `Q4_K`/`Q5_K`/`Q6_K` multi-token dot products (`-20%..-35%`); AVX2 weighted CPU MoE reduction (`1.95x`, cuts PCIe miss merge `176-280 KiB -> <= 64 KiB`); AVX2/VNNI `quantize_row_q8_K` (`14.1x-20.1x`); flat bitset + AVX2 KV extract (`68.6x`) & 190k mask (`4.65x`) | Sustains `54-59 GB/s` on DDR5-4800 (`65-67 GB/s` peak); reaches **`203.1` tape / `205.6` real tok/s** | [DEF-032](docs/defects/DEF-032.md), [DEF-041](docs/defects/DEF-041.md), [DEF-050](docs/defects/DEF-050.md), [DEF-053](docs/defects/DEF-053.md), [DEF-055](docs/defects/DEF-055.md) |
| **Zero-Copy Lazy PLE + Async `io_uring`** | Keep `10.73 GiB` `IQ4_NL` PLE shard `MAP_SHARED` file-backed under `-lm dio`; submit non-blocking fixed-file `io_uring` reads into 2-slot ping-pong `CUDA0_Mapped` buffer overlapped behind Layer 0; sync & dequantize on GPU via coherent `ld.global.cv` + FIFO `hdr[2]` PTX kernel (`7.3 us`) | **`VmRSS 35.0 -> 23.52 GiB`**, **`RssAnon 11.05 -> 0.59 GiB`**, startup **`20.1 -> 12.1 s`**, 100% of `549 us` I/O hidden | [DEF-052](docs/defects/DEF-052.md), [DEF-056](docs/defects/DEF-056.md) |
| **Zero-Bloat Engine & Story-Telling Layout** | Pruned 54 dead GGML ops (`101 -> 47`), autodiff, 19 unused quants, `IQ4_NL` matmul/non-VMM pool, dead CUDA kernels, LoRA/cvec, mtmd/wuffs, non-DFlash2 drafters, legacy chat/tokenizers, and single-impl class hierarchies; decomposed 5 monoliths (`2k-5.2k` LOC) into a strict acyclic DAG (`0` violations/cycles/dup headers) | **`-427,665` cumulative net LOC**, **`73 -> 30.5 MiB` (`-58.2%`)**, **`1,238 -> 539` files**, **`0` strict warnings**, **`-0.4%` real ms/r** | [DEF-057](docs/defects/DEF-057.md), [DEF-058](docs/defects/DEF-058.md) |

---

## Hardware and Quality Guarantees (`DEF-058`)

Nano Inference never alters model weights, never degrades KV precision below `Q8_0`, never drops GDN recurrent state below `F32`, and never prunes active experts below `8`. All Phase 1 C++/CUDA originals remain preserved commented alongside active Phase 2 PTX/AVX2-VNNI ASM kernels.

| Verification Gate | Exact Configuration | Measured Result (`nano-059w6` vs `nano-058`) |
|---|---|---|
| Unit, Fuzz, Backend Parity & Compiler Hygiene | `ctest`, `test-tiled-mulmat --fuzz`, `test-backend-ops test -b CUDA0`, strict `-Wunused-* -Wunused-macros` | **`16/16` ctest PASS**, fuzz PASS (`max_err 0.000065`), **`12,496/12,502` CUDA0 ops (same 6 pre-existing `DFLASH_PART(ffn)` NaNs, 0 new fails)**, **`0` warnings** |
| 3-Domain KL-Divergence & PPL (`text` / `code` / `math`) | `nano-perplexity -c 512 -b 512 -ub 512 --chunks 8` vs `UD-Q4_K_XL` reference | **`Mean KLD = 0.000000`** (`Max <= 0.000062`, **3/3 `cmp` BIT-IDENTICAL to `g058`**), **`Same top p = 100.000%`** |
| Layer DAG & Header Hygiene | Repo-wide include graph check across `include/`, `ggml/`, `src/`, `common/`, `tools/` | **`0` layer violations**, **`0` duplicate header basenames**, **`0` include cycles** |
| Memory & Startup (`190k` context) | `-c 204800 -ctk q8_0 -ctv q8_0 -lm dio -lzm off --moe-cache-mib 7530 --moe-cache-cpu-share 0.7` | VRAM `11,539 MiB`, `VmRSS -16.4 MiB`, `RssAnon -10.7 MiB`, `VmSwap = 0`, startup `11.28-11.49 s`, `0` OOM, `0/0` graph reallocs, `text-md5 68b329da` |
| 3-Block Interleaved 190k Speed Parity (`191,807` tok) | `--tools` real (`537` r) & `NANO_SPEC_TAPE_TEXT=1` (`537` r), `0.01` other cores | Real: **`206.7 vs 206.0 tok/s`** (`17.749 vs 17.812 ms/r`, `-0.4%`, CI `-0.4%..-0.3%`, `8/8` exact); Tape: **`206.0 vs 205.6 tok/s`** (`17.806 vs 17.839 ms/r`, `-0.1%`, CI `-0.8%..+0.1%`, `8/8` exact), `0.00` faults, `0%` stalls |

---

## Build and Quickstart

### 1. Build for RTX 4070 (`sm_89`) + `i5-12600K` (`AVX2/AVX-VNNI`)

```bash
cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16" \
    -DGGML_CUDA_GRAPHS=ON

cmake --build build --target nano-server nano-perplexity -j
```

### 2. Launch `nano-server` at 200k Context (Recommended Flags)

```bash
./build/bin/nano-server \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -md /path/to/DFlash-v9-Q4_K.gguf \
    --spec-type draft-dflash2 \
    --spec-draft-n-max 7 \
    --spec-draft-p-path 0.4 \
    -c 204800 -b 512 -ub 512 -np 1 \
    -ctk q8_0 -ctv q8_0 -fa on --jinja \
    -cmoe \
    -lm dio -lzm off \
    --moe-cache-mib 7530 \
    --moe-cache-cpu-share 0.7 \
    -t 6 -tb 10
```

Notes on operational flags:
- `-lm dio -lzm off`: loads shard 1 (`CUDA0` weights + `20.4 GiB` pinned `CUDA_Host` MoE experts) via `O_DIRECT` while keeping the `10.73 GiB` `IQ4_NL` PLE shard file-backed (`MAP_SHARED`) and fetched asynchronously via `io_uring` behind Layer 0 ([DEF-013](docs/defects/DEF-013.md), [DEF-052](docs/defects/DEF-052.md), [DEF-056](docs/defects/DEF-056.md)).
- `--moe-cache-mib 7530 --moe-cache-cpu-share 0.7`: combines `7,530 MiB` dedicated VRAM cache with `~553 MiB` borrowed prefill compute buffer (`~8,083 MiB` total during decode) and pins CPU miss execution to the 6 P-cores (`-t 6`).

### 3. Run Verification Tests

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bin/test-tiled-mulmat --fuzz
./build/bin/test-backend-ops test -b CUDA0
```

---

## Documentation

- [Architecture, Execution Flows, and Optimization Analysis](docs/ARCHITECTURE_FLOWS.md) -- Story-telling directory architecture, `DEF-057`/`DEF-058` footprint charts, detailed Mermaid execution flows, 3-tier 200k memory map, MoE cache hybrid pipeline, DFlash2 sequence, two-phase assembly workflow, latency tables, and ceiling map.
- [Defect and Experiment Ledger](docs/DEFECTS.md) -- Complete chronological record (`DEF-001` through `DEF-058`) of fixes, silicon limits, refactoring milestones, and disproved hypotheses.
- [MoE Weight Cache Reference](docs/moe-cache.md) -- In-graph GPU cache, direct I/O, and argument tuning guide.
- [Speculative Decoding Reference](docs/speculative.md) -- DFlash2 block-diffusion and selector overview.
- [Bibliography](docs/BIBLIOGRAPHY.md) -- Research references and candidate technique rankings.

## License and Attribution

Released under the [MIT License](LICENSE). Built as a specialized fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml).
