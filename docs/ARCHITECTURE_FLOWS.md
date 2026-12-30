# Nano Inference: Architecture, Execution Flows, and Optimization Analysis

**Nano Inference** is a minimal, zero-bloat, maximum-cohesion inference engine built specifically for `Qwen4-35B-A3B-UD-Q4_K_XL` + `DFlash2` (`DFlash v9 Q4_K`) speculative decoding at 200k context (`-c 204800`, 190k active context, `Q8_0` KV cache, `F32` GDN recurrent state, 8 active routed experts) on a single 12 GiB RTX 4070 (`AD104`, `sm_89`) paired with an Intel Core `i5-12600K` and 64 GiB DDR5-4800 over PCIe 4.0 x8.

Stripped to only the exact architectures (`qwen4exp`, `dflash2`), tools (`nano-server`, `nano-perplexity`), 47 forward-only GGML ops (`8` unary, `1` GLU: `SWIGLU`), and execution paths (`CUDA sm_89` + `x86-64 AVX2/AVX-VNNI`), Nano Inference trades general-purpose framework overhead (`-427,665` cumulative net LOC, `73 -> 30.5 MiB` binaries, `0` strict unused warnings, `0` layer violations in [DEF-057](defects/DEF-057.md) and [DEF-058](defects/DEF-058.md)) for full-stack co-design against the physical ceilings of this machine. Every architectural decision, memory budget, latency figure, and throughput milestone in this document is grounded directly in the measured defect and experiment ledger ([DEFECTS.md](DEFECTS.md), `DEF-001` through `DEF-058`).

## Executive Summary and Hardware Roofline

Across `DEF-031` through `DEF-058`, steady-state 190k-context decode throughput progressed from **`123.7 tok/s` (`30.99 ms/round`)** pre-`DEF-031` (and `134.2 tok/s` / `26.65 ms/round` after `DEF-031` adaptive drafting) to **`206.7 tok/s` (`17.749 ms/round`, category mean `225.7 tok/s`)** on real un-taped 190k tool-calling workloads and **`206.0 tok/s` (`17.806 ms/round`, category mean `225.2 tok/s`, `8/8` exact text)** on the fixed 190k text tape (`nano-059w6`, matching or beating golden `nano-058` `206.0` / `205.6 tok/s`, `-0.4%` / `-0.1%` ms/round, after shrinking the compiled footprint from `33.86 MiB` to `30.48 MiB`, `-58.2%` from pre-`DEF-057` `73 MiB`). All weights remain untouched `UD-Q4_K_XL`, with `Mean KLD = 0.000000` (`100.000%` top-1 match, 3/3 `cmp` bit-identical across text, code, and math), `12,496/12,502` `test-backend-ops test -b CUDA0` passing (exact same 6 pre-existing `DFLASH_PART(ffn)` NaN cases as baseline, 0 new failures), `16/16` `ctest` passing, and `0` OOMs / `0` CUDA graph reallocations.

| Subsystem / Resource | Measured Specification | Physical Ceiling / Operational Rule | Ledger Reference |
|---|---|---|---|
| GPU (`RTX 4070`, `AD104`, `sm_89`) | 46 SMs, 36 MiB L2, 12,288 MiB GDDR6X (`11,924 MiB` usable) | `504.2 GB/s` theoretical / `~477 GB/s` practical VRAM peak; 46-SM wave multiples (`46, 92, 138, 184`); 1 KiB CTA SMEM reserve; no Hopper PDL | [DEF-006](defects/DEF-006.md), [DEF-007](defects/DEF-007.md), [DEF-008](defects/DEF-008.md), [DEF-049](defects/DEF-049.md) |
| Host Interconnect | PCIe 4.0 x8 (pinned DMA) | `~12.7-13.0 GB/s` effective pinned H2D/D2H ceiling; `2` CTAs per `cache_fill` stream already saturate PCIe | [DEF-003](defects/DEF-003.md), [DEF-030](defects/DEF-030.md), [DEF-034](defects/DEF-034.md), [DEF-044](defects/DEF-044.md) |
| Host CPU (`i5-12600K`) | 6 P-cores + 4 E-cores (`AVX2`, `AVX-VNNI`, `F16C`) | Pin MoE miss workers to the 6 P-cores (including E-cores hurts under host load); dynamic 64 KiB work-stealing | [DEF-032](defects/DEF-032.md), [DEF-041](defects/DEF-041.md), [DEF-055](defects/DEF-055.md) |
| Host Memory | 64 GiB DDR5-4800 | `65-67 GB/s` plain DRAM read bandwidth shared between CPU MoE miss compute and PCIe DMA copies (`--moe-cache-cpu-share 0.7`) | [DEF-032](defects/DEF-032.md), [DEF-037](defects/DEF-037.md), [DEF-052](defects/DEF-052.md) |
| Target Model (`Qwen4-35B-A3B-UD-Q4_K_XL`) | 40 layers (30 GDN `F32` + 10 QSA `Q8_0` sparse attn), 256 routed experts (top-8, `n_embd=2048`, `n_ff_exp=512`) + shared expert, `hc=4`, `248,320` vocab, `10.73 GiB` `IQ4_NL` PLE | `-lm dio -lzm off --moe-cache-mib 7530 --moe-cache-cpu-share 0.7`; `~8,083 MiB` effective MoE VRAM cache with compute-buffer borrowing | [DEF-035](defects/DEF-035.md), [DEF-040](defects/DEF-040.md), [DEF-043](defects/DEF-043.md), [DEF-052](defects/DEF-052.md) |
| Drafter (`DFlash v9 Q4_K`) | 5 block-diffusion layers (20 local convs/round) + rank-256 top-k candidate selector lattice | Block size 8 (1 anchor + up to 7 draft tokens), adaptive early truncation `p_path = 0.4`, `15.9 MiB` reserve | [DEF-031](defects/DEF-031.md), [DEF-040](defects/DEF-040.md), [DEF-042](defects/DEF-042.md), [DEF-043](defects/DEF-043.md) |
| Codebase & Binary Surface (`nano-059w6`) | `539` tracked files, `198,119` non-vendor C/C++/CUDA LOC (`382` files), `47` GGML ops, `30.48 MiB` total binaries | Zero `-Wunused-* -Wunused-macros` warnings; `0` layer violations, `0` duplicate header basenames, `0` include cycles; Phase 1 originals retained commented | [DEF-057](defects/DEF-057.md), [DEF-058](defects/DEF-058.md) |

---

## 1. Cohesive Story-Telling Codebase & Zero-Bloat Footprint (`DEF-057` + `DEF-058`)

`DEF-057` (`8be5294 -> bc2e1c7`) and `DEF-058` (`7a0dbc5 -> eadc088`, [DEF-058](defects/DEF-058.md), 18 atomic commits across Waves 1-6) stripped non-essential subsystems, platform branches, dead ops/quants, and single-implementation class hierarchies, leaving a strict single-direction 4-tier DAG (`tools -> common -> src -> include/ggml`) with `0` layer violations, `0` duplicate header basenames, and `0` header include cycles.

### 1.1 Directory-to-Runtime Architecture Map

```mermaid
flowchart LR
    subgraph tier_tools ["Layer 1: Entrypoints (tools/, 10,643 LOC / 24 files)"]
        TS1["tools/server/: server.cpp, server-http.cpp, server-routes.cpp, server-schema.cpp"]
        TS2["tools/server/ Core Loop: server-context.cpp, server-context-impl.h, server-loop.cpp, server-slot.h, server-spec.h"]
        TP1["tools/perplexity/: main.cpp, perplexity.cpp (3-Domain KLD & PPL Gate)"]
    end

    subgraph tier_common ["Layer 2: Control, Chat & Speculation (common/, 25,322 LOC / 45 files)"]
        CC1["common/cli/: arg.cpp, common.cpp, log.cpp"]
        CC2["common/chat/: chat.cpp, jinja/, parsers/qwen3-coder.cpp, peg-parser.cpp, utf8.cpp, json-schema.cpp"]
        CC3["common/sampling/: sampling.cpp, reasoning-budget.cpp"]
        CC4["common/speculative/: speculative.cpp (DFlash2 Draft & p_path=0.4 Early Stop)"]
    end

    subgraph tier_src ["Layer 3: Engine Orchestration (include/ 1,445 LOC / 3 files + src/ 48,033 LOC / 59 files)"]
        SR0["include/: nano.h, nano-ext.h (public layer boundary)"]
        SR1["src/runtime/: nano.cpp, nano-context.cpp, nano-graph.cpp, nano-batch.cpp, nano-grammar.cpp"]
        SR2["src/model/: nano-model.cpp, nano-model-loader.cpp, nano-mmap.cpp (O_DIRECT + io_uring PLE), nano-hparams.cpp"]
        SR3["src/models/: qwen4exp-{model,ple,qsa,gdn,graph}.cpp, dflash2.cpp"]
        SR4["src/memory/: nano-kv-cache.cpp, nano-kv-cells.h (AVX2), nano-memory-hybrid.cpp, nano-memory-recurrent.cpp"]
        SR5["src/moe/: moe-cache.cpp, moe-cache-{borrow,copy,host}.cpp, moe-cache-lru.h"]
    end

    subgraph tier_ggml ["Layer 4: Tensor IR & Hardware Kernels (ggml/src/, 76,296 LOC / 216 files)"]
        GG1["ggml/src/core/: ggml.c (47 Forward Ops), ggml-alloc.c, ggml-backend.cpp, ggml-quants.c, gguf.cpp"]
        GG2["ggml/src/ggml-cuda/runtime/ & elementwise/: ggml-cuda.cu, common.cuh, graph.cuh, fusion.cu, internal-ops.cu, argmax.cu, argsort.cu, dsv4-hc.cu"]
        GG3["ggml/src/ggml-cuda/attention/ & matmul/: fattn-vec-quant.cuh, lightning-indexer.cu, kv-window.cu, mm-small-k.cu, mmvq.cu, mmq.cu"]
        GG4["ggml/src/ggml-cuda/moe/, recurrent/ & speculative/: cache-ops.cu, host-call.cu, gated_delta_net.cu, dflash2-ops.cu, ple-sync.cu"]
        GG5["ggml/src/ggml-cpu/: moe-fast/ (Q4K/Q5K/Q6K/Reduce ASM), quants/ (AVX2/VNNI q8_K), runtime/ (cpu-common.h), ops/, tiled/"]
    end

    TS1 --> CC1
    TS1 --> CC2
    TS2 --> CC3
    TS2 --> CC4
    TP1 --> CC1
    CC4 --> SR0
    CC1 --> SR0
    SR0 --> SR1
    SR1 --> SR2
    SR1 --> SR3
    SR1 --> SR4
    SR1 --> SR5
    SR2 --> GG1
    SR3 --> GG1
    SR4 --> GG1
    GG1 --> GG2
    GG1 --> GG3
    SR5 --> GG4
    SR5 --> GG5
    GG1 --> GG5
```

### 1.2 Binary Footprint Reduction (`q4-056` Bar vs `nano-059w6` Line, MiB)

```mermaid
xychart-beta
    title "Cumulative Binary Footprint: q4-056 (Bar) vs nano-059w6 (Line) (MiB)"
    x-axis ["Total", "ggml-cuda", "common", "libnano", "ggml-cpu", "libmtmd", "ggml-base"]
    y-axis "Size (MiB)" 0 --> 80
    bar [73.0, 58.0, 6.0, 3.7, 1.5, 0.9, 0.8]
    line [30.5, 21.8, 3.2, 2.3, 0.5, 0.0, 0.4]
```

### 1.3 Non-CUDA Library Shrinkage Zoom (MiB) & Footprint vs Throughput Retained (`%` of `q4-056`)

```mermaid
xychart-beta
    title "Core & Removed Shared Libraries: q4-056 (Bar) vs nano-059w6 (Line) (MiB)"
    x-axis ["common", "libnano", "ggml-cpu", "libmtmd", "ggml-base", "bench-impl", "quant-impl"]
    y-axis "Size (MiB)" 0 --> 7
    bar [6.0, 3.7, 1.5, 0.9, 0.8, 0.46, 0.13]
    line [3.2, 2.3, 0.51, 0.0, 0.44, 0.0, 0.0]
```

```mermaid
xychart-beta
    title "DEF-058 Surface Remaining vs 190k Performance Retained (% of nano-058)"
    x-axis ["Total MiB", "CUDA .so", "Files", "GGML Ops", "190k Tape", "190k Real"]
    y-axis "Percent of nano-058 Baseline (%)" 0 --> 110
    bar [90.0, 94.0, 96.6, 92.2, 100.3, 100.3]
    line [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
```

### 1.4 Monolith Decompositions, Hierarchy Collapses, and Footprint Summary (`7a0dbc5 -> eadc088`)

| Area / Artifact | `nano-058` (`7a0dbc5`) | `nano-059w6` (`eadc088`) | Delta / Result |
|---|---:|---:|---|
| Total build binaries (9 real artifacts) | `33.86 MiB` | **`30.48 MiB`** | **`-10.0%`** (`-58.2%` vs pre-`DEF-057` `73 MiB`) |
| Tracked files / Git diff (`7a0dbc5 -> eadc088`) | `558` files | **`539` files** | **`-19` files**, **`-44,162` net LOC** (`-427,665` from `8be5294`) |
| `GGML_OP_COUNT` / Unary / GLU | `51` / `22` / `7` | **`47` / `8` / `1`** | `SWIGLU` only; `IQ4_NL` matmul & non-VMM CUDA pool removed |
| Strict unused warnings & header DAG | `33` warn | **`0` warn, `0/0/0`** | `0` layer violations, `0` duplicate basenames, `0` include cycles |
| `nano_model_base` / `nano_model` | 2-class hierarchy + 8 virtuals | Single `nano_model` | Self-pointer & 8 virtual dispatches removed |
| `llm_build_delta_net_base` | Separate base class | `qwen4exp-gdn.cpp` | Methods folded into `nano_model_qwen4exp::graph` |
| `nano_memory_hybrid_idx` | Subclass (1,110L) + `use_idx` | `nano-memory-hybrid.cpp` | Optional `filter_idx = nullptr`, no duplicated `init_batch`/`state_read` |
| `common_chat_dialect` | Virtual interface + factory | 2 free functions | `common_chat_is_qwen3_coder`, `common_chat_params_qwen3_coder` |
| `src/runtime/nano-ext.h` | Internal header leaking out | `include/nano-ext.h` | Public boundary; `common.h` -> `cpu-common.h`, `unicode.*` -> `utf8.*` |

---

## 2. End-to-End 190k-Context Speculative Decode Round

A single speculative verification round evaluates `n_tokens = 2..8` tokens (1 confirmed anchor + 1..7 DFlash2 draft tokens) in one unbroken `CUDA0` captured graph (`<= 16` cached shape-keyed CUDA graphs, `MAX_DECODE_GRAPHS = 12`). Three asynchronous execution engines overlap continuously throughout the round: (1) Linux `io_uring` gathering Per-Layer Embeddings (PLE) behind Layer 0 (`src/model/nano-mmap.cpp` -> `ggml/src/ggml-cuda/speculative/ple-sync.cu`), (2) the 6 P-core CPU AVX2/VNNI pool computing 70% of MoE cache misses concurrently with GPU cached experts and `ffn_shexp` (`src/moe/moe-cache-host.cpp` -> `ggml/src/ggml-cpu/moe-fast/`), and (3) CUDA side streams filling 30% of MoE misses and booking LRU/CRF metadata behind the main graph (`ggml/src/ggml-cuda/moe/cache-ops.cu`).

### 2.1 System Execution Topology

```mermaid
flowchart TD
    subgraph host_prep ["Host Control Thread (i5-12600K, ~0.3 ms inter-graph gap)"]
        H1["DFlash2 Draft Ready: n_tokens = 2..8 (p_path = 0.4, DEF-031)"]
        H2["Host KV Metadata & 190k Mask: Flat Bitset + AVX2 ASM (18 us, DEF-050)"]
        H3["Direct Indexer Range: Zero Block Tables Sent (DEF-038)"]
        H4["Submit Async io_uring PLE Read (IQ4_NL, 2x32 KiB Ping-Pong, DEF-052/056)"]
    end

    subgraph io_bg ["Async Storage / Page Cache (NVMe + MAP_SHARED RssFile)"]
        IO1["io_uring Reaper Thread (IORING_REGISTER_FILES, 549 us Hidden Behind L0)"]
    end

    subgraph gpu_graph ["RTX 4070 sm_89 Captured CUDA Graph (1 Unbroken CUDA0 Split)"]
        G0["Token Embed Lookup (CUDA0_Mapped) -> HC Wide Residual (hc = 4)"]
        G1["Layer 0 (GDN F32 + MoE) Executes While PLE io_uring Is In-Flight"]
        G2["Layer 1 Entry: ple_sync_dequant_iq4_nl_ptx (7.3 us, ld.global.cv + FIFO gpu_done_seq, DEF-056)"]
        G3{"Layer Type (40 Layers Total)"}
        G4["30x GDN Recurrent Layers (F32 State, 77 MiB VRAM)"]
        G5["10x QSA Sparse Attn: lightning_indexer_ptx (16.7 us) -> top_k_fast11_ptx (12.0 us)"]
        G6["VRAM KV Window (362 MiB, 4-cell blocks) -> flash_attn_ext_vec_gqa8_q8_0_ptx (29.1 us)"]
        G7["Dense Small-K Q8_0 (hc_up 256x8192, mul_mat_q8_0_smallk_ptx, DEF-047)"]
        G8["Hybrid MoE FFN (40x): GPU Cached Experts + GPU Weighted Reduce + ffn_shexp"]
        G9["Merge CPU Misses (host_call_wait_ptx -> host_add_ptx 4.7 us) + Fused dsv4_hc_post"]
        G10["Head Mix -> LM Head (248,320 vocab) -> argmax_f32_split_ptx (20.4 us, DEF-049)"]
    end

    subgraph cpu_pool ["6 P-Core CPU Worker Pool (DDR5-4800, 65-67 GB/s)"]
        C1["Dynamic 64 KiB Chunks + AVX2/VNNI ASM quantize_row_q8_K (DEF-032/055)"]
        C2["AVX2/VNNI ASM Q4_K/Q5_K/Q6_K Multi-Token Dots + AVX2 Weighted Reduce (DEF-041/053)"]
    end

    subgraph gpu_side ["GPU Side Streams (Behind Graph, Non-Blocking)"]
        S1["cache_fill (3 Streams x 2 CTAs, PCIe 12.7 GB/s) + cache_book (1 CTA, DEF-003/030)"]
    end

    H1 --> H2 --> H3 --> H4
    H4 -->|"non-blocking submit"| IO1
    H4 -->|"launch cached graph"| G0
    G0 --> G1 --> G2 --> G3
    IO1 -->|"PCIe pinned slot (ready_seq published)"| G2
    G3 -->|"3 of every 4 layers"| G4
    G3 -->|"1 of every 4 layers"| G5 --> G6
    G4 --> G7
    G6 --> G7
    G7 --> G8
    G8 -->|"host_call_store_ptx (<= 64 KiB input)"| C1
    C1 --> C2
    C2 -->|"<= 64 KiB reduced (n_tok x 2048) over PCIe"| G9
    G8 --> G9
    G8 -.->|"30% misses async fill"| S1
    G9 -->|"next layer (il + 1)"| G3
    G9 -->|"after Layer 39"| G10
    G10 -->|"accepted tokens + layer_inp features"| H1
```

### 2.2 Per-Round Asynchronous Overlap Timeline

```mermaid
sequenceDiagram
    participant Host as Host Thread
    participant IOU as io_uring Reaper
    participant GPU as GPU Main Stream (sm_89)
    participant CPU as CPU 6 P-Core Pool
    participant Side as GPU Side Streams

    Host->>Host: AVX2 KV extract & 190k F16 mask (18 us, DEF-050)
    Host->>IOU: submit_async PLE IQ4_NL rows (2-slot ping-pong, FIFO check)
    Host->>GPU: Launch captured CUDA Graph (n_tokens = 2..8)

    par Layer 0 Compute Overlaps PLE Disk/Page-Cache Read
        GPU->>GPU: Layer 0 GDN + MoE (~0.45 ms)
    and Async PLE Gather
        IOU->>IOU: io_uring_enter fixed-file read -> pinned CUDA0_Mapped slot
        IOU-->>GPU: Publish hdr[1] = seq (release)
    end

    GPU->>GPU: Layer 1 ple_sync_dequant_iq4_nl_ptx (7.3 us, ld.global.cv, hdr[2]=seq)

    loop Layers il = 0..39 (30 GDN + 10 QSA Sparse Attention)
        alt QSA Layer (10 layers)
            GPU->>GPU: lightning_indexer_ptx (16.7 us) -> top_k_fast11_ptx (12.0 us)
            GPU->>GPU: kv_window mark/pick/copy/xlate (362 MiB VRAM window, ~3.6 MiB/r PCIe)
            GPU->>GPU: flash_attn_ext_vec_gqa8_q8_0_ptx (29.1 us at ntok=8)
        else GDN Layer (30 layers)
            GPU->>GPU: Gated DeltaNet F32 recurrent step (77 MiB VRAM state)
        end

        GPU->>GPU: cache_assign_ptx (2.8 us all-hit / 6.9-13.5 us miss)
        alt Misses > 0 (CPU computes 70% misses, Side copies 30%)
            GPU->>CPU: host_call_store_ptx (ticket + inputs + router weights)
            par GPU Cached Work Overlaps CPU Miss Compute & Async Fill
                GPU->>GPU: Cached VRAM experts + moe_weighted_reduction + ffn_shexp
            and CPU P-Core Miss Execution
                CPU->>CPU: AVX2/VNNI quantize_row_q8_K + Q4_K/Q5_K/Q6_K ASM + AVX2 reduce
                CPU-->>GPU: Write <= 64 KiB reduced [n_tok, 2048] + ticket done
            and Background Cache Refill
                Side->>Side: cache_fill (3 streams x 2 CTAs) + cache_book (no wait)
            end
            GPU->>GPU: host_call_wait_ptx -> host_add_ptx (4.7 us) -> fused dsv4_hc_post
        else All Hits (count == 0)
            GPU->>GPU: Zero-fence fast skip (host_call_store 1.6 us, wait 1.25 us) + fused dsv4_hc_post
        end
    end

    GPU->>GPU: LM Head + argmax_f32_split_ptx (20.4 us)
    GPU-->>Host: Return verified token IDs (round ~17.73-17.84 ms avg)
```

---

## 3. MoE Weight Cache and Hybrid GPU/CPU Execution Flow

`Qwen4-35B-A3B-UD-Q4_K_XL` holds `~20.4 GiB` of MoE experts (`256` experts/layer x `40` layers), which exceeds the RTX 4070's `11,924 MiB` usable VRAM. Placing all MoE experts in pinned `CUDA_Host` memory (`-lm dio` shard 1) and combining an `~8,083 MiB` VRAM cache (`7,530 MiB` dedicated + `~553 MiB` dynamically borrowed from the idle prefill compute buffer in `src/moe/moe-cache-borrow.cpp`) with in-graph GPU routing (`ggml/src/ggml-cuda/moe/cache-ops.cu`, `host-call.cu`) and 6-P-core AVX2/VNNI CPU miss execution (`src/moe/moe-cache-host.cpp`, `ggml/src/ggml-cpu/moe-fast/`) avoids both per-layer host sync stalls (`DEF-001`) and PCIe bottlenecks (`DEF-030`, `DEF-032`).

```mermaid
flowchart TD
    IN["MoE Layer Input (n_tokens = 2..8, n_embd = 2048)"]
    RTR["Router F32 Vector Kernel (2048 -> 256, Top-8 Experts, n_ids <= 64)"]
    UB{"Batch Regime?"}

    subgraph decode_path ["Small-Batch Decode / Speculative Path (n_tokens <= 8, In-Graph)"]
        CA["cache_assign_ptx (64 Threads / 2 Warps, 0 Spills, DEF-051)"]
        HIT{"All n_ids Cached? (count == 0)"}

        FAST1["All-Hit Fast Path (2.79 us): Skip 93 KB L1 Prefetch & Sort"]
        FAST2["GPU Cached Experts + moe_weighted_reduction + ffn_shexp"]
        FAST3["host_call_store_ptx (1.60 us) & wait_ptx (1.25 us): Zero PCIe Write, Zero fence.sc.sys"]

        MISS1["Miss Partition: SMEM atomicMin + Ballot + Bitonic Sort (6.9-13.5 us)"]
        MISS2["70% Misses -> Host CPU Ticket | 30% Misses -> Side-Stream cache_fill"]

        subgraph gpu_ov ["GPU Main Stream (Overlapped)"]
            G_EXP["Compute Cached Experts in VRAM (7,530 MiB Dedicated + 553 MiB Borrowed)"]
            G_RED["GPU moe_weighted_reduction Before Wait (DEF-053)"]
            G_SH["Overlapped ffn_shexp (mul_mat_q8_0_smallk_ptx 5.3 us at nc=8, DEF-047)"]
        end

        subgraph cpu_ov ["CPU 6 P-Core Pool (Overlapped, DDR5 65-67 GB/s)"]
            C_Q1["AVX2/VNNI ASM quantize_row_q8_K on in_vec (1.06 us for 8x2048, 19.2x, DEF-055)"]
            C_P1["Phase 1 & 2: 64 KiB Dynamic Chunks, Read Shared Expert Once (DEF-032)"]
            C_ASM["x86-64 AVX2/VNNI ASM Q4_K/Q5_K/Q6_K (NT=1..4, 0 Spills, 54-59 GB/s, DEF-041)"]
            C_Q2["Bulk quantize_row_q8_K on hid_vec (MT when n_active >= 16, DEF-055)"]
            C_P3["Phase 3: AVX2 ASM Weighted Reduction (1.86 us, Outputs <= 64 KiB, DEF-053)"]
        end

        subgraph side_ov ["GPU Side Streams (Behind Graph, Non-Blocking)"]
            S_FILL["cache_fill (3 Streams x 2 CTAs, Pinned CUDA_Host -> VRAM Banks, DEF-003)"]
            S_BOOK["cache_book (1 CTA Async LRU + Decayed CRF Update, DEF-054)"]
        end

        WAIT["host_call_wait_ptx (ld.global.cv + fence.sc.sys)"]
        ADD["host_add_ptx (4.73 us, Ballot Skip 0-Miss Tokens, <= 64 KiB PCIe Read, DEF-053)"]
        POST["Fused dsv4_hc_post_rms_norm_mul (2.56 us, Guarded by async_reorder Fix, DEF-053)"]
    end

    subgraph prompt_path ["Large Prompt Ubatch Path (n_tokens > 32, Warmup Learning, DEF-039)"]
        P1["Release Borrowed Compute-Buffer Banks (597 MiB Returned to Prefill)"]
        P2["learn(): Update Token-by-Token CRF & LRU Stats, Pick Uncached CRF >= 3.0"]
        P3["flush_uploads(): Stream Needed Experts H2D into Compute Staging"]
        P4["store_learned() -> flush_copies(): Deferred D2D Copy into Cache Banks (No Interleave)"]
    end

    IN --> RTR --> UB
    UB -->|"n_tokens <= 8 (Borrow Active: 252 q6_K Slots)"| CA
    UB -->|"n_tokens > 32 (Prompt Prefill)"| P1 --> P2 --> P3 --> P4

    CA --> HIT
    HIT -->|"Yes (70.7% Prose / 19.0% Code Layers)"| FAST1 --> FAST2 --> FAST3 --> POST
    HIT -->|"No (Cache Misses Present)"| MISS1 --> MISS2

    MISS2 --> G_EXP --> G_RED --> G_SH --> WAIT
    MISS2 -->|"host_call_store_ptx"| C_Q1 --> C_P1 --> C_ASM --> C_Q2 --> C_P3 --> WAIT
    MISS2 -.->|"async behind graph"| S_FILL --> S_BOOK

    WAIT --> ADD --> POST
```

Key architectural takeaways from the MoE subsystem:
- **Why `--moe-cache-cpu-share 0.7` wins (`DEF-030`, `DEF-034`, `DEF-037`):** On PCIe 4.0 x8 (`12.7 GB/s`) + DDR5-4800 (`65-67 GB/s`), the 6 P-cores read host experts at `54-59 GB/s` (`~4.5x` faster than PCIe upload). Copying every miss starves DDR5 and stalls PCIe; copying `0%` prevents the cache from adapting to topic shifts. `0.7` (CPU computes `100%` of misses during the round while `30%` are copied asynchronously behind the graph for future rounds) is the measured optimum.
- **Reducing miss merge traffic by `3x-5x` (`DEF-053`):** Moving weighted expert reduction onto the CPU (`1.86 us` AVX2 ASM in `ggml/src/ggml-cpu/moe-fast/moe-fast-reduce-asm.h`) and executing GPU `moe_weighted_reduction` before `host_call_wait_ptx` shrank the post-wait PCIe read from `176-280 KiB/layer` (up to 64 unreduced expert rows) down to `<= 64 KiB/layer` (`[n_tokens, 2048]`), cutting `host_add` from `17.0 us` to `4.73 us` per layer.
- **Eliminating cold starts after topic switches (`DEF-039`):** Prompt ubatches previously left the cache cold for the first 30-50 generation rounds; learning CRF statistics during prefill (`src/moe/moe-cache-copy.cpp`, `moe-cache-lru.h`) and issuing batched VRAM-to-VRAM `store_learned()` copies after `flush_uploads()` delivered **`-6.5%` to `-7.0%` ms/round** (`164.8 -> 174.3 tok/s`) on 190k context.

---

## 4. 200k-Context Memory Architecture (12 GiB VRAM vs 64 GiB RAM)

At `-c 204800`, naive placement fills `11,924 MiB` VRAM with KV cache (`2,125 MiB`), cold lookup tables (`667 MiB`), and idle prefill scratch (`548-597 MiB`), starving the MoE cache down to `5,000 MiB` (`DEF-034`). Meanwhile, `-lm dio` previously allocated the `10.73 GiB` `IQ4_NL` Per-Layer Embedding table in unreclaimable private anonymous RAM (`RssAnon`), pushing `VmRSS` to `35.0 GiB` and triggering the Linux OOM killer during `0 -> 200k` prefill (`DEF-052`).

### 4.1 Three-Tier Memory Placement Diagram

```mermaid
flowchart LR
    subgraph tier_nvme ["Tier 3: NVMe + Linux Page Cache (Reclaimable RssFile, 0 RssAnon)"]
        PLE_FILE["Shard 2: per_layer_token_embd.weight (10,986.57 MiB IQ4_NL, MAP_SHARED Lazy, DEF-052)"]
    end

    subgraph tier_ram ["Tier 2: 64 GiB DDR5-4800 Host RAM (VmRSS 23.52 GiB, RssAnon 0.59 GiB, VmSwap 0)"]
        H_EXPS["CUDA_Host Pinned (O_DIRECT Shard 1): 20,400 MiB MoE Expert Weights"]
        H_KV["CUDA0_KV Pinned: 2,125 MiB Full 200k Q8_0 K+V (10 Sparse Layers, DEF-035)"]
        H_MAP1["CUDA0_Mapped: token_embd.weight (272.8 MiB, <= 8 rows/r, DEF-040)"]
        H_MAP2["CUDA0_Mapped: Raw indexer_k idx_ (265.6 MiB, <= 8 rows/r, DEF-040)"]
        H_MAP3["CUDA0_Mapped: DFlash2 selector_prev + selector_next (128.8 MiB Q8_0, ~35 KiB/r, DEF-043)"]
        H_PLE_BUF["CUDA0_Mapped Ping-Pong: 2 x 32 KiB + 64B FIFO Header (DEF-056)"]
    end

    subgraph tier_vram ["Tier 1: RTX 4070 12 GiB GDDR6X (11,924 MiB Usable, Peak ~11,781 MiB, 477 GB/s)"]
        V_MOE["Dedicated MoE Weight Cache: 7,530 MiB (+2,535 MiB Reclaimed)"]
        V_BORROW["Borrowed Compute-Buffer MoE Banks: ~553 MiB (252 q6_K Slots Active at <= 8 tok, DEF-040/053)"]
        V_WT["Target Non-MoE Dense/Shared Weights: ~2,324 MiB"]
        V_KVWIN["VRAM KV Window: 362 MiB (10 Layers x 512 Sets x 16 Blocks x 4 Cells, DEF-035)"]
        V_DFT["DFlash2 Weights (~152 MiB) + KV (7 MiB) + layer_inp Taps (20 MiB) + Reserve (15.9 MiB)"]
        V_GDN["GDN F32 Recurrent State (30 Layers): 77 MiB"]
        V_KPOOL["Scanned Pooled kpool_keys (4-Cell Compressed Q8_0, 49k Keys): 69 MiB"]
        V_SCRATCH["Decode Active Scratch (8.6 MiB + 16 MiB Margin) + <= 16 CUDA Graphs + Runtime"]
    end

    PLE_FILE -->|"io_uring Fixed-File Read (Hidden Behind L0)"| H_PLE_BUF
    H_PLE_BUF -->|"ld.global.cv.v4.u32 -> PTX IQ4_NL Dequant (7.3 us)"| V_SCRATCH
    H_EXPS -->|"PCIe 4.0 x8 cache_fill (30% misses)"| V_MOE
    H_EXPS -.->|"DDR5 65-67 GB/s (70% misses -> CPU P-Cores)"| V_SCRATCH
    H_KV -->|"kv_window_copy (3.63 MiB/r vs 42.8 MiB/r Uncached)"| V_KVWIN
    H_MAP1 -->|"GET_ROWS <= 8 tok/r"| V_WT
    H_MAP2 -->|"4-Cell Pool Update"| V_KPOOL
    H_MAP3 -->|"~35 KiB/r (< 3 us PCIe)"| V_DFT
```

### 4.2 VRAM Reclamation Progression (MoE Cache Capacity in MiB)

```mermaid
xychart-beta
    title "Effective MoE Cache Capacity in 12 GiB VRAM at 200k Context (MiB)"
    x-axis ["DEF-031/034 Base", "DEF-035 KV Window", "DEF-040 Step 1 Map", "DEF-040 + Borrow", "DEF-043/057 Final"]
    y-axis "Effective MoE Cache (MiB)" 4000 --> 8500
    bar [4995, 6700, 7400, 7953, 8083]
    line [4995, 6700, 7400, 7953, 8083]
```

### 4.3 Exact Before vs After Memory Allocation Table

| Memory Region | Before (`DEF-034` / pre-`DEF-052`) | After (`DEF-056/057`) | Delta | Defect Source |
|---|---:|---:|---:|---|
| **VRAM: Effective MoE Weight Cache** | `4,995 MiB` | **`~8,083 MiB`** (`7,530` + `553` borrowed) | **`+3,088 MiB (+61.8%)`** | [DEF-035](defects/DEF-035.md), [DEF-040](defects/DEF-040.md), [DEF-043](defects/DEF-043.md) |
| VRAM: 10-Layer Sparse Attention K+V | `2,125 MiB` | `362 MiB` (512-set x 16-way 4-cell window) | `-1,763 MiB` | [DEF-035](defects/DEF-035.md) |
| VRAM: Idle Compute Buffer During Decode | `548-568 MiB` idle | `~25 MiB` active (`553 MiB` lent to MoE) | `-553 MiB` freed | [DEF-040](defects/DEF-040.md) |
| VRAM: DFlash2 Compute Reserve | `507.5 MiB` | `15.9 MiB` | `-491.6 MiB` | [DEF-040](defects/DEF-040.md) |
| VRAM: `token_embd.weight` | `272.8 MiB` | `0 MiB` (`CUDA0_Mapped`) | `-272.8 MiB` | [DEF-040](defects/DEF-040.md) |
| VRAM: Raw `indexer_k` (`idx_`) | `265.6 MiB` | `0 MiB` (`CUDA0_Mapped`, `kpool_keys` stays `69 MiB`) | `-265.6 MiB` | [DEF-040](defects/DEF-040.md) |
| VRAM: DFlash2 `selector_prev`/`next` | `128.8 MiB` | `0 MiB` (`CUDA0_Mapped`) | `-128.8 MiB` | [DEF-043](defects/DEF-043.md) |
| VRAM: Captured CUDA Graph Cache Cap | `32` graphs (`~300+ MiB` stale) | `16` graphs (`MAX_DECODE_GRAPHS=12`, LRU OOM retry) | Bounded peak `11,781 MiB` | [DEF-031](defects/DEF-031.md), [DEF-040](defects/DEF-040.md) |
| **Host RAM: Server `VmRSS`** | `35.0 GiB` | **`23.52 GiB`** | **`-11.5 GiB`** | [DEF-052](defects/DEF-052.md) |
| **Host RAM: Unreclaimable `RssAnon`** | `11.05 GiB` (OOM at ~35k prefill) | **`0.59 GiB`** (`VmSwap = 0 kB`, PLE file-backed) | **`-10.46 GiB`** | [DEF-052](defects/DEF-052.md) |
| Server Startup Time (`-lm dio -lzm off`) | `20.1 s` | **`12.1 s`** | **`-8.0 s (-39.8%)`** | [DEF-052](defects/DEF-052.md) |

---

## 5. DFlash2 Speculative Decoding and Verification Flow

DFlash2 generates a whole block of up to `7` candidate draft tokens in a single parallel block-diffusion pass conditioned on target-model hidden features (`t_layer_inp`). Adaptive path truncation (`p_path = 0.4`, `DEF-031`) solves a key MoE trade-off: verifying `8` tokens routes `~1,158` distinct experts across 40 layers versus `~488` for `2` tokens, yet in `55%` of fixed-7 rounds only `1-2` tokens are accepted. Stopping uncertain drafts early while preserving full `8`-token bursts in confident rounds (`17%` of rounds) works seamlessly because `DEF-031` and `DEF-040` keep captured CUDA graphs alive across variable draft lengths even while compute-buffer borrowing is active.

```mermaid
sequenceDiagram
    participant Driver as Speculative Loop (common/speculative/speculative.cpp)
    participant DFlash as DFlash2 Drafter (src/models/dflash2.cpp, CUDA0)
    participant Sel as Fused PTX Selector (speculative/dflash2-ops.cu)
    participant Target as Target Qwen4-35B-A3B (src/models/qwen4exp-*.cpp)
    participant State as KV Cells (src/memory/) + GDN F32 State

    Note over Driver,DFlash: Step 1 - Target Feature Injection (SWA-Bounded)
    Driver->>DFlash: Inject accepted target t_layer_inp rows via build_inject()
    DFlash->>DFlash: Project target features (fc) -> update DFlash2 KV (7 MiB VRAM)

    Note over Driver,Sel: Step 2 - Single-Pass Block Diffusion Draft (1 Anchor + 7 Masks)
    Driver->>DFlash: Launch DFlash2 decode (8 tokens: [id_last, mask x 7])
    DFlash->>DFlash: 5 Layers x 4 Fused PTX dflash2_conv_f32_vec4_k2_ptx (24.4 us total, 5.3x, DEF-042)
    DFlash->>Sel: top_k_fast11_ptx candidates + gate projection
    Sel->>Sel: Fetch <= 16 rows/pos from CUDA0_Mapped selector_prev/next (~35 KiB, DEF-043)
    Sel->>Sel: Fused PTX dflash2_selector_kernel_ptx (4.66 us, 7.9x, DEF-042)
    Sel-->>Driver: Return packed top-k candidate & transition score lattice

    Note over Driver,Target: Step 3 - Adaptive Early Truncation (p_path = 0.4, DEF-031)
    Driver->>Driver: Walk greedy/sampled path through lattice and accumulate p_path
    alt p_path < 0.4 at step i
        Driver->>Driver: Truncate draft early (saves ~670 routed experts vs fixed 7)
    else Confident through step 7
        Driver->>Driver: Emit full 7 draft tokens (n_verify = 8 tokens)
    end

    Note over Driver,State: Step 4 - Parallel Target Verification (Cached CUDA Graph)
    Driver->>State: Append n_verify KV cells (O(1) flat bitset + sorted seq_pos, DEF-050)
    Driver->>State: Fill 190k F16 attention mask via AVX2 ASM (17.65 us, DEF-050)
    Driver->>Target: Dispatch shape-keyed CUDA graph (n_tokens = 2..8, 0 reallocs, DEF-031/040)
    Target->>Target: 40-Layer Hybrid Forward + argmax_f32_split_ptx (20.4 us, DEF-049)
    Target-->>Driver: Return target argmax tokens [t_0 .. t_{n_verify-1}] + t_layer_inp

    Note over Driver,State: Step 5 - Verification, Acceptance, and O(1) Rollback
    Driver->>Driver: Compare drafted tokens against target tokens -> accept k tokens + 1 bonus
    alt Rejected draft tail exists (k < n_draft)
        Driver->>State: O(1) tail rollback on nano_kv_seq_pos & GDN state commit
    else All draft tokens accepted
        Driver->>State: Commit all verified cells and advance seq_pos
    end
```

---

## 6. Two-Phase Optimization Methodology and Dual Verification Gate

Starting at `DEF-041`, every kernel optimization followed a disciplined two-phase workflow designed to avoid premature assembly complexity and reject microbenchmark illusions that fail on the full 190k server workload (such as `DEF-044` and `DEF-054`). All Phase 1 C++/CUDA originals remain preserved commented in-place alongside active Phase 2 kernels after Wave 6 ([DEF-057](defects/DEF-057.md)).

```mermaid
flowchart TD
    P0["Profile Full 190k Server (nsys, samp.so, res.py / clean.py)"]
    P1["Roofline Check: Compare Against 477 GB/s VRAM, 65-67 GB/s DDR5, 12.7 GB/s PCIe"]
    P2["Phase 1: High-Level C++ / CUDA Redesign (Fusion, Memory Layout, Occupancy, Wave Math)"]
    G1{"Phase 1 Correctness & Microbench Check?"}

    P3["Phase 2: Hand-Scheduled Target Assembly (sm_89 PTX or x86-64 AVX2/VNNI ASM, 0 Spills)"]
    G2A{"Gate A: Numerical & Functional Parity? (0-ULP or KLD <= 0.01, Unit Tests, 0->200k 6-Turn)"}
    G2B{"Gate B: End-to-End Speed Win? (Microbench P2 > P1 > Base AND 3-Block Interleaved 190k A/B)"}

    KEEP["Activate Phase 2, Keep Phase 1 Commented In-Place With Measured Numbers -> Mark FIXED"]
    REVERT["Revert Change Cleanly, Record Measurements & Root Cause -> Mark WONTFIX (e.g. DEF-044, DEF-054)"]
    P1_ONLY["Keep Phase 1 If P1 Beats Base & P2 Does Not Beat P1"]

    P0 --> P1 --> P2 --> G1
    G1 -->|"Fail / Hardware-Capped"| REVERT
    G1 -->|"Pass"| P3 --> G2A
    G2A -->|"Fail (Fix Hazard, e.g. DEF-056 ld.global.cv)"| P3
    G2A -->|"Pass (Bit-Exact / KLD = 0.000000)"| G2B
    G2B -->|"P2 Wins Both Microbench & Server A/B"| KEEP
    G2B -->|"P1 Wins Server, P2 Neutral"| P1_ONLY
    G2B -->|"0% Server Gain or Regression"| REVERT
```

Key low-level techniques validated through Phase 2:
- **`sm_89` PTX Tensor Core & Warp Primitives (`0` spills):** `mma.sync.aligned.m16n8k32` (INT8 `Q*K^T` in `ggml/src/ggml-cuda/attention/fattn-vec-quant.cuh` `DEF-045` and small-K `Q8_0` in `matmul/mm-small-k.cu` `DEF-047`), `mma.sync.aligned.m16n8k16` (FP16 `P*V` in `DEF-045` and `attention/lightning-indexer.cu` `DEF-046`), in-register `movmatrix.sync.aligned.m8n8.trans.b16` + `ldmatrix.x4.trans` (`DEF-045`), branchless float ordering via `shr.s32` + `lop3.b32 0x1E` (`elementwise/argsort.cu` `DEF-048`, `elementwise/argmax.cu` `DEF-049`), fire-and-forget SMEM histograms `red.shared.add.u32` (`DEF-048`), ballot/popc/bfind/bitonic sort (`moe/cache-ops.cu` `DEF-051`), and strict PCIe coherence via `ld.global.cv` + `fence.sc.sys` + `st.global.wt` (`moe/host-call.cu` `DEF-051`, `speculative/ple-sync.cu` `DEF-056`).
- **x86-64 `AVX2` + `AVX-VNNI` + `F16C` Inline Assembly (`0` YMM/XMM spills):** Multi-token weight-sharing `{vex} vpdpwssd` and `vcvtph2ps` with pinned accumulator registers (`ggml/src/ggml-cpu/moe-fast/moe-fast-{q4k,q5k,q6k}-asm.h` `DEF-041`), single-pass 4-YMM FMA weighted MoE reduction (`moe-fast/moe-fast-reduce-asm.h` `DEF-053`), 8-superblock batched `vdivps` + `vpdpbusd` `quantize_row_q8_K` (`ggml/src/ggml-cpu/quants/x86-quants.c` `DEF-055`), and runtime-CPUID-guarded AVX2 `vpshufps`/`vpermq` KV cell extraction and `vpcmpgtd`/`vpblendvb` F16 attention mask generation (`src/memory/nano-kv-cells.h`, `nano-kv-cache.cpp` `DEF-050`).

---

## 7. Measured Performance Progression and Latency Breakdown

### 7.1 190k-Context Throughput Progression (tok/s)

Note: `Base` through `DEF-055` plot measured 190k fixed-tape totals (`NANO_SPEC_TAPE_TEXT=1`, `res.py`); `DEF-056` plots its 3-block real `--tools` ledger value (`202.2 tok/s` under `1.58` other cores); `DEF-057` plots its paired idle-host real `--tools` total (`205.6 tok/s`); and `DEF-058` plots the final paired idle-host real `--tools` total (`206.7 tok/s` vs golden `nano-058` `206.0 tok/s`, `-0.4%` ms/round; paired fixed-tape `206.0 vs 205.6 tok/s`, `-0.1%` ms/round).

```mermaid
xychart-beta
    title "190k Context Throughput Progression: Baseline to DEF-058 (tok/s)"
    x-axis ["Base", "D031", "D032", "D033", "D035", "D038", "D039", "D040", "D041", "D043", "D045", "D046", "D047", "D048", "D051", "D055", "D056", "D057", "D058"]
    y-axis "Throughput (tok/s)" 110 --> 220
    bar [123.7, 134.2, 140.0, 149.1, 161.1, 164.0, 174.3, 184.2, 185.5, 188.2, 192.1, 193.8, 195.6, 197.4, 200.4, 202.7, 202.2, 205.6, 206.7]
    line [123.7, 134.2, 140.0, 149.1, 161.1, 164.0, 174.3, 184.2, 185.5, 188.2, 192.1, 193.8, 195.6, 197.4, 200.4, 202.7, 202.2, 205.6, 206.7]
```

### 7.2 Per-Round Latency Progression (ms/round, Fixed Text Tape)

```mermaid
xychart-beta
    title "190k Context Fixed-Tape Round Latency: Baseline to DEF-058 (ms/round)"
    x-axis ["Base", "D031", "D032", "D033", "D035", "D038", "D039", "D040", "D041", "D043", "D045", "D046", "D047", "D048", "D051", "D055", "D056", "D057", "D058"]
    y-axis "Latency (ms/round)" 15 --> 33
    bar [30.99, 26.65, 25.58, 24.28, 22.40, 22.08, 20.55, 19.59, 19.45, 19.17, 18.75, 18.59, 18.48, 18.31, 18.04, 17.76, 17.93, 17.73, 17.81]
    line [30.99, 26.65, 25.58, 24.28, 22.40, 22.08, 20.55, 19.59, 19.45, 19.17, 18.75, 18.59, 18.48, 18.31, 18.04, 17.76, 17.93, 17.73, 17.81]
```

### 7.3 Subsystem Latency Before (Bar) vs After (Line) in Microseconds per Round

The chart below compares measured per-round latency (`us/round`, at `n_tokens = 8` / 190k context) before optimization (bars) against the active PTX / AVX2-VNNI optimized implementation (line) across the nine primary compute, I/O, and host-prep subsystems:

```mermaid
xychart-beta
    title "Measured Subsystem Latency per Round: Before (Bar) vs After (Line) (us/round)"
    x-axis ["Indexer", "FlashAttn", "SmallK Q8", "HostAdd", "PLE I/O", "Top-K", "DFlash2", "Host KV", "Argmax"]
    y-axis "Latency (us/round)" 0 --> 1650
    bar [1540, 1250, 1230, 680, 549, 419, 167, 104, 69]
    line [167, 291, 799, 189, 7, 143, 29, 18, 20]
```

### 7.4 Final 190k Workload Category Throughput (`DEF-058`, Real Un-Taped `--tools`)

```mermaid
xychart-beta
    title "Final Real Un-Taped 190k Throughput by Request Category (DEF-058, tok/s)"
    x-axis ["Prose", "Tool Calls", "Math", "Code", "Total Pool", "Cat Mean"]
    y-axis "Throughput (tok/s)" 0 --> 285
    bar [141.4, 214.9, 264.6, 271.2, 206.7, 225.7]
```

### 7.5 Detailed Component Latency Reduction Table

| Subsystem / Kernel Group | Calls / Round | Before (`ms/round`) | After (`ms/round`) | Saved (`ms/round`) | Measured Speedup | Primary Strategy & Defect |
|---|---:|---:|---:|---:|---:|---|
| Lightning Indexer (49,152 pooled Q8_0 keys) | 10 | `1.540` (`0.518` C++ fused) | **`0.167`** (`16.7 us/l`) | `-1.373` (`-0.351` vs C++) | **`9.2x`** (`3.11x` vs C++) | Direct Q8_0 gather + PTX `sm_89` FP16 Tensor Core ([DEF-033](defects/DEF-033.md), [DEF-046](defects/DEF-046.md)) |
| Sparse FlashAttention (`D=256`, `GQA=8`, `Q8_0`) | 10 | `1.250` (`123.6 us/l`) | **`0.291`** (`29.1 us/l`) | `-0.959` | **`4.25x`** | PTX `sm_89` INT8+FP16 Tensor Core GQA-8 + `movmatrix` ([DEF-045](defects/DEF-045.md)) |
| Dense Small-K `Q8_0` (`hc_up` 80x + `shexp` 40x) | 120 | `1.230` (`0.96 + 0.27`) | **`0.799`** (`0.59 + 0.21`) | `-0.431` | **`2.22x` / `1.53x`** | PTX `sm_89` INT8 Tensor Core + inline `Q8_1` quant ([DEF-047](defects/DEF-047.md)) |
| MoE Host Miss Merge (`host_add`) | 40 | `0.680` (`17.0 us/l`) | **`0.189`** (`4.73 us/l`) | `-0.491` | **`2.54x - 3.16x`** | CPU AVX2 weighted reduce (`1.95x`) + `<= 64 KiB` PTX `host_add_ptx` ([DEF-053](defects/DEF-053.md)) |
| Fused `dsv4_hc_post_rms_norm_mul` Restoration | 40 | 6 unfused kernels/layer | 1 fused `2.56 us` kernel | `-0.361` | Restored `3,352x` fused | `async_reorder` heavy-compute guard ([DEF-053](defects/DEF-053.md)) |
| Async PLE Read (`10.73 GiB` `IQ4_NL` shard) | 1 | `0.549` (sync `io_uring`) | **`0.007`** (`7.3 us` GPU) | `-0.542` | **100% I/O hidden** | Async `io_uring` behind L0 + PTX `ple_sync_dequant_iq4_nl_ptx` ([DEF-052](defects/DEF-052.md), [DEF-056](defects/DEF-056.md)) |
| MoE Cache Control (`cache_assign` + `host_call`) | 40 | `0.459` + `0.684` (store) | `2.8-13.5 us` / `1.6 us` skip | `~-0.30` to `-0.45` | **`2.07x - 3.56x`** | 2-warp PTX `cache_assign_ptx` + zero-miss fence skip ([DEF-051](defects/DEF-051.md)) |
| Radix `top_k` (10x 49k sparse + 1x 248k vocab) | 11 | `0.419` (~110 launches) | **`0.143`** (33 launches) | `-0.276` | **`2.90x` / `2.54x`** | PTX 3-launch 11-bit radix + parallel warp scan ([DEF-048](defects/DEF-048.md)) |
| DFlash2 Conv (`20x`) + Candidate Selector (`1x`) | 21 | `0.167` (~163 kernels) | **`0.029`** (21 kernels) | `-0.138` | **`5.3x` / `7.9x`** | Fused PTX `dflash2_conv` (`24.4 us`) & `selector` (`4.7 us`) ([DEF-042](defects/DEF-042.md)) |
| Host KV Metadata + 190k F16 Mask + Host Prep | 1 | `0.104` (+ `1.6-2.7 ms` gap) | **`0.018`** (+ `~0.3 ms` gap) | `-0.086` (+ table skip) | **`68.6x` / `4.65x`** | Flat bitset + AVX2 extract/mask + no block tables ([DEF-038](defects/DEF-038.md), [DEF-050](defects/DEF-050.md)) |
| Greedy `argmax_f32` (`8 x 248,320` logits) | 1 | `0.069` (`71.8 us` cold) | **`0.020`** (`20.4 us` cold) | `-0.049` | **`3.52x`** (`4.77x` L2) | PTX multi-block (`192` CTAs) `float4` split argmax ([DEF-049](defects/DEF-049.md)) |
| MoE Miss Volume & CPU Compute (`host_call_wait`) | 40 | `9.0-17.0` miss-heavy rounds | **`~2.2` avg** (further cut in `D053/055`) | **`~-8.0` overall** | Cache `+62%`, CPU `1.35x`, `q8_K` `14-20x` | VRAM reclaim (`5.0->8.08 GiB`), prompt learn, P-core pool, AVX2/VNNI ASM ([DEF-032](defects/DEF-032.md), [DEF-035](defects/DEF-035.md), [DEF-039](defects/DEF-039.md), [DEF-040](defects/DEF-040.md), [DEF-041](defects/DEF-041.md), [DEF-055](defects/DEF-055.md)) |

### 7.6 Complete Milestone Progression Table (`DEF-031` to `DEF-057`)

| Milestone | MoE Cache (MiB) | `ms/round` | Total `tok/s` | Category Mean `tok/s` | Headline Change |
|---|---:|---:|---:|---:|---|
| Pre-`DEF-031` Base | `5,400` | `30.99` | `123.7` | -- | Fixed 7-token drafts, lost decode graphs on length change ([DEF-031](defects/DEF-031.md)) |
| [DEF-031](defects/DEF-031.md) | `5,000` | `26.65` | `134.2` | -- | Retain variable-length decode CUDA graphs + `p_path = 0.4` early stop |
| [DEF-032](defects/DEF-032.md) | `5,000` | `25.58` | `140.0` | -- | 64 KiB dynamic P-core work-stealing CPU pool; read shared experts once |
| [DEF-033](defects/DEF-033.md) | `5,000` | `24.28` | `149.1` | -- | Fused `GET_ROWS + LIGHTNING_INDEXER` on pooled Q8_0 keys (`<= 8` tok) |
| [DEF-035](defects/DEF-035.md) | `6,700` | `22.40` | `161.1` | -- | Host Q8_0 KV + `362 MiB` VRAM 4-cell KV window (`+1,700 MiB` MoE cache) |
| [DEF-038](defects/DEF-038.md) | `6,700` | `22.08` | `164.0` | `172.8-174.2` | Drop per-round sparse block tables + cache `hardware_concurrency()` once |
| [DEF-039](defects/DEF-039.md) | `6,700` | `20.55` | `174.3` | -- | Prompt ubatches learn CRF/LRU stats and populate MoE cache via D2D copies |
| [DEF-040](defects/DEF-040.md) | `7,400 + 553` | `19.59` | `184.2` | `200.8` | Host-map `token_embd`/`indexer_k`, borrow compute buffer, cap DFlash2 reserve & graphs |
| [DEF-041](defects/DEF-041.md) | `7,400 + 553` | `19.45` | `185.5` | `203.7` | x86-64 AVX2/AVX-VNNI ASM CPU MoE dots (`Q4_K`/`Q5_K`/`Q6_K`, 0 spills) |
| [DEF-042](defects/DEF-042.md) | `7,400 + 553` | `19.25` | `186.4` | `204.8` | Fused PTX `sm_89` `dflash2_conv` (`5.3x`) & `dflash2_selector` (`7.9x`) |
| [DEF-043](defects/DEF-043.md) | `7,530 + 553` | `19.17` | `188.2` | `206.1` | Host-map DFlash2 selector tables (`+129 MiB` VRAM for MoE cache) |
| [DEF-045](defects/DEF-045.md) | `7,530 + 553` | `18.75` | `192.1` | `209.4` | PTX `sm_89` Tensor Core GQA-8 `Q8_0` FlashAttention (`D=256`, `4.25x`) |
| [DEF-046](defects/DEF-046.md) | `7,530 + 553` | `18.59` | `193.8` | `212.9` | PTX `sm_89` FP16 Tensor Core `lightning_indexer` (`3.11x`) |
| [DEF-047](defects/DEF-047.md) | `7,530 + 553` | `18.48` | `195.6` | `216.3` | PTX `sm_89` INT8 Tensor Core small-K `Q8_0` (`hc_up` `2.22x`, `shexp` `1.53x`) |
| [DEF-048](defects/DEF-048.md) | `7,530 + 553` | `18.31` | `197.4` | `218.6` | PTX `sm_89` 3-launch 11-bit radix `top_k_fast11_ptx` (`2.90x / 2.54x`) |
| [DEF-049](defects/DEF-049.md) | `7,530 + 553` | `18.29` | `197.6` | `218.8` | PTX `sm_89` multi-block vectorized `argmax_f32` (`3.52x` cold VRAM) |
| [DEF-050](defects/DEF-050.md) | `7,530 + 553` | `18.29` (`17.64` clean) | `197.6` | -- | Flat bitset + sorted `seq_pos` + AVX2 ASM KV extract (`68.6x`) & mask (`4.65x`) |
| [DEF-051](defects/DEF-051.md) | `7,530 + 553` | `18.04` | `200.4` | `220.1` | PTX `cache_assign_ptx` (`2.4-3.6x`) + zero-miss `host_call` fence skip (first >= 200 tok/s) |
| [DEF-052](defects/DEF-052.md) | `7,530 + 553` | `18.33` vs `18.60` sync | `197.2` vs `194.3` | `216.3` | File-backed lazy PLE (`-11.5 GiB` `VmRSS`, `-8 s` startup) + async `io_uring` + PTX dequant |
| [DEF-053](defects/DEF-053.md) | `7,530 + 553` | `18.00` (quiet) | `200.1` | `219.9` | CPU AVX2 weighted MoE reduce + PTX `host_add_ptx` + `async_reorder` fusion fix |
| [DEF-055](defects/DEF-055.md) | `7,530 + 553` | `17.76` (quiet) | `202.7` | `223.2` | x86-64 AVX2/VNNI ASM `quantize_row_q8_K` (`14.1x-20.1x`) + bulk `hid_vec` |
| [DEF-056](defects/DEF-056.md) | `7,530 + 553` | `18.14` real / `17.93` tape (`17.85 / 17.74` idle) | `202.2` real / `200.8` tape (`205.5 / 203.1` idle) | `220.3 / 221.1` (`224.4 / 223.9` idle) | Coherent `ld.global.cv` + FIFO `hdr[2]` async PLE fix; `KLD = 0.000000`, `6/6` 200k pass |
| [DEF-057](defects/DEF-057.md) | `7,530 + 553` | `17.84` real / `17.73` tape | `205.6` real / `203.1` tape | `224.6` real / `224.1` tape | Waves 1-7 refactor: `-383,459` LOC, `73 -> 34 MiB`, `101 -> 51` ops, `0` warnings, `0.0%` regression |
| [DEF-058](defects/DEF-058.md) | `7,530 + 553` | **`17.75`** real / **`17.81`** tape | **`206.7`** real / **`206.0`** tape | **`225.7`** real / **`225.2`** tape | Deep DCE + DAG + collapse: `-44,162` LOC (`-427,665` cum.), `33.9 -> 30.5 MiB`, `51 -> 47` ops, `0` warn/viol, `-0.4%` real ms/r |

---

## 8. Optimization Strategy Map: What Worked vs Hardware Ceilings

Not every micro-optimization translates to end-to-end speed. Mapping every accepted optimization (`FIXED`) against disproved experiments (`WONTFIX` / `OPEN`) reveals a sharp structural boundary defined by the machine's three bandwidth walls (`477 GB/s` VRAM, `65-67 GB/s` DDR5-4800, `12.7-13.0 GB/s` PCIe 4.0 x8) and `46`-SM / `36 MiB`-L2 silicon limits.

```mermaid
flowchart LR
    ROOT["190k Decode Optimization Space (RTX 4070 + PCIe 4.0 x8 + i5-12600K)"]

    subgraph wins ["Strategies That Delivered Measured End-to-End Wins"]
        W1["Reclaim VRAM for MoE Cache (+3.08 GiB: DEF-035, 040, 043)"]
        W2["Reduce Total Bytes & Experts Routed (p_path=0.4 DEF-031, Prompt Learn DEF-039, CPU Reduce DEF-053)"]
        W3["Eliminate Redundant VRAM Reads via sm_89 Tensor Cores (GQA-8 FA DEF-045, Indexer DEF-046, Small-K DEF-047)"]
        W4["Cut Critical-Path Launches & Serial Scans (DFlash2 DEF-042, Top-K DEF-048, Argmax DEF-049, CacheAssign DEF-051)"]
        W5["Zero-Spill x86-64 AVX2/VNNI ASM on CPU Critical Path (DEF-032, 041, 050, 053, 055)"]
        W6["Hide Cold Storage I/O & Drop RssAnon (Async io_uring PLE Behind L0 + PTX Dequant, DEF-052/056)"]
        W7["Eliminate Dead Code, Decouple DAG & Collapse Hierarchies (-428k LOC, 73->30.5 MiB, 0 Warn, -0.4% Real ms/r, DEF-057/058)"]
    end

    subgraph ceilings ["Strategies Blocked by Physical Ceilings (WONTFIX / OPEN)"]
        C1["PCIe 4.0 x8 Wall (12.7-13.0 GB/s): Copy Reordering (DEF-030), kv_window_copy PTX (DEF-044), Early host_stage +1.7% (DEF-051)"]
        C2["DDR5-4800 Wall (65-67 GB/s): Router Prefetch Contention - 1 Copy Costs 2 CPU Experts (DEF-037), E-Core Workers (DEF-032)"]
        C3["46-SM & 36 MiB L2 Wall: cache_fill > 2 CTAs SM Contention (DEF-003), st.global.cs L2 Eviction +0.5% (DEF-025/044), No Hopper PDL (DEF-008)"]
        C4["Off-Critical-Path Asynchrony: cache_book_ptx 2.79x Isolated -> +0.0% Server (DEF-054)"]
        C5["Linux VM / kswapd Contention: Startup RssFile Prefault -> 22,406 Major Faults (DEF-052), Serial pread QD=1 -> 21.3 ms/r"]
    end

    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W1
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W2
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W3
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W4
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W5
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W6
    ROOT -->|"Attack Byte Volume, Critical Path & Bloat"| W7

    ROOT -.->|"Hit Hardware / OS Ceiling"| C1
    ROOT -.->|"Hit Hardware / OS Ceiling"| C2
    ROOT -.->|"Hit Hardware / OS Ceiling"| C3
    ROOT -.->|"Hit Hardware / OS Ceiling"| C4
    ROOT -.->|"Hit Hardware / OS Ceiling"| C5
```

### Key Negative Experiments Summary

| Experiment | Isolated Measurement | Server Impact (190k) | Root Cause / Physical Ceiling | Ledger |
|---|---:|---:|---|---|
| Raise `CUDA_CACHE_FILL_BLOCKS > 2` | Faster isolated copy | Net decode regression | 2 CTAs already saturate PCIe; extra CTAs contend with Pass 1 compute on 46 SMs | [DEF-003](defects/DEF-003.md) |
| Reorder MoE miss copies / change share (`50%/85%/90%`) | -- | `+0.0%` to `+19.8%` slower | PCIe 4.0 x8 saturated during topic shifts; `70%` CPU share + behind-graph copy optimal | [DEF-030](defects/DEF-030.md) |
| Add 4 E-cores to CPU MoE pool | Faster on idle machine | Wide CI `-14.5%..+12.7%` vs P-cores | E-cores stall entire layer under background host activity | [DEF-032](defects/DEF-032.md) |
| Linear next-layer router prefetch (4 experts) | `66%` (`91%` high-margin) sim | `23.75-28.67` vs `22.60 ms/r` | DDR5-4800 (`65-67 GB/s`) read contention between PCIe fill and CPU miss workers | [DEF-037](defects/DEF-037.md) |
| Streaming `st.global.cs` in `cache_fill` + PTX `kv_window_copy` | `-0.2%` to `-3.3%` micro | `+0.1%` (`+0.5%` clean slower) | `kv_window_copy` at `12.72 GB/s` PCIe wall; `st.global.cs` evicts hot experts from 36 MiB L2 | [DEF-044](defects/DEF-044.md) |
| Early DtoH `host_stage` of 64 KiB MoE input | Lower wait setup | `+1.7%` (`+0.38 ms/r`) slower | PCIe contention with in-flight `cache_fill` + extra stream/graph overhead | [DEF-051](defects/DEF-051.md) |
| Startup `RssFile` prefault / serial `pread()` / unfused async PLE | -- | `21.28 ms/r` (`pread`), `18.65 ms/r` (unfused) | Prefault woke `kswapd` (`22,406` faults); unfused PLE broke CUDA graph into 7 splits | [DEF-052](defects/DEF-052.md) |
| `cache_book_ptx` zero-collision parallel unlink | **`2.79x`** (`28.6 -> 10.3 us`) | `+0.0%` (`18.018 -> 18.008 ms/r`) | Runs asynchronously on 1-CTA side stream well off the critical path | [DEF-054](defects/DEF-054.md) |
