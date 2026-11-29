# Adaptive CPU–GPU Placement for Real-Time Image Processing — Project Plan

> Parallel Architecture & GPU Programming course project → IEEE Access submission 

## 1. Summary

We are building a **deadline-aware runtime** that decides, for each image-processing stage, whether to run on the
**CPU**, the **GPU**, or a **fused GPU kernel**. It uses hand-optimised CUDA kernels, a roofline-backed cost model, and
online re-planning when the GPU is busy with other work.

**What changed in this update**

- Hand-written **Numba CUDA kernels** (naive + optimised): Gaussian blur with shared-memory tiling, Sobel, histogram/threshold with atomics
- **Kernel fusion** as a third placement option (consecutive GPU stages run as one kernel)
- **Roofline analysis** to explain why each stage is faster on CPU or GPU
- **CPU–GPU co-execution**: CPU and GPU work on different frames at the same time
- **Live demo**: video feed with an on-screen overlay of placement and latency
- Scope trimmed for 3 members: DAG/ILP, contention prediction, Jetson and energy are now optional

## 2. End-to-end pipeline

```mermaid
flowchart TD
    subgraph P1[Offline profiling]
        S1[1. Input frames and pipeline stages] --> S2[2. Profile CPU, GPU, H2D, D2H times] --> S3[3. Cost tables + roofline model]
    end
    subgraph P2[Planning]
        S4[4. Stage-location graph: CPU / GPU / Fused] --> S5[5. DP shortest-path placement, p95 costs] --> S6[6. Placement plan per stage]
    end
    subgraph P3[Runtime loop]
        S7[7. Execute: streams, fusion, co-execution] --> S8[8. Measure latency, update EWMA + p95] --> S9{9. Cost drift past threshold?}
    end
    subgraph P4[Evaluation of the loop]
        S10[10. Kernel + fusion studies] --> S11[11. GPU contention test] --> S12[12. Baselines + ablation] --> S13[13. Results + live demo]
    end
    S3 --> S4
    S6 --> S7
    S9 -- yes: re-plan --> S4
    S9 -- no: next frame --> S7
```

Steps 1–3 run once. Steps 4–9 run for every frame; re-planning happens only on a "yes" at step 9.
Steps 10–13 are the experiments that test the whole loop.

## 3. Core components

| Component | What it does | Course concept shown |
| --- | --- | --- |
| Stage implementations | Resize, Denoise, Edge, Threshold: each has a CPU version (OpenCV/NumPy), a CuPy version and a hand-written Numba CUDA version | CUDA programming model |
| Optimised kernels | Blur with shared-memory tiling, Sobel with coalesced access, histogram/threshold with atomics; naive vs optimised | Memory hierarchy, coalescing, occupancy, atomics |
| Kernel fusion | Consecutive GPU stages merged into one kernel; intermediates stay on-chip | Global-memory traffic reduction |
| Profiler | CPU time, GPU kernel time, H2D/D2H transfer, launch/sync overhead per stage and resolution; warm-up + 30+ reps | PCIe and transfer cost |
| Cost model + roofline | Plan latency = compute cost + transfer cost whenever data changes device; roofline explains crossover points | Performance modelling |
| DP placement planner | Shortest path over (stage, data location) with options CPU / GPU / Fused; optimal for linear pipelines | Heterogeneous scheduling |
| Tail-aware re-planning | Sliding-window p95 costs updated with EWMA; DP re-runs when costs drift | Real-time / deadline scheduling |
| Streams + co-execution | Pinned memory + CUDA streams overlap frame n+1 transfer with frame n compute; CPU and GPU run different frames | Asynchrony, pipelining |

Planner recurrence (L = best latency so far, C = p95 compute cost, X = transfer cost, zero when the device doesn't change):

```
L_i(d) = min over d' of [ L_{i-1}(d') + X(d', d) ] + C_i(d),   d ∈ {CPU, GPU, Fused}
```

## 4. Experiments and metrics

Every result: 30+ repetitions, report **median + IQR**, log `nvidia-smi` and `lscpu` output.

| Experiment | What we vary | What it shows |
| --- | --- | --- |
| Kernel study | Naive vs optimised vs CuPy, per kernel and resolution | Gains from shared memory, coalescing, atomics |
| Fusion study | Fused vs unfused GPU stages | Memory traffic saved, latency gain |
| Roofline | Arithmetic intensity per stage on T4 and P100 | Memory- vs compute-bound stages |
| Crossover sweep | 5–6 resolutions, 240p to 4K | Where GPU beats CPU, per stage |
| Contention test | Background GPU load (matmul loop or DL inference) started mid-stream | Static plans miss deadlines; adaptive recovers |
| Overlap + co-execution | Streams on/off, co-execution on/off | Latency and throughput gains |
| Ablation | Remove one feature at a time: p95, re-planning, fusion, overlap | Contribution of each feature |

- **Pipelines (≥3):** surveillance motion detection, document scanning, lane detection (public videos/datasets)
- **Baselines:** all-CPU, all-GPU, fixed size threshold, HEFT-style list scheduler, mean-based (StarPU-dmda-style) scheduler
- **Metrics:** deadline-miss rate, p95/p99 latency, throughput (FPS), scheduler overhead (µs)
- **Platforms:** Kaggle P100, Kaggle T4, Colab T4 (+ one physical NVIDIA PC/laptop if available)

## 5. Scope

| Core (must do) | Optional (only if time allows) |
| --- | --- |
| Hand-written kernels: blur (tiled), Sobel, histogram/threshold | DAG pipelines with exact ILP baseline |
| Kernel fusion as a placement option | Regression model to predict contention |
| Profiler, cost model, roofline | Jetson / integrated-memory platform |
| DP planner with p95 costs + online re-planning | Energy measurement via NVML |
| CUDA streams, overlap, CPU–GPU co-execution | Multi-GPU runs |
| Contention test, baselines, ablation | |
| Live demo with placement overlay | |

Start optional items only after the core experiments run end to end.

## 6. Implementation steps

Implement the core path in dependency order. Each step should leave the project runnable and produce an artifact that the
next step can use.

1. **Set up the project and experiment contract.** Create the initial installable package and test/config structure
   following Section 10, define a common image/stage
   input-output contract, configuration format, and CSV schema. Add a small deterministic test image and record hardware,
   software versions, and run configuration with every result.
   **Done when:** a CPU-only smoke run processes one frame through all four stages and saves reproducible metadata.
2. **Complete and validate reference stages.** Extend correctness tests for the CPU Resize, Denoise, Edge, and Threshold
   implementations, then add optional CuPy implementations behind the same operation names. Check output shape, dtype,
   and numerical agreement on deterministic inputs when a supported NVIDIA GPU is available.
   **Done when:** CPU reference stages pass correctness tests independently and as a pipeline; CuPy parity is verified
   on a CUDA-capable test system.
3. **Build the profiler and baseline measurements.** Measure CPU stage costs with warm-up and repeated runs; extend
   profiling to CuPy/GPU, transfer, and launch/synchronization costs when GPU support is available. Save raw samples and
   summaries rather than only aggregate values.
   **Done when:** profiler output can be loaded to recreate per-stage cost tables and reports median, IQR, and p95.
4. **Implement custom CUDA kernels.** Start with naive Numba CUDA kernels for blur, Sobel, and histogram/threshold;
   validate against the CPU reference. Then add the planned tiled blur, shared-memory Sobel, and shared-atomic histogram
   variants. Use Numba's simulator for CPU-only correctness checks, then confirm CUDA compilation, correctness, and
   comparable timings on an NVIDIA GPU; simulator timings are not performance evidence.
   **Done when:** every kernel passes reference checks and naive/optimized timings are measured on real CUDA hardware.
5. **Add the cost model and placement planner.** Convert backend-labeled profiler samples to per-stage p95 costs and
   provide explicit directional transfer costs when both CPU and GPU measurements are present. Implement the
   linear-pipeline dynamic program for CPU/GPU choices; `fusion-plan` writes the selected placements and predicted cost.
   Add the fused option when its measured cost is available. Compare planner output with exhaustive enumeration on
   small test cases.
   **Done when:** planner choices and predicted costs match the brute-force optimum for test inputs.
6. **Implement fusion as a separately validated option.** Fuse Denoise + Edge first, keep the blurred intermediate in
   shared memory, and test its output against the unfused reference. Measure both paths on real CUDA hardware before
   exposing the fused cost to the planner; simulator tests establish correctness only.
   **Done when:** fusion passes reference checks and its measured cost can be selected by the planner.
7. **Build the runtime execution path.** Execute one frame according to its placement plan and record stage and transfer
   timings, then add pinned buffers and CUDA-stream transfer/compute overlap. Add CPU-GPU co-execution across different
   frames only after single-frame execution is reliable.
   **Done when:** planned runtime output matches the reference and overlap/co-execution can be enabled or disabled for
   comparison.
8. **Add online adaptation and baselines.** At frame boundaries, track a rolling window of 30 samples, update EWMA
   (alpha 0.2) and rolling p95 estimates, and trigger replanning when EWMA drift exceeds 20%. Implement all-CPU,
   all-GPU, fixed-threshold, HEFT-style, and mean-cost comparisons through `fusion-baseline`.
   **Done when:** controlled cost drift triggers replanning and every baseline uses the same inputs and measurements.
9. **Run the evaluation, then finish the demo and paper.** Freeze the core implementation before running the planned
   kernel, fusion, crossover, contention, overlap, and ablation experiments. Save raw data and hardware logs; generate
   plots from scripts. Build the live overlay against the stable runtime API and write claims from measured results.
   **Done when:** all core experiments are reproducible, the demo reports placement and latency, and paper figures trace
   back to saved raw results.

**Implementation gate:** do not start an experiment that depends on a component until that component's correctness
checks pass. If the end-to-end milestone is at risk, defer optional scope before reducing experiment repetitions or
removing raw-result logging.

## 7. Work split

| Member | Owns | Paper sections |
| --- | --- | --- |
| Member 1 — GPU kernels | Numba CUDA kernels (naive + optimised), kernel fusion, roofline, kernel/fusion studies | Kernel design, roofline, kernel results |
| Member 2 — Scheduler | Profiler, cost model, DP planner, p95/EWMA re-planning, baselines | Problem formulation, algorithm, baselines |
| Member 3 — Runtime & evaluation | CUDA streams, overlap, co-execution, contention injection, pipelines, live demo, experiment scripts + plots | Experimental setup, evaluation, related work |

All three review each other's code weekly and share the final paper write-up.

## 8. Timeline and milestones

| Phase | Dates |
| --- | --- |
| Kernels and profiler | 24 Nov – 21 Dec 2026 |
| DP planner and streams | 14 Dec 2026 – 10 Jan 2027 |
| Fusion, co-execution, re-planning, baselines | 4 Jan – 31 Jan 2027 |
| **Milestone: full system working end to end** | **31 Jan 2027** |
| Experiments and ablations | 1 Feb – 28 Feb 2027 |
| Paper and live demo | 15 Feb – 21 Mar 2027 |
| **Milestone: submit to IEEE Access** | **31 Mar 2027** |

If the 31 January milestone slips, drop optional items first, never experiments.

### Checklist

**Kernels and profiler (Member 1 + 2)**
- [ ] CPU + CuPy versions of Resize, Denoise, Edge, Threshold
- [ ] Naive Numba CUDA kernels for blur, Sobel, histogram/threshold
- [ ] Optimised kernels: shared-memory tiling, coalescing, atomics
- [ ] Profiler: CPU, GPU kernel, H2D, D2H, launch/sync timings → CSV

**Planner and streams (Member 2 + 3)**
- [ ] Cost model from profiler CSVs
- [ ] DP planner (CPU / GPU) + unit tests against brute force
- [ ] Pinned memory + CUDA-stream overlap

**Fusion and adaptation (all)**
- [ ] Fused Denoise + Edge kernel; add "Fused" option to the DP
- [ ] Sliding-window p95 + EWMA cost updates, drift-triggered re-planning
- [ ] CPU–GPU co-execution across frames
- [ ] Baselines: all-CPU, all-GPU, threshold, HEFT-style, mean-based
- [ ] Roofline plots for T4 and P100

**Experiments (Member 3 leads)**
- [ ] Three pipelines on public videos/datasets
- [ ] Crossover sweep, kernel study, fusion study
- [ ] Contention test with background GPU load
- [ ] Overlap/co-execution study, ablation

**Paper and demo**
- [ ] Live demo with placement + latency overlay
- [ ] IEEE Access paper draft (Overleaf), internal review, proofread
- [ ] Public GitHub repo with scripts and raw results

## 9. Tech stack

| Area | Tools |
| --- | --- |
| Language | Python 3 |
| CPU image processing | OpenCV, NumPy |
| GPU | CuPy (`cupyx.scipy.ndimage`), Numba CUDA (custom + fused kernels) |
| Transfers | Pinned memory, CUDA streams |
| Measurement | `time.perf_counter`, CUDA events, NVML (pynvml), nvidia-smi, Nsight Systems/Compute |
| Platforms | Kaggle (T4, P100), Google Colab (T4) |
| Analysis | Pandas, Matplotlib |
| Demo | OpenCV video capture + overlay |
| Paper | IEEE Access LaTeX template (Overleaf) |

The CPU pipeline and its smoke tests do not require CUDA or an NVIDIA GPU. CUDA is needed only for the planned Numba
CUDA experiments and requires an NVIDIA GPU; the CPU vendor (AMD or Intel) does not determine CUDA availability.
Supporting an AMD GPU would require a compatible non-CUDA backend and is outside the current core scope.

## 10. Suggested repo layout

```
.
├── PLAN.md
├── pyproject.toml
├── configs/            # JSON run configurations
├── src/
│   └── cpu_gpu_kernel_fusion/
│       ├── stages/     # CPU, CuPy and Numba implementations per stage
│       ├── kernels/    # naive, optimised and fused Numba CUDA kernels
│       ├── profiler/   # timing harness, CSV output
│       ├── planner/    # cost model, DP planner, baselines
│       ├── runtime/    # streams, co-execution, re-planning loop
│       └── demo/       # live video demo with overlay
├── experiments/        # one script per experiment, resumable
├── results/            # raw CSVs + hardware logs (never edited by hand)
├── plots/              # figure scripts and generated figures
├── tests/
└── paper/             # LaTeX source (or link to Overleaf)
```

## 11. Team rules

- Do not use OpenCV's CUDA module (not in pip builds; building from source wastes days).
- One GitHub repo for all code, scripts and raw results; make it public at submission.
- Log every experiment: hardware, settings, commit hash, raw timings (CSV).
- Each member uses their own Colab and Kaggle accounts to spread GPU quota.
- Scripts must be resumable and save results after every configuration (cloud sessions disconnect).
