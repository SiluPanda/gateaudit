# Deep Research Blueprint: Paper Topics in Context Engineering & Inference Optimization (Late 2026)

As of late 2026, **Context Engineering for AI Agents** and **LLM Inference Optimization** have undergone a major structural convergence. Extending raw context windows to millions of tokens did not solve long-horizon autonomy; instead, it exposed **context rot** (attention dilution and rival-value interference) on the modeling side and **dual memory/prefill walls** (KV-cache capacity bloat and prefix-cache invalidation) on the systems side.

> [!IMPORTANT]
> **The Highest-Leverage Insights from 2025–2026 Literature:**
> 1. **Context Engineering has moved from static prompts to active runtimes:** Frontier works treat context either as an *evolving playbook* (ACE), an *executable REPL environment* (RLMs, Scroll), or an *intrinsically model-editable file* (Context Language Models).
> 2. **Naive context editing breaks inference efficiency:** Every time an agent summarizes, prunes, or edits middle-context tokens, exact-match `RadixAttention` prefix caching invalidates downstream KV states—dropping cache hit rates from ~99% to ~10%.
> 3. **The Intersection ("Agentic Inference") is the highest-alpha paper territory:** Co-designing *what* an agent keeps in working memory with *how* the serving engine caches, patches, compresses, and speculates over KV states and tool calls bridges NeurIPS/ICML and MLSys/OSDI communities.

```mermaid
flowchart TD
    Root["2026–2027 Research Landscape"] --> TrackA["Track A: AI Agents & Context Engineering"]
    Root --> TrackC["Track C: The Intersection (Agentic Inference Co-Design)"]
    Root --> TrackB["Track B: Core LLM Inference Optimization"]

    TrackA --> A1["A1: Constraint-Safe Compaction & Triage"]
    TrackA --> A2["A2: Programmatic vs. Intrinsic Context Hybridization"]
    TrackA --> A3["A3: Attention-Guided Context Rot Prevention"]
    TrackA --> A4["A4: Meta-Learned Multi-Agent Context Isolation"]

    TrackC --> C1["C1: KV-Cache-Preserving Context Editing & Compaction"]
    TrackC --> C2["C2: Speculative Tool + Token Co-Scheduling"]
    TrackC --> C3["C3: Action-Causal KV Compression for Hybrid/MoE"]
    TrackC --> C4["C4: Verifiable & Safe Latent/KV Multi-Agent Channels"]

    TrackB --> B1["B1: Hybrid Linear + MLA Attention Serving"]
    TrackB --> B2["B2: Microscaling FP4 (NVFP4/MXFP4) KV & MoE"]
    TrackB --> B3["B3: Block-Diffusion Drafters for Constrained Decoding"]
    TrackB --> B4["B4: Staleness-Aware Async Agentic RL Rollout Engines"]
```

---

## Track C: The Intersection — Agentic Inference & Context-System Co-Design

If you are interested in **both** context engineering and inference optimization, **start here**. Most agent researchers ignore GPU KV-cache physics, and most systems researchers treat prompts as immutable token streams. Bridging this gap yields strong papers for **MLSys, OSDI/SOSP, ICML, ICLR, and NeurIPS**.

### Topic C1: Cache-Aware Context Compaction & Surgical KV Patching
* **Working Title:** *Compact Without Re-Prefill: Co-Designing Agentic Context Compaction with Surgical KV-Cache Recovery*
* **2026 State of the Art:**
  * *Context Language Models (CLMs)* (`arXiv:2609.37725`, Shao et al., Sep 2026) let models edit context files directly and introduce *Suffix Cache Reuse* via RoPE re-rotation.
  * *PatchKV* (Yang et al., NeurIPS 2026) repairs sparse "dirty" KV blocks when interior spans change, while *"Models Take Notes at Prefill"* (Jun 2026) shows append-only errata can update facts without invalidating prefix caches.
* **The Open Gap:** Current agent harnesses (coding agents, deep-research loops) still trigger bulk LLM summarization when hitting token thresholds, destroying prefix caches AND suffering high compaction latency (*SpecCompact*, Nov 2026). Meanwhile, *Suffix Cache Reuse* and *PatchKV* assume arbitrary edits rather than co-optimizing the **agent's compaction policy itself** to make edits *KV-block-aligned* and *minimally drift-inducing*.
* **Proposed Novelty:** Design a **KV-Block-Aligned Context Manager** (trained via RL or bi-level optimization) where context segments are allocated into modular, page-aligned KV slots. When compacting tool outputs, the policy trades off *token reduction*, *downstream task fidelity*, and *KV recomputation drift*—appending delta errata when drift is high and performing in-place RoPE-realigned block eviction when cross-attention coupling is low.
* **Evaluation:**
  * *Benchmarks:* `SWE-bench Verified`, `Terminal-Bench 2.1`, `LOCA-bench` (`arXiv:2602.07962`), `BrowseComp-Plus`.
  * *Baselines:* Standard SGLang/vLLM RadixAttention + LLM summarization, `CliffCompaction`, `PatchKV`, zero-shot `CLMs`.
  * *Metrics:* Task resolution rate, p50/p99 Time-to-First-Token (TTFT), prefill FLOPs saved, prefix/suffix cache hit rate.
* **Compute & Venues:** Medium (2–4 GPUs running custom SGLang/vLLM kernels) | **MLSys, ICML, NeurIPS, OSDI**.

---

### Topic C2: Joint Token-and-Tool Speculative Execution under Concurrency
* **Working Title:** *Speculating Across the Boundary: Joint Token-Level and Out-of-Order Tool Speculation for Multi-Tenant Agent Serving*
* **2026 State of the Art:**
  * *PASTE* (Sui et al., Mar 2026) predicts upcoming tool invocations from control/data-flow patterns while the LLM is still decoding.
  * *TomasuLLM* (Yu et al., Sep 2026) applies Tomasulo's out-of-order CPU execution algorithm to run long coding/terminal tools in copy-on-write sandboxes ahead of trajectory commit.
  * *Speculate with Memory* (Jul 2026) uses episodic transition memory to boost action prediction hit rates.
* **The Open Gap:** Existing speculative tool systems treat the LLM engine as a black box and ignore **context pollution and memory contention**. When multiple concurrent agents speculate over branching tool calls (web searches, compiler runs, DB queries), pre-prefilling speculative tool returns into GPU HBM causes catastrophic KV-cache thrashing and OOM cascades (*WAIT*, `arXiv:2606.07923`) if mispredicted!
* **Proposed Novelty:** Formulate **Risk-Calibrated Speculative Agent Serving**: unify draft-model speculative decoding with sandboxed tool pre-execution AND speculative KV prefill staging in host DRAM (`LMCache`). Introduce an expected-utility scheduler that budgets GPU prefill vs. CPU sandbox compute based on model token-entropy/confidence over tool arguments and real-time cluster KV pressure.
* **Evaluation:**
  * *Benchmarks:* `SWE-bench Verified`, `Terminal-Bench 2.1`, `AppWorld`, multi-hop search (`BrowseComp`).
  * *Baselines:* Serial vLLM/SGLang, `PASTE`, `TomasuLLM`, `SPAgent`.
  * *Metrics:* End-to-end wall-clock latency, wasted sandbox CPU/API calls, cluster goodput (tasks/sec under SLO) at high concurrency.
* **Compute & Venues:** Medium (4–8 GPUs + container pool) | **OSDI, SOSP, MLSys, EuroSys**.

---

### Topic C3: Action-Causal KV Compression for Reasoning & Hybrid-Attention Agents
* **Working Title:** *Beyond Fluency Eviction: Action-Causal Memory Compression for Long-Horizon Reasoning Agents*
* **2026 State of the Art:**
  * *ActKV* (`arXiv:2609.31395`, Sep 2026) shows that generic KV eviction (SnapKV, H2O) fails on agents because it preserves conversational fluency rather than *action-critical* tokens; ActKV retains 98.5% accuracy at ~26% KV memory.
  * *SideQuest* (NVIDIA, Feb 2026) uses a parallel reasoning thread to prune retrieved web/tool noise in Large Reasoning Models (LRMs).
* **The Open Gap:** In reasoning agents (LRMs with long internal thinking traces + verbose MCP tool payloads), two distinct bloat sources interact: *ephemeral reasoning scratchpads* and *structured tool outputs* (`DTOC`, `arXiv:2609.26121`). Furthermore, frontier 2026 open models increasingly use **Multi-head Latent Attention (MLA)** or **Hybrid Linear/Softmax Attention** (*SelectKV / HyLaMAS*), where standard per-head KV eviction breaks or recurrent linear states silently overwrite exact tool IDs/hashes.
* **Proposed Novelty:** Develop a **Dual-Channel Agentic Memory Compressor** for MLA and Hybrid-Attention reasoning models: (1) automatically fold completed internal chain-of-thought traces into compressed latent anchors once an action is emitted, and (2) apply causal saliency attribution from action-token logits to selectively pin exact-match identifiers (file paths, UUIDs, safety constraints) in full-attention KV pages while routing bulk observations through recurrent/low-bit tiers.
* **Evaluation:**
  * *Benchmarks:* `LOCA-bench`, `LongMemEval`, `GAIA`, `LiveCodeBench` / `SWE-bench`.
  * *Baselines:* `ActKV`, `SnapKV`, `DTOC`, full-context MLA/Hybrid models.
* **Compute & Venues:** Low–Medium (1–4 GPUs, open-weight 7B–70B/MoE models) | **ICLR, ICML, NeurIPS, EMNLP**.

---

### Topic C4: Causally Verified & Tamper-Proof Latent/KV Multi-Agent Communication
* **Working Title:** *Trustworthy Latent Swarms: Auditable, Prefix-Aligned KV Communication Across Specialized Agents*
* **2026 State of the Art:**
  * *LatentMAS* (ICML Spotlight), *CacheFuse* (2026), *KVCOMM* (NeurIPS), and *LRAgent* (ICML) bypass slow text serialization between agents by transmitting hidden states or KV caches directly—slashing TTFT and token budgets.
  * However, two late-2026 critiques—*"Do Latent Channels Actually Communicate?"* and *"When Latent Agents Lie"*—revealed that (a) many latent channels leak superficial artifacts rather than structured plans, and (b) a compromised or miscalibrated subagent can perturb KV magnitudes to hijack coordinator decisions while emitting benign visible text!
* **The Open Gap:** There is currently **no unified protocol** that achieves the 3–5× latency speedup of KV/latent handoffs *while* guaranteeing **semantic auditability, prompt-injection isolation, and cross-context positional stability**.
* **Proposed Novelty:** Introduce **Sparse Bottleneck KV Handoffs (SB-KV)**: instead of passing raw, opaque full-layer KV tensors between subagents, compress subagent trajectories into a small set of *interpretable, discrete-anchored latent summary slots* (combining `$C^2KV$` position-agnostic manifolds with a lightweight text-projection decoder for zero-cost runtime auditing and norm-bounded safety clipping).
* **Evaluation:**
  * *Benchmarks:* Multi-agent reasoning (`MATH`, `GPQA`, `HumanEval`/`SWE-bench` swarms) + adversarial subagent injection benchmarks (`AgentDojo`).
  * *Baselines:* Text-only MAS, `LatentMAS`, `CacheFuse`, `KVCOMM`.
* **Compute & Venues:** Low–Medium (1–4 GPUs) | **ICML, NeurIPS, ICLR, IEEE S&P / USENIX Security**.

---

## Track A: Pure AI Agents & Context Engineering

Ideal if your strength is **agent architectures, ML/NLP algorithms, RL/post-training, or formal foundations**—many of these require minimal GPU infrastructure (or can combine open-weight 8B–32B models with frontier APIs).

### Topic A1: Solving the "Compaction Cliff" with Verifiable Invariant Preservation
* **Working Title:** *Crossing the Compaction Cliff: Formal Invariant-Preserving Context Compaction for Long-Running Agents*
* **2026 State of the Art:**
  * *The Compaction Cliff* (Zerhoudi et al., Aug 2026) demonstrated that production coding/enterprise agents lose up to 80%+ of exact safety rules and user constraints after 3–5 rounds of context summarization.
  * *Context Compaction Theory* (`arXiv:2608.01326`, Tirmazi et al., Aug 2026) formalized compaction via one-way communication complexity.
* **The Open Gap:** Heuristic "Knowledge Triage" requires brittle hand-crafted schemas. Agents lack a principled mechanism to distinguish **non-negotiable invariants** (security policies, API schemas, negative constraints from past failures) from **compressible episodic state** (search dead-ends, intermediate diffs).
* **Proposed Novelty:** Frame context compaction as **Constrained Rate-Distortion Optimization**: extract explicit lightweight logical/executable predicates (invariants) from system/user instructions and failed tool calls, pin them in a non-compressible *Invariant Register*, and verify every compacted state update against this register via fast symbolic/entailment checks before discarding raw turns.
* **Evaluation:** `LOCA-bench`, `MemoryAgentBench` (`arXiv:2507.05257`, conflict resolution & selective forgetting splits), `AgentDojo` / long-horizon safety drift suites, `Terminal-Bench`.
* **Compute & Venues:** Low (API + 1 GPU for local verifier/open-weight ablations) | **ACL, EMNLP, COLM, NeurIPS, ICLR**.

---

### Topic A2: Hybridizing Programmatic Environments (`Scroll` / `RLMs`) with Self-Evolving Playbooks (`ACE`)
* **Working Title:** *Code for State, Playbooks for Strategy: Unifying Programmatic Context Environments and Self-Evolving Agent Memory*
* **2026 State of the Art:**
  * *Recursive Language Models (RLMs)* (`arXiv:2512.24601`, Zhang & Khattab et al.) and *Scroll / Context as an Environment* (Lin et al., Aug 2026) bind verbose tool outputs to typed Python variables in a stateful REPL kernel instead of dumping raw JSON/logs into the prompt.
  * *Agentic Context Engineering (ACE)* (`arXiv:2510.04618`, Zhang et al.) evolves structured natural-language strategy playbooks across episodes via Generation-Reflection-Curation.
* **The Open Gap:** Programmatic context (`Scroll`/`RLMs`) excels at **within-episode lossless state querying** (preventing context rot from huge API/DOM payloads) but starts from scratch every session and struggles with fuzzy semantic heuristics. Conversely, `ACE` playbooks capture **cross-episode procedural wisdom** but bloat the prompt with text rules and still suffer intra-episode tool-output overflow (`Less Context, Better Agents`, `arXiv:2606.10209`).
* **Proposed Novelty:** Co-evolve **Executable Context Libraries**: instead of accumulating verbose text bullets in a playbook, the agent synthesizes, tests, and curates *reusable Python context-lens functions* (parsers, filters, state-summarizers, schema validators) across episodes inside a persistent REPL workspace—compressing both raw data *and* procedural strategy into compact, composable code.
* **Evaluation:** `AppWorld`, `BrowseComp-Plus`, `SWE-bench`, `LOCA-bench`.
* **Compute & Venues:** Low (API or 1–2 GPUs) | **ICLR, NeurIPS, ICML, COLM**.

---

### Topic A3: Online Attention-Diagnostic Intervention Against Context Rot
* **Working Title:** *Detecting Context Rot Before Action Failure: Real-Time Attention-Entropy Diagnostics and Targeted Context Defragmentation*
* **2026 State of the Art:**
  * *Length Is Cheap, Context Rot Is Not* (`arXiv:2611.04169`, Nov 2026) proved that agent degradation over long trajectories is not caused merely by token count, but specifically by **attention dilution and rival-value competition** (e.g., stale file contents, superseded variable values, old error traces competing with current state).
  * *Context Rot in AI-Assisted Software Development* (`arXiv:2606.09090`) and *Classifier Context Rot* (`arXiv:2605.12366`) document severe reliability collapse when stale state persists.
* **The Open Gap:** Existing context managers trigger compaction blindly based on **token count thresholds** (e.g., at 80% of 128k tokens), even when context rot frequently strikes at just 15k–30k tokens if rival/contradictory states accumulate!
* **Proposed Novelty:** Build a zero-extra-LLM-call **Attention-Interference Monitor** (inspired by `ReCAP` persistent context graphs) that tracks cross-turn attention dispersion and rival-span competition on key entity/state tokens during standard prefill/decode. When rival-state interference spikes above a calibrated threshold, trigger targeted **Causal State Supersession**—archiving superseded file reads/tool outputs and linking only the latest authoritative version.
* **Evaluation:** `LOCA-bench`, `MemoryAgentBench` (conflict resolution), `SWE-bench` multi-edit trajectories.
* **Compute & Venues:** Low–Medium (1–2 GPUs to inspect open-model attention heads) | **ICML, NeurIPS, ACL, COLM**.

---

### Topic A4: Dynamic Tool/Skill Context Routing at Enterprise MCP Scale
* **Working Title:** *Sub-Linear Tool Contexts: Learning Budget-Aware Schema & Skill Loading for 10,000-Tool Agents*
* **2026 State of the Art:**
  * Enterprise deployments connecting dozens of MCP servers easily expose 500–5,000+ tool schemas and domain skill files (`Context Engineering for AI Agents in OSS`, `arXiv:2510.21413`), consuming 50k+ tokens before the user even speaks.
  * *Meta Context Engineering* (ICML 2026) and dynamic tool-search harnesses attempt lazy loading, while *DTOC* (`arXiv:2609.26121`) compresses verbose tool outputs via reversible placeholders.
* **The Open Gap:** Naive top-$k$ embedding retrieval over tool descriptions misses **multi-step compositional dependencies** (Tool A's output schema requires Tool B's parser) and causes severe **prefix-cache thrashing** if the injected tool schemas reorder every turn.
* **Proposed Novelty:** Learn a **Graph-Structured, Prefix-Stable Context Router** over tool schemas, `SKILL.md` modules, and reversible output placeholders: mount an append-only tiered working set of tool/skill bundles predicted over a multi-step lookahead horizon, evicting cold schemas only at coarse epoch boundaries.
* **Evaluation:** Large-scale MCP / `ToolBench` / `AppWorld` / `BFCL` (Berkeley Function Calling Leaderboard) multi-turn benchmarks.
* **Compute & Venues:** Low (1–2 GPUs) | **EMNLP, ACL, KDD, WebConf, NeurIPS**.

---

## Track B: Core LLM Inference Optimization

Ideal if your strength is **GPU kernels (Triton/CUDA/TileLang), computer architecture, distributed systems, numerical quantization, or stochastic scheduling** targeting **MLSys, OSDI, SOSP, ASPLOS, ISCA, ICML, or ICLR**.

### Topic B1: Disaggregated & Heterogeneous Serving for Hybrid Linear-Softmax + MLA Models
* **Working Title:** *Serving Hybrid State: Memory Management and Prefill-Decode Disaggregation for Linear-Attention and MLA Mixtures-of-Experts*
* **2026 State of the Art:**
  * Frontier 2026 architectures blend **Multi-head Latent Attention (MLA)**, **Linear Attention / Gated DeltaNet recurrent states**, and **fine-grained MoE** (`MoE-MLA-RoPE`, *Ring-Linear*, *InplaceKVCache* `arXiv:2609`, *AdaOffload* `arXiv:2611`).
* **The Open Gap:** PagedAttention, `LMCache` (`arXiv:2510.09665`), and Prefill-Decode (PD) disaggregation were built for homogeneous GQA KV tensors! In hybrid models, *linear layers* maintain fixed-size recurrent state matrices (which cannot be arbitrarily sliced or prefix-cached at arbitrary token offsets without checkpoint snapshots), while *sparse full-attention/MLA layers* grow linearly with sequence length.
* **Proposed Novelty:** Design a **Unified Hybrid State Manager & PD-Transfer Scheduler** that co-manages periodic recurrent-state checkpoints alongside paged MLA latent caches—optimizing checkpoint intervals mathematically to maximize prefix reuse while overlapping heterogeneous state transfers across NVLink/RDMA during PD disaggregation.
* **Evaluation:** Throughput, TTFT/TPOT SLO attainment, and memory efficiency on hybrid open models (Qwen3-Next / hybrid-linear / DeepSeek-MLA style architectures) in vLLM/SGLang.
* **Compute & Venues:** Medium–High (4–8 GPUs, multi-node RDMA optional) | **OSDI, SOSP, MLSys, ASPLOS**.

---

### Topic B2: Accuracy-Preserving Microscaling FP4 (`NVFP4` / `MXFP4`) for Long-Context KV Caches & Dynamic MoE
* **Working Title:** *Calibration-Free Online Microscaling FP4 for Dynamic KV Caches and Fine-Grained MoE Routing*
* **2026 State of the Art:**
  * *MR-GPTQ* (`arXiv:2509.23202`, ICLR 2026) and *FOCUS* (2026) showed that hardware-native 4-bit microscaling formats (`NVFP4` group-size 16; `MXFP4` power-of-two `E8M0` scales) suffer severe quantization error under naive PTQ, solving static weight/activation quantization via block-wise Hadamard rotations.
* **The Open Gap:** Long-context **reasoning traces** and **fine-grained MoE router logits / dynamic KV caches** exhibit extreme token-wise and channel-wise transient outliers that shift *online* across 100k+ token reasoning loops—causing router expert-flip errors in MoE and silent reasoning collapse on `AIME` / `LiveCodeBench` under `MXFP4`/`NVFP4` KV quantization.
* **Proposed Novelty:** Co-design a **Fused Hadamard-RoPE Online KV Quantizer + Router-Sensitivity-Aware Mixed-Precision (`FP4`/`FP8`) Kernel** tailored for Blackwell/CDNA4 tensor cores, dynamically promoting<5% high-saliency attention sinks and router-critical tokens to `FP8` with zero memory fragmentation.
* **Evaluation:** Perplexity, `AIME`, `GPQA`, `SWE-bench`, `LOCA-bench`, plus kernel TFLOPS and end-to-end tokens/sec.
* **Compute & Venues:** Medium (1–4 Blackwell B200 / RTX 5090 GPUs, or emulated + kernel benchmarks) | **ICLR, ICML, NeurIPS, MLSys**.

---

### Topic B3: Block-Diffusion Speculative Drafters for Structured & Tool-Constrained Decoding
* **Working Title:** *Grammar-Guided Block Diffusion Drafting: Sub-Autoregressive Inference for Structured Agentic Generation*
* **2026 State of the Art:**
  * *DFlash* (ICML 2026) demonstrates that discrete **Diffusion LLMs (dLLMs)** act as remarkably fast parallel speculative drafters—predicting entire blocks of tokens in a single forward pass for an autoregressive target verifier.
  * Separately, *Constrained Decoding over Finite Automata for dLLMs* (Jul 2026) enforces JSON/SQL grammars on standalone diffusion models.
* **The Open Gap:** Agentic workloads spend huge fractions of decode steps emitting **highly structured, boilerplate-heavy syntax** (JSON tool calls, unified code diffs, SQL/Python ASTs). Yet standard autoregressive draft models still step sequentially through predictable syntax tokens, while unconstrained block-diffusion drafters suffer frequent draft rejections at strict schema boundaries!
* **Proposed Novelty:** Combine **PDA/FSM Grammar Masking directly inside a lightweight Block-Diffusion Drafter** coupled with lossless parallel verification on a frontier AR model—auto-filling deterministic syntactic skeletons (`{"tool_name": ...}`) in $O(1)$ draft steps while concentrating draft denoising capacity purely on high-entropy semantic arguments.
* **Evaluation:** Acceptance length ($\tau$), end-to-end wall-clock speedup on `BFCL`, `Spider` SQL, `SWE-bench` patch diffs, and structured JSON benchmarks (`JSONSchemaBench`).
* **Compute & Venues:** Low–Medium (1–4 GPUs) | **ICML, ICLR, NeurIPS, ACL**.

---

### Topic B4: Staleness-Aware Elastic Inference Engines for Asynchronous Agentic RL Rollouts
* **Working Title:** *Zero-Bubble Agentic Rollouts: Prefix-Shared Elastic Serving for Asynchronous Multi-Turn Reinforcement Learning*
* **2026 State of the Art:**
  * Post-training agents via multi-turn RL (on coding, browsing, terminal tasks) spends **80–90% of wall-clock cluster time in inference rollouts** waiting on heavy-tailed straggler trajectories (*SAO*, *A-3PO*, *GAC*, 2026).
* **The Open Gap:** Standard serving engines optimize for steady user traffic, whereas agentic RL rollouts feature (1) massive branching from shared prompt prefixes (GRPO/tree rollouts), (2) extreme idle GPU bubbles while waiting on slow Docker/compiler environments, and (3) mid-episode **live weight updates** from the trainer that normally flush or invalidate the inference engine's KV cache!
* **Proposed Novelty:** Build a **Weight-Delta-Tolerant Rollout Serving Engine**: dynamically time-multiplex GPU SMs between prefill/decode of active branches and critic/reward scoring during environment I/O stalls, and evaluate **Bounded-Drift KV Reuse Across Policy Updates** (reusing prefill KV caches across 1–$k$ small proximal gradient steps with importance-sampling/PatchKV correction rather than flushing HBM every step).
* **Evaluation:** End-to-end RL convergence wall-clock time, GPU utilization (MFU), off-policy KL stability on `veRL`/open-RL pipelines over math + `Terminal-Bench` / coding environments.
* **Compute & Venues:** High (8+ GPUs) | **MLSys, OSDI, ICML, NeurIPS**.

---

## Comparison Matrix: Choosing Your Best Fit

| Topic ID | Focus Area | Compute Needed | Primary Skillset | Crowdedness Risk | Top Target Venues |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C1** | KV-Preserving Context Compaction | Medium (2–4 GPUs) | Systems + Agent Algorithms | Low–Med (Very fresh!) | MLSys, ICML, NeurIPS |
| **C2** | Joint Token + Tool Speculation | Medium (4–8 GPUs) | Distributed Systems / Scheduling | Medium | OSDI, SOSP, MLSys |
| **C3** | Action-Causal KV for Reasoning/MLA | Low–Med (1–4 GPUs) | ML Modeling + Attention Analysis | Low | ICLR, ICML, NeurIPS |
| **C4** | Auditable Latent/KV Swarms | Low–Med (1–4 GPUs) | Multi-Agent ML + Security | Low | ICML, NeurIPS, Security |
| **A1** | Invariant-Safe Compaction Cliff | **Low** (API + 1 GPU) | Formal/NLP + Agent Scaffolds | Low | ACL, COLM, ICLR, NeurIPS |
| **A2** | Programmatic REPL + Playbooks | **Low** (API + 1 GPU) | Agent Design + Code Synthesis | Medium | ICLR, NeurIPS, COLM |
| **A3** | Attention Diagnostics for Context Rot | Low–Med (1–2 GPUs) | Mechanistic/Attention + Agents | **Very Low** | ICML, NeurIPS, ACL |
| **A4** | Enterprise 10k-Tool Context Routing | **Low** (1–2 GPUs) | Graph Retrieval + Caching | Medium | EMNLP, KDD, NeurIPS |
| **B1** | Hybrid Linear + MLA Disaggregation | Med–High (4–8 GPUs) | Systems / vLLM / SGLang | Low | OSDI, SOSP, MLSys |
| **B2** | Online `NVFP4`/`MXFP4` KV & MoE | Medium (1–4 GPUs) | CUDA/Triton Kernels + Quantization | Medium | ICLR, ICML, MLSys |
| **B3** | Grammar Block-Diffusion Drafters | Low–Med (1–4 GPUs) | Speculative Decoding + Grammars | **Very Low** | ICML, ICLR, NeurIPS |
| **B4** | Async Agentic RL Rollout Serving | High (8+ GPUs) | RL Infrastructure + Serving | Medium | MLSys, OSDI, ICML |

---

## Essential 2025–2026 Anchor Papers & Benchmarks to Cite

### Must-Cite Papers by Subfield
* **Context Engineering & Compaction:**
  * *Agentic Context Engineering (ACE)* (`arXiv:2510.04618`) — Generation-Reflection-Curation playbooks.
  * *Recursive Language Models (RLMs)* (`arXiv:2512.24601`) — Programmatic self-querying over external REPL context.
  * *Context as an Environment / Scroll* (Aug 2026) — Typed Python namespace binding for lossless session state.
  * *Context Language Models (CLMs)* (`arXiv:2609.37725`) — Intrinsic file-based context editing + *Suffix Cache Reuse*.
  * *The Compaction Cliff* (Aug 2026) & *Context Compaction Theory* (`arXiv:2608.01326`) — Constraint loss & communication-complexity bounds.
  * *Length Is Cheap, Context Rot Is Not* (`arXiv:2611.04169`) — Attention dilution and rival-value competition as the root cause of context rot.
  * *DTOC* (`arXiv:2609.26121`) & *Less Context, Better Agents* (`arXiv:2606.10209`) — Reversible tool-output compression.
* **Agentic Serving, KV Management & Speculation:**
  * *Helium* (`arXiv:2603.16104`) — Database query-plan optimization for multi-call agent workflows.
  * *ActKV* (`arXiv:2609.31395`) — Action-guided causal KV eviction for agents.
  * *PatchKV* (NeurIPS 2026) & *"Models Take Notes at Prefill"* (Jun 2026) — Surgical KV cache editing without full re-prefill.
  * *PASTE* (Mar 2026) & *TomasuLLM* (Sep 2026) — Pattern-aware and out-of-order speculative tool execution.
  * *LatentMAS* (ICML), *CacheFuse* (2026), & *"When Latent Agents Lie"* (2026) — Latent/KV multi-agent communication and integrity audits.
  * *LMCache* (`arXiv:2510.09665`) & *WAIT* (`arXiv:2606.07923`) — Disaggregated KV storage fabrics & fluid online scheduling.
* **Core Hardware/Algorithmic Inference:**
  * *MR-GPTQ* (`arXiv:2509.23202`, ICLR 2026) — Micro-Rotated GPTQ for `NVFP4`/`MXFP4`.
  * *Sem-MoE* (Apr 2026) & *AdaOffload* (Nov 2026) — Semantic expert co-location & heterogeneous MoE offloading.
  * *DFlash* (ICML 2026) — Block-diffusion flash speculative decoding.

### Standard 2026 Evaluation Suite
* **Context Growth & Memory Fidelity:** `LOCA-bench` (`arXiv:2602.07962` — controllable context scaling), `MemoryAgentBench` (`arXiv:2507.05257`), `LongMemEval`.
* **Realistic Long-Horizon Agent Execution:** `Terminal-Bench 2.1`, `SWE-bench Verified`, `AppWorld`, `BrowseComp` / `BrowseComp-Plus` (`arXiv:2504.12516`).
* **Serving & Kernel Frameworks:** `SGLang`, `vLLM`, `LMCache`, `KernelBench`.
