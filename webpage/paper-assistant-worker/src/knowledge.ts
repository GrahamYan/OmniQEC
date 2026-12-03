export interface KnowledgeChunk {
  id: string;
  keywords: string[];
  text: string;
}

export const knowledgeChunks: KnowledgeChunk[] = [
  {
    id: "Abstract",
    keywords: [
      "abstract",
      "summary",
      "overview",
      "omniqec",
      "ai scientist",
      "paper",
      "key findings",
      "contribution",
    ],
    text:
      "OmniQEC is an AI scientist for discovering quantum error-correcting (QEC) codes suited to deployment on modern quantum processors. It treats QEC design as an iterative discovery process in which an orchestrator built on large language models (LLMs) coordinates code generation, code-level screening, syndrome-extraction synthesis and decoder-based circuit evaluation. A fast loop explores candidates with inexpensive code-level proxies, while a slow loop performs physically grounded circuit-level evaluation and feeds the evidence back into the search. Evaluated across four qLDPC construction families, three LLM backends and nine physical-qubit budgets, the discovered codes outperform the bivariate-bicycle (BB) [[72,12,6]] reference at N = 98 and the larger [[144,12,12]] reference at N = 260 in quantum memory and N = 220 in transversal-CNOT circuits.",
  },
  {
    id: "Motivation",
    keywords: [
      "motivation",
      "why",
      "code-centric",
      "proxy",
      "practical",
      "circuit-level",
      "problem",
      "previous approaches",
    ],
    text:
      "Many QEC code families exist, but only a small subset has reached quantum processors, and flexible hardware is expanding the qLDPC design space beyond purely expert-driven search. Earlier automated approaches, based on reinforcement learning, Bayesian optimization or LLM-guided program search, remain code-centric: they rank candidates by the algebraic parameters [[n,k,d]] (n data qubits, k logical qubits, distance d) or by cheap proxies derived from them. These quantities miss practical determinants of QEC performance such as hardware constraints, syndrome extraction and decoding, so a code that looks promising at the code level may deliver poor logical performance in practice. OmniQEC therefore directly optimizes the circuit-level logical error rate (LER), a standard metric of implementation-level QEC performance.",
  },
  {
    id: "Architecture",
    keywords: [
      "architecture",
      "workflow",
      "orchestrator",
      "pipeline",
      "system",
      "design objective",
      "agent",
      "iterations",
    ],
    text:
      "A user specifies a QEC design objective, such as the target code family, optimization criterion, physical-qubit budget N, connectivity, native gate set and available ancilla resources. An LLM-based orchestrator turns this into a structured discovery task and runs a self-evolving discovery process over T iterations, each containing a fast loop and a slow loop. It routes work between a code-search agent and scientific tools for code characterization, circuit synthesis and circuit evaluation, keeping a unified record of each candidate's program, code properties, compiled circuits and decoding results. The process stops when the objective is met, the iteration limit T is reached or the computational budget is exhausted. The output is a ranked package of reproducible construction programs, discovered codes, compiled circuits and decoding performance.",
  },
  {
    id: "Fast Loop",
    keywords: [
      "fast loop",
      "code-search agent",
      "screening",
      "construction program",
      "code characterization",
      "distance",
      "figure of merit",
      "kd^2/n",
      "fast",
    ],
    text:
      "In the fast loop, the code-search agent writes executable construction programs: a construction rule plus tunable parameters such as matrix size, polynomial support, sparsity pattern and random seed, so one program can yield a family of related codes. Code-characterization tools execute each program and check validity, including the CSS condition H_X H_Z^T = 0, at least one logical qubit, the qubit budget, the maximum check weight and a connected Tanner graph, and remove duplicates. They compute n, k and check weights and estimate the distance d_search by a randomized search for low-weight logical operators. Codes are scored by the figure of merit Φ_code = k d_search^2 / n. This takes seconds per candidate, and the most promising codes are promoted to the slow loop.",
  },
  {
    id: "Slow Loop",
    keywords: [
      "slow loop",
      "circuit synthesis",
      "syndrome extraction",
      "compile",
      "decoder",
      "stim",
      "detector error model",
      "hook error",
      "circuit evaluation",
      "slow",
    ],
    text:
      "In the slow loop, promoted codes are first deduplicated by comparing canonical forms of their coloured Tanner graphs. The circuit-synthesis module assigns one measurement ancilla to each check and compiles a syndrome-extraction circuit: edge colouring of the Tanner graph gives conflict-free parallel CNOT layers, and the layer order is refined by tracking ancilla-fault propagation to reduce hook errors. The circuit-evaluation module builds the task circuit (quantum memory or transversal CNOT), uses Stim to derive a detector error model and sample syndromes, and decodes them through a decoder-agnostic interface that integrates the Telescoping decoder, BP-OSD, BP-LSD, Relay-BP and beam search. This takes minutes to hours per code, so it is reserved for selected candidates, and the resulting LER ranking is fed back to the orchestrator.",
  },
  {
    id: "Feedback and Memory",
    keywords: [
      "feedback",
      "memory",
      "discovery memory",
      "self-evolving",
      "hypothesis",
      "review",
      "strategy",
      "history",
    ],
    text:
      "After each iteration, the same LLM writes a review of the plan, constructions, screening results and new circuit-level measurements; it is stored as an advisory record and never alters the measurements. The discovery memory is a set of linked records: programs, candidates, measurements, iterations, hypotheses and strategy statistics. Rather than the full history, the orchestrator sees a structured summary of recent outcomes, structural and measured archives, search guidance and a hypothesis list, and can retrieve older records through tool calls. Hypotheses linking code properties to LER are screened by bootstrap resampling on later measurements and labelled supported or refuted. Strategies that add codes to the leading measured archive gain recommendation weight, with a floor that keeps alternatives in play. Programs behind promising codes can be reused as parents.",
  },
  {
    id: "Code Families",
    keywords: [
      "code family",
      "families",
      "bivariate bicycle",
      "bb",
      "hypergraph product",
      "hgp",
      "lifted product",
      "lp",
      "abelian",
      "non-abelian",
    ],
    text:
      "OmniQEC searches four qLDPC construction families: generalized bivariate-bicycle (BB), hypergraph-product (HGP), Abelian lifted-product (LP) and non-Abelian LP codes. All fit a general LP framework in which a finite group and two seed matrices over its group algebra are expanded into binary CSS check matrices. BB codes use the group C_l × C_m with 1×1 seeds (two polynomials, here allowing mixed monomials x^i y^j); HGP is the trivial-group case; LP seeds have dimensions up to 3. The families overlap, so each code is labelled by the template that generated it. In quantum memory, BB constructions give 22 of the 27 champion codes and Abelian LP the other 5, all two-block codes with 1×1 seeds; no HGP or non-Abelian LP code reaches the frontier.",
  },
  {
    id: "LLM Backends",
    keywords: [
      "llm",
      "backend",
      "model",
      "claude",
      "gpt",
      "deepseek",
      "opus",
      "reasoning effort",
      "language model",
    ],
    text:
      "Three LLM backends are used through their APIs: Claude Opus 5 (claude-opus-5), GPT-5.6 Sol (gpt-5.6-sol) and DeepSeek-V4-Pro (deepseek-v4-pro-20260423), giving 54 independent discovery runs. Within a run, the same backend serves as orchestrator and code-search agent through separate prompts and also writes the iteration reviews. The default reasoning settings were high effort for Claude, medium for GPT and high for DeepSeek; Claude's transversal-CNOT searches used medium effort. Temperatures were 1.0 for Claude and GPT and 0.45 for DeepSeek. Only the orchestrator and code-search agent use LLMs; code characterization, circuit synthesis and circuit evaluation invoke predefined tools. Newer backends can be integrated through the same API-based interface.",
  },
  {
    id: "Search Settings",
    keywords: [
      "settings",
      "hyperparameters",
      "qubit budget",
      "budgets",
      "programs",
      "seeds",
      "constraints",
      "configuration",
      "search budget",
    ],
    text:
      "The physical-qubit budgets are N = 60, 98, 144, 180, 220, 260, 288, 320 and 360. Each code block must satisfy n + m_X + m_Z ≤ N, counting data qubits and one ancilla per measured X- or Z-check row; searches also require valid CSS codes, at least one logical qubit, a connected Tanner graph and maximum check weight w_max ≤ 8. Every run has T = 30 iterations. Each iteration requests 96 construction programs (four batches of 24), each executed with 40 random seeds, giving up to 3,840 realizations per iteration and 115,200 per run. Five manually written seed programs initialize the first iteration. The slow loop evaluates six candidates per iteration for quantum memory and seven for transversal CNOT.",
  },
  {
    id: "Evaluation Protocol",
    keywords: [
      "logical error rate",
      "ler",
      "p_ler",
      "metric",
      "noise model",
      "depolarizing",
      "telescoping",
      "shots",
      "rounds",
      "p=0.005",
    ],
    text:
      "All circuit-level evaluations use R = 12 rounds of syndrome extraction with separate Z- and X-basis experiments, under uniform circuit-level depolarizing noise with physical error rate p = 0.005 on measurements, resets and preparation, idling during measurement or reset, and two-qubit gates. Decoding uses the three CPU substages of Stage 3 of the Telescoping decoder. The reported metric p_LER is the LER per round per logical qubit, p_LER = 1 − [(1 − P_X)(1 − P_Z)]^(1/(KR)), with basis failure rates P_X and P_Z, K = k for memory and K = 2k for CNOT circuits. Search-stage sampling stops at 30 block failures per basis or 25,000 shots; the five leading distinct codes of each run then receive additional sampling, and pooled counts decide the champion.",
  },
  {
    id: "Quantum Memory Results",
    keywords: [
      "results",
      "quantum memory",
      "memory",
      "frontier",
      "figure 2",
      "fig. 2",
      "[[72,12,6]]",
      "[[144,12,12]]",
      "outperform",
      "scaling",
    ],
    text:
      "In quantum memory (Fig. 2), one code block is preserved under repeated syndrome-extraction rounds and then read out. For all three LLM backends, the best discovered codes form a clear resource-performance frontier, with p_LER decreasing approximately exponentially as the budget N grows, and all three surpass the BB [[72,12,6]] reference, which needs N = 144. The discovered codes already outperform the BB [[72,12,6]] reference at N = 98, a scale within reach of current reconfigurable processors such as Helios. They outperform the larger BB [[144,12,12]] reference, which needs N = 288, at N = 260. The choice of backend influences the outcome, with an effect that varies with N. A non-LLM Bayesian-optimization baseline is competitive at several smaller budgets, but all three backends find lower-LER codes at N = 288, 320 and 360.",
  },
  {
    id: "Proxy Mismatch",
    keywords: [
      "proxy",
      "figure of merit",
      "kd^2/n",
      "mismatch",
      "rank reversal",
      "code-level",
      "structural score",
      "phi",
    ],
    text:
      "The fast-loop proxy Φ_code = k d^2 / n, widely used in earlier code-centric searches, scores the BB [[72,12,6]] and [[144,12,12]] references at 6 and 12. Yet, despite their lower proxy scores, many codes discovered at N ≥ 98 achieve lower circuit-level LER than the BB [[72,12,6]] reference. In the supplementary analysis, higher Φ_code is often associated with lower LER across budgets, but within a fixed budget the ordering by Φ_code frequently disagrees with the ordering by measured LER, and in many cases is reversed, in both tasks and for all three backends. Because Φ_code ignores stabilizer structure, syndrome-extraction circuits and decoding, the paper argues that LER should be a direct objective rather than relying on code-level proxies alone.",
  },
  {
    id: "Logical CNOT Results",
    keywords: [
      "cnot",
      "transversal cnot",
      "logical circuit",
      "logical operation",
      "two blocks",
      "figure 3",
      "fig. 3",
      "joint decoding",
      "fault-tolerant gate",
    ],
    text:
      "OmniQEC also searches for codes suited to logical circuits: two identical CSS code blocks with 11 layers of transversal CNOT gates interleaved between 12 rounds of syndrome extraction (Fig. 3). Each layer applies logical CNOTs to all k pairs of encoded qubits, spreading X errors from control to target and Z errors in reverse, so the two blocks are decoded jointly. N is the budget per block, so the circuit uses at most 2N physical qubits. The best codes again form a frontier, with p_LER decreasing approximately exponentially as N grows. The BB [[144,12,12]] reference is surpassed at N = 220, compared with N = 260 in memory. The BO baseline is competitive at smaller budgets but has higher LERs than all three backends at the largest budgets.",
  },
  {
    id: "Cross-task Ranking",
    keywords: [
      "cross-task",
      "reciprocal",
      "ranking",
      "memory vs cnot",
      "task-dependent",
      "figure 4",
      "setting-dependent",
      "best code per task",
    ],
    text:
      "To test whether rankings depend on the task, the leading code of each backend under each objective at every budget, 54 champion selections in total, is evaluated under both the memory and the transversal-CNOT protocol. Within a fixed budget, the code with the lowest memory LER generally differs from the one with the lowest CNOT LER. At N = 144, Claude's memory-optimized code has a 1.56-fold lower LER point estimate under the memory protocol than its CNOT-optimized counterpart, while the CNOT-optimized code is 1.21-fold lower under the CNOT protocol. There, all three memory searches find [[72,4,8]] codes (Φ_code = 3.56) and the CNOT searches find [[72,2,8]] codes (Φ_code = 1.78). Since Φ_code is task-independent, memory performance alone cannot identify codes suited to logical operations.",
  },
  {
    id: "Check Weight",
    keywords: [
      "check weight",
      "stabilizer weight",
      "w_max",
      "weight",
      "low-weight",
      "fixed weight",
      "measurement complexity",
      "figure 4c",
    ],
    text:
      "The maximum stabilizer-check weight w_max of the selected codes generally increases with the qubit budget, and CNOT-optimized codes tend to have slightly lower weights than memory-optimized ones; at N = 144, Claude's top-three mean weights are 5.3 for memory and 4.0 for CNOT. In additional transversal-CNOT searches with Claude and w_max fixed at 4, 5, 6 or 7 (N = 98, 144 and 180), lower fixed weights consistently give better circuit-level performance. At N = 144, the mean LER of the three leading codes falls from 7.86×10^-4 at w_max = 7 to 1.36×10^-4 at w_max = 4, a 5.79-fold reduction. The gap between weight-4 and weight-5 searches narrows as N increases, suggesting that the favorable weight range grows with the budget.",
  },
  {
    id: "Baselines and Ablations",
    keywords: [
      "ablation",
      "baseline",
      "bayesian optimization",
      "bo",
      "random search",
      "w/o slow",
      "without feedback",
      "non-llm",
      "comparison",
    ],
    text:
      "The non-LLM baseline adapts the Bayesian-optimization (BO) method of Chengyu et al.: a graph-neural-network code embedding with a Gaussian-process surrogate, trained on circuit-level LERs and selecting BB codes through the same fast- and slow-loop tools as OmniQEC, without any LLM. Ablations, run with Claude at N = 98, 180 and 260 for both tasks, compare the full framework with 'w/o slow' (no circuit-level feedback), 'w/o slow & fast' (no feedback) and random sampling from the four families. The full framework achieves lower LERs than both feedback-reduced configurations in all six settings, with reductions exceeding an order of magnitude in several N = 260 comparisons. Code-level feedback alone is not consistently better than none. Random search overlaps at N = 98 in memory but falls clearly behind at larger budgets.",
  },
  {
    id: "Physical-error Sweep",
    keywords: [
      "physical error rate",
      "physical error",
      "error rates",
      "sweep",
      "scan",
      "crossing",
      "threshold",
      "noise strength",
      "p=0.01",
    ],
    text:
      "In a supplementary scan, the quantum-memory champions of Claude, GPT and DeepSeek and the two BB references are held fixed and evaluated at nine physical error rates from p = 0.001 to p = 0.01, with 12 rounds and no new search. LERs rise with p over several orders of magnitude. At p = 0.006 the LER decreases with increasing budget for all three backends, and the N = 60 champions have LERs 38–143 times those of their N = 260 counterparts. As p approaches 0.007, several curves begin to cross; at p = 0.01 the Claude N = 260 code has an LER of 1.42×10^-2, above the 5.66×10^-3 of its N = 180 counterpart. This supports p = 0.005 as the operating point for discovery.",
  },
  {
    id: "Cost",
    keywords: [
      "cost",
      "price",
      "token",
      "api",
      "usd",
      "dollar",
      "expense",
      "money",
    ],
    text:
      "Across the 54 main discovery runs, OmniQEC consumed about 456 million API tokens at an estimated total cost of US$3,774, using prices recorded on 28 October 2026 (per million input/output tokens: US$5/US$25 for Claude, US$4/US$20 for GPT, US$1.32/US$3.96 for DeepSeek). Token use does not grow in proportion to the qubit budget N, consistent with the fixed 30-iteration configuration in which LLM usage comes from planning, program generation and feedback. Claude is the most expensive backend and DeepSeek the least: a complete search costs on average about US$160 with Claude, US$31 with GPT and US$19 with DeepSeek. These figures exclude code characterization, circuit simulation and decoding, as well as ablation and earlier exploratory runs.",
  },
  {
    id: "Discussion",
    keywords: [
      "discussion",
      "future",
      "limitation",
      "outlook",
      "conclusion",
      "multi-agent",
      "hardware",
      "next steps",
    ],
    text:
      "The authors present OmniQEC as a new paradigm that targets implementation-level performance rather than algebraic proxies or code-capacity evaluations. Its main computational bottleneck is circuit-level verification, which limits how many candidates receive physical evidence; better syndrome-extraction synthesis, simulation, decoding and statistical estimation, or an uncertainty-aware surrogate, could help. The uniform Pauli noise model does not capture coherent faults, leakage or other non-Pauli effects, and other noise models may change LERs and rankings. Future directions include turning the circuit-synthesis, decoding and evaluation modules into specialized agents, calibration-aware search driven by processor data and measured detector records, and broader families such as higher-dimensional HGP, two-block group-algebra, balanced-product and Floquet codes.",
  },
  {
    id: "Data and Code Availability",
    keywords: [
      "data availability",
      "code availability",
      "source code",
      "github",
      "repository",
      "download",
      "open source",
      "open-source",
      "project page",
      "get the code",
      "find the code",
      "access the code",
      "where is the code",
      "code available",
      "codes available",
      "code released",
      "released code",
      "data available",
    ],
    text:
      "According to the manuscript's Data Availability statement, all codes discovered in the study, together with their structure information, are available at https://github.com/GrahamYan/OmniQEC/tree/main/data. The Code Availability statement gives the OmniQEC source code at https://github.com/GrahamYan/OmniQEC/tree/main/code. The supplementary information adds that the five manually written seed programs are provided in the released implementation, and it lists the algebraic construction inputs and code parameters of the top-three finalists from every quantum-memory and transversal-CNOT discovery run. The project page is https://grahamyan.github.io/OmniQEC.",
  },
];
