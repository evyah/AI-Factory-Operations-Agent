# Landscape: how infrastructure and SRE agents are built, and what it means for the open agents

This document surveys how leading vendors and open source projects build AI agents for
infrastructure operations, and turns what they have in common into design rules for the open agents
in this fork. It is guidance, not a contract: the runtime contract is
[CONVENTIONS.md](CONVENTIONS.md), and the security boundaries are in
[security_model.md](../security_model.md). Everything here is generic; site content stays out of
this repository.

Sources were read in December 2026. Vendor accuracy and time-to-resolution figures are
self-reported and are not repeated here as facts.

## 1. Systems surveyed

| System | Shape | Default authority | Evaluation | Deployment |
| --- | --- | --- | --- | --- |
| HolmesGPT (CNCF Sandbox) | One agent loop over pluggable toolsets (YAML, HTTP, MCP) and a runbook catalog | Read-only, respects RBAC | Recorded tool outputs replayed, LLM judge on minimal expected findings | Self-hosted; any OpenAI-compatible model |
| K8sGPT | Rule-based analyzers find problems; the model only explains | Read-only; optional anonymization | Not documented | Self-hosted CLI and operator; local models; MCP mode |
| Datadog Bits AI SRE | Hypothesis tree, each branch tested with its own queries | Investigates; recommends from runbooks | Large labeled set of real incidents with telemetry snapshots and distractors | SaaS |
| Azure SRE Agent | Orchestrator plus sub-agents with scoped tools and handoff descriptions | Reader identity; Review mode before writes; temporary elevation | Not public | SaaS |
| AWS DevOps Agent | Specialized triage, investigation, mitigation and prevention over a learned topology | Read-only roles; writes off by default and approval-gated; immutable journal | Not public | SaaS; callable over MCP and A2A |
| Gemini Cloud Assist investigations | Ranked observations linked to sources, then hypotheses | Caller-scoped token, documented as never used to modify data | Not public | SaaS (preview) |
| PagerDuty SRE Agent | Precomputed incident context, then a focused agent with memory | Proposes only; approval to execute | LLM judges, human sampling, dogfooding | SaaS |
| Resolve AI | Parallel investigators plus independent verifiers | Not detailed | Simulated incidents; shadow mode | SaaS |
| Cleric | Sub-agents with isolated context; reusable investigation code | Autonomy by action risk | Before and after comparison per memory | SaaS |
| Traversal | Causal search over indexed telemetry, code and knowledge | Not detailed | Vendor case studies | Not stated |
| Komodor Klaudia | Workflow agents consulting many domain specialists over a knowledge graph | Guardrail engine; sandboxed custom agents | Eval engine, shadow and A/B tests | SaaS |

GPU-cluster operations work that is not an agent but shapes this domain:

| Work | Contribution |
| --- | --- |
| Meta, reliability of large ML research clusters | Periodic node checks with severity tiers, hardware attribution by time window, "lemon node" detection from history |
| ByteDance ByteRobust | Passive inspection, hierarchical stop-time diagnostics, stack-trace grouping to isolate outliers, evicting a suspect group rather than chasing exact causes |
| L4 log diagnosis of training failures | Error level is a weak signal; comparing with successful jobs, peer nodes and earlier iterations removes noise |
| Microsoft SuperBench | Proactive validation against gray failures, trading validation time against incident cost |
| NVIDIA DCGM diagnostics | Levels from seconds (software) to hours (memory and power stress) |
| OpenRCA, ITBench | Public benchmarks for root cause analysis and for SRE agents on injected faults |

## 2. Patterns that recur among the best systems

**P1. Findings carry their evidence.** Gemini links each observation to its source data, Azure's
memory search answers with citations, AWS calls a finding a root cause only when evidence connects
it, and PagerDuty cites the signals behind each proposal. *Why:* operators act only on output they
can check quickly, and an evidence trail lets a reviewer, verifier or test harness tell a correct
answer from a fluent one.

**P2. Hypotheses are tested one at a time, and by something other than their author.** Datadog
moved to testing each hypothesis against its own telemetry after a summarize-everything design let
a red herring win. AWS weighs supporting and counter-evidence per candidate. Resolve credits
independent verifiers, separate from investigators, with its largest accuracy gain. *Why:*
confirmation bias is the dominant failure of LLM investigators, and longer context does not fix it.

**P3. Specialists with isolated context return compact findings.** Azure sub-agents have their own
tools and a description telling the orchestrator when to delegate; Komodor, Cleric and Resolve split
work for the same reason. Datadog saw quality fall as raw tool output piled up. *Why:* short,
evidenced verdicts keep the main agent's context small and make each specialist testable alone.

**P4. Deterministic analysis first, the model second.** K8sGPT's analyzers decide what is wrong
before the model explains it; the GPU fleet papers rely on fixed checks, grouping and peer
comparison; OpenRCA's baseline writes code to analyze telemetry instead of reading it; PagerDuty cut
first response from over a minute to about ten seconds by precomputing context. *Why:* rules are
fast, cheap and reproducible; the model is best at ranking, explaining and choosing the next check.

**P5. Curated tools and runbooks, routed by description.** HolmesGPT matches questions to a runbook
catalog by description and reports which steps ran and which were skipped. A CNCF case study cut
wasted tool calls per investigation from sixteen to two by stating in each runbook which tools
apply, and bounded runs with a step budget. *Why:* descriptions are the routing layer.

**P6. Read-only by default, scoped identities, approval-gated writes, an append-only record.**
Azure, AWS, Gemini, HolmesGPT and PagerDuty all separate observing from acting, and grant autonomy
per action class over time: Azure suggests a few weeks in Review before automating triggers that are
always approved. *Why:* instructions to the model are not a security boundary.

**P7. Reviewed memory of past incidents.** Bits keeps root causes and user corrections as viewable,
deletable memories. PagerDuty separates durable service facts from incident recollections,
normalizes alerts into stable signatures by dropping volatile fields, and promotes a pattern to a
playbook only after a human confirms it. Cleric measures whether a memory improves outcomes. *Why:*
faults recur, and unreviewed memory multiplies one wrong conclusion.

**P8. Evaluation on replayed real incidents, with distractors.** Datadog pairs a ground-truth cause
with a snapshot of what was observable, found that snapshots without unrelated noise overstated
quality, and scores the trajectory as well as the answer. HolmesGPT replays recorded tool outputs.
Resolve warns that a coherent narrative is not a correct root cause. *Why:* without replay, a prompt
or model change that helps one incident class silently breaks another.

**P9. Topology and change awareness.** AWS learns a resource graph from infrastructure definitions,
runtime signals and CI/CD and uses it for investigation and blast radius; Gemini, Komodor and
Traversal also reason over dependencies. *Why:* "what changed, just before, on the resources this
workload uses" is the highest-yield first question.

**P10. GPU fleet health is statistical and tiered.** One observation rarely convicts a node: Meta
finds bad nodes from repeated failures, ByteRobust from outliers among peers, L4 from deviations
against good runs. Checks run from passive and cheap to intrusive and slow, and intrusive ones need
an idle node. Meta also notes collective timeouts often implicate the wrong rank. *Why:* GPU faults
are the largest failure category at scale, and both false drains and missed bad nodes are costly.

**P11. Latency budgets shape the design.** PagerDuty posts an initial analysis unprompted, Cleric
sees most findings in the first few minutes, and Resolve sets targets for first and deep insight.
*Why:* late answers are worth little, and unbounded agents starve a shared model endpoint.

## 3. Gap analysis: this project today versus those patterns

| Pattern | Already strong | Missing or partial |
| --- | --- | --- |
| P1 Evidence | Skills demand the exact evidence used; research results are marked as documentation, not observation | No shared evidence format; research citations and Hardware Agent evidence are free-form |
| P2 Hypotheses | `AGENTS.md` separates observations, candidates and verified causes and requires discriminating checks | No hypothesis ledger; no independent check before the final answer |
| P3 Specialists | Research and Hardware Agent are separate services; hardware triage is asynchronous with status and report endpoints | No scheduler, fabric, storage or change specialists |
| P4 Deterministic first | DCGM metrics, Slurm evidence collector, validated SSH and Redfish policies | No fault-signature rules; no peer or baseline comparison |
| P5 Runbooks | Skills act as runbooks with routing rules and honest tool descriptions | No step budget; no catalog or step checklist for site runbooks |
| P6 Safety | Strong: read-only default, separate read and admin identities, View, Edit and Auto, View-only automation, per-operation approval, audit stream, mutation ledger | Untrusted text reaching service prompts is not called out as an injection risk |
| P7 Memory | Recent hardware triages are reused; feedback is recorded | No incident memory, signatures or reviewed promotion |
| P8 Evaluation | Offline unit, chart render and plugin contract tests | No replay harness; answer quality is untested |
| P9 Topology and change | Skills resolve workload to pods, nodes, GPUs and NICs | No change timeline |
| P10 Fleet health | Triage, DCGM, Base Command Manager health and Redfish provide signals | No node history, lemon detection or validation planning |
| P11 Latency | Quick research by default; long hardware work is asynchronous | Deep research shares the model endpoint with chat and has no concurrency cap |

The clearest advantage is deployment: among the systems surveyed only HolmesGPT and K8sGPT run fully
self-hosted with a local model, and neither covers GPU hardware, fabrics or Slurm.

## 4. Recommendations

### 4.1 Rules for every open agent (in addition to CONVENTIONS.md)

1. **Return evidence records, additively.** Each finding carries what was observed, its source
   (tool, query or file), resource, time window, and a reference the operator can open (document
   section, artifact path and hash). Add them as optional fields inside existing response shapes so
   the plugins and contract tests keep passing.
2. **Label claims** as observation, hypothesis or verified cause, as `AGENTS.md` does, and make
   "insufficient evidence" a reachable result.
3. **Derive confidence from evidence** (rule matches, corroborating sources, contradictions found),
   never from the model rating itself.
4. **Analyze deterministically before the model.** Parse, filter, group and compare in code; send
   the model a compact digest, not raw bundles or whole documents.
5. **Budget everything.** Step, wall-clock and token limits per request, and a per-service cap on
   concurrent calls to the shared model endpoint.
6. **Treat retrieved and collected text as untrusted.** Documents, logs and diagnostic bundles can
   contain instructions; fence them off in prompts and never act on them.
7. **Ship replay fixtures** (recorded inputs plus minimal expected findings) for the harness in 4.4.

### 4.2 Research agent (documentation retrieval), being built now

- **Cite or decline.** Every statement maps to a retrieved passage with document id, section or
  page, and version; if the corpus does not cover the question, say so rather than answer from
  model memory.
- **Hybrid retrieval that degrades gracefully.** Lexical search always works offline; add
  embeddings only when the site configures an endpoint, fuse the rankings, and never block startup.
- **Version awareness.** Record product and version at ingestion, prefer matching versions, and
  flag conflicting documents.
- **Quick and deep as budgets.** Quick: one retrieval round and one synthesis. Deep: plan
  sub-questions, retrieve for each, then a separate pass checks every claim against its cited
  passage and drops unsupported ones.
- **Answer what the skills ask:** documented mechanisms and discriminating checks with their
  prerequisites, never a local cause.
- **Provenance and evaluation.** Ingest only operator-mounted sources with a hash per document;
  test recall of expected documents and faithfulness of answers on fixtures built from public
  documentation.

### 4.3 Hardware Agent (GPU node triage), being built now

- **Tier the evidence.** Passive sources first (metrics, DCGM health and quick checks, kernel and
  XID messages, BMC event logs through existing read paths); the full collection only when those
  are inconclusive. Record which tier produced each finding.
- **Never stress a busy node.** Load-generating diagnostics run only on a node verified idle;
  otherwise recommend a drain, which remains a human-approved action through edit mode.
- **Signature rules before the model.** A versioned, tested rule file maps known signals (XID codes,
  ECC and row remapping, PCIe errors, link errors, thermal and power events) to a fault domain with a
  differential diagnosis. The model explains and ranks; it does not invent signatures.
- **Compare with peers and history.** Judge a node against same-category peers and its own past
  triages; store a normalized fault signature per triage and flag repeat offenders.
- **Attribute by time window.** Link a job failure to hardware only when a qualifying event falls
  within a configurable window around it; treat collective timeouts as weak location evidence.
- **Typed, inert recommendations.** Each `recommended_actions` entry gives action class, risk,
  preconditions, verification and rollback. The service never executes them.
- **One active collection per node**, idempotent retries, and no BMC addresses or credentials in
  any response.

### 4.4 Roadmap of further open agents

These are new capabilities, so each needs its own plugin and skill and follows the same conventions:
opt-in, read-only, audited, air-gap first.

| Priority | Agent | Scope | Why |
| --- | --- | --- | --- |
| 1 | Evaluation harness | Replays labeled incidents (recorded tool outputs, ground truth, distractors) through the headless chat API; judges root-cause correctness on minimal expected findings; checks trajectories deterministically (for example, no mutation attempted in View); reports pass rate over repeated runs per category | Every prompt, agent and model change needs a regression signal; labels can come from reviewed investigations and recorded feedback |
| 2 | Incident memory | Normalized signature, symptoms, evidence queries, cause, fix and human verdict per investigation; similar cases retrieved at start; promotion to runbooks only after review; listable, deletable, isolated per tenant | Recurring faults dominate |
| 3 | Change correlation | Timeline of rollouts, chart releases, node image, driver and firmware changes, configuration edits, cordons and drains for the affected resources | Highest-yield first question, mostly deterministic |
| 4 | Scheduler and queue diagnosis | Why work is pending or preempted across Slurm and Kubernetes batch schedulers: reasons, quotas, gang and topology constraints, fragmentation | Frequent tenant question |
| 5 | Fabric health | Per-job InfiniBand or RoCE path: port counters, link flaps, error rates, congestion, routing; builds on the GPU networking skill | Fabric faults masquerade as hangs and timeouts |
| 6 | Fleet reliability | Node failure history into repeat-offender lists and proactive validation suggestions, from scheduled View-only sessions | Turns single triages into fleet decisions |
| 7 | Storage | Checkpoint and dataset paths: mount state, latency, metadata load, capacity | Data stalls look like GPU underuse |
| 8 | Verifier | Independent check of a proposed cause against evidence records, usable by the main agent and deep research | Largest reported accuracy gain among surveyed systems |

## 5. Sources

- HolmesGPT repository: https://github.com/HolmesGPT/holmesgpt
- CNCF blog, HolmesGPT agentic troubleshooting (January 2026): https://www.cncf.io/blog/2026/01/07/holmesgpt-agentic-troubleshooting-built-for-the-cloud-native-era/
- CNCF blog, auto-diagnosing Kubernetes alerts with HolmesGPT (April 2026): https://www.cncf.io/blog/2026/04/21/auto-diagnosing-kubernetes-alerts-with-holmesgpt-and-cncf-tools/
- HolmesGPT runbooks reference: https://deploy-preview-1837--holmes-docs.netlify.app/reference/runbooks
- HolmesGPT writing evals: https://robusta-dev.github.io/holmesgpt/development/evals/writing
- K8sGPT repository: https://github.com/k8sgpt-ai/k8sgpt
- Datadog, building Bits AI SRE: https://datadoghq.com/blog/building-bits-ai-sre/
- Datadog, evaluation platform for Bits AI SRE: https://datadoghq.com/blog/engineering/bits-ai-eval-platform
- Datadog docs, helping Bits learn: https://docs.datadoghq.com/bits_ai/bits_ai_sre/help_bits_learn
- Azure SRE Agent run modes: https://learn.microsoft.com/azure/sre-agent/run-modes
- Azure SRE Agent permissions: https://learn.microsoft.com/azure/sre-agent/permissions
- Azure SRE Agent sub-agents: https://learn.microsoft.com/en-us/azure/sre-agent/sub-agents
- Azure SRE Agent memory system: https://learn.microsoft.com/en-us/azure/sre-agent/memory-system
- AWS DevOps Agent overview: https://docs.aws.amazon.com/devopsagent/latest/userguide/about-aws-devops-agent.html
- AWS DevOps Agent security: https://docs.aws.amazon.com/devopsagent/latest/userguide/aws-devops-agent-security.html
- AWS DevOps Agent learned skills: https://docs.aws.amazon.com/devopsagent/latest/userguide/about-aws-devops-agent-learned-skills.html
- AWS DevOps blog, multi-agent reasoning to find root causes: https://aws.amazon.com/jp/blogs/devops/how-aws-devops-agent-uses-multi-agent-reasoning-to-find-root-causes/
- Google Cloud, Gemini Cloud Assist investigations docs: https://docs.cloud.google.com/cloud-assist/investigations
- Google Cloud blog, investigations perform root cause analysis: https://cloud.google.com/blog/products/management-tools/gemini-cloud-assist-investigations-performs-root-cause-analysis
- PagerDuty engineering, building the SRE Agent: https://www.pagerduty.com/eng/context-over-cleverness-building-pagerdutys-sre-agent/
- PagerDuty, SRE agent with memory: https://www.pagerduty.com/blog/ai/we-built-an-sre-agent-with-memory-and-its-transforming-incident-response/
- Resolve AI, failures that led to accuracy improvement: https://resolve.ai/blog/Failures-That-Led-to-2x-Agent-Accuracy-Improvement
- Resolve AI, evaluating AI SRE: https://resolve.ai/blog/AI-SRE-Evaluation
- WorkOS, Cleric and production outages: https://workos.com/blog/cleric-ai-production-outages
- LangChain, Cleric customer story: https://www.langchain.com/blog/customers-cleric
- Traversal, causal search engine: https://www.traversal.com/blog/introducing-causal-search-engine-from-correlated-alerts-to-causally-consistent-diagnoses
- Komodor, multi-agent AI SRE: https://komodor.com/blog/multi-agent-ai-sre-has-landed-and-its-built-for-your-most-complex-stacks/
- Meta, Revisiting Reliability in Large-Scale Machine Learning Research Clusters: https://arxiv.org/abs/2410.21680
- ByteDance, Robust LLM Training Infrastructure at ByteDance: https://arxiv.org/abs/2509.16293
- L4: Diagnosing Large-scale LLM Training Failures via Automated Log Analysis: https://arxiv.org/abs/2503.20263
- Microsoft, SuperBench (USENIX ATC 2024): https://www.usenix.org/conference/atc24/presentation/xiong
- NVIDIA DCGM diagnostics: https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html
- OpenRCA: https://github.com/microsoft/OpenRCA
- ITBench: https://github.com/itbench-hub/ITBench
