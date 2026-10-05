# TrackRL

Code for *Trackable Skill Library Lifecycle Management for Agentic Reinforcement Learning*.

Skill-augmented agents accumulate skills faster than they can tell which ones still help. A skill
that filled a capability gap early in training may be redundant once the policy internalizes it,
may survive as useful external scaffolding, or may turn harmful — and episode-level reward cannot
separate these cases, because co-retrieved skills free-ride on one another and task difficulty
confounds the comparison.

TrackRL turns each GRPO group into an online randomized controlled experiment. Every retrieved
skill is injected into a random subset of the group's episodes and withheld from the rest, so its
treatment and control arms share one task and one policy. Within-group contrasts therefore isolate
a skill's own contribution; independent assignment across skills prevents free-riding. Accumulated
across groups with reliability weights and a recency discount, these contrasts yield two tracked
quantities per skill: **utility** `u_s`, its causal contribution as scaffolding, and **mastery**
`m_s`, how far the policy has internalized the capability, estimated from control-arm success.
Both carry uncertainty, and an **evidence** count `E_s` gates every decision. Skills move through
generation, admission, and protected incubation, then to retention, retirement, or removal, under
a soft capacity bound that evicts only skills already shown to be non-beneficial.

## Repository layout

Modules are grouped by where they install into the framework.

### `src/memory/` → `agent_system/memory/`

| File | Role |
|---|---|
| `skills_only_memory.py` | The skill library: task-level and step-level pools, the discounted running statistics behind `u_s`, `SE(u_s)`, `m_s` and `E_s` (Eq. 5–9), and the state transitions of §2.2 — admission, incubation, retention, retirement, removal, and soft-capacity eviction |
| `retrieval_memory.py` | Similarity retrieval over the pools (Eq. 1): top-`m` candidates above threshold `δ` |
| `skill_updater.py` | Skill generation — reflection over failed trajectories from the lowest-success groups, with the deduplication check of Eq. 10 |
| `admission_demand.py` | Demand-driven admission: caps admissions per pool per step so per-task attribution evidence is not diluted across too many new skills |
| `trajectory_refinement.py` | Condenses a failed trajectory before reflection |
| `task_extraction.py` | Builds the retrieval query uniformly across environments, so retrieval keys agree |
| `eval_log.py` | Per-step validation records for the skill-assisted and skill-free evaluation modes |

### `src/environments/` → `agent_system/environments/`

| File | Role |
|---|---|
| `skill_tracking_kernel.py` | Environment-independent tracking: records the per-arm outcomes the estimators consume, and drives the skill-free episodes — the same `force_no_skills` path serves both the reserved skill-free rollouts and skill-free evaluation |
| `per_skill_injection.py` | Randomized injection (Eq. 4), one independent Bernoulli(`p`) draw per (episode, skill). Task-level assignments are drawn at episode onset; step-level assignments are drawn at first retrieval and reused for the rest of the episode, so an episode sits in exactly one arm per skill |
| `skill_rerank.py` | Reranking (Eq. 2): `α·sim + (1−α)·[u_s + exploration bonus]`, so selection reflects accumulated evidence rather than similarity alone |
| `task_family.py` | Task-family labels, used for the family baseline `b_f(s)` that calibrates the retirement threshold (Eq. 12) |

### `src/integration/` and `patches/`

`src/integration/` holds two upstream files replaced wholesale. `patches/` holds 22 unified diffs
against the framework — 14 under `agent_system/`, 8 under `verl/` — covering the rollout loop,
the environment managers, and the trainer hooks that emit per-arm outcomes each step.

## Setup

TrackRL runs inside [`verl-agent`](https://github.com/langfengQ/verl-agent), pinned at:

```
20bd331bdbc9026a5668e11362178e10ab7400c8
```

```bash
git clone https://github.com/langfengQ/verl-agent
cd verl-agent && git checkout 20bd331bdbc9026a5668e11362178e10ab7400c8

cp /path/to/this/repo/src/memory/*.py        agent_system/memory/
cp /path/to/this/repo/src/environments/*.py  agent_system/environments/

for p in /path/to/this/repo/patches/*.patch; do patch -p1 < "$p"; done
```

Patches are named for the file they modify with `/` replaced by `__`. Their headers carry a leading
`upstream/` component, so they apply from the framework root with `-p1`.

`skill_updater.py` calls an OpenAI-compatible endpoint for reflection; Azure OpenAI, the standard
OpenAI API, and a self-hosted vLLM `openai.api_server` all work. Configure it through the
environment — no credentials are included here.

## Parameters

Tracking and lifecycle:

| | Symbol | Value |
|---|---|---|
| Injection probability | `p` | 1/2 |
| Skill-free episodes per group | — | 1 task-level, 1 step-level |
| Recency discount | `γ` | 0.98 |
| Evidence threshold for any exit | `E_min` | 10 |
| Confidence level, both one-sided tests | `λ` | 2 |
| Absolute mastery floor for retirement | `m_min` | 0.5 |
| Soft capacity per pool | `C` | 300 |
| Admission cap per pool per step | `A` | 5 |
| Deduplication threshold | `δ_dup` | 0.90 |

Retrieval, shared with the skill-augmented baselines:

| | Symbol | Value |
|---|---|---|
| Embedding model | — | Qwen3-Embedding-0.6B |
| Similarity threshold | `δ` | 0.70 |
| Candidates retrieved per pool | `m` | 10 |
| Skills selected per pool | `K` | 3 |
| Relevance–evidence balance | `α` | 0.1 |
| Exploration coefficient | `η` | 0.2 |

Policy optimization follows standard GRPO: Qwen3-4B-Instruct-2507, 16 tasks per step, 8 episodes
per group, 160 steps, learning rate 1e-6, `ε` 0.2, KL weight `β` 0.01, invalid-action penalty
`ν` 1.0, vLLM rollout, at most 50 turns on ALFWorld and 40 on AppWorld.

## Acknowledgement

Built on `verl-agent`, the implementation of GiGPO, which is itself built on
[veRL](https://github.com/volcengine/verl).

```bibtex
@inproceedings{gigpo2025,
  title     = {Group-in-Group Policy Optimization for LLM Agent Training},
  author    = {Feng, Lang and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```
