# TrackRL

Reference implementation of **TrackRL**, a skill-memory method for reinforcement learning
with language agents. The agent maintains a memory of reusable *skills* distilled from past trajectories,
retrieves a small set of them per task, and injects them into the rollout context. TrackRL's distinguishing component is a **per-skill randomized injection** estimator, which makes the
contribution of an individual skill measurable rather than inferred from aggregate reward.

This repository contains **only TrackRL itself**. It deliberately excludes baselines, benchmark code
and data, and training configurations. It is organised as source modules plus patches against a
pinned upstream framework, so no third-party code is redistributed here.

## What is in this repository

```
src/memory/     the skill memory itself
  skills_only_memory.py    skill store: add / retrieve / rank / retire
  retrieval_memory.py      retrieval over the skill store
  skill_updater.py         distils new skills from failed trajectories via an LLM
  admission_demand.py      demand-driven admission; caps admissions per step so that
                           per-task attribution evidence is not diluted
  task_extraction.py       uniform short-task extraction, so retrieval keys agree across envs
  trajectory_refinement.py condenses a failed trajectory before it is turned into a skill
  eval_log.py              one row per validation step x pass, for every arm

src/environments/    the parts that run inside the rollout
  skill_tracking_kernel.py benchmark-independent skill-tracking logic
  per_skill_injection.py   per-skill randomized injection (the estimator this method turns on)
  skill_rerank.py          score-informed reordering of the retrieval shortlist
  task_family.py           task grouping used to restrict task-level retrieval

src/integration/      additional modules that attach the method to the training loop
patches/              unified diffs against the upstream framework (see below)
```

## Applying to the framework

TrackRL runs on top of `verl-agent`. Patches apply against commit:

```
20bd331bdbc9026a5668e11362178e10ab7400c8
```

```bash
git clone https://github.com/langfengQ/verl-agent
cd verl-agent && git checkout 20bd331bdbc9026a5668e11362178e10ab7400c8

# TrackRL modules
mkdir -p agent_system/memory agent_system/environments
cp /path/to/this/repo/src/memory/*.py   agent_system/memory/
cp /path/to/this/repo/src/environments/*.py  agent_system/environments/

# framework changes
for p in /path/to/this/repo/patches/*.patch; do patch -p1 < "$p"; done
```

Each patch is named for the file it modifies, with `/` replaced by `__`. Patch headers carry the
original path with a leading `upstream/` component, so `patch -p1` applies them from the framework root.

## What is intentionally absent

| Not included | Why |
|---|---|
| Baseline implementations | Out of scope; this is the method only |
| Benchmark code and task data | Obtained from the benchmarks' own distributions |
| Training configurations and run scripts | Contain cluster-specific paths and hyperparameters |
| Model weights and checkpoints | Distributed separately |
| Test suites | Reference internal fixtures |

## Notes

- `skill_updater.py` expects an OpenAI-compatible endpoint for skill distillation. It supports
  Azure OpenAI, standard OpenAI-compatible APIs, and a self-hosted server such as vLLM's
  `openai.api_server`. No credentials are included; configure them through the environment.
- Comments retain design rationale from development, including cases where an initial approach
  was wrong and what replaced it. These are kept deliberately: they explain why the code is
  shaped the way it is.

## Citing the upstream framework

TrackRL builds on `verl-agent`, the official implementation of GiGPO. If you use this code,
please cite their work as well:

```bibtex
@inproceedings{feng2025gigpo,
  title     = {Group-in-Group Policy Optimization for LLM Agent Training},
  author    = {Feng, Lang and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

`verl-agent` is in turn built on [veRL](https://github.com/volcengine/verl).
