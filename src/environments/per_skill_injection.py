"""
Per-skill randomized injection (the TrackRL estimator swap).

Replaces D2Skill's group-level A/B split (first half of each GRPO group gets ALL
retrieved skills, second half gets none) with an independent per-skill coin:
every candidate skill returned by retrieval is injected into this episode's
prompt with probability p, decided independently per (episode, skill).

Why: under the group A/B split all co-retrieved skills receive one shared credit
(free-riding); with independent coins, for any skill A the episodes that got A
and the episodes that were offered A but did not get it differ only in A, so
the success-rate difference between the two arms is A's own average effect.

Coin policy:
- One coin per (episode, skill). Step-level skills are re-retrieved every turn;
  the first coin for a given skill is cached and reused for the rest of the
  episode ("sticky coin"), so each episode is cleanly in exactly one arm of
  each skill it was offered (matches the agreed per-episode aggregation).
- Draws are deterministic: seeded by (master_seed, global_step, phase, env_idx,
  skill_id), so any episode's coins can be replayed exactly offline.

This module only decides and records; it never touches training logic. The
trainer reads the records after each rollout to (a) write the episode ledger
(JSONL, one line per episode) and (b) update per-skill two-arm counters.
"""
import random
from typing import Any, Dict, List, Optional


class PerSkillInjector:
    """Coin-flip filter + per-episode record keeper for one env-manager batch."""

    def __init__(self, inject_prob: float = 0.5, master_seed: int = 20260910,
                 fixed_prob: bool = False, step_none_per_group: int = 0,
                 task_none_per_group: int = 0):
        self.inject_prob = float(inject_prob)
        self.master_seed = int(master_seed)
        # v4: every skill uses the global inject_prob (per-skill annealed
        # inject_prob fields on skill dicts are ignored).
        self.fixed_prob = bool(fixed_prob)
        # v4: per GRPO group, this many randomly chosen episodes get no step
        # skills at all (retrieval and recording still run). Train phase only.
        self.step_none_per_group = max(0, int(step_none_per_group))
        # v5: per group, this many episodes get no task skills (step skills follow
        # their coins). Chosen disjoint from the step-none episodes when possible.
        self.task_none_per_group = max(0, int(task_none_per_group))
        self.records: List[Dict[str, Any]] = []
        self._coins: List[Dict[str, bool]] = []
        self._done: List[bool] = []

    # ------------------------------------------------------------------ #
    # Batch lifecycle                                                     #
    # ------------------------------------------------------------------ #
    def begin_batch(
        self,
        batch_size: int,
        tasks: List[str],
        gamefiles: Optional[List[Any]],
        global_step: int,
        phase: str,
        rollout_n: int,
    ) -> None:
        self.records = []
        self._coins = [{} for _ in range(batch_size)]
        self._done = [False] * batch_size
        # v3 rerank ledger compression: per (episode, pool) remember the last
        # recorded shortlist signature; full item lists are written only when
        # the shortlist actually changed (offline replay needs each distinct
        # list once, not one copy per turn).
        self._rr_sigs: List[Dict[str, Any]] = [{} for _ in range(batch_size)]
        self._global_step = int(global_step)
        self._phase = str(phase)
        n_group = max(1, rollout_n)
        step_none, task_none = set(), set()
        if self._phase == "train" and 0.0 < self.inject_prob < 0.999 and (self.step_none_per_group or self.task_none_per_group):
            for g in range((batch_size + n_group - 1) // n_group):
                members = list(range(g * n_group, min(batch_size, (g + 1) * n_group)))
                rng = random.Random(f"{self.master_seed}|{self._global_step}|{self._phase}|step_none|{g}")
                order = rng.sample(members, len(members))
                k_s = min(self.step_none_per_group, len(order))
                for i in order[:k_s]:
                    step_none.add(i)
                rest = order[k_s:] or order
                for i in rest[:min(self.task_none_per_group, len(rest))]:
                    task_none.add(i)
        for i in range(batch_size):
            self.records.append({
                "task_id": (gamefiles[i] if gamefiles is not None and i < len(gamefiles) else None),
                "task": tasks[i] if i < len(tasks) else "",
                "sample": i % max(1, rollout_n),
                "group": i // max(1, rollout_n),
                "phase": self._phase,
                "global_step": self._global_step,
                "skills_offered": [],
                "skills_injected": [],
                "inject_probs": {},
                "coin_seed": f"{self.master_seed}|{self._global_step}|{self._phase}|{i}",
                "turn_step_skills": [],
                "skill_block_chars": 0,
                "step_none": i in step_none,
                "task_none": i in task_none,
                # success / n_turns are joined in by the trainer after rollout
            })

    def mark_done(self, dones) -> None:
        """Stop recording for episodes that already ended (vectorized envs may
        keep stepping finished slots; post-episode retrievals must not count)."""
        for i, d in enumerate(dones):
            if i < len(self._done) and bool(d):
                self._done[i] = True

    def is_done(self, i: int) -> bool:
        return bool(self._done[i]) if i < len(self._done) else False

    # ------------------------------------------------------------------ #
    # Coin + filter                                                       #
    # ------------------------------------------------------------------ #
    def _coin(self, env_idx: int, key: str, prob: float = None) -> bool:
        cache = self._coins[env_idx]
        if key not in cache:
            rng = random.Random(f"{self.master_seed}|{self._global_step}|{self._phase}|{env_idx}|{key}")
            p = self.inject_prob if prob is None else prob
            cache[key] = rng.random() < p
        return cache[key]

    def filter_pool(
        self,
        env_idx: int,
        skills: List[Dict[str, Any]],
        pool: str,
        turn: int,
    ) -> List[Dict[str, Any]]:
        """Return the injected subset of `skills`; record offered/injected.

        pool: "task" or "step". turn: 0 for the reset-time task retrieval,
        1-based for step retrievals.
        """
        if env_idx >= len(self.records):
            return skills
        rec = self.records[env_idx]
        injected: List[Dict[str, Any]] = []
        offered_keys: List[str] = []
        injected_keys: List[str] = []
        for s in skills:
            sid = s.get("skill_id")
            if not sid:
                injected.append(s)  # never drop unidentifiable skills silently
                continue
            key = f"{pool}/{sid}"
            offered_keys.append(key)
            # similarity stats (diagnoses the retrieval similarity threshold:
            # if offered sims all cluster just above the threshold while many
            # episodes get zero candidates, the threshold is binding/too high)
            sim = s.get("similarity")
            if isinstance(sim, (int, float)):
                rec["sim_n"] = int(rec.get("sim_n", 0)) + 1
                rec["sim_sum"] = float(rec.get("sim_sum", 0.0)) + float(sim)
                rec["sim_min"] = min(float(rec.get("sim_min", 1.0)), float(sim))
                rec["sim_max"] = max(float(rec.get("sim_max", 0.0)), float(sim))
            # v2: each skill may carry its own annealed injection probability
            # (set by the lifecycle from its mastery); default = the global prob.
            p_skill = s.get("inject_prob")
            p_use = float(p_skill) if isinstance(p_skill, (int, float)) and not self.fixed_prob else self.inject_prob
            if self.inject_prob >= 0.999:  # validation manager: always inject
                p_use = 1.0
            if pool == "step" and rec.get("step_none"):
                p_use = 0.0  # v4 step-none episode: offered, never injected
            if pool == "task" and rec.get("task_none"):
                p_use = 0.0  # v5 task-none episode: offered, never injected
            if key not in rec["inject_probs"]:
                rec["inject_probs"][key] = p_use
            if key not in rec["skills_offered"]:
                rec["skills_offered"].append(key)
            if p_use > 0.0 and self._coin(env_idx, key, p_use):
                injected.append(s)
                injected_keys.append(key)
                if key not in rec["skills_injected"]:
                    rec["skills_injected"].append(key)
        if pool == "step":
            rec["turn_step_skills"].append(
                {"turn": turn, "offered": offered_keys, "injected": injected_keys}
            )
        return injected

    def note_rerank(self, env_idx: int, pool: str, turn: int, meta: Optional[Dict[str, Any]]) -> None:
        """Record one rerank decision into the episode ledger (v3).

        Always appends a compact entry {pool, turn, changed, sel}; the full
        per-candidate item list is included only when the shortlist differs
        from the last recorded one for this (episode, pool)."""
        if meta is None or env_idx >= len(self.records) or self.is_done(env_idx):
            return
        rec = self.records[env_idx]
        sig = tuple((it.get("sid"), it.get("gated"), it.get("u"), it.get("n")) for it in meta.get("items", []))
        entry: Dict[str, Any] = {
            "pool": pool,
            "turn": int(turn),
            "changed": bool(meta.get("changed")),
            # full final ordering (<= pool_size ids); which prefix was selected
            # is implied by the top_k config recorded in the run's config dump
            "sel": [it["sid"] for it in sorted(meta.get("items", []), key=lambda x: x["rank_final"])],
        }
        sigs = self._rr_sigs[env_idx] if env_idx < len(self._rr_sigs) else None
        if sigs is not None and sigs.get(pool) != sig:
            entry["items"] = meta.get("items")
            entry["alpha"] = meta.get("alpha")
            if "eta" in meta:
                entry["eta"] = meta.get("eta")
                entry["pool_N"] = meta.get("pool_N")
            sigs[pool] = sig
        rec.setdefault("rerank", []).append(entry)

    def note_block_chars(self, env_idx: int, n_chars: int) -> None:
        """Track the largest skill-block size this episode saw (proxy for
        prompt-length burden; per-turn detail is not worth the volume)."""
        if env_idx < len(self.records):
            rec = self.records[env_idx]
            rec["skill_block_chars"] = max(int(rec.get("skill_block_chars", 0)), int(n_chars))

    def any_injected_mask(self) -> List[bool]:
        """True for episodes that had at least one skill injected so far.

        Used as the new meaning of with_skills_mask: downstream consumers
        (metrics, reflection-candidate filtering, intrinsic-reward baseline)
        then read 'episodes with >=1 injected skill' vs 'zero-injection
        episodes' instead of the old fixed group halves.
        """
        return [len(r["skills_injected"]) > 0 for r in self.records]


def base_episode_records(
    batch_size: int,
    tasks: List[str],
    gamefiles: Optional[List[Any]],
    global_step: int,
    phase: str,
    rollout_n: int,
) -> List[Dict[str, Any]]:
    """Minimal per-episode records, independent of the skill system.

    Holds only what any arm can produce (task identity, group position, phase,
    step); the trainer joins success / n_turns after the rollout. Control arms
    (pure GRPO, template-only) use this so their episodes can be paired with the
    skill arm's episodes step by step; PerSkillInjector adds the skill fields on
    top of the same shape.
    """
    n = max(1, int(rollout_n))
    return [
        {
            "task_id": (gamefiles[i] if gamefiles is not None and i < len(gamefiles) else None),
            "task": tasks[i] if i < len(tasks) else "",
            "sample": i % n,
            "group": i // n,
            "phase": str(phase),
            "global_step": int(global_step),
        }
        for i in range(batch_size)
    ]


def per_skill_cfg(config) -> Dict[str, Any]:
    """Read the injection-mode config block; returns {} when not in per_skill mode."""
    som = (config.env.get("skills_only_memory") or {}) if hasattr(config, "env") else {}
    mgr = (som.get("management") or {}) if som else {}
    if (mgr.get("injection_mode") or "group_ab") != "per_skill":
        return {}
    return {
        "inject_prob": float(mgr.get("per_skill_inject_prob", 0.5)),
        "master_seed": int(mgr.get("coin_master_seed", 20260910)),
        "fixed_prob": bool(mgr.get("per_skill_fixed_prob", False)),
        "step_none_per_group": int(mgr.get("step_none_per_group", 0) or 0),
        "task_none_per_group": int(mgr.get("task_none_per_group", 0) or 0),
    }
