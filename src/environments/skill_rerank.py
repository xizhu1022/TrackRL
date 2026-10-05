"""
v3 rerank: score-informed reordering of the retrieval shortlist.

Position in the per-episode pipeline:
retrieval returns the similarity top-`pool_size` (threshold already applied
client-side) -> THIS module reorders them by a blend of similarity and the
skill's own two-arm utility -> the top `final_k` proceed to the per-skill
injection coin. This is the first place measured scores feed back into
skill exposure.

Spec (agreed with Jerry 2026-09-14):
- Both quantities are standardized WITHIN the shortlist before blending
  (raw similarity spans ~[0.70, 0.85] while utility spans ±0.1-0.3, so any
  raw-value weight below ~0.9 would de facto rank by utility alone).
- Evidence gate: a skill's utility joins the blend only when BOTH arms have
  >= `evidence_gate` (discounted) episodes; below the gate its utility term
  is neutral (0 after standardization) and it competes on similarity alone.
- Utility standardization uses only the gated-in cohort (>= 2 members,
  else everyone is neutral); z values are clamped to +/- `z_clamp` so a
  single outlier cannot dominate.
- Deterministic: ties broken by similarity desc, then original rank.
- Every rerank emits a compact meta record for the episode ledger so any
  other alpha/formula can be replayed offline without rerunning.
"""
import math
from typing import Any, Dict, List, Optional, Tuple


class SkillReranker:
    def __init__(
        self,
        alpha: float = 0.5,
        pool_size: int = 10,
        evidence_gate: float = 30.0,
        z_clamp: float = 2.0,
    ):
        self.alpha = float(alpha)
        self.pool_size = int(pool_size)
        self.evidence_gate = float(evidence_gate)
        self.z_clamp = float(z_clamp)
        # batch-level counters, read + reset by the trainer each step
        self.n_lists = 0
        self.n_changed = 0

    def reset_counters(self) -> None:
        self.n_lists = 0
        self.n_changed = 0

    @staticmethod
    def _z(values: List[float]) -> List[float]:
        n = len(values)
        if n < 2:
            return [0.0] * n
        mean = sum(values) / n
        var = sum((v - mean) ** 2 for v in values) / n
        if var < 1e-18:
            return [0.0] * n
        sd = var ** 0.5
        return [(v - mean) / sd for v in values]

    def rerank(
        self,
        skills: List[Dict[str, Any]],
        final_k: int,
        pool: str = "task",
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Return (selected top final_k skills, meta record or None).

        `skills` is the threshold-filtered shortlist from retrieval, in
        similarity order, each dict carrying `similarity`, `utility`,
        `arm_n_on`, `arm_n_off`. Skills without a similarity value keep
        their position ahead of the blend (never dropped silently).
        """
        if not skills:
            return skills, None
        if len(skills) <= final_k and len(skills) == 1:
            return list(skills), None

        sims = [float(s.get("similarity") or 0.0) for s in skills]
        gated_in = [
            float(s.get("arm_n_on", 0.0)) >= self.evidence_gate
            and float(s.get("arm_n_off", 0.0)) >= self.evidence_gate
            for s in skills
        ]
        utils = [float(s.get("utility") or 0.0) for s in skills]

        sim_z = self._z(sims)
        # utility standardized over the gated-in cohort only; others neutral
        cohort = [u for u, g in zip(utils, gated_in) if g]
        u_z = [0.0] * len(skills)
        if len(cohort) >= 2:
            cz = self._z(cohort)
            it = iter(cz)
            for i, g in enumerate(gated_in):
                if g:
                    u_z[i] = next(it)
        c = self.z_clamp
        sim_z = [max(-c, min(c, v)) for v in sim_z]
        u_z = [max(-c, min(c, v)) for v in u_z]

        scores = [self.alpha * sz + (1.0 - self.alpha) * uz for sz, uz in zip(sim_z, u_z)]
        order = sorted(range(len(skills)), key=lambda i: (-scores[i], -sims[i], i))
        selected_idx = order[:final_k]
        sim_top = list(range(min(final_k, len(skills))))  # input is similarity-ordered
        changed = set(selected_idx) != set(sim_top) or selected_idx != sim_top

        self.n_lists += 1
        if changed:
            self.n_changed += 1

        meta = {
            "alpha": self.alpha,
            "changed": bool(changed),
            "items": [
                {
                    "sid": skills[i].get("skill_id"),
                    "sim": round(sims[i], 4),
                    "u": round(utils[i], 4),
                    "gated": bool(not gated_in[i]),
                    "rank_sim": i,
                    "rank_final": (order.index(i)),
                }
                for i in range(len(skills))
            ],
        }
        return [skills[i] for i in selected_idx], meta


class Eq6Reranker:
    """v4 rerank: D2Skill paper Eq. 6 on the threshold-filtered shortlist.

    score(m) = alpha * sim_norm(m) + (1 - alpha) * (u_m + eta * sqrt(log(1 + N) / (1 + n_m)))

    sim_norm = (cos + 1) / 2; u_m, n_m (retrieval_count) and N (sum of
    retrieval_count over the pool) come from the CLIENT skill bank via
    `lookup`. Any utility/ucb/retrieval_score fields carried by the retrieval
    service response are ignored; only `similarity` is read from it. Same
    arithmetic as SkillsOnlyMemory._apply_simutil_ucb.
    """

    def __init__(self, lookup, alpha: float = 0.1, eta: float = 0.05, pool_size: int = 10):
        # lookup(pool: "task"|"step") -> (by_id: {skill_id: skill_dict}, N: int)
        self.lookup = lookup
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.pool_size = int(pool_size)
        self.n_lists = 0
        self.n_changed = 0

    def reset_counters(self) -> None:
        self.n_lists = 0
        self.n_changed = 0

    def rerank(
        self,
        skills: List[Dict[str, Any]],
        final_k: int,
        pool: str = "task",
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        if not skills:
            return skills, None
        by_id, N = self.lookup(pool)
        log_N = math.log(1 + N) if N > 0 else 0.0
        sims, utils, counts, bonus, scores = [], [], [], [], []
        for s in skills:
            sim = float(s.get("similarity") or 0.0)
            sk = by_id.get(s.get("skill_id")) or {}
            u = float(sk.get("utility", 0.0) or 0.0)
            n = int(sk.get("retrieval_count", 0) or 0)
            b = self.eta * math.sqrt(log_N / (1 + n)) if log_N > 0 else 0.0
            sim_norm = (sim + 1.0) / 2.0
            sims.append(sim); utils.append(u); counts.append(n); bonus.append(b)
            scores.append(self.alpha * sim_norm + (1.0 - self.alpha) * (u + b))
        order = sorted(range(len(skills)), key=lambda i: (-scores[i], -sims[i], i))
        selected_idx = order[:final_k]
        changed = selected_idx != list(range(min(final_k, len(skills))))
        self.n_lists += 1
        if changed:
            self.n_changed += 1
        meta = {
            "alpha": self.alpha,
            "eta": self.eta,
            "pool_N": int(N),
            "changed": bool(changed),
            "items": [
                {
                    "sid": skills[i].get("skill_id"),
                    "sim": round(sims[i], 6),
                    "u": round(utils[i], 6),
                    "n": counts[i],
                    "bonus": round(bonus[i], 6),
                    "score": round(scores[i], 6),
                    "rank_sim": i,
                    "rank_final": order.index(i),
                }
                for i in range(len(skills))
            ],
        }
        return [skills[i] for i in selected_idx], meta


def rerank_cfg(config) -> Dict[str, Any]:
    """Read the rerank config block; {} when disabled.

    management.rerank_mode: "v3" (standardized blend, default) | "eq6" (v4)."""
    som = (config.env.get("skills_only_memory") or {}) if hasattr(config, "env") else {}
    mgr = (som.get("management") or {}) if som else {}
    if not mgr.get("rerank_enabled", False):
        return {}
    mode = str(mgr.get("rerank_mode", "v3"))
    if mode == "eq6":
        return {
            "mode": "eq6",
            "alpha": float(mgr.get("rerank_alpha", 0.1)),
            "eta": float(mgr.get("rerank_eta", 0.05)),
            "pool_size": int(mgr.get("rerank_pool_size", 10)),
        }
    return {
        "mode": "v3",
        "alpha": float(mgr.get("rerank_alpha", 0.5)),
        "pool_size": int(mgr.get("rerank_pool_size", 10)),
        "evidence_gate": float(mgr.get("rerank_evidence_gate", 30)),
        "z_clamp": float(mgr.get("rerank_z_clamp", 2.0)),
    }
