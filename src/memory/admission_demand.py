"""Demand-driven admission (v6.2 option C): the per-step admission cap protects the
attribution budget (each step yields about tasks x top_k units of task-level evidence,
shared by every admitted skill). When a task's retrieval slots are NOT filled, that
budget is unused, so admitting a skill for such a task dilutes nobody's evidence:

    a candidate bypasses the cap  <=>  its source task was offered fewer than top_k
                                       task skills in this step's rollouts.

No new constant (top_k already exists), no task families, self-terminating: once a
kind of task gets its slots filled, the cap takes over. Pure python (unit-testable).
"""
import re
from typing import Any, Dict, Iterable, List, Optional

_WS = re.compile(r"\s+")


def norm_task(text: Optional[str]) -> str:
    """Normalised task text used as the join key between episode records and candidates."""
    t = (text or "").split("\n\nCurrent observation:", 1)[0]
    return _WS.sub(" ", t).strip().rstrip(".").lower()


def task_offered_map(records: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """task text -> number of task skills offered to that task's episodes this step
    (max over the group's episodes; task-none episodes are still 'offered')."""
    out: Dict[str, int] = {}
    for rec in records or []:
        key = norm_task(rec.get("task"))
        if not key:
            continue
        n = sum(1 for k in (rec.get("skills_offered") or []) if str(k).startswith("task/"))
        out[key] = max(out.get(key, 0), n)
    return out


def mark_demand_exempt(candidates: List[Dict[str, Any]], offered: Dict[str, int], top_k: int) -> int:
    """Flag task-skill candidates whose source task had unmet retrieval demand. The flag
    (`_cap_exempt`) is consumed and removed by SkillsOnlyMemory.add_skills_v4. A candidate
    whose task cannot be found in this step's records is NOT exempt (cap applies)."""
    n = 0
    for c in candidates or []:
        if not isinstance(c, dict):
            continue
        key = norm_task(c.get("retrieval_obs"))
        got = offered.get(key) if key else None
        if got is not None and int(got) < int(top_k):
            c["_cap_exempt"] = True
            c["_cap_exempt_n"] = int(got)
            n += 1
    return n
