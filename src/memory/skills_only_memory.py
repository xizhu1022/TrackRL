# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Lightweight skills-only memory system.

This is a simplified version of RetrievalMemory that only uses Claude-style skills
without the overhead of loading and indexing trajectory memories.

Supports two retrieval modes:
  - "template": keyword-based task type detection + return all task-specific skills
    (original behaviour, zero latency, no GPU needed)
  - "embedding": encode the task description with Qwen3-Embedding-0.6B and rank
    both general and task-specific skills by cosine similarity, so only the
    top-k most relevant ones are injected into the prompt
"""

import json
import math
import os
import re
from typing import Dict, Any, List, Optional, Tuple, Union
from .base import BaseMemory

# Defaults for dynamic memory management fields (missing => 0)
DEFAULT_UTILITY = 0.0
DEFAULT_RETRIEVAL_COUNT = 0
DEFAULT_LAST_RETRIEVAL_STEP = 0
DEFAULT_CREATED_AT_STEP = 0


# ---------------------------------------------------------------------------
# 2026-09-23 00:1x -- a reviewer. THE RETRIEVAL SERVER OOMs AND TAKES THE RUN WITH IT.
#
# the AppWorld SFT arms died with
#   requests.exceptions.HTTPError: 500 ... http://127.0.0.1:8044/retrieve_batch
# and the server's own log has the real cause:
#   torch.OutOfMemoryError: HIP out of memory. Tried to allocate 58.41 GiB
#     (GPU 0 has 255.98 GiB total, 1.52 GiB free, 102.48 GiB held by the trainer)
#
# The batch is 128 queries in EVERY AppWorld arm, and only the two w/SFT arms OOM -- so it is
# the query LENGTH, not the count: a step query carries the current observation, and
# `model.encode` batches by default (sentence-transformers uses batch_size=32), so one batch
# of long step queries allocates attention for all of them at once on a GPU the trainer is
# already using.
#
# This bounds the encoder's memory and CHANGES NO EMBEDDING: `encode` is per-item inference,
# so chunking alters padding and peak memory only, never the vectors. On OOM it halves the
# chunk and retries down to 1 rather than returning a 500 that kills a multi-day run.
# ---------------------------------------------------------------------------
_ENCODE_BATCH = max(1, int(os.environ.get("CAPEVOLVE_RETRIEVAL_ENCODE_BATCH", "16")))


def _encode_queries_chunked(model, texts, **kw):
    """model.encode with a bounded batch and an OOM-halving retry. Same vectors, less memory."""
    import numpy as _np
    bs = _ENCODE_BATCH
    while True:
        try:
            out = []
            for i in range(0, len(texts), bs):
                out.append(model.encode(texts[i:i + bs], batch_size=bs, **kw))
            if not out:
                return _np.zeros((0, 0))
            return _np.concatenate([_np.atleast_2d(o) for o in out], axis=0)
        except Exception as e:
            oom = ("out of memory" in str(e).lower()
                   or type(e).__name__ in ("OutOfMemoryError", "HIPOutOfMemoryError"))
            if not oom or bs <= 1:
                raise
            try:
                import torch as _t
                _t.cuda.empty_cache()
            except Exception:
                pass
            bs = max(1, bs // 2)
            print(f"[SkillsOnlyMemory] encode OOM -> retrying with batch_size={bs} "
                  f"({len(texts)} queries)", flush=True)


class SkillsOnlyMemory(BaseMemory):
    """
    Lightweight memory system that only uses Claude-style skills.

    Retrieval mode is controlled by the ``retrieval_mode`` constructor argument:

    * ``"template"`` (default) – keyword matching selects the task category;
      *all* task-specific skills for that category are returned, and the first
      ``top_k`` general skills are returned in document order.  No embedding
      model is needed.

    * ``"embedding"`` – the task description is encoded with a
      SentenceTransformer model (Qwen3-Embedding-0.6B by default).  Both
      general skills and task-specific skills (searched across **all**
      categories) are ranked by cosine similarity and the top-k are returned.
      Skill embeddings are pre-computed once and cached in memory.
    """

    # ------------------------------------------------------------------ #
    # Construction                                                         #
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        skills_json_path: Optional[str] = None,
        retrieval_mode: str = "template",
        embedding_model_path: Optional[str] = None,
        task_specific_top_k: Optional[int] = None,
        device: Optional[str] = None,
        skill_retrieval_service_url: Optional[Union[str, List[str]]] = None,
        num_gpus: int = 1,
        skill_text_for_retrieval: str = "full",
        load_initial_skills: bool = True,
        similarity_threshold: Optional[float] = None,
        skill_retrieval_timeout: int = 60,
        retrieval_top_2k: Optional[int] = None,
        retrieval_alpha: Optional[float] = None,
        retrieval_ucb_c: float = 0.5,
        eviction_enabled: bool = False,
    ):
        """
        Args:
            skills_json_path:     Path to Claude-style skills JSON file. Can be None when load_initial_skills=False.
            skill_retrieval_timeout: Timeout in seconds for remote retrieval HTTP requests (default 60).
            retrieval_mode:       ``"template"`` or ``"embedding"``.
            skill_text_for_retrieval: Which skill fields to use as document input.
                                  ``"full"`` = title + principle + when_to_apply (default);
                                  ``"when_to_apply"`` = only when_to_apply;
                                  ``"principle"`` = only principle.
            load_initial_skills:  If False, do not load from skills_json_path; start with empty skill bank.
            similarity_threshold: If set (embedding mode), only return skills with similarity >= this value.
            embedding_model_path: Local path (or HF model ID) for the
                                  SentenceTransformer embedding model.  Only
                                  used when ``retrieval_mode="embedding"`` and
                                  ``skill_retrieval_service_url`` is not set.
                                  Defaults to ``"Qwen/Qwen3-Embedding-0.6B"``.
            task_specific_top_k:  Maximum number of task-specific skills to
                                  return.  ``None`` means *return all* in
                                  template mode and use ``top_k`` (general
                                  skills count) in embedding mode.
            device:               Device for the embedding model when running
                                  in-process (e.g. ``"cuda:0"``, ``"cpu"``).
                                  Only used when ``retrieval_mode="embedding"``
                                  and ``skill_retrieval_service_url`` is None.
                                  Defaults to SentenceTransformer default (often cuda:0).
            skill_retrieval_service_url: If set, retrieval is done via HTTP
                                  to this URL or list of URLs (batch endpoint).
                                  When a list (e.g. 8 URLs for 8 GPUs), queries
                                  are split across URLs and requested in parallel
                                  (e.g. 128 queries -> 8×16 to 8 servers).
                                  No local embedding model is loaded.
            num_gpus:             When > 1 and not using remote URL, load this many
                                  embedding models on cuda:0..num_gpus-1 and
                                  encode query batches in parallel (one URL server
                                  can thus use multiple GPUs).
            retrieval_top_2k:     For SimUtil-UCB: take this many by similarity first (default 2*top_k).
            retrieval_alpha:     SimUtil-UCB: score = alpha*sim + (1-alpha)*(utility+UCB). None => similarity only.
            retrieval_ucb_c:      SimUtil-UCB exploration coefficient c.
            eviction_enabled:   When True, trainer may call ``evict_excess_skills`` at validation steps.
        """
        if retrieval_mode not in ("template", "embedding"):
            raise ValueError(
                f"retrieval_mode must be 'template' or 'embedding', got '{retrieval_mode}'"
            )

        if load_initial_skills:
            if not skills_json_path or not os.path.exists(skills_json_path):
                raise FileNotFoundError(f"Skills file not found: {skills_json_path}")
            with open(skills_json_path, 'r') as f:
                loaded = json.load(f)
            self.skills = {
                "task_skills": loaded.get("task_skills") or [],
                "step_skills": loaded.get("step_skills") or [],
            }
        else:
            self.skills = {"task_skills": [], "step_skills": []}
        self.skills.setdefault("task_skills", [])
        self.skills.setdefault("step_skills", [])

        self.retrieval_mode = retrieval_mode
        self.embedding_model_path = embedding_model_path or "Qwen/Qwen3-Embedding-0.6B"
        self.task_specific_top_k = task_specific_top_k
        self.device = device
        self._num_gpus = max(1, int(num_gpus)) if not getattr(num_gpus, "__iter__", None) else 1
        # Normalize to list of URLs for single or multi-server parallel retrieval
        raw_url = skill_retrieval_service_url
        if raw_url is None:
            self._retrieval_service_urls = None
        elif isinstance(raw_url, str):
            u = raw_url.strip()
            self._retrieval_service_urls = [u] if u else None
        else:
            # list, tuple, or OmegaConf ListConfig
            self._retrieval_service_urls = [str(u).strip() for u in raw_url if (u or "").strip()]
            if not self._retrieval_service_urls:
                self._retrieval_service_urls = None

        if skill_text_for_retrieval not in ("full", "when_to_apply", "principle"):
            raise ValueError(
                f"skill_text_for_retrieval must be 'full', 'when_to_apply', or 'principle', got '{skill_text_for_retrieval}'"
            )
        self._skill_text_for_retrieval = skill_text_for_retrieval
        self.load_initial_skills = load_initial_skills
        self.similarity_threshold = similarity_threshold
        self._retrieval_timeout = max(60, int(skill_retrieval_timeout))
        self._retrieval_top_2k = retrieval_top_2k
        self._retrieval_alpha = retrieval_alpha
        self._retrieval_ucb_c = float(retrieval_ucb_c)
        self._eviction_enabled = bool(eviction_enabled)

        # Lazy-initialised embedding state (only used in embedding mode, in-process)
        self._embedding_model = None
        self._embedding_models: Optional[List[Any]] = None  # when _num_gpus > 1
        # Caches for task_skills and step_skills (keyed by retrieval_obs)
        self._task_skill_embeddings_cache: Optional[Dict] = None
        self._step_skill_embeddings_cache: Optional[Dict] = None
        # v4 content-dedup embeddings keyed by (skill_id, "title\nprinciple")
        self._content_emb_cache: Dict[Any, Any] = {}

        self._normalize_all_skill_meta()
        n_tsk = len(self.skills.get('task_skills', []))
        n_stp = len(self.skills.get('step_skills', []))
        print(
            f"[SkillsOnlyMemory] Loaded skills: {n_tsk} task_skills, {n_stp} step_skills  "
            f"| retrieval_mode={retrieval_mode}"
            + (f" | remote={len(self._retrieval_service_urls)} server(s)" if self._retrieval_service_urls else "")
            + (f" | num_gpus={self._num_gpus}" if self._num_gpus > 1 else "")
        )

    def _normalize_skill_meta(self, skill: Dict[str, Any]) -> None:
        """Ensure dynamic memory fields exist; missing => 0. Modifies skill in place."""
        if skill.get("utility") is None:
            skill["utility"] = DEFAULT_UTILITY
        if skill.get("retrieval_count") is None:
            skill["retrieval_count"] = DEFAULT_RETRIEVAL_COUNT
        if skill.get("last_retrieval_step") is None:
            skill["last_retrieval_step"] = DEFAULT_LAST_RETRIEVAL_STEP
        if skill.get("created_at_step") is None:
            skill["created_at_step"] = DEFAULT_CREATED_AT_STEP
        # Two-arm counters for per-skill injection mode (discounted counts):
        # on-arm = episodes where the skill was offered AND injected,
        # off-arm = episodes where it was offered but NOT injected.
        for f in ("arm_n_on", "arm_s_on", "arm_n_off", "arm_s_off"):
            if skill.get(f) is None:
                skill[f] = 0.0
        # v4 within-group utility accumulators (discounted): effective group
        # count G, weight sum W, weighted difference sum S, weighted square sum Q.
        for f in ("util_G", "util_W", "util_S", "util_Q"):
            if skill.get(f) is None:
                skill[f] = 0.0
        # v5: undecayed evidence count (groups ever contributed); gates lifecycle exits.
        if skill.get("util_E") is None:
            skill["util_E"] = 0.0

    def _normalize_all_skill_meta(self) -> None:
        """Normalize utility/retrieval_count/last_retrieval_step/created_at_step for all skills in pool."""
        for s in self.skills.get("task_skills", []):
            self._normalize_skill_meta(s)
        for s in self.skills.get("step_skills", []):
            self._normalize_skill_meta(s)

    # ------------------------------------------------------------------ #
    # Embedding helpers                                                    #
    # ------------------------------------------------------------------ #

    def _get_embedding_model(self):
        """Lazy-load the SentenceTransformer model(s). When _num_gpus > 1, load one per GPU and return the first."""
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for embedding retrieval. "
                "Install with: pip install sentence-transformers"
            )
        # Prefer GPU when available; fall back to CPU
        target_device = self.device
        if not target_device:
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(target_device).startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"
            print(f"[SkillsOnlyMemory] CUDA not available, using CPU for embedding model.")

        if self._num_gpus > 1 and torch.cuda.is_available():
            if self._embedding_models is None:
                n = min(self._num_gpus, torch.cuda.device_count())
                print(f"[SkillsOnlyMemory] Loading {n} embedding models on cuda:0..{n-1}")
                self._embedding_models = [
                    SentenceTransformer(self.embedding_model_path, device=f"cuda:{i}")
                    for i in range(n)
                ]
                self._embedding_model = self._embedding_models[0]
                print(f"[SkillsOnlyMemory] {n} embedding models ready.")
            return self._embedding_models[0]
        if self._embedding_model is None:
            print(f"[SkillsOnlyMemory] Loading embedding model: {self.embedding_model_path} on {target_device}")
            self._embedding_model = SentenceTransformer(self.embedding_model_path, device=target_device)
            print(f"[SkillsOnlyMemory] Embedding model ready on {target_device}.")
        return self._embedding_model

    def _skill_to_text(self, skill: Dict[str, Any], mode: Optional[str] = None) -> str:
        """Build the text used as document input for retrieval. mode overrides self._skill_text_for_retrieval.
        If skill has non-empty 'retrieval_obs' (task+obs at error turn), use that for embedding (server/trainer auto-adapt)."""
        ro = (skill.get("retrieval_obs") or "").strip()
        if ro:
            return ro
        use = (mode or self._skill_text_for_retrieval)
        if use == "retrieval_obs":
            use = self._skill_text_for_retrieval
        if use == "when_to_apply":
            return (skill.get("when_to_apply") or "").strip()
        if use == "principle":
            return (skill.get("principle") or "").strip()
        parts = []
        for field in ("title", "principle", "when_to_apply"):
            val = (skill.get(field) or "").strip()
            if val:
                parts.append(val)
        return ". ".join(parts)

    def _skill_item_key(self, skill: Dict, index: int) -> str:
        """Stable key for cache reuse: skill_id if present, else index-based."""
        return (skill.get("skill_id") or f"_{index}")

    def replace_skills_keep_cache_incremental(self, new_skills: Dict[str, Any]) -> None:
        """
        Replace skill bank but keep embedding cache incremental when possible.
        When the new list is a prefix-preserving superset of the cached list (same skill_ids
        in order for the prefix), only encode the new tail and merge. Otherwise clear cache.
        Used by the retrieval server on reload_skills to avoid re-encoding the full set every sync.
        """
        import numpy as np
        new_skills = {
            "task_skills": new_skills.get("task_skills") or [],
            "step_skills": new_skills.get("step_skills") or [],
        }
        for pool, attr in [("task_skills", "_task_skill_embeddings_cache"), ("step_skills", "_step_skill_embeddings_cache")]:
            new_items = new_skills.get(pool, [])
            existing = getattr(self, attr, None)
            if not new_items:
                setattr(self, attr, None)
                continue
            cached_items = (existing.get("items", []) if existing else []) or []
            if not existing or len(cached_items) == 0 or len(new_items) < len(cached_items):
                setattr(self, attr, None)
                continue
            ids_cached = tuple(s.get("skill_id", f"_{i}") for i, s in enumerate(cached_items))
            ids_new_prefix = tuple(s.get("skill_id", f"_{i}") for i, s in enumerate(new_items[: len(cached_items)]))
            if ids_cached != ids_new_prefix:
                setattr(self, attr, None)
                continue
            tail = new_items[len(cached_items) :]
            if not tail:
                # Same list (or same length), just update items reference
                setattr(self, attr, {"items": list(new_items), "embeddings": existing["embeddings"]})
                continue
            # Encode only the tail and concatenate
            texts = [(s.get("retrieval_obs") or "").strip() or self._skill_to_text(s) for s in tail]
            model = self._get_embedding_model()
            tail_embs = model.encode(
                texts,
                batch_size=self._encode_batch_size(texts) or 32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            if hasattr(tail_embs, "shape") and len(tail_embs.shape) == 1:
                tail_embs = np.expand_dims(tail_embs, axis=0)
            old_embs = existing["embeddings"]
            merged = np.concatenate([old_embs, tail_embs], axis=0)
            setattr(self, attr, {"items": list(new_items), "embeddings": merged})
        self.skills = new_skills

    # --- ENCODE BATCH SIZING (2026-09-23, retrieval-server OOM) -----------------
    # `SentenceTransformer.encode` already defaults to batch_size=32 and already loops
    # in batches -- so "encode in sub-batches of 32", the fix approved on 2026-09-22,
    # would have changed 32 into 32 and fixed nothing. The driver is LENGTH, not count:
    # encode() pads each batch to its longest member, so attention costs roughly
    # batch x heads x seq^2. This arm's step_skills reach ~10.3k tokens (36149 chars)
    # and there are only 25 of them -- fewer than 32, so no count-based batching can
    # ever split that pool. That is how the single-GPU server asked for 23.94 GiB in
    # SDPA with 23.83 GiB free and died. task_skills, longest 311 chars,
    # has never crashed: same code, short texts.
    #
    # So size the batch from the LONGEST text. Budget is linear in tokens while the
    # cost is quadratic, which makes it conservative exactly where it must be.
    # Set SKILL_ENCODE_TOKEN_BUDGET=0 to restore the old unbatched-by-length behaviour.
    def _encode_batch_size(self, texts: List[str]) -> Optional[int]:
        try:
            budget = int(os.environ.get("SKILL_ENCODE_TOKEN_BUDGET", "16384"))
        except ValueError:
            budget = 16384
        if budget <= 0 or not texts:
            return None
        longest_chars = max((len(t) for t in texts), default=0)
        if longest_chars <= 0:
            return None
        # Prefer the real tokenizer; fall back to a chars/3.5 estimate if it is absent.
        longest_tokens = longest_chars / 3.5
        try:
            tok = getattr(self._get_embedding_model(), "tokenizer", None)
            if tok is not None:
                longest_tokens = max(
                    len(tok.encode(t, add_special_tokens=False)) for t in texts)
        except Exception:
            pass
        if longest_tokens <= 0:
            return None
        return max(1, min(32, int(budget // longest_tokens)))

    def _compute_pool_embeddings(self, pool: str) -> Optional[Dict]:
        """Compute and cache embeddings for task_skills or step_skills using retrieval_obs. pool is 'task_skills' or 'step_skills'.
        Reuses existing cache when skill set is unchanged (same length and same skill_ids order); cache is cleared on add_skills / load_skills / remove_skill."""
        import numpy as np
        items = self.skills.get(pool, [])
        attr = "_task_skill_embeddings_cache" if pool == "task_skills" else "_step_skill_embeddings_cache"
        existing = getattr(self, attr, None)
        if not items:
            if existing is None:
                setattr(self, attr, {"items": [], "embeddings": np.array([]).reshape(0, 0)})
            return getattr(self, attr)
        cached_items = existing.get("items", []) if existing else []
        if existing is not None and len(cached_items) == len(items):
            # Reuse only if skill_id sequence matches (avoid wrong reuse when same length but different content)
            ids_now = tuple(s.get("skill_id", f"_{i}") for i, s in enumerate(items))
            ids_cached = tuple(s.get("skill_id", f"_{i}") for i, s in enumerate(cached_items))
            if ids_now == ids_cached:
                return existing
        texts = [(s.get("retrieval_obs") or "").strip() or self._skill_to_text(s) for s in items]
        model = self._get_embedding_model()
        embeddings = model.encode(
            texts,
            batch_size=self._encode_batch_size(texts) or 32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if hasattr(embeddings, "shape") and len(embeddings.shape) == 1:
            embeddings = np.expand_dims(embeddings, axis=0)
        cache = {"items": list(items), "embeddings": embeddings}
        if pool == "task_skills":
            self._task_skill_embeddings_cache = cache
        else:
            self._step_skill_embeddings_cache = cache
        return cache

    def _apply_simutil_ucb(
        self,
        pool_name: str,
        indices_2k: List[int],
        sims_1d: "np.ndarray",
        top_k: int,
    ) -> List[int]:
        """
        From top-2k indices by similarity, compute score = alpha*sim + (1-alpha)*(utility+UCB)
        and return top_k indices by score. Uses pool's utility/retrieval_count.
        """
        import numpy as np
        items = self.skills.get(pool_name, [])
        alpha = self._retrieval_alpha
        c = self._retrieval_ucb_c
        if alpha is None or not indices_2k:
            return list(indices_2k[:top_k])
        N = sum(int(s.get("retrieval_count", 0)) for s in items)
        # When N=0 no skill has been retrieved yet; use log(2) so UCB is positive for exploration
        log_N = math.log(max(2, 1 + N)) if N >= 0 else math.log(2)
        scored: List[Tuple[float, int]] = []
        for idx in indices_2k:
            sim = float(sims_1d[idx])
            sim_norm = (sim + 1.0) / 2.0 if sim >= -1 else 0.0  # map [-1,1] -> [0,1]
            skill = items[idx] if 0 <= idx < len(items) else {}
            self._normalize_skill_meta(skill)
            u = float(skill.get("utility", 0))
            n = int(skill.get("retrieval_count", 0))
            denom = 1 + n
            exploration_bonus = c * (math.sqrt(log_N / denom) if log_N > 0 and denom > 0 else 0.0)
            score = alpha * sim_norm + (1.0 - alpha) * (u + exploration_bonus)
            scored.append((score, idx))
        scored.sort(key=lambda x: -x[0])
        return [idx for _, idx in scored[:top_k]]

    def _get_skill_ranking_meta(self, pool_name: str, idx: int, sim_val: float) -> Dict[str, Any]:
        """
        Return utility, UCB, and retrieval_score for a skill (for logging in retrieved_skills JSON).
        When retrieval_alpha is set: score = alpha*sim_norm + (1-alpha)*(utility+UCB).
        When not set: no UCB, retrieval_score = sim_norm (or similarity for display).
        """
        items = self.skills.get(pool_name, [])
        skill = items[idx] if 0 <= idx < len(items) else {}
        self._normalize_skill_meta(skill)
        u = float(skill.get("utility", 0))
        sim_norm = (float(sim_val) + 1.0) / 2.0 if float(sim_val) >= -1 else 0.0
        alpha = self._retrieval_alpha
        c = self._retrieval_ucb_c
        if alpha is None:
            return {"utility": u, "ucb": 0.0, "retrieval_score": sim_norm}
        n = int(skill.get("retrieval_count", 0))
        N = sum(int(s.get("retrieval_count", 0)) for s in items)
        # Standard UCB: use log(1+N). When N=0, log_N=0 and UCB naturally stays 0
        # without extra boosting or hard-forcing behavior.
        log_N = math.log(1 + N) if N > 0 else 0.0
        denom = 1 + n
        exploration_bonus = c * (math.sqrt(log_N / denom) if log_N > 0 and denom > 0 else 0.0)
        score = alpha * sim_norm + (1.0 - alpha) * (u + exploration_bonus)
        return {"utility": u, "ucb": exploration_bonus, "retrieval_score": score}

    def _enrich_remote_result_with_ranking_meta(
        self, result_list: List[Dict[str, Any]], pool_key: str
    ) -> List[Dict[str, Any]]:
        """
        After remote retrieval, attach utility/ucb/retrieval_score using **client's** pool
        so N = sum(retrieval_count) is from the client (updated by update_utilities_for_trajectory).
        Server-side N is often 0 until reload_skills, which would make recorded UCB always 0.
        """
        pool = "task_skills" if pool_key == "task_skills" else "step_skills"
        items = self.skills.get(pool, [])
        skill_id_to_idx = {s.get("skill_id"): i for i, s in enumerate(items) if s.get("skill_id")}
        for item in result_list:
            skills = item.get(pool_key, [])
            for sk in skills:
                sid = sk.get("skill_id")
                sim = sk.get("similarity")
                if sim is None:
                    continue
                sim_val = float(sim)
                if sid is not None and sid in skill_id_to_idx:
                    idx = skill_id_to_idx[sid]
                    meta = self._get_skill_ranking_meta(pool, idx, sim_val)
                else:
                    # Skill not in client pool (e.g. server has newer skills); still use client's N for UCB
                    meta = self._get_skill_ranking_meta_unknown_skill(pool, sim_val)
                sk.update(meta)
        return result_list

    def _get_skill_ranking_meta_unknown_skill(self, pool_name: str, sim_val: float) -> Dict[str, Any]:
        """UCB/score for a skill not in client pool: use client's N, n=0 (so UCB = c*sqrt(log_N))."""
        items = self.skills.get(pool_name, [])
        u = 0.0
        sim_norm = (float(sim_val) + 1.0) / 2.0 if float(sim_val) >= -1 else 0.0
        alpha = self._retrieval_alpha
        c = self._retrieval_ucb_c
        if alpha is None:
            return {"utility": u, "ucb": 0.0, "retrieval_score": sim_norm}
        n = 0
        N = sum(int(s.get("retrieval_count", 0)) for s in items)
        log_N = math.log(1 + N) if N > 0 else 0.0
        denom = 1 + n
        exploration_bonus = c * (math.sqrt(log_N / denom) if log_N > 0 and denom > 0 else 0.0)
        score = alpha * sim_norm + (1.0 - alpha) * (u + exploration_bonus)
        return {"utility": u, "ucb": exploration_bonus, "retrieval_score": score}

    def retrieve_task_skills_batch(
        self,
        task_descriptions: List[str],
        top_k: int = 6,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k task_skills for each task description (by retrieval_obs). Returns list of { task_skills: [...], query_text: task }."""
        pool = "task_skills"
        items = self.skills.get(pool, [])
        if not items:
            return [{"task_skills": [], "query_text": t} for t in task_descriptions]
        if self.retrieval_mode == "embedding" and self._retrieval_service_urls:
            timeout = getattr(self, "_retrieval_timeout", 60)
            return self._remote_retrieve_batch(
                task_descriptions, top_k=top_k, timeout=timeout, pool="task_skills"
            )
        if self.retrieval_mode == "embedding":
            import numpy as np
            cache = self._compute_pool_embeddings(pool)
            if cache["embeddings"].size == 0:
                return [{"task_skills": [], "query_text": t} for t in task_descriptions]
            model = self._get_embedding_model()
            query_embs = _encode_queries_chunked(
                model,
                task_descriptions,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            if hasattr(query_embs, "shape") and len(query_embs.shape) == 1:
                query_embs = np.expand_dims(query_embs, axis=0)
            sims = cache["embeddings"] @ query_embs.T
            top_2k = self._retrieval_top_2k if self._retrieval_top_2k is not None else max(2 * top_k, top_k + 1)
            top_2k = min(top_2k, len(cache["items"]))
            out = []
            for j in range(len(task_descriptions)):
                s = np.asarray(sims[:, j]).ravel()
                idx_2k = np.lexsort((-np.arange(len(s)), -s))[:top_2k].tolist()
                if self._retrieval_alpha is not None:
                    idx_final = self._apply_simutil_ucb(pool, idx_2k, s, top_k)
                else:
                    idx_final = idx_2k[:top_k]
                skills = []
                for i in idx_final:
                    sk = dict(cache["items"][int(i)])
                    sk["similarity"] = float(s[int(i)])
                    sk.update(self._get_skill_ranking_meta(pool, int(i), float(s[int(i)])))
                    if self.similarity_threshold is None or sk["similarity"] >= self.similarity_threshold:
                        skills.append(sk)
                out.append({"task_skills": skills, "query_text": task_descriptions[j]})
            return out
        # Template: return first top_k
        return [{"task_skills": [dict(s) for s in items[:top_k]], "query_text": t} for t in task_descriptions]

    def retrieve_step_skills_batch(
        self,
        query_texts: List[str],
        top_k: int = 6,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k step_skills for each query (task + Current observation: obs). Returns list of { step_skills: [...], query_text: query }."""
        pool = "step_skills"
        items = self.skills.get(pool, [])
        if not items:
            return [{"step_skills": [], "query_text": q} for q in query_texts]
        if self.retrieval_mode == "embedding" and self._retrieval_service_urls:
            timeout = getattr(self, "_retrieval_timeout", 60)
            return self._remote_retrieve_batch(
                query_texts, top_k=top_k, timeout=timeout, pool="step_skills"
            )
        if self.retrieval_mode == "embedding":
            import numpy as np
            cache = self._compute_pool_embeddings(pool)
            if cache["embeddings"].size == 0:
                return [{"step_skills": [], "query_text": q} for q in query_texts]
            model = self._get_embedding_model()
            query_embs = _encode_queries_chunked(
                model,
                query_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            if hasattr(query_embs, "shape") and len(query_embs.shape) == 1:
                query_embs = np.expand_dims(query_embs, axis=0)
            sims = cache["embeddings"] @ query_embs.T
            top_2k = self._retrieval_top_2k if self._retrieval_top_2k is not None else max(2 * top_k, top_k + 1)
            top_2k = min(top_2k, len(cache["items"]))
            out = []
            for j in range(len(query_texts)):
                s = np.asarray(sims[:, j]).ravel()
                idx_2k = np.lexsort((-np.arange(len(s)), -s))[:top_2k].tolist()
                if self._retrieval_alpha is not None:
                    idx_final = self._apply_simutil_ucb(pool, idx_2k, s, top_k)
                else:
                    idx_final = idx_2k[:top_k]
                skills = []
                for i in idx_final:
                    sk = dict(cache["items"][int(i)])
                    sk["similarity"] = float(s[int(i)])
                    sk.update(self._get_skill_ranking_meta(pool, int(i), float(s[int(i)])))
                    if self.similarity_threshold is None or sk["similarity"] >= self.similarity_threshold:
                        skills.append(sk)
                out.append({"step_skills": skills, "query_text": query_texts[j]})
            return out
        return [{"step_skills": [dict(s) for s in items[:top_k]], "query_text": q} for q in query_texts]

    def _remote_retrieve_batch(
        self,
        task_descriptions: List[str],
        top_k: int = 6,
        timeout: Optional[int] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Call the skill retrieval HTTP service(s) for batch retrieval.
        When multiple URLs are configured, queries are split across URLs and
        requested in parallel (e.g. 128 queries, 8 servers -> 8×16 concurrent).
        """
        import requests
        from concurrent.futures import ThreadPoolExecutor, as_completed

        timeout = timeout if timeout is not None else self._retrieval_timeout
        urls = self._retrieval_service_urls
        n = len(urls)

        def _normalize_url(u: str) -> str:
            u = u.rstrip("/")
            return u if "/retrieve_batch" in u else f"{u}/retrieve_batch"

        def _request_one(url: str, queries: List[str], pool: Optional[str] = None) -> List[Dict[str, Any]]:
            payload = {
                "queries": queries,
                "top_k": top_k,
                "task_specific_top_k": kwargs.get("task_specific_top_k") or self.task_specific_top_k,
                "skill_text_for_retrieval": kwargs.get("skill_text_for_retrieval") or self._skill_text_for_retrieval,
            }
            if pool is not None:
                payload["pool"] = pool
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if "result" in data:
                return data["result"]
            return data

        if n == 0:
            return []

        def _apply_threshold_to_pool_result(result_list: List[Dict[str, Any]], pool_key: str) -> List[Dict[str, Any]]:
            """After remote retrieval, filter by similarity_threshold on client (server does not apply it)."""
            if self.similarity_threshold is None or not result_list:
                return result_list
            out_filtered = []
            for item in result_list:
                skills = item.get(pool_key, [])
                filtered = [s for s in skills if s.get("similarity") is not None and s["similarity"] >= self.similarity_threshold]
                out_filtered.append({**item, pool_key: filtered})
            return out_filtered

        raw = _request_one(_normalize_url(urls[0]), task_descriptions, kwargs.get("pool")) if n == 1 else None
        if n == 1:
            pool = kwargs.get("pool")
            pool_key = "task_skills" if pool == "task_skills" else "step_skills"
            if raw is not None:
                raw = self._enrich_remote_result_with_ranking_meta(raw, pool_key)
            if pool == "task_skills" and raw is not None:
                return _apply_threshold_to_pool_result(raw, "task_skills")
            if pool == "step_skills" and raw is not None:
                return _apply_threshold_to_pool_result(raw, "step_skills")
            return raw if raw is not None else []

        # Split queries across URLs (e.g. 128 -> 8 chunks of 16)
        size = len(task_descriptions)
        chunk_size = (size + n - 1) // n
        chunks = [
            task_descriptions[i : i + chunk_size]
            for i in range(0, size, chunk_size)
        ]
        # Pad to n chunks so we have one chunk per URL
        while len(chunks) < n:
            chunks.append([])
        chunks = chunks[:n]

        results_by_idx: List[Optional[List[Dict[str, Any]]]] = [None] * n
        with ThreadPoolExecutor(max_workers=n) as executor:
            pool = kwargs.get("pool")
            futures = {
                executor.submit(_request_one, _normalize_url(urls[i]), chunks[i], pool): i
                for i in range(n)
                if chunks[i]
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                results_by_idx[idx] = fut.result()
        # Concatenate in order to preserve query order
        out = []
        for i in range(n):
            if results_by_idx[i] is not None:
                out.extend(results_by_idx[i])
        pool = kwargs.get("pool")
        pool_key = "task_skills" if pool == "task_skills" else "step_skills"
        if out:
            out = self._enrich_remote_result_with_ranking_meta(out, pool_key)
        if pool == "task_skills" and out:
            return _apply_threshold_to_pool_result(out, "task_skills")
        if pool == "step_skills" and out:
            return _apply_threshold_to_pool_result(out, "step_skills")
        return out

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def format_for_prompt(self, retrieved_memories: Dict[str, Any]) -> str:
        """
        Format retrieved skills (task_skills + step_skills) into a string for prompt injection.
        """
        sections = []
        task_skills = retrieved_memories.get('task_skills', [])
        if task_skills:
            lines = ["### Task-level experience (for this kind of task)"]
            for skill in task_skills:
                title = skill.get('title', '')
                principle = skill.get('principle', '')
                # when = skill.get('when_to_apply', '')
                lines.append(f"- **{title}**: {principle}")
                # if when:
                #     lines.append(f"  _Apply when: {when}_")
            sections.append("\n".join(lines))
        step_skills = retrieved_memories.get('step_skills', [])
        if step_skills:
            lines = ["### Step-level experience (relevant to current situation)"]
            for skill in step_skills:
                title = skill.get('title', '')
                principle = skill.get('principle', '')
                # when = skill.get('when_to_apply', '')
                lines.append(f"- **{title}**: {principle}")
                # if when:
                #     lines.append(f"  _Apply when: {when}_")
            sections.append("\n".join(lines))
        return "\n\n".join(sections) if sections else "No relevant skills found for this task."

    # ------------------------------------------------------------------ #
    # BaseMemory interface (not used in skills-only memory)               #
    # ------------------------------------------------------------------ #

    def reset(self, batch_size: int):
        pass

    def store(self, record: Dict[str, List[Any]]):
        pass

    def fetch(self, step: int):
        pass

    def __len__(self):
        return len(self.skills.get('task_skills', [])) + len(self.skills.get('step_skills', []))

    def __getitem__(self, idx: int):
        return self.skills

    # ------------------------------------------------------------------ #
    # Dynamic update methods                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_skill_text(s: Any) -> str:
        if s is None:
            return ""
        t = str(s).strip().lower()
        return re.sub(r"\s+", " ", t)

    def _skill_content_fingerprint(self, skill: Dict[str, Any]) -> str:
        """
        Content key for deduplication: same title/principle/when_to_apply/retrieval_obs
        => same skill (LLM often re-emits identical skills with new IDs across updates).
        """
        parts = [
            self._normalize_skill_text(skill.get("retrieval_obs")),
            self._normalize_skill_text(skill.get("title")),
            self._normalize_skill_text(skill.get("principle")),
            self._normalize_skill_text(skill.get("when_to_apply")),
        ]
        return "\x00".join(parts)

    def _pool_content_fingerprints(self, pool_name: str) -> set:
        seen = set()
        for s in self.skills.get(pool_name, []):
            fp = self._skill_content_fingerprint(s)
            if fp:
                seen.add(fp)
        return seen

    def _all_skill_records(self, pool_name: str) -> List[Dict[str, Any]]:
        """Active skills of a pool plus archived (deleted / deactivated) ones that
        came from it, so new ids never reuse an archived id."""
        out = list(self.skills.get(pool_name, []))
        for arch in ("deleted_skills", "deactivated_skills"):
            for s in self.skills.get(arch, []) or []:
                if s.get("deleted_from", s.get("deactivated_from")) == pool_name:
                    out.append(s)
        return out

    def _next_task_skill_id(self) -> str:
        """Return next task_xxx id (task_001, task_002, ...)."""
        pool = self._all_skill_records("task_skills")
        max_n = 0
        for s in pool:
            sid = (s.get("skill_id") or "")
            if sid.startswith("task_"):
                try:
                    max_n = max(max_n, int(sid[5:].lstrip("0") or "0"))
                except ValueError:
                    pass
        return f"task_{max_n + 1:03d}"

    def _next_step_skill_id(self) -> str:
        """Return next step_xxx id (step_001, step_002, ...)."""
        pool = self._all_skill_records("step_skills")
        max_n = 0
        for s in pool:
            sid = (s.get("skill_id") or "")
            if sid.startswith("step_"):
                try:
                    max_n = max(max_n, int(sid[5:].lstrip("0") or "0"))
                except ValueError:
                    pass
        return f"step_{max_n + 1:03d}"

    def add_skills(
        self,
        new_skills: List[Dict],
        category: str = 'task',
        created_at_step: Optional[int] = None,
        dedupe_by_content: bool = True,
    ) -> int:
        """
        Add new skills to the bank. category must be 'task' or 'step'.

        Args:
            new_skills: List of skill dicts (title, principle, when_to_apply; retrieval_obs set by caller).
            category:   'task' -> task_skills; 'step' -> step_skills.
            created_at_step: Optional global step when adding (for created_at_step field); default 0.
            dedupe_by_content: If True, skip skills whose normalized content matches an existing
                or already-added skill in the same pool (avoids task_090 vs task_100 duplicates).

        Returns:
            Number of skills actually added (duplicates skipped).
        """
        if category not in ("task", "step"):
            raise ValueError(f"category must be 'task' or 'step', got {category!r}")
        step = created_at_step if created_at_step is not None else DEFAULT_CREATED_AT_STEP
        added = 0
        skipped_content = 0
        existing_ids = self._get_all_skill_ids()
        pool_name = "task_skills" if category == "task" else "step_skills"
        content_keys = self._pool_content_fingerprints(pool_name) if dedupe_by_content else set()
        for skill in new_skills:
            skill = dict(skill)
            skill.setdefault("utility", DEFAULT_UTILITY)
            skill.setdefault("retrieval_count", DEFAULT_RETRIEVAL_COUNT)
            skill.setdefault("last_retrieval_step", DEFAULT_LAST_RETRIEVAL_STEP)
            # When created_at_step is provided by the caller, always overwrite it
            # with the current training step to avoid stale 0 values from LLM/templates.
            if created_at_step is not None:
                skill["created_at_step"] = int(created_at_step)
            else:
                skill.setdefault("created_at_step", step)
            fp = self._skill_content_fingerprint(skill) if dedupe_by_content else ""
            if dedupe_by_content and fp in content_keys:
                skipped_content += 1
                continue
            if category == "task":
                skill["skill_id"] = skill.get("skill_id") or self._next_task_skill_id()
                if skill["skill_id"] in existing_ids:
                    continue
                self.skills.setdefault("task_skills", []).append(skill)
                existing_ids.add(skill["skill_id"])
                if dedupe_by_content:
                    content_keys.add(fp)
                self._task_skill_embeddings_cache = None
            else:
                skill["skill_id"] = skill.get("skill_id") or self._next_step_skill_id()
                if skill["skill_id"] in existing_ids:
                    continue
                self.skills.setdefault("step_skills", []).append(skill)
                existing_ids.add(skill["skill_id"])
                if dedupe_by_content:
                    content_keys.add(fp)
                self._step_skill_embeddings_cache = None
            added += 1
        if skipped_content:
            print(f"[SkillsOnlyMemory] Skipped {skipped_content} skill(s) (duplicate content in {pool_name})")
        return added

    def remove_skill(self, skill_id: str) -> bool:
        """Remove a skill by ID and invalidate the embedding cache."""
        removed = False
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            self.skills[pool_name] = [s for s in pool if s.get("skill_id") != skill_id]
            if len(self.skills[pool_name]) < len(pool):
                removed = True
                if pool_name == "task_skills":
                    self._task_skill_embeddings_cache = None
                else:
                    self._step_skill_embeddings_cache = None
        if removed:
            print(f"[SkillsOnlyMemory] Removed skill: {skill_id}")
        return removed

    def evict_excess_skills(
        self,
        current_step: int,
        max_task_skills: Optional[int] = None,
        max_step_skills: Optional[int] = None,
        protect_recent_steps: int = 0,
        score_c: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Shrink task_skills / step_skills pools when over max size.

        Deletion order: among skills **not** created in the last ``protect_recent_steps``
        (i.e. ``created_at_step <= current_step - protect_recent_steps``), sort by
        ``utility + score_c * ucb_bonus`` **ascending** (smallest first), where
        ``ucb_bonus`` uses the same formula as retrieval: ``c * sqrt(log(1+N)/(1+n))``
        per pool with ``N = sum(retrieval_count)``, ``n = skill's retrieval_count``.

        Returns:
            Dict with removed skill records and counts for logging / JSON audit.
        """
        out: Dict[str, Any] = {
            "current_step": int(current_step),
            "removed": [],
            "task_skills_before": 0,
            "task_skills_after": 0,
            "step_skills_before": 0,
            "step_skills_after": 0,
            "warnings": [],
        }
        c_ucb = float(self._retrieval_ucb_c)
        protect_recent_steps = max(0, int(protect_recent_steps))
        try:
            score_c = float(score_c)
            if math.isnan(score_c) or math.isinf(score_c):
                score_c = 1.0
        except (TypeError, ValueError):
            score_c = 1.0
        cutoff_created = int(current_step) - protect_recent_steps

        def _evict_pool(pool_name: str, max_size: Optional[int]) -> None:
            pool = self.skills.get(pool_name, [])
            key_before = f"{pool_name.replace('_skills', '')}_skills_before"
            key_after = f"{pool_name.replace('_skills', '')}_skills_after"
            if max_size is None or max_size < 0:
                n = len(pool)
                out[key_before] = out[key_after] = n
                return
            out[key_before] = len(pool)
            if len(pool) <= max_size:
                out[key_after] = len(pool)
                return
            excess = len(pool) - max_size
            N = sum(int(s.get("retrieval_count", 0)) for s in pool)
            log_N = math.log(1 + N) if N > 0 else 0.0
            # Always delete by index. Deleting by skill_id can over-delete when
            # duplicate skill_id values exist in the pool.
            candidates: List[Tuple[float, int, Dict[str, Any]]] = []
            for idx, skill in enumerate(pool):
                if not isinstance(skill, dict):
                    continue
                try:
                    self._normalize_skill_meta(skill)
                    created = int(skill.get("created_at_step", 0) or 0)
                    if created > cutoff_created:
                        continue
                    u = float(skill.get("utility", 0))
                    if math.isnan(u) or math.isinf(u):
                        u = 0.0
                    n = int(skill.get("retrieval_count", 0))
                    denom = 1 + n
                    ucb_bonus = c_ucb * (math.sqrt(log_N / denom) if log_N > 0 and denom > 0 else 0.0)
                    sort_key = u + score_c * ucb_bonus
                    if math.isnan(sort_key) or math.isinf(sort_key):
                        sort_key = u
                    candidates.append((sort_key, idx, skill))
                except (TypeError, ValueError):
                    continue
            candidates.sort(key=lambda x: x[0])
            picked = candidates[:excess]
            remove_idx = {c[1] for c in picked}
            if len(picked) < excess:
                out["warnings"].append(
                    f"{pool_name}: need_remove={excess} but only {len(picked)} deletable "
                    f"(protected by recent_steps={protect_recent_steps}); pool may stay above max."
                )
            if not picked:
                out[key_after] = len(pool)
                return

            self.skills[pool_name] = [s for i, s in enumerate(pool) if i not in remove_idx]
            if pool_name == "task_skills":
                self._task_skill_embeddings_cache = None
            else:
                self._step_skill_embeddings_cache = None
            for sort_key, pidx, skill in picked:
                try:
                    sk = float(sort_key)
                    if math.isnan(sk) or math.isinf(sk):
                        sk = 0.0
                except (TypeError, ValueError):
                    sk = 0.0
                try:
                    uu = float(skill.get("utility", 0) or 0)
                    if math.isnan(uu) or math.isinf(uu):
                        uu = 0.0
                except (TypeError, ValueError):
                    uu = 0.0
                try:
                    rc = int(skill.get("retrieval_count", 0) or 0)
                except (TypeError, ValueError):
                    rc = 0
                try:
                    cas = int(skill.get("created_at_step", 0) or 0)
                except (TypeError, ValueError):
                    cas = 0
                out["removed"].append(
                    {
                        "pool": pool_name,
                        "pool_index": int(pidx),
                        "skill_id": skill.get("skill_id") or f"(no_id_index={pidx})",
                        "title": (str(skill.get("title") or ""))[:500],
                        "utility": uu,
                        "retrieval_count": rc,
                        "created_at_step": cas,
                        "eviction_sort_key": sk,
                    }
                )
            out[key_after] = len(self.skills[pool_name])
            print(
                f"[SkillsOnlyMemory] Evicted {len(picked)} from {pool_name} "
                f"({out[key_before]} -> {out[key_after]}, max={max_size})"
            )

        _evict_pool("task_skills", max_task_skills)
        _evict_pool("step_skills", max_step_skills)
        return out

    def update_utilities_for_trajectory(
        self,
        skill_ids: List[str],
        credit: float,
        global_step: int,
        beta: float,
    ) -> int:
        """
        Update utility (EMA), retrieval_count, and last_retrieval_step for each skill
        that was retrieved in a trajectory. Used after rollout: credit = success (or success - baseline).

        new_utility = (1 - beta) * current_utility + beta * credit;
        retrieval_count += 1; last_retrieval_step = global_step.

        Args:
            skill_ids: Unique skill_id list (task + step skills retrieved in this trajectory).
            credit: Single credit for this trajectory (e.g. success 0/1 or success - success_baseline).
            global_step: Current training step.
            beta: EMA step size (e.g. 0.05--0.3).

        Returns:
            Number of skills updated.
        """
        if not skill_ids or beta <= 0:
            return 0
        seen: set = set()
        updated = 0
        for pool_name in ("task_skills", "step_skills"):
            for skill in self.skills.get(pool_name, []):
                sid = skill.get("skill_id")
                if sid not in skill_ids or sid in seen:
                    continue
                seen.add(sid)
                self._normalize_skill_meta(skill)
                u = float(skill.get("utility", 0))
                skill["utility"] = (1.0 - beta) * u + beta * credit
                skill["retrieval_count"] = int(skill.get("retrieval_count", 0)) + 1
                skill["last_retrieval_step"] = global_step
                updated += 1
        return updated

    def update_two_arm_from_records(
        self,
        records: List[Dict[str, Any]],
        global_step: int,
        gamma: float,
        set_utility: bool = True,
    ) -> int:
        """
        Per-skill injection mode: replace the EMA utility update with a two-arm
        counter update from this step's episode records. Called once per training
        step.

        1) All counters are discounted by `gamma` (older evidence fades as the
           policy changes; effective window ~= 1/(1-gamma) steps).
        2) For every episode record and every skill it OFFERED (retrieved as a
           candidate): if the skill was injected, its on-arm counters grow by
           (1, success); otherwise its off-arm counters grow the same way.
           retrieval_count / last_retrieval_step keep their original semantics
           (one count per offering episode), so eviction and the UCB bonus in
           reranking read the same fields as before.
        3) utility = on-arm success rate - off-arm success rate, once both arms
           have at least one (discounted) observation; until then it stays at
           its current value (0 for new skills).

        Record keys are pool-prefixed skill ids ("task/<id>", "step/<id>").
        Returns the number of arm increments applied.
        """
        # 1) discount
        for pool_name in ("task_skills", "step_skills"):
            for skill in self.skills.get(pool_name, []):
                self._normalize_skill_meta(skill)
                for f in ("arm_n_on", "arm_s_on", "arm_n_off", "arm_s_off"):
                    skill[f] = float(skill.get(f, 0.0)) * float(gamma)
        # 2) index and increment
        by_key: Dict[str, Dict[str, Any]] = {}
        for pool_name, prefix in (("task_skills", "task"), ("step_skills", "step")):
            for skill in self.skills.get(pool_name, []):
                sid = skill.get("skill_id")
                if sid:
                    by_key[f"{prefix}/{sid}"] = skill
        increments = 0
        for rec in records or []:
            if rec.get("success") is None:
                continue
            win = 1.0 if rec.get("success") else 0.0
            injected = set(rec.get("skills_injected") or [])
            for key in (rec.get("skills_offered") or []):
                skill = by_key.get(key)
                if skill is None:
                    continue  # evicted between rollout and update
                if key in injected:
                    skill["arm_n_on"] = float(skill["arm_n_on"]) + 1.0
                    skill["arm_s_on"] = float(skill["arm_s_on"]) + win
                else:
                    skill["arm_n_off"] = float(skill["arm_n_off"]) + 1.0
                    skill["arm_s_off"] = float(skill["arm_s_off"]) + win
                skill["retrieval_count"] = int(skill.get("retrieval_count", 0)) + 1
                skill["last_retrieval_step"] = global_step
                increments += 1
        # 3) recompute utility (v4: utility comes from update_within_group_from_records)
        if not set_utility:
            return increments
        for pool_name in ("task_skills", "step_skills"):
            for skill in self.skills.get(pool_name, []):
                n_on = float(skill.get("arm_n_on", 0.0))
                n_off = float(skill.get("arm_n_off", 0.0))
                if n_on >= 1.0 and n_off >= 1.0:
                    skill["utility"] = (float(skill.get("arm_s_on", 0.0)) / n_on
                                        - float(skill.get("arm_s_off", 0.0)) / n_off)
        return increments

    @staticmethod
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def run_lifecycle_v2(
        self,
        global_step: int,
        mastery_gate: float = 30,
        delete_gate: float = 50,
        floor: int = 8,
        p_min: float = 0.05,
        p_max: float = 0.95,
        deact_conf: float = 0.9,
        deact_thresh: float = 0.7,
        deact_floor_streak: int = 5,
        deact_conf_streak_mode: bool = False,
        del_util_thresh: float = 0.05,
        del_conf: float = 0.9,
        del_mastery: float = 0.3,
        prog_window: int = 10,
        bank_cap: int = 32,
        stall_limit: int = 5,
    ) -> Dict[str, Any]:
        """v2 lifecycle (rules-and-gates table).

        Per skill, from the two-arm counters:
        - mastery = Beta-posterior mean of the CONTROL arm success rate;
        - learning progress = mastery change over the last `prog_window` steps;
        - injection probability = clip(1 - mastery, p_min, p_max), only once the
          control arm has >= mastery_gate episodes; below the gate stays 0.5;
        - deactivation: P(mastery > deact_thresh) > deact_conf AND the injection
          probability has sat at its floor for `deact_floor_streak` consecutive
          steps -> moved out of the active pool into skills["deactivated_skills"];
        - deletion (all four): P(utility < del_util_thresh) > del_conf;
          mastery < del_mastery; learning progress ~ 0 (change within 2 joint
          standard errors across a full window); control arm >= delete_gate.
          Never below `floor` skills per pool.
        - capacity-stall fallback: a pool at bank_cap with no deletion for
          `stall_limit` consecutive steps evicts its least-retrieved skill
          (candidacy count, never the score) to free the admission lane.
        Returns an event dict for logging/observability.
        """
        events: Dict[str, Any] = {"annealed": 0, "deactivated": [], "deleted": [],
                                  "stall_evicted": [], "gated": 0}
        stall = self.skills.setdefault("_admission_stall", {"task_skills": 0, "step_skills": 0})
        self.skills.setdefault("deactivated_skills", [])
        # Full-text archive of removed skills, so a human (or model) can later
        # judge whether the mechanism deleted genuinely useful skills.
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            deleted_this_step = False
            removed_this_pool = 0  # deactivated + deleted in THIS pool (floor accounting)
            keep: List[Dict[str, Any]] = []
            for skill in pool:
                self._normalize_skill_meta(skill)
                n_off = float(skill.get("arm_n_off", 0.0)); s_off = float(skill.get("arm_s_off", 0.0))
                n_on = float(skill.get("arm_n_on", 0.0)); s_on = float(skill.get("arm_s_on", 0.0))
                m_mean = (1.0 + s_off) / (2.0 + n_off)
                m_se = math.sqrt(max(m_mean * (1 - m_mean), 1e-9) / (3.0 + n_off))
                skill["mastery_mean"] = round(m_mean, 4)
                skill["mastery_se"] = round(m_se, 4)
                hist = skill.setdefault("mastery_hist", [])
                hist.append([int(global_step), round(m_mean, 4), round(m_se, 4)])
                if len(hist) > prog_window + 2:
                    del hist[0:len(hist) - (prog_window + 2)]
                # learning progress ~ 0 test (needs a full window)
                prog_flat = False
                if len(hist) >= 2 and hist[-1][0] - hist[0][0] >= prog_window:
                    dm = hist[-1][1] - hist[0][1]
                    joint = 2.0 * math.sqrt(hist[-1][2] ** 2 + hist[0][2] ** 2)
                    prog_flat = abs(dm) <= joint
                    skill["progress_per_step"] = round(dm / max(1, hist[-1][0] - hist[0][0]), 5)
                # annealed injection probability behind the evidence gate
                if n_off >= mastery_gate:
                    p = max(p_min, min(p_max, 1.0 - m_mean))
                    skill["inject_prob"] = round(p, 3)
                    events["annealed"] += 1
                    skill["p_floor_streak"] = int(skill.get("p_floor_streak", 0)) + 1 if p <= p_min + 1e-9 else 0
                else:
                    skill["inject_prob"] = 0.5
                    skill["p_floor_streak"] = 0
                    events["gated"] += 1
                # deactivation. Two modes:
                # - default (v2-identical): confidence condition AND the inject
                #   probability has sat at its floor for `deact_floor_streak` steps;
                # - deact_conf_streak_mode (approved simplification, 2026-09-14,
                #   config-gated for the version after v3): the confidence
                #   condition alone, held `deact_floor_streak` consecutive steps
                #   (decoupled from the probability clip values).
                if n_off >= mastery_gate and m_se > 0:
                    p_mastered = 1.0 - self._norm_cdf((deact_thresh - m_mean) / m_se)
                    if deact_conf_streak_mode:
                        skill["conf_streak"] = int(skill.get("conf_streak", 0)) + 1 if p_mastered > deact_conf else 0
                        deact_now = int(skill.get("conf_streak", 0)) >= deact_floor_streak
                    else:
                        deact_now = p_mastered > deact_conf and int(skill.get("p_floor_streak", 0)) >= deact_floor_streak
                    if deact_now:
                        skill["deactivated_at"] = int(global_step)
                        skill["deactivated_from"] = pool_name
                        self.skills["deactivated_skills"].append(skill)
                        events["deactivated"].append(f"{pool_name[:4]}/{skill.get('skill_id')}")
                        removed_this_pool += 1
                        continue
                # deletion (four conditions, floor-protected; floor counts the
                # skills that will remain ACTIVE in this pool after this pass)
                if (len(pool) - removed_this_pool > floor and n_off >= delete_gate
                        and n_on >= 1 and m_mean < del_mastery and prog_flat):
                    u = s_on / max(n_on, 1e-9) - s_off / max(n_off, 1e-9)
                    u_se = math.sqrt(max((s_on / max(n_on, 1e-9)) * (1 - s_on / max(n_on, 1e-9)), 1e-9) / n_on
                                     + max(m_mean * (1 - m_mean), 1e-9) / n_off)
                    p_useless = self._norm_cdf((del_util_thresh - u) / max(u_se, 1e-9))
                    if p_useless > del_conf:
                        skill["deleted_at"] = int(global_step)
                        skill["deleted_from"] = pool_name
                        skill["deleted_reason"] = f"u={u:+.3f} p_useless={p_useless:.2f} m={m_mean:.2f}"
                        self.skills["deleted_skills"].append(skill)
                        events["deleted"].append(
                            f"{pool_name[:4]}/{skill.get('skill_id')} u={u:+.3f} m={m_mean:.2f}")
                        deleted_this_step = True
                        removed_this_pool += 1
                        continue
                keep.append(skill)
            self.skills[pool_name] = keep
            if removed_this_pool:
                if pool_name == "task_skills":
                    self._task_skill_embeddings_cache = None
                else:
                    self._step_skill_embeddings_cache = None
            # capacity-stall bookkeeping
            if len(keep) >= bank_cap and not deleted_this_step:
                stall[pool_name] = int(stall.get(pool_name, 0)) + 1
            else:
                stall[pool_name] = 0
        return events

    def admit_with_throttle(self, pool_name: str, skill: Dict[str, Any],
                            bank_cap: int, stall_limit: int) -> str:
        """Admission lane for v2: one candidate per pool per step arrives here.
        Returns 'admitted' | 'stall_evicted_then_admitted' | 'skipped_full'."""
        pool = self.skills.setdefault(pool_name, [])
        stall = self.skills.setdefault("_admission_stall", {"task_skills": 0, "step_skills": 0})
        cache_attr = ("_task_skill_embeddings_cache" if pool_name == "task_skills"
                      else "_step_skill_embeddings_cache")
        if len(pool) < bank_cap:
            pool.append(skill)
            setattr(self, cache_attr, None)
            return "admitted"
        if int(stall.get(pool_name, 0)) >= stall_limit:
            # evict the least-retrieved active skill (candidacy count, never the score)
            idx = min(range(len(pool)), key=lambda i: int(pool[i].get("retrieval_count", 0)))
            evicted = pool.pop(idx)
            evicted["stall_evicted_at"] = True
            evicted["deleted_from"] = pool_name
            evicted["deleted_reason"] = "capacity_stall_eviction (min retrieval_count)"
            self.skills.setdefault("deleted_skills", []).append(evicted)
            pool.append(skill)
            stall[pool_name] = 0
            setattr(self, cache_attr, None)
            return f"stall_evicted_then_admitted (out: {evicted.get('skill_id')})"
        return "skipped_full"

    def add_skills_v2(
        self,
        new_skills: List[Dict],
        category: str,
        created_at_step: int,
        bank_cap: int,
        stall_limit: int,
        max_admit: int = 1,
    ) -> List[str]:
        """v2 admission lane: normalize + dedupe like add_skills, but admit at
        most `max_admit` skill(s) per pool per step through admit_with_throttle
        (bank_cap respected; capacity-stall fallback evicts min retrieval_count).

        Returns one human-readable event string per candidate, e.g.
        'admitted task/xxx <title>' / 'skipped_full ...' / 'dedup_skipped ...'
        / 'throttled ...' — used by the trainer log and semantics reports.
        """
        if category not in ("task", "step"):
            raise ValueError(f"category must be 'task' or 'step', got {category!r}")
        pool_name = "task_skills" if category == "task" else "step_skills"
        existing_ids = self._get_all_skill_ids()
        content_keys = self._pool_content_fingerprints(pool_name)
        events: List[str] = []
        admitted = 0
        for raw in new_skills:
            skill = dict(raw)
            title = str(skill.get("title", ""))[:60]
            if admitted >= max_admit:
                events.append(f"throttled {category}: {title}")
                continue
            skill.setdefault("utility", DEFAULT_UTILITY)
            skill.setdefault("retrieval_count", DEFAULT_RETRIEVAL_COUNT)
            skill.setdefault("last_retrieval_step", DEFAULT_LAST_RETRIEVAL_STEP)
            skill["created_at_step"] = int(created_at_step)
            fp = self._skill_content_fingerprint(skill)
            if fp in content_keys:
                events.append(f"dedup_skipped {category}: {title}")
                continue
            skill["skill_id"] = skill.get("skill_id") or (
                self._next_task_skill_id() if category == "task" else self._next_step_skill_id())
            if skill["skill_id"] in existing_ids:
                events.append(f"id_collision_skipped {category}/{skill['skill_id']}")
                continue
            self._normalize_skill_meta(skill)
            outcome = self.admit_with_throttle(pool_name, skill, bank_cap, stall_limit)
            events.append(f"{outcome} {category}/{skill['skill_id']}: {title}")
            if outcome.startswith(("admitted", "stall_evicted")):
                admitted += 1
                existing_ids.add(skill["skill_id"])
                content_keys.add(fp)
        return events

    # ------------------------------------------------------------------ #
    # v4: within-group utility, lifecycle, Eq. 7 eviction, content dedup  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def within_group_stats(skill: Dict[str, Any]) -> Tuple[float, Optional[float]]:
        """(utility, standard error) from the v4 accumulators; se is None when G < 2."""
        G = float(skill.get("util_G", 0.0) or 0.0)
        W = float(skill.get("util_W", 0.0) or 0.0)
        S = float(skill.get("util_S", 0.0) or 0.0)
        Q = float(skill.get("util_Q", 0.0) or 0.0)
        if W <= 0:
            return 0.0, None
        u = S / W
        if G < 2:
            return u, None
        var = max(Q - S * S / W, 0.0) / (G - 1.0)
        return u, math.sqrt(var / W)

    def update_within_group_from_records(
        self,
        records: List[Dict[str, Any]],
        gamma: float,
    ) -> Dict[str, Any]:
        """v4 utility.

        1) Discount G, W, S, Q of every active skill by gamma.
        2) Group this step's train records by GRPO group. For each skill offered
           in a group: n_on / n_off = episodes of that group where it was offered
           and injected / offered and not injected. Groups with both >= 1
           contribute d = ybar_on - ybar_off with weight w = n_on*n_off/(n_on+n_off):
           G += 1, W += w, S += w*d, Q += w*d^2.
        3) utility = S / W for skills with W > 0.
        Also accumulates the step-pool effect: per group, step-none episodes
        (control) vs the other episodes (treated), same formula, stored under
        skills["_step_pool_effect"].
        """
        g = float(gamma)
        for pool_name in ("task_skills", "step_skills"):
            for skill in self.skills.get(pool_name, []):
                self._normalize_skill_meta(skill)
                for f in ("util_G", "util_W", "util_S", "util_Q"):
                    skill[f] = float(skill.get(f, 0.0)) * g
        by_key: Dict[str, Dict[str, Any]] = {}
        for pool_name, prefix in (("task_skills", "task"), ("step_skills", "step")):
            for skill in self.skills.get(pool_name, []):
                sid = skill.get("skill_id")
                if sid:
                    by_key[f"{prefix}/{sid}"] = skill
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for rec in records or []:
            if rec.get("success") is None:
                continue
            groups.setdefault((rec.get("global_step"), rec.get("group")), []).append(rec)
        pe = self.skills.setdefault("_step_pool_effect", {"G": 0.0, "W": 0.0, "S": 0.0, "Q": 0.0})
        te = self.skills.setdefault("_task_pool_effect", {"G": 0.0, "W": 0.0, "S": 0.0, "Q": 0.0})
        for f in ("G", "W", "S", "Q"):
            pe[f] = float(pe.get(f, 0.0)) * g
            te[f] = float(te.get(f, 0.0)) * g
        # v6: per-family success rate of the task-none episodes (policy without any
        # task skill), decayed like the utility statistics; the mastered-deactivation
        # floor is max(r_f, deact_floor_min).
        fsr = self.skills.setdefault("_family_none_sr", {})
        for fam, acc in fsr.items():
            acc["n"] = float(acc.get("n", 0.0)) * g
            acc["s"] = float(acc.get("s", 0.0)) * g
        for rec in records or []:
            if rec.get("success") is None or not rec.get("task_none"):
                continue
            fam = str(rec.get("task_family") or "unknown")
            acc = fsr.setdefault(fam, {"n": 0.0, "s": 0.0})
            acc["n"] += 1.0
            acc["s"] += 1.0 if rec.get("success") else 0.0
        n_groups_used = 0
        for recs in groups.values():
            tally: Dict[str, List[float]] = {}  # key -> [n_on, s_on, n_off, s_off]
            for rec in recs:
                win = 1.0 if rec.get("success") else 0.0
                injected = set(rec.get("skills_injected") or [])
                for key in set(rec.get("skills_offered") or []):
                    t = tally.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                    if key in injected:
                        t[0] += 1.0; t[1] += win
                    else:
                        t[2] += 1.0; t[3] += win
            for key, (n_on, s_on, n_off, s_off) in tally.items():
                skill = by_key.get(key)
                if skill is None or n_on < 1 or n_off < 1:
                    continue
                d = s_on / n_on - s_off / n_off
                w = n_on * n_off / (n_on + n_off)
                skill["util_G"] = float(skill["util_G"]) + 1.0
                skill["util_E"] = float(skill.get("util_E", 0.0)) + 1.0
                skill["util_W"] = float(skill["util_W"]) + w
                skill["util_S"] = float(skill["util_S"]) + w * d
                skill["util_Q"] = float(skill["util_Q"]) + w * d * d
                n_groups_used += 1
            for flag, acc in (("step_none", pe), ("task_none", te)):
                ctrl = [r for r in recs if r.get(flag)]
                trt = [r for r in recs if not r.get(flag)]
                if ctrl and trt:
                    d = (sum(1.0 for r in trt if r.get("success")) / len(trt)
                         - sum(1.0 for r in ctrl if r.get("success")) / len(ctrl))
                    w = len(trt) * len(ctrl) / (len(trt) + len(ctrl))
                    acc["G"] += 1.0; acc["W"] += w; acc["S"] += w * d; acc["Q"] += w * d * d
        for pool_name in ("task_skills", "step_skills"):
            for skill in self.skills.get(pool_name, []):
                if float(skill.get("util_W", 0.0)) > 0:
                    u, se = self.within_group_stats(skill)
                    skill["utility"] = u
                    skill["utility_se"] = se
        pe_u, pe_se = self.within_group_stats(
            {"util_G": pe["G"], "util_W": pe["W"], "util_S": pe["S"], "util_Q": pe["Q"]})
        te_u, te_se = self.within_group_stats(
            {"util_G": te["G"], "util_W": te["W"], "util_S": te["S"], "util_Q": te["Q"]})
        return {"skill_group_updates": n_groups_used, "step_pool_utility": pe_u,
                "step_pool_se": pe_se, "step_pool_G": pe["G"],
                "task_pool_utility": te_u, "task_pool_se": te_se, "task_pool_G": te["G"],
                "family_none_sr": {f: (round(a["s"] / a["n"], 4) if a.get("n", 0) > 0 else None, round(a.get("n", 0.0), 2))
                                   for f, a in self.skills.get("_family_none_sr", {}).items()}}

    def family_none_sr(self, family: Optional[str]) -> float:
        """Decayed success rate of task-none episodes of `family` (0.0 when unknown)."""
        acc = (self.skills.get("_family_none_sr") or {}).get(str(family or "unknown"))
        if not acc or float(acc.get("n", 0.0)) <= 0:
            return 0.0
        return float(acc["s"]) / float(acc["n"])

    def run_lifecycle_v4(
        self,
        global_step: int,
        deact_conf: float = 0.9,
        deact_thresh: float = 0.7,
        deact_min_control: float = 30.0,
        deact_max_utility: Optional[float] = None,
        prog_window: int = 10,
        del_se_mult: float = 2.0,
        del_min_groups: float = 20.0,
    ) -> Dict[str, Any]:
        """v4 lifecycle.

        Mastery (Beta posterior mean of the control-arm success rate) and the
        learning-progress history are computed and logged for every skill
        (learning progress is recorded only; it drives no decision). Task skills
        only: deactivation when the control arm has >= deact_min_control
        episodes and P(mastery > deact_thresh) > deact_conf; otherwise deletion
        when G >= del_min_groups and utility + del_se_mult * se < 0. Step skills
        leave only through capacity eviction.
        """
        events: Dict[str, Any] = {"deactivated": [], "deleted": []}
        self.skills.setdefault("deactivated_skills", [])
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            keep: List[Dict[str, Any]] = []
            removed = 0
            for skill in pool:
                self._normalize_skill_meta(skill)
                n_off = float(skill.get("arm_n_off", 0.0)); s_off = float(skill.get("arm_s_off", 0.0))
                m_mean = (1.0 + s_off) / (2.0 + n_off)
                m_se = math.sqrt(max(m_mean * (1 - m_mean), 1e-9) / (3.0 + n_off))
                skill["mastery_mean"] = round(m_mean, 4)
                skill["mastery_se"] = round(m_se, 4)
                hist = skill.setdefault("mastery_hist", [])
                hist.append([int(global_step), round(m_mean, 4), round(m_se, 4)])
                if len(hist) > prog_window + 2:
                    del hist[0:len(hist) - (prog_window + 2)]
                if len(hist) >= 2 and hist[-1][0] - hist[0][0] >= prog_window:
                    dm = hist[-1][1] - hist[0][1]
                    skill["progress_per_step"] = round(dm / max(1, hist[-1][0] - hist[0][0]), 5)
                    skill["progress_flat"] = abs(dm) <= 2.0 * math.sqrt(hist[-1][2] ** 2 + hist[0][2] ** 2)
                if pool_name != "task_skills":
                    keep.append(skill)
                    continue
                p_mastered = 1.0 - self._norm_cdf((deact_thresh - m_mean) / max(m_se, 1e-9))
                u_now, _ = self.within_group_stats(skill)
                util_ok = deact_max_utility is None or u_now <= float(deact_max_utility)
                if n_off >= deact_min_control and p_mastered > deact_conf and util_ok:
                    skill["deactivated_at"] = int(global_step)
                    skill["deactivated_from"] = pool_name
                    self.skills["deactivated_skills"].append(skill)
                    events["deactivated"].append(f"task/{skill.get('skill_id')} m={m_mean:.2f}")
                    removed += 1
                    continue
                u, se = self.within_group_stats(skill)
                if (se is not None and float(skill.get("util_G", 0.0)) >= del_min_groups
                        and u + del_se_mult * se < 0):
                    skill["deleted_at"] = int(global_step)
                    skill["deleted_from"] = pool_name
                    skill["deleted_reason"] = f"harmful u={u:+.4f} se={se:.4f} m={m_mean:.2f}"
                    self.skills["deleted_skills"].append(skill)
                    events["deleted"].append(f"task/{skill.get('skill_id')} u={u:+.4f} se={se:.4f}")
                    removed += 1
                    continue
                keep.append(skill)
            self.skills[pool_name] = keep
            if removed:
                self._task_skill_embeddings_cache = None
        return events

    def evict_eq7(
        self,
        global_step: int,
        cap: int = 300,
        eta: float = 0.05,
        protect_steps: int = 10,
    ) -> List[Dict[str, Any]]:
        """Paper Eq. 7: when a pool exceeds `cap`, remove skills in ascending
        evict(m) = u_m + eta*sqrt(log(1+N)/(1+n_m)) until |pool| <= cap; skills
        with global_step - created_at_step < protect_steps are exempt. Evicted
        skills are archived in deleted_skills."""
        removed_all: List[Dict[str, Any]] = []
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            excess = len(pool) - int(cap)
            if excess <= 0:
                continue
            N = sum(int(sk.get("retrieval_count", 0) or 0) for sk in pool)
            log_N = math.log(1 + N) if N > 0 else 0.0
            cands = []
            for idx, sk in enumerate(pool):
                if int(global_step) - int(sk.get("created_at_step", 0) or 0) < int(protect_steps):
                    continue
                u = float(sk.get("utility", 0.0) or 0.0)
                n = int(sk.get("retrieval_count", 0) or 0)
                score = u + (eta * math.sqrt(log_N / (1 + n)) if log_N > 0 else 0.0)
                cands.append((score, idx))
            cands.sort()
            picked = {idx: score for score, idx in cands[:excess]}
            if not picked:
                continue
            keep = []
            for idx, sk in enumerate(pool):
                if idx in picked:
                    sk["deleted_at"] = int(global_step)
                    sk["deleted_from"] = pool_name
                    sk["deleted_reason"] = f"eq7_eviction score={picked[idx]:+.4f}"
                    self.skills["deleted_skills"].append(sk)
                    removed_all.append({"pool": pool_name, "skill_id": sk.get("skill_id"),
                                        "evict_score": round(picked[idx], 6)})
                else:
                    keep.append(sk)
            self.skills[pool_name] = keep
            if pool_name == "task_skills":
                self._task_skill_embeddings_cache = None
            else:
                self._step_skill_embeddings_cache = None
        return removed_all

    def run_lifecycle_v5(
        self,
        global_step: int,
        e_min: float = 10.0,
        del_se_mult: float = 2.0,
        deact_thresh: float = 0.7,
        deact_max_utility: float = 0.0,
    ) -> Dict[str, Any]:
        """v5 lifecycle: one evidence gate, two statistics.

        For every active skill (both pools): mastery m from the control arm is
        logged. Skills with undecayed evidence util_E < e_min are left alone.
        Otherwise, in order: harmful deletion when u + del_se_mult*se < 0;
        mastered deactivation (task pool only, needs a control arm) when
        m - 2*se_m > deact_thresh and u <= deact_max_utility.
        """
        events: Dict[str, Any] = {"deactivated": [], "deleted": [], "protected": 0}
        self.skills.setdefault("deactivated_skills", [])
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            keep: List[Dict[str, Any]] = []
            removed = 0
            for skill in pool:
                self._normalize_skill_meta(skill)
                n_off = float(skill.get("arm_n_off", 0.0)); s_off = float(skill.get("arm_s_off", 0.0))
                m_mean = (1.0 + s_off) / (2.0 + n_off)
                m_se = math.sqrt(max(m_mean * (1 - m_mean), 1e-9) / (3.0 + n_off))
                skill["mastery_mean"] = round(m_mean, 4)
                skill["mastery_se"] = round(m_se, 4)
                u, se = self.within_group_stats(skill)
                E = float(skill.get("util_E", 0.0) or 0.0)
                if E < e_min or se is None:
                    events["protected"] += 1
                    keep.append(skill)
                    continue
                if u + del_se_mult * se < 0:
                    skill["deleted_at"] = int(global_step)
                    skill["deleted_from"] = pool_name
                    skill["deleted_reason"] = f"harmful u={u:+.4f} se={se:.4f} E={E:.0f}"
                    self.skills["deleted_skills"].append(skill)
                    events["deleted"].append(f"{pool_name[:4]}/{skill.get('skill_id')} u={u:+.4f} se={se:.4f} E={E:.0f}")
                    removed += 1
                    continue
                if pool_name == "task_skills" and n_off > 0 and m_mean - 2.0 * m_se > deact_thresh and u <= deact_max_utility:
                    skill["deactivated_at"] = int(global_step)
                    skill["deactivated_from"] = pool_name
                    skill["deactivated_reason"] = f"mastered m={m_mean:.3f} se={m_se:.3f} u={u:+.4f} E={E:.0f}"
                    self.skills["deactivated_skills"].append(skill)
                    events["deactivated"].append(f"task/{skill.get('skill_id')} m={m_mean:.2f} u={u:+.4f}")
                    removed += 1
                    continue
                keep.append(skill)
            self.skills[pool_name] = keep
            if removed:
                if pool_name == "task_skills":
                    self._task_skill_embeddings_cache = None
                else:
                    self._step_skill_embeddings_cache = None
        return events

    def evict_v5(self, global_step: int, cap: int = 300, e_min: float = 10.0,
                 se_mult: float = 2.0) -> List[Dict[str, Any]]:
        """v5 capacity eviction: when a pool exceeds `cap`, remove skills with
        util_E >= e_min in ascending order of u + se_mult*se (upper bound of the
        utility) until |pool| <= cap. Skills below the evidence gate are never
        evicted; if too few are eligible the pool stays above cap this step."""
        removed_all: List[Dict[str, Any]] = []
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            excess = len(pool) - int(cap)
            if excess <= 0:
                continue
            cands = []
            for idx, sk in enumerate(pool):
                self._normalize_skill_meta(sk)
                if float(sk.get("util_E", 0.0) or 0.0) < e_min:
                    continue
                u, se = self.within_group_stats(sk)
                if se is None:
                    continue
                cands.append((u + se_mult * se, idx))
            cands.sort()
            picked = {idx: score for score, idx in cands[:excess]}
            if not picked:
                continue
            keep = []
            for idx, sk in enumerate(pool):
                if idx in picked:
                    sk["deleted_at"] = int(global_step)
                    sk["deleted_from"] = pool_name
                    sk["deleted_reason"] = f"capacity ub={picked[idx]:+.4f} E={float(sk.get('util_E', 0)):.0f}"
                    self.skills["deleted_skills"].append(sk)
                    removed_all.append({"pool": pool_name, "skill_id": sk.get("skill_id"),
                                        "upper_bound": round(picked[idx], 6),
                                        "E": float(sk.get("util_E", 0.0) or 0.0)})
                else:
                    keep.append(sk)
            self.skills[pool_name] = keep
            if pool_name == "task_skills":
                self._task_skill_embeddings_cache = None
            else:
                self._step_skill_embeddings_cache = None
        return removed_all

    @staticmethod
    def content_text(skill: Dict[str, Any]) -> str:
        return f"{(skill.get('title') or '').strip()}\n{(skill.get('principle') or '').strip()}"

    def embed_texts(self, texts: List[str]):
        """L2-normalized embeddings (numpy, shape [n, d]) from the retrieval
        service /embed endpoint, or the in-process model when no service URL."""
        import numpy as np
        if not texts:
            return np.zeros((0, 0))
        if self._retrieval_service_urls:
            import requests
            u = self._retrieval_service_urls[0].rstrip("/")
            base = u[: -len("/retrieve_batch")] if u.endswith("/retrieve_batch") else u
            resp = requests.post(f"{base}/embed", json={"texts": texts}, timeout=self._retrieval_timeout)
            resp.raise_for_status()
            return np.asarray(resp.json()["embeddings"], dtype=np.float32)
        model = self._get_embedding_model()
        embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(embs, dtype=np.float32).reshape(len(texts), -1)

    def _content_embeddings(self, skills: List[Dict[str, Any]]):
        """Content embeddings for skills, cached by (skill_id, content text)."""
        import numpy as np
        cache = getattr(self, "_content_emb_cache", None)
        if cache is None:
            cache = self._content_emb_cache = {}
        keys = [(sk.get("skill_id"), self.content_text(sk)) for sk in skills]
        missing = [k for k in keys if k not in cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            embs = self.embed_texts([k[1] for k in uniq])
            for k, e in zip(uniq, embs):
                cache[k] = e
        if not keys:
            return np.zeros((0, 0))
        return np.stack([cache[k] for k in keys])

    def run_lifecycle_v6(
        self,
        global_step: int,
        e_min: float = 10.0,
        del_se_mult: float = 2.0,
        deact_floor_min: float = 0.5,
        deact_max_utility: float = 0.0,
    ) -> Dict[str, Any]:
        """v6 lifecycle.

        Same evidence gate and harmful-deletion test as v5. Mastered deactivation
        (task pool) uses a family-relative floor: m - 2*se_m >= max(r_f, deact_floor_min)
        where r_f is the decayed success rate of the task-none episodes of the skill's
        family, and u <= deact_max_utility. Every exit is recorded with u, se, z = u/se,
        E and m (both in the event list and on the archived skill)."""
        events: Dict[str, Any] = {"deactivated": [], "deleted": [], "protected": 0, "exits": []}
        self.skills.setdefault("deactivated_skills", [])
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            keep: List[Dict[str, Any]] = []
            removed = 0
            for skill in pool:
                self._normalize_skill_meta(skill)
                n_off = float(skill.get("arm_n_off", 0.0)); s_off = float(skill.get("arm_s_off", 0.0))
                m_mean = (1.0 + s_off) / (2.0 + n_off)
                m_se = math.sqrt(max(m_mean * (1 - m_mean), 1e-9) / (3.0 + n_off))
                skill["mastery_mean"] = round(m_mean, 4)
                skill["mastery_se"] = round(m_se, 4)
                u, se = self.within_group_stats(skill)
                E = float(skill.get("util_E", 0.0) or 0.0)
                if E < e_min or se is None:
                    events["protected"] += 1
                    keep.append(skill)
                    continue
                z = (u / se) if se > 0 else 0.0
                exit_rec = {"pool": pool_name, "skill_id": skill.get("skill_id"), "u": round(u, 4), "se": round(se, 4),
                            "z": round(z, 3), "E": E, "m": round(m_mean, 4), "family": skill.get("family"), "step": int(global_step)}
                if u + del_se_mult * se < 0:
                    skill.update({"deleted_at": int(global_step), "deleted_from": pool_name, "exit_z": round(z, 3), "exit_E": E,
                                  "deleted_reason": f"harmful u={u:+.4f} se={se:.4f} z={z:+.2f} E={E:.0f}"})
                    self.skills["deleted_skills"].append(skill)
                    events["deleted"].append(f"{pool_name[:4]}/{skill.get('skill_id')} u={u:+.4f} se={se:.4f} z={z:+.2f} E={E:.0f}")
                    events["exits"].append(dict(exit_rec, channel="harmful"))
                    removed += 1
                    continue
                if pool_name == "task_skills" and n_off > 0:
                    floor = max(self.family_none_sr(skill.get("family")), float(deact_floor_min))
                    if m_mean - 2.0 * m_se >= floor and u <= deact_max_utility:
                        skill.update({"deactivated_at": int(global_step), "deactivated_from": pool_name, "exit_z": round(z, 3), "exit_E": E,
                                      "deactivated_reason": f"mastered m={m_mean:.3f} se={m_se:.3f} floor={floor:.3f} u={u:+.4f} E={E:.0f}"})
                        self.skills["deactivated_skills"].append(skill)
                        events["deactivated"].append(f"task/{skill.get('skill_id')} m={m_mean:.2f} floor={floor:.2f} u={u:+.4f}")
                        events["exits"].append(dict(exit_rec, channel="mastered", floor=round(floor, 4)))
                        removed += 1
                        continue
                keep.append(skill)
            self.skills[pool_name] = keep
            if removed:
                if pool_name == "task_skills":
                    self._task_skill_embeddings_cache = None
                else:
                    self._step_skill_embeddings_cache = None
        return events

    @staticmethod
    def projected_steps_to_evidence(E: float, age_steps: float, e_min: float) -> float:
        """Steps an unevaluated skill still needs to reach e_min groups at its observed
        evidence rate r = (E + 1) / (age + 1) (add-one smoothing, as for mastery): a skill
        admitted this step gets the optimistic T = e_min, one that sat 50 steps with E = 0
        gets T = 510. Used to order the second capacity tier (least evaluable first)."""
        E = max(0.0, float(E)); age = max(0.0, float(age_steps))
        return max(0.0, float(e_min) - E) * (age + 1.0) / (E + 1.0)

    def evict_v6(self, global_step: int, cap: int = 300, e_min: float = 10.0, unevaluable_tier: bool = False):
        """v6 capacity eviction: when a pool exceeds
        `cap`, remove skills with util_E >= e_min AND point estimate u <= 0 in ascending
        order of u until |pool| <= cap. When no such skill is left the pool stays over
        capacity (soft capacity); the over-capacity count is returned per pool.

        `unevaluable_tier` (v6.3 option, default off): if the pool is still over capacity,
        remove skills with util_E < e_min in descending order of the projected number of
        steps they still need to reach e_min (`projected_steps_to_evidence`; ties: older
        first). Skills with enough evidence and u > 0 are never removed for capacity.
        Returns (removed_list, overcap_dict)."""
        removed_all: List[Dict[str, Any]] = []
        overcap: Dict[str, int] = {}
        self.skills.setdefault("deleted_skills", [])
        for pool_name in ("task_skills", "step_skills"):
            pool = self.skills.get(pool_name, [])
            excess = len(pool) - int(cap)
            if excess <= 0:
                continue
            cands = []
            for idx, sk in enumerate(pool):
                self._normalize_skill_meta(sk)
                if float(sk.get("util_E", 0.0) or 0.0) < e_min:
                    continue
                u, se = self.within_group_stats(sk)
                if se is None or u > 0:
                    continue
                cands.append((u, idx))
            cands.sort()
            picked = {idx: u for u, idx in cands[:excess]}
            picked_t2: Dict[int, Tuple[float, float, float]] = {}
            if unevaluable_tier and len(picked) < excess:
                t2 = []
                for idx, sk in enumerate(pool):
                    E_i = float(sk.get("util_E", 0.0) or 0.0)
                    if E_i >= e_min:
                        continue
                    age = max(0.0, float(global_step) - float(sk.get("created_at_step", global_step) or 0.0))
                    T = self.projected_steps_to_evidence(E_i, age, e_min)
                    t2.append((-T, -age, idx, E_i, age, T))
                t2.sort()
                for _negT, _negage, idx, E_i, age, T in t2[:excess - len(picked)]:
                    picked_t2[idx] = (E_i, age, T)
            overcap[pool_name] = max(0, excess - len(picked) - len(picked_t2))
            if not picked and not picked_t2:
                continue
            keep = []
            for idx, sk in enumerate(pool):
                if idx in picked:
                    u, se = self.within_group_stats(sk)
                    E = float(sk.get("util_E", 0.0) or 0.0)
                    z = (u / se) if (se and se > 0) else 0.0
                    sk.update({"deleted_at": int(global_step), "deleted_from": pool_name, "exit_z": round(z, 3), "exit_E": E,
                               "deleted_reason": f"capacity u={u:+.4f} se={(se or 0.0):.4f} z={z:+.2f} E={E:.0f}"})
                    self.skills["deleted_skills"].append(sk)
                    removed_all.append({"pool": pool_name, "skill_id": sk.get("skill_id"), "u": round(u, 6),
                                        "se": round(se or 0.0, 6), "z": round(z, 3), "E": E, "channel": "capacity",
                                        "family": sk.get("family"), "step": int(global_step)})
                elif idx in picked_t2:
                    E_i, age, T = picked_t2[idx]
                    u, se = self.within_group_stats(sk)
                    sk.update({"deleted_at": int(global_step), "deleted_from": pool_name, "exit_E": E_i,
                               "deleted_reason": f"capacity_unevaluable E={E_i:.0f} age={age:.0f} T={T:.1f} retrievals={int(sk.get('retrieval_count', 0) or 0)}"})
                    self.skills["deleted_skills"].append(sk)
                    removed_all.append({"pool": pool_name, "skill_id": sk.get("skill_id"), "u": round(float(u or 0.0), 6),
                                        "se": round(se or 0.0, 6), "z": 0.0, "E": E_i, "channel": "capacity_unevaluable",
                                        "age": age, "T": round(T, 2), "retrievals": int(sk.get("retrieval_count", 0) or 0),
                                        "family": sk.get("family"), "step": int(global_step)})
                else:
                    keep.append(sk)
            self.skills[pool_name] = keep
            removed_all.sort(key=lambda r: (r["pool"], r["channel"], r["u"]))  # grounded tier (lowest u first), then unevaluable tier
            if pool_name == "task_skills":
                self._task_skill_embeddings_cache = None
            else:
                self._step_skill_embeddings_cache = None
        return removed_all, overcap

    def add_skills_v4(
        self,
        new_skills: List[Dict],
        category: str,
        created_at_step: int,
        dedup_threshold: float = 0.92,
        dedup_include_deleted: bool = True,
        max_admit: Optional[int] = None,
        dedup_deleted_scope: str = "all",
        cap_exempt_family_below: Optional[int] = None,
    ) -> List[str]:
        """v4 admission: every candidate is admitted unless its content
        embedding ("title\nprinciple") has cosine >= dedup_threshold with a skill
        of the same pool (active, plus deleted archive when enabled, plus
        candidates admitted earlier in this call). Capacity is handled afterwards
        by the eviction routine.

        v6 additions: `max_admit` = per-call (per-step) admission cap; candidates
        are processed in the given order and, once the cap is reached, the rest are
        recorded as `cap_dropped`. `dedup_deleted_scope` = "all" (v5: every archived
        deletion is compared against) or "harmful" (v6: only skills whose
        deleted_reason starts with "harmful" — capacity evictions do not block
        re-admission).

        v6.2 (coverage-aware cap, default off): with `cap_exempt_family_below` = K > 0, a
        candidate that arrives after the cap is reached is still admitted when its task
        family has fewer than K active skills in this pool (counting admissions made
        earlier in the same call). Thin families fill up without waiting for their turn
        under the cap; families that already have K skills stay rate-limited, which keeps
        the per-skill evidence concentrated. Candidates without a family tag are capped.

        v6.2 option C (demand-driven, no new constant): a candidate carrying the transient
        flag `_cap_exempt` (set by the trainer when its source task was offered fewer than
        top_k task skills this step, see admission_demand.py) is admitted after the cap too.
        The flag is removed here and never stored."""
        import numpy as np
        if category not in ("task", "step"):
            raise ValueError(f"category must be 'task' or 'step', got {category!r}")
        pool_name = "task_skills" if category == "task" else "step_skills"
        refs = list(self.skills.get(pool_name, []))
        ref_state = ["active"] * len(refs)
        if dedup_include_deleted:
            for sk in self.skills.get("deleted_skills", []) or []:
                if sk.get("deleted_from") != pool_name:
                    continue
                if str(dedup_deleted_scope) == "harmful" and not str(sk.get("deleted_reason", "")).startswith("harmful"):
                    continue
                refs.append(sk); ref_state.append("deleted")
        n_admitted = 0
        ref_embs = self._content_embeddings(refs) if refs else None
        events: List[str] = []
        existing_ids = self._get_all_skill_ids()
        fam_counts: Dict[str, int] = {}
        for _sk in self.skills.get(pool_name, []) or []:
            _f = _sk.get("family")
            if _f:
                fam_counts[_f] = fam_counts.get(_f, 0) + 1
        _k_exempt = int(cap_exempt_family_below) if cap_exempt_family_below else 0
        for raw in new_skills:
            skill = dict(raw)
            # option C (demand-driven admission): flag set by the trainer when the candidate's
            # source task was offered fewer than top_k task skills this step; never persisted
            demand_exempt = bool(skill.pop("_cap_exempt", False))
            demand_n = skill.pop("_cap_exempt_n", None)
            cap_exempt = False
            title = str(skill.get("title", ""))[:60]
            # observation only: the candidate's task family (tagged by the trainer from the
            # retrieval key) so dropped / skipped candidates can be counted per family
            fam_txt = f" | family={skill.get('family')}" if skill.get("family") else ""
            if max_admit is not None and n_admitted >= int(max_admit):
                _fam = skill.get("family")
                cap_exempt = bool(_k_exempt > 0 and _fam and fam_counts.get(_fam, 0) < _k_exempt)
                if not cap_exempt and not demand_exempt:
                    events.append(f"cap_dropped {category}: {title}{fam_txt}")
                    continue
            emb = self.embed_texts([self.content_text(skill)])[0]
            nn_sim, nn_id, nn_state = -1.0, None, None
            if ref_embs is not None and len(refs):
                sims = ref_embs @ emb
                j = int(np.argmax(sims))
                nn_sim, nn_id, nn_state = float(sims[j]), refs[j].get("skill_id"), ref_state[j]
            if nn_sim >= dedup_threshold:
                events.append(f"dedup_skipped {category}: {title} | nn={nn_state}/{nn_id} sim={nn_sim:.4f}{fam_txt}")
                continue
            skill["utility"] = DEFAULT_UTILITY
            skill["retrieval_count"] = DEFAULT_RETRIEVAL_COUNT
            skill["last_retrieval_step"] = DEFAULT_LAST_RETRIEVAL_STEP
            skill["created_at_step"] = int(created_at_step)
            skill["skill_id"] = (self._next_task_skill_id() if category == "task" else self._next_step_skill_id())
            if skill["skill_id"] in existing_ids:
                events.append(f"id_collision_skipped {category}/{skill['skill_id']}")
                continue
            self._normalize_skill_meta(skill)
            self.skills.setdefault(pool_name, []).append(skill)
            existing_ids.add(skill["skill_id"])
            if getattr(self, "_content_emb_cache", None) is None:
                self._content_emb_cache = {}
            self._content_emb_cache[(skill["skill_id"], self.content_text(skill))] = emb
            refs.append(skill); ref_state.append("active")
            ref_embs = emb[None, :] if ref_embs is None else np.vstack([ref_embs, emb[None, :]])
            if pool_name == "task_skills":
                self._task_skill_embeddings_cache = None
            else:
                self._step_skill_embeddings_cache = None
            nn_txt = f" | nn={nn_state}/{nn_id} sim={nn_sim:.4f}" if nn_id else ""
            ex_txt = f" | cap_exempt family={skill.get('family')} n={fam_counts.get(skill.get('family'), 0)}" if cap_exempt else ""
            if not cap_exempt and demand_exempt and max_admit is not None and n_admitted >= int(max_admit):
                ex_txt = f" | cap_exempt demand n_offered={demand_n}"
            events.append(f"admitted {category}/{skill['skill_id']}: {title}{nn_txt}{ex_txt}")
            if skill.get("family"):
                fam_counts[skill["family"]] = fam_counts.get(skill["family"], 0) + 1
            n_admitted += 1
        return events

    def save_skills(self, path: str):
        """Persist the current skill bank to a JSON file."""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.skills, f, indent=2)
        print(f"[SkillsOnlyMemory] Saved {len(self)} skills to {path}")

    def load_skills(self, path: str) -> bool:
        """
        Load skill bank from a JSON file (e.g. updated_skills_train_stepN.json).
        Use when resuming training to restore the skill state saved at checkpoint.

        Args:
            path: Path to the skills JSON file.

        Returns:
            True if loaded successfully, False if file not found or load failed.
        """
        if not path or not os.path.isfile(path):
            return False
        try:
            with open(path, 'r') as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                return False
            self.skills = {
                'task_skills': loaded.get('task_skills') or [],
                'step_skills': loaded.get('step_skills') or [],
            }
            # v2 lifecycle state must survive supervisor restarts: the archive
            # of deactivated/deleted skills and the per-pool admission-stall
            # counters live in the same JSON snapshot.
            for extra in ('deactivated_skills', 'deleted_skills', '_admission_stall', '_step_pool_effect', '_task_pool_effect', '_family_none_sr'):
                if extra in loaded:
                    self.skills[extra] = loaded[extra]
            self._normalize_all_skill_meta()
            self._task_skill_embeddings_cache = None
            self._step_skill_embeddings_cache = None
            print(f"[SkillsOnlyMemory] Loaded {len(self)} skills from {path}")
            return True
        except Exception as e:
            print(f"[SkillsOnlyMemory] Failed to load skills from {path}: {e}")
            return False

    def _get_all_skill_ids(self) -> set:
        ids = set()
        for s in self.skills.get('task_skills', []):
            if s.get('skill_id'):
                ids.add(s['skill_id'])
        for s in self.skills.get('step_skills', []):
            if s.get('skill_id'):
                ids.add(s['skill_id'])
        return ids

    def get_skill_count(self) -> Dict[str, int]:
        return {
            'task_skills': len(self.skills.get('task_skills', [])),
            'step_skills': len(self.skills.get('step_skills', [])),
            'total': len(self),
        }
