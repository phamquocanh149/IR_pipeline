"""
Retrievers: shared candidate pools
==================================
Build one stage-1 candidate pool per information need (qid) on a fixed corpus.

For each qid, the stage-1 top-``k`` of EVERY query view (e.g. VI, EN, CSW) is
merged into one pool (at most ``k x views`` documents). Every view is then
reranked against that same pool, so differences between views come only from
the reranker, not from which candidates stage 1 happened to find.

Pool order: best (lowest) stage-1 rank across views, then doc_id. Listwise
rerankers receive candidates in this order; pointwise scorers ignore it.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

from tqdm import tqdm

from ir_system.domain.query import Query
from ir_system.retrievers.base import Retriever


def build_shared_pools(
    candidate_retriever: Retriever,
    query_views: Mapping[str, Sequence[Query]],
    candidate_top_k: int,
) -> Dict[str, List[str]]:
    """Return qid -> pooled doc_ids. The retriever must already be built."""
    if candidate_top_k <= 0:
        raise ValueError("build_shared_pools: candidate_top_k must be positive.")
    best_rank: Dict[str, Dict[str, int]] = {}
    for lang, queries in query_views.items():
        for query in tqdm(queries, desc=f"[POOL] stage 1 ({lang} queries)", unit="query"):
            ranks = best_rank.setdefault(query.qid, {})
            for rank, hit in enumerate(candidate_retriever.retrieve(query, candidate_top_k)):
                if rank < ranks.get(hit.doc_id, rank + 1):
                    ranks[hit.doc_id] = rank
    return {qid: sorted(ranks, key=lambda doc_id: (ranks[doc_id], doc_id))
            for qid, ranks in best_rank.items()}
