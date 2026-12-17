"""Shared reranking pools in the main CLI: every view reranks one per-qid pool."""
import json

import pytest

from ir_system.domain.hit import Hit
from ir_system.domain.query import Query
from ir_system.models.cross_encoder import CrossEncoderModel
from ir_system.retrievers.base import Retriever
from ir_system.retrievers.candidate_pool import build_shared_pools


class _Fixed(Retriever):
    def __init__(self, rankings):
        self._rankings = rankings

    def build(self, documents):
        pass

    def retrieve(self, query, top_k):
        return [Hit(doc_id=d, score=1.0) for d in self._rankings[query.text][:top_k]]


def test_pool_is_union_ordered_by_best_rank():
    stage1 = _Fixed({"vi": ["a", "b"], "en": ["c", "a"], "csw": ["b", "d"]})
    views = {lang: [Query(qid="q", text=lang)] for lang in ("vi", "en", "csw")}
    # Best ranks: a=0, b=0, c=0, d=1 -> ties broken by doc_id.
    assert build_shared_pools(stage1, views, 2) == {"q": ["a", "b", "c", "d"]}
    assert build_shared_pools(stage1, views, 1) == {"q": ["a", "b", "c"]}


@pytest.mark.parametrize("pool", ["per-query", "shared"])
def test_main_cli_shared_pool(tmp_path, monkeypatch, pool):
    from ir_system.cli import main as cli
    from ir_system.models import factory
    seen = []

    class Reranker(CrossEncoderModel):
        name = "fixture-reranker"

        def score(self, query_texts, document_texts, **kwargs):
            seen.append(sorted(document_texts))
            return [.9 if text == "positive" else .1 for text in document_texts]

    monkeypatch.setattr(factory, "create_model", lambda *a, **kw: Reranker())
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for lang, text in {"vi": "alpha", "en": "beta", "csw": "positive"}.items():
        (data / f"queries.{lang}.jsonl").write_text(json.dumps({"qid": "q", "text": text}))
    (data / "documents.vi.jsonl").write_text("\n".join(json.dumps({"doc_id": d, "text": t}) for d, t in
                                                      [("d+", "positive"), ("dA", "alpha"), ("dB", "beta")]))
    (data / "qrels.tsv").write_text("q\td+\t1\n")
    # Only VI queries are evaluated; the shared pool still uses EN and CSW stage-1 results.
    assert cli.main(["--dataset", str(data), "--retriever", "cross-encoder", "--model", "fixture",
                     "--candidate-retriever", "bm25", "--candidate-top-k", "1", "--rerank-pool", pool,
                     "--queries", "vi", "--documents", "vi", "--top-k", "3",
                     "--metrics", "recall@3", "--name", "run"]) == 0
    metrics = json.loads((tmp_path / "results/run/metrics.json").read_text(encoding="utf-8"))
    config = json.loads((tmp_path / "results/run/config.json").read_text(encoding="utf-8"))
    recall = metrics["queries=vi  x  docs=vi"]["recall@3"]
    if pool == "shared":
        assert seen == [["alpha", "beta", "positive"]]
        assert recall == 1.0
        assert config["rerank_pool_size"]["vi"]["max"] == 3
    else:
        assert seen == [["alpha"]]
        assert recall == 0.0
        assert config["rerank_pool_size"] is None


def test_shared_pool_rejects_non_reranker(caplog):
    from ir_system.cli import main as cli
    assert cli.main(["--dataset", ".", "--retriever", "bm25", "--rerank-pool", "shared",
                     "--top-k", "1", "--metrics", "recall@1"]) == 1
    assert "requires --retriever cross-encoder" in caplog.text
