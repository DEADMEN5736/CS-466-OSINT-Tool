"""Hybrid retrieval pieces (BM25, RRF fusion, contextual headers, eval scoring) - no embeddings needed."""

import sys
from pathlib import Path

from langchain_core.documents import Document

from osint.rag import BM25, contextualize, hybrid_search, is_toc_chunk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def _docs():
    texts = ["Barbra Kerns Chief Information Officer brk@x.edu Morgan Hall",
             "The faculty handbook describes information about sabbatical leave for every officer of instruction",
             "Smoking is prohibited within 15 feet of entrances under the Smoke Free Illinois Act",
             "Tenure and promotion procedures for faculty members"]
    return [Document(page_content=t, metadata={"source": f"u{i}"}) for i, t in enumerate(texts)]


def test_bm25_prefers_exact_terms():
    bm = BM25(_docs())
    assert bm.search("Who is the Chief Information Officer?", 2)[0].metadata["source"] == "u0"
    assert bm.search("smoking near entrances", 1)[0].metadata["source"] == "u2"
    assert bm.search("zzz unknown", 3) == []


def test_rrf_fuses_dense_and_keyword_rankings():
    docs = _docs()

    class FakeStore:  # 'dense' ranking that puts the right answer second
        def similarity_search(self, q, k):
            return [docs[3], docs[0], docs[1]][:k]

    out = hybrid_search(FakeStore(), BM25(docs), "Chief Information Officer", k=2)
    assert out[0].metadata["source"] == "u0"          # ranked by both -> wins the fusion
    assert len({d.metadata["source"] for d in out}) == 2


def test_contextual_header_and_toc_detection():
    assert contextualize("text", {"source": "https://www.x.edu/about/leadership/", "title": "https://www.x.edu/about/leadership/"}) \
        .startswith("[about leadership]")
    assert contextualize("t", {"source": "u", "title": "Faculty Handbook"}).startswith("[Faculty Handbook]")
    toc = "2. Service Desk ........................ 185\n3. Computer Labs ....................... 186"
    assert is_toc_chunk(toc) and not is_toc_chunk("Contact the Service Desk at 677-2961.")


def test_eval_scoring():
    from eval_rag import score

    assert score(["nothing", "Barbra Kerns, CIO", "x"], "barbra kerns") == (2, 0)
    assert score(["a", "b"], "zzz") == (None, 0)
