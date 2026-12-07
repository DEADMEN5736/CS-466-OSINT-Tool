import os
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


def test_cached_embeddings(tmp_path):
    from osint.rag import CachedEmbeddings

    class Inner:
        calls = []

        def embed_documents(self, texts):
            self.calls.append(list(texts))
            return [[float(len(t)), 0.5] for t in texts]

        def embed_query(self, text):
            return [1.0, 1.0]

    e = CachedEmbeddings(Inner(), tmp_path / "e.sqlite", "model-a")
    assert e.embed_documents(["aa", "bbb"]) == [[2.0, 0.5], [3.0, 0.5]]
    assert e.embed_documents(["bbb", "cccc", "aa"]) == [[3.0, 0.5], [4.0, 0.5], [2.0, 0.5]]
    assert Inner.calls == [["aa", "bbb"], ["cccc"]] and e.hits == 2 and e.misses == 3
    other = CachedEmbeddings(Inner(), tmp_path / "e.sqlite", "model-b")       # other model: separate keys
    other.embed_documents(["aa"])
    assert Inner.calls[-1] == ["aa"]


def test_suggested_questions():
    from osint.rag import clean_questions, suggest_questions
    assert clean_questions(["  How are   passwords reset ", "x", "How are passwords reset?", 5 * "long " * 40]) == [
        "How are passwords reset?"]
    docs = [{"title": "Faculty Handbook", "sensitivity": "medium"}, {"title": "IT Policy", "sensitivity": "high"}]
    people = [{"name": "Ann Lee", "title": "Director of Information Technology"}]
    qs = suggest_questions(docs, people)
    assert qs[0] == "What security-relevant procedures does the IT Policy describe?"
    assert "Who works in IT or the help desk, and how can they be reached?" in qs
    assert suggest_questions([], []) == []


def test_rerank_reorders_with_cross_encoder(monkeypatch):
    from langchain_core.documents import Document

    from osint import rag

    docs = [Document(page_content=t) for t in ("campus parking map", "reset your password at the help desk",
                                               "password policy table of contents")]

    class FakeCE:
        def predict(self, pairs):
            return [3.0 if "reset" in p else 1.0 if "password" in p else 0.0 for _, p in pairs]

    monkeypatch.setattr(rag, "RERANK_MODEL", "fake")
    monkeypatch.setattr(rag, "_cross_encoder", lambda: FakeCE())
    out = rag.rerank("how do I reset my password", docs, 2)
    assert [d.page_content for d in out] == ["reset your password at the help desk",
                                             "password policy table of contents"]
    monkeypatch.setattr(rag, "RERANK_MODEL", "")                       # disabled: input order kept
    assert rag.rerank("q", docs, 2) == docs[:2]

    def broken():
        raise OSError("model download failed")
    monkeypatch.setattr(rag, "RERANK_MODEL", "fake")
    monkeypatch.setattr(rag, "_cross_encoder", broken)
    assert rag.rerank("q", docs, 1) == docs[:1]                        # never breaks the agent


def test_search_only_answers_without_a_model(monkeypatch):
    from osint import llm, rag

    toc = Document(page_content="1. Passwords ........ 181\n2. Services ........ 182", metadata={"source": "u1"})
    real = Document(page_content="Passwords are reset at the Service Desk in Morgan Hall.", metadata={"source": "u2"})
    monkeypatch.setattr(llm, "NO_LLM", True)
    monkeypatch.setattr(rag, "_load", lambda d: (None, {"target": {"name": "X"}, "employees": [
        {"name": "Ann Lee", "title": "Service Desk Manager", "email": "alee@x.edu", "source_url": "s"}],
        "role_contacts": []}))
    monkeypatch.setattr(rag, "search", lambda index_dir, q, k=4: [toc, real])
    qa = rag.ReconQA("idx")
    assert qa.agent is None
    out = qa.ask("Where do I reset my password at the service desk?")
    assert "no model wrote this answer" in out["answer"] and "Morgan Hall" in out["answer"]
    assert "........" not in out["answer"] and "Ann Lee" in out["answer"]


def test_use_local_model_goes_offline_only_for_cached_models(monkeypatch):
    from osint import rag

    monkeypatch.setattr(rag, "_USER_OFFLINE", None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(rag, "is_cached", lambda m: m == "cached/model")
    assert rag.use_local_model("cached/model") is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert rag.use_local_model("new/model") is False
    assert os.environ["HF_HUB_OFFLINE"] == "0"


def test_use_local_model_respects_user_setting(monkeypatch):
    from osint import rag

    monkeypatch.setattr(rag, "_USER_OFFLINE", "0")
    monkeypatch.setattr(rag, "is_cached", lambda m: True)
    assert rag.use_local_model("cached/model") is False


def test_people_matching_understands_acronyms_and_short_forms():
    from osint.rag import acronyms, expand_query, people_matches

    assert "ciso" in acronyms("Chief Information Security Officer, Blue Health")
    assert "cio" in acronyms("Chief Information Officer (CIO)")
    hay = "jo doe chief information security officer"
    assert people_matches(["ciso"], hay, "Chief Information Security Officer") == 1
    assert people_matches(["hr"], "ann human resources generalist", "Generalist") == 1
    assert people_matches(["it"], "john smith with", "Lecturer") == 0  # never inside other words
    assert "information security officer" in expand_query("Who is the CISO?")
    assert expand_query("Who is the dean?") == "Who is the dean?"
