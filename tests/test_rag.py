"""Offline tests for Pillar 3. No network, no API key."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter

from campaignforge.rag import cli
from campaignforge.rag.bm25 import BM25, tokenize
from campaignforge.rag.embeddings import GeminiEmbedder, normalise
from campaignforge.rag.errors import (EmbeddingError, GroundingError, IndexStoreError,
                                      IngestError)
from campaignforge.rag.grounding import (Claim, generate_claims, numbers,
                                         unsupported_numbers, verify)
from campaignforge.rag.ingest import Chunk, chunk_page, load_folder, load_pdf
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex, rrf


class FakeEmbedder:
    name = "fake:64"

    def __init__(self, fail_query=False):
        self.fail_query, self.embedded = fail_query, []

    def _vec(self, text):
        v = np.full(64, 0.01, dtype="float32")
        for token in tokenize(text):
            v[hashlib.sha256(token.encode()).digest()[0] % 64] += 1
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        self.embedded += texts
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        if self.fail_query:
            raise EmbeddingError("quota")
        return self._vec(text)


@pytest.fixture(scope="module")
def chunks(tmp_path_factory):
    folder = tmp_path_factory.mktemp("docs")
    write_samples(folder)
    return load_folder(folder)


PRICE = Chunk("c1", "Product Fact Sheet", 2,
              "The Team plan costs 49 US dollars per user per month. "
              "Zentrova Flow does not offer an on-premise deployment.")


def claim(text, quote="The Team plan costs 49 US dollars per user per month.", cid="c1"):
    return Claim(text=text, chunk_id=cid, quote=quote)


# ---------- ingestion ----------
def test_pages_and_names_are_exact(chunks):
    price = next(c for c in chunks if "49 US dollars" in c.text)
    assert price.citation == "[Product Fact Sheet, Page 2]"
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("text", ["", "   \n\n ", "\x00"])
def test_empty_page_gives_no_chunks(text):
    assert chunk_page(text) == []


def test_long_text_respects_limit_and_loses_nothing():
    words = [f"word{i}" for i in range(500)]
    pieces = chunk_page(" ".join(words), max_chars=100)
    assert all(len(p) <= 100 for p in pieces)
    assert set(words) <= set(" ".join(pieces).split())


def test_unbroken_string_is_hard_wrapped():
    assert [len(p) for p in chunk_page("x" * 250, max_chars=100)] == [100, 100, 50]


def test_tiny_limit_is_rejected():
    with pytest.raises(ValueError):
        chunk_page("text", max_chars=10)


def test_wrapped_lines_stay_one_sentence():
    assert chunk_page("The trial lasts\n14 days.") == ["The trial lasts 14 days."]


@pytest.mark.parametrize("content", [b"", b"not a pdf"])
def test_bad_pdf(tmp_path, content):
    (tmp_path / "bad.pdf").write_bytes(content)
    with pytest.raises(IngestError):
        load_folder(tmp_path)


def test_blank_and_encrypted_pdfs(tmp_path):
    blank = PdfWriter()
    blank.add_blank_page(200, 200)
    blank.write(tmp_path / "blank.pdf")
    with pytest.raises(IngestError, match="no extractable text"):
        load_pdf(tmp_path / "blank.pdf")
    locked = PdfWriter()
    locked.add_blank_page(200, 200)
    locked.encrypt("secret", algorithm="RC4-128")
    locked.write(tmp_path / "locked.pdf")
    with pytest.raises(IngestError, match="password"):
        load_pdf(tmp_path / "locked.pdf")


def test_missing_empty_and_duplicate_folders(tmp_path):
    with pytest.raises(IngestError, match="not found"):
        load_folder(tmp_path / "nope")
    with pytest.raises(IngestError, match="No PDF"):
        load_folder(tmp_path)
    (tmp_path / "a_b.pdf").write_bytes(b"x")
    (tmp_path / "a-b.pdf").write_bytes(b"x")
    with pytest.raises(IngestError, match="same document name"):
        load_folder(tmp_path)


# ---------- retrieval ----------
def test_bm25_edges():
    bm = BM25(["colour #3B82F6 accent", "price 1,000 dollars"])
    assert bm.search("#3b82f6", 5)[0][0] == 0
    assert bm.search("1000", 5)[0][0] == 1
    assert bm.search("unrelated", 5) == bm.search("the of", 5) == bm.search("price", 0) == []
    assert BM25([]).search("x", 3) == []


def test_rrf_rewards_agreement():
    assert rrf([[0, 1], [2, 1]])[0][0] == 1
    assert rrf([[], []]) == []


def test_hybrid_search_finds_page(chunks):
    emb = FakeEmbedder()
    result = HybridIndex.build(chunks, emb).search("how long is the free trial", emb, 3)
    assert not result.degraded and "14 days" in result.hits[0].chunk.text


@pytest.mark.parametrize("query,k", [("", 5), ("   ", 5), ("price", 0), ("price", -1)])
def test_search_degenerate_inputs(chunks, query, k):
    emb = FakeEmbedder()
    assert HybridIndex.build(chunks, emb).search(query, emb, k).hits == []


def test_keyword_fallback_when_embedding_fails(chunks):
    index = HybridIndex.build(chunks, FakeEmbedder())
    result = index.search("free trial", FakeEmbedder(fail_query=True), 3)
    assert result.degraded and result.hits


def test_top_k_larger_than_corpus():
    emb = FakeEmbedder()
    assert len(HybridIndex.build([PRICE], emb).search("plan", emb, 50).hits) == 1


def test_save_load_and_reuse(tmp_path, chunks):
    index = HybridIndex.build(chunks, FakeEmbedder())
    index.save(tmp_path / "sub" / "i.npz")
    loaded = HybridIndex.load(tmp_path / "sub" / "i.npz")
    assert loaded.chunks == index.chunks
    again = FakeEmbedder()
    HybridIndex.build(chunks + [PRICE], again, previous=loaded)
    assert again.embedded == [PRICE.text]
    assert not list((tmp_path / "sub").glob("*.tmp"))


def test_index_errors(tmp_path):
    with pytest.raises(IndexStoreError, match="run ingest"):
        HybridIndex.load(tmp_path / "none.npz")
    (tmp_path / "bad.npz").write_bytes(b"garbage")
    with pytest.raises(IndexStoreError, match="corrupt"):
        HybridIndex.load(tmp_path / "bad.npz")
    with pytest.raises(IndexStoreError):
        HybridIndex.build([], FakeEmbedder())
    other = FakeEmbedder()
    other.name = "other"
    with pytest.raises(IndexStoreError, match="different embedding"):
        HybridIndex.build([PRICE], FakeEmbedder()).search("plan", other)


# ---------- embeddings ----------
class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def fake_client(failures=(), dim=4, short=False):
    calls, pending = [], list(failures)

    def embed_content(model, contents, config):
        calls.append(len(contents))
        if pending:
            raise pending.pop(0)
        count = len(contents) - 1 if short else len(contents)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * dim)] * count)

    return SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)), calls


def test_batching_and_normalisation():
    client, calls = fake_client()
    out = GeminiEmbedder(client, dim=4, batch_size=2).embed_documents(list("abcde"))
    assert calls == [2, 2, 1] and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_retry_then_success():
    client, calls = fake_client([ApiError(429), ApiError(503)])
    waits = []
    GeminiEmbedder(client, dim=4, sleep=waits.append).embed_query("q")
    assert len(calls) == 3 and waits == [2.0, 4.0]


@pytest.mark.parametrize("error,expected_calls", [(ApiError(429), 3), (ApiError(400), 1)])
def test_retry_limits(error, expected_calls):
    client, calls = fake_client([error] * 5)
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(client, dim=4, max_retries=2, sleep=lambda s: None).embed_query("q")
    assert len(calls) == expected_calls


@pytest.mark.parametrize("kwargs", [{"short": True}, {"dim": 3}])
def test_malformed_response(kwargs):
    client, _ = fake_client(**kwargs)
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(client, dim=4).embed_documents(["a", "b"])


@pytest.mark.parametrize("texts", [[], ["  "]])
def test_empty_embedding_input(texts):
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(fake_client()[0], dim=4).embed_documents(texts)


def test_zero_and_nan_vectors_rejected():
    for bad in ([[0.0, 0.0]], [[float("nan"), 1.0]]):
        with pytest.raises(EmbeddingError):
            normalise(np.array(bad))


# ---------- grounding ----------
def test_supported_claim_gets_code_written_citation():
    report = verify([claim("The Team plan costs 49 dollars per month [Fake Doc, Page 9]")], [PRICE])
    assert report.accepted[0].render().endswith("[Product Fact Sheet, Page 2]")
    assert "Fake" not in report.accepted[0].render()


@pytest.mark.parametrize("bad,reason", [
    (claim("The Team plan costs 39 dollars per month"), "numbers"),
    (claim("The Team plan costs 49% per month"), "numbers"),
    (claim("Zentrova includes SOC certification and SSO"), "wording"),
    (claim("The Team plan costs 49 dollars", cid="zzz"), "not retrieved"),
    (claim("The Team plan costs 49 dollars", quote="The plan costs 49 euros"), "quote"),
    (claim("The Team plan does not cost 49 dollars"), "negation"),
    (claim("Zentrova Flow offers on-premise deployment",
           quote="Zentrova Flow does not offer an on-premise deployment."), "negation"),
])
def test_hallucination_traps(bad, reason):
    report = verify([bad], [PRICE])
    assert not report.has_support and reason in report.rejected[0].reason


@pytest.mark.parametrize("bad,reason", [
    (claim("The Team plan costs 49 US dollars per user per month with SSO"), "sso"),
    (claim("The Team plan includes unlimited users",
           quote="The Team plan costs 49 US dollars per user per month."), "unlimited"),
    (claim("Zentrova Flow offers an on-premise deployment",
           quote="offer an on-premise deployment"), "negation"),
])
def test_added_words_and_clipped_negation_are_rejected(bad, reason):
    report = verify([bad], [PRICE])
    assert not report.has_support and reason in report.rejected[0].reason


def test_httpx_style_timeout_is_retried():
    class ReadTimeout(Exception):
        pass

    client, calls = fake_client([ReadTimeout()])
    GeminiEmbedder(client, dim=4, sleep=lambda s: None).embed_query("q")
    assert len(calls) == 2


def test_number_formats():
    assert numbers("1,000 users, five days, 20 percent, 2.50") == {"1000", "5", "20%", "2.5"}


def test_duplicates_and_unsupported_copy_numbers():
    report = verify([claim("Team plan costs 49 dollars")] * 2, [PRICE])
    assert len(report.accepted) == 1
    assert unsupported_numbers("Only 49 dollars, save 70%", report) == {"70%"}


def test_generate_claims_fenced_json_and_repair():
    good = json.dumps({"claims": [claim("Team plan costs 49 dollars").model_dump()]})
    replies = iter(["oops", f"```json\n{good}\n```"])
    assert generate_claims("price", [PRICE], lambda p: next(replies)).has_support


@pytest.mark.parametrize("reply", ["", "[]", '{"claims": [{"text": "x"}]}', '{"other": 1}'])
def test_invalid_model_output(reply):
    with pytest.raises(GroundingError):
        generate_claims("price", [PRICE], lambda p: reply)


def test_no_sources_means_no_model_call():
    def never(prompt):
        raise AssertionError("called")

    assert not generate_claims("price", [], never).has_support


# ---------- CLI ----------
def test_cli_errors_are_readable(tmp_path, capsys):
    assert cli.main(["--index", str(tmp_path / "x.npz"), "search", "q"], lambda: None) == 1
    assert "run ingest" in capsys.readouterr().err


def test_cli_ingest_then_search(tmp_path, capsys):
    write_samples(tmp_path / "docs")
    client, _ = fake_client(dim=768)
    index = str(tmp_path / "i.npz")
    assert cli.main(["--index", index, "ingest", "--docs", str(tmp_path / "docs")],
                    lambda: client) == 0
    assert cli.main(["--index", index, "search", "free trial"], lambda: client) == 0
    assert "Page" in capsys.readouterr().out
