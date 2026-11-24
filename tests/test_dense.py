import subprocess
import sys

import numpy as np

from codelocator.cache import EmbeddingCache
from codelocator.chunker import chunk_file
from codelocator.dense import DenseRetriever, ModelConfig, doc_text, l2_normalize
from codelocator.tokenizer import split_identifier

VOCAB = ["parse", "http", "date", "cache", "get", "key", "header"]


class BagOfWordsEncoder:
    """Tiny stand-in for a real model: counts vocabulary words. Records every call."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for i, t in enumerate(texts):
            words = [w for tok in t.replace(".", " ").split() for w in split_identifier(tok)]
            for j, v in enumerate(VOCAB):
                out[i, j] = sum(w.startswith(v) for w in words)
        return out + 1e-3  # never all-zero


FILES = {
    "pkg/http.py": "def parse_http_date(value):\n    return value\n",
    "pkg/cache.py": "class Cache:\n    def get(self, key):\n        return key\n",
}
CFG = ModelConfig("fake/model", max_tokens=64, query_prefix="query: ")


def _chunks(files=FILES):
    return [c for p, s in files.items() for c in chunk_file(p, s)]


def test_dense_ranks_by_cosine(tmp_path):
    enc = BagOfWordsEncoder()
    r = DenseRetriever(CFG, "fake", encoder=enc, cache=EmbeddingCache(tmp_path))
    r.index(_chunks())
    res = r.search("Parsing an HTTP date header fails")
    assert res[0].file == "pkg/http.py" and res[0].best_symbol == "parse_http_date"
    assert enc.calls[-1] == ["query: Parsing an HTTP date header fails"]  # prefix on queries only
    assert all(not t.startswith("query: ") for t in enc.calls[0])


def test_second_snapshot_served_from_cache(tmp_path):
    enc = BagOfWordsEncoder()
    r = DenseRetriever(CFG, "fake", encoder=enc, cache=EmbeddingCache(tmp_path))
    r.index(_chunks())
    first = r.stats.embedded
    assert first == len(_chunks()) and r.stats.cached == 0

    # Next commit: one function changed, everything else identical.
    changed = dict(FILES, **{"pkg/http.py": "def parse_http_date(value):\n    return value.strip()\n"})
    r2 = DenseRetriever(CFG, "fake", encoder=enc, cache=EmbeddingCache(tmp_path))  # reloads from disk
    r2.index(_chunks(changed))
    assert r2.stats.embedded == 1 and r2.stats.cached == first - 1
    assert r2.search("http date")[0].file == "pkg/http.py"


def test_cached_and_fresh_vectors_score_alike(tmp_path):
    fresh = DenseRetriever(CFG, "fake", encoder=BagOfWordsEncoder(), use_cache=False)
    fresh.index(_chunks())
    warm = DenseRetriever(CFG, "fake", encoder=BagOfWordsEncoder(), cache=EmbeddingCache(tmp_path))
    warm.index(_chunks())
    warm.index(_chunks())  # second pass: all from cache (float16)
    assert warm.stats.embedded == 0
    np.testing.assert_allclose(fresh.chunk_scores("cache key"), warm.chunk_scores("cache key"), atol=1e-3)


def test_duplicate_texts_embedded_once(tmp_path):
    enc = BagOfWordsEncoder()
    chunks = _chunks()
    r = DenseRetriever(CFG, "fake", encoder=enc, use_cache=False)
    r.index(chunks + chunks)
    assert r.stats.embedded == len(chunks)
    assert len(r.chunk_scores("key")) == 2 * len(chunks)


def test_doc_text_has_path_and_is_capped():
    chunk = _chunks()[0]
    text = doc_text(chunk, CFG)
    assert text.startswith(chunk.file + "\n") and chunk.text in text
    long = chunk_file("big.py", "def f():\n" + "    x = 1\n" * 10_000)[0]
    assert len(doc_text(long, CFG)) <= CFG.max_tokens * 10


def test_l2_normalize():
    x = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(x[0], [0.6, 0.8])
    assert not x[1].any()


def test_importing_methods_does_not_load_torch():
    code = ("import sys, codelocator.methods, codelocator.dense; "
            "assert 'torch' not in sys.modules and 'sentence_transformers' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
