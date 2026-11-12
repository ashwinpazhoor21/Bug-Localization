import numpy as np
import pytest

from codelocator.cache import EmbeddingCache, namespace, text_key


def _vecs(n, dim=4, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


def test_miss_then_hit(tmp_path):
    cache = EmbeddingCache(tmp_path / "m")
    keys = [text_key(t) for t in ["a", "b", "c"]]
    vecs, missing = cache.get(keys)
    assert missing == [0, 1, 2] and len(cache) == 0

    v = _vecs(2)
    cache.put(keys[:2], v)
    got, missing = cache.get(keys)
    assert missing == [2]
    np.testing.assert_allclose(got[:2], v, atol=1e-2)  # stored as float16
    assert not got[2].any()


def test_persists_across_instances(tmp_path):
    v = _vecs(3)
    EmbeddingCache(tmp_path).put(["k1", "k2", "k3"], v)
    EmbeddingCache(tmp_path).put(["k3", "k4"], _vecs(2, seed=1))  # k3 already stored
    reopened = EmbeddingCache(tmp_path)
    assert len(reopened) == 4
    got, missing = reopened.get(["k4", "k1"])
    assert missing == []
    np.testing.assert_allclose(got[1], v[0], atol=1e-2)
    assert len(list(tmp_path.glob("seg-*.npz"))) == 2
    assert not list(tmp_path.glob(".*tmp*"))


def test_put_only_existing_keys_writes_nothing(tmp_path):
    cache = EmbeddingCache(tmp_path)
    cache.put(["a"], _vecs(1))
    cache.put(["a"], _vecs(1, seed=2))
    assert len(list(tmp_path.glob("seg-*.npz"))) == 1


def test_dimension_mismatch(tmp_path):
    cache = EmbeddingCache(tmp_path)
    cache.put(["a"], _vecs(1, dim=4))
    with pytest.raises(ValueError):
        cache.put(["b"], _vecs(1, dim=3))


def test_namespace_depends_on_model_and_settings():
    a = namespace("nomic-ai/CodeRankEmbed", max_tokens=1024)
    assert a.startswith("nomic-ai__CodeRankEmbed-")
    assert a == namespace("nomic-ai/CodeRankEmbed", max_tokens=1024)
    assert a != namespace("nomic-ai/CodeRankEmbed", max_tokens=512)
    assert a != namespace("other/model", max_tokens=1024)


def test_use_cache_dir_redirects_new_caches(tmp_path):
    from codelocator import cache

    assert cache.cache_dir() == cache.CACHE_DIR
    with cache.use_cache_dir(tmp_path / "a"):
        assert cache.cache_dir() == tmp_path / "a"
        with cache.use_cache_dir(tmp_path / "b"):
            assert cache.cache_dir() == tmp_path / "b"
        assert cache.cache_dir() == tmp_path / "a"
    assert cache.cache_dir() == cache.CACHE_DIR
