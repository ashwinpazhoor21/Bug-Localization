from codelocator.bm25 import BM25Retriever
from codelocator.chunker import chunk_file


def test_bm25_end_to_end():
    files = {
        "pkg/http.py": "def parse_http_date(value):\n    return value\n",
        "pkg/cache.py": "class Cache:\n    def get(self, key):\n        return key\n",
    }
    chunks = [c for p, s in files.items() for c in chunk_file(p, s)]
    r = BM25Retriever()
    r.index(chunks)
    res = r.search("Parsing an HTTP date header raises an error")
    assert res[0].file == "pkg/http.py" and res[0].best_symbol == "parse_http_date"
    assert all(x.file != "pkg/cache.py" for x in res)  # no shared terms -> not ranked
