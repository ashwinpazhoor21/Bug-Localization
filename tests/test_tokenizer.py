from codelocator.tokenizer import split_identifier, tokenize


def test_split_identifier():
    assert split_identifier("parse_http_date") == ["parse", "http", "date"]
    assert split_identifier("parseHttpDate") == ["parse", "http", "date"]
    assert split_identifier("HTTPResponseCode") == ["http", "response", "code"]
    assert split_identifier("__init__") == ["init"]
    assert split_identifier("utf8Decode") == ["utf8", "decode"]


def test_snake_and_camel_match_prose():
    prose = set(tokenize("Parsing the HTTP date fails"))
    assert {"http", "date"} <= prose
    assert {"parse", "http", "date"} <= set(tokenize("parseHttpDate"))
    assert {"parse", "http", "date"} <= set(tokenize("parse_http_date"))


def test_full_identifier_kept():
    toks = tokenize("x = parse_http_date(value)")
    assert "parse_http_date" in toks
    assert "value" in toks


def test_dotted_names():
    toks = tokenize("django.db.models.QuerySet.filter")
    assert {"django", "db", "models", "query", "set", "queryset", "filter"} <= set(toks)


def test_drops_keywords_stopwords_numbers_short():
    toks = tokenize("def f(self): return None if x is 42 else the_value")
    assert "def" not in toks and "return" not in toks and "self" not in toks
    assert "none" not in toks and "the" not in toks and "42" not in toks
    assert "f" not in toks and "x" not in toks
    assert "value" in toks and "the_value" in toks


def test_keeps_term_frequency():
    assert tokenize("cache cache cache").count("cache") == 3
