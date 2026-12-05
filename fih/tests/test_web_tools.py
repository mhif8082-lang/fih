"""Search fallback, filters, passage extraction, paging and research, with no live network."""

import pytest
from fih import power_tools as p


@pytest.fixture
def engines(monkeypatch):
    calls = []

    def make(name, results=None, error=None):
        def engine(query, time_range, region, limit):
            calls.append((name, query, time_range, region))
            if error:
                raise ValueError(error)
            return results or []

        return engine

    monkeypatch.delenv("FIH_SEARXNG_URL", raising=False)
    monkeypatch.delenv("FIH_BRAVE_API_KEY", raising=False)
    return calls, make


def test_fallback_records_why_each_engine_failed(engines, monkeypatch):
    calls, make = engines
    monkeypatch.setattr(
        p,
        "ENGINES",
        {
            "duckduckgo": make("duckduckgo", error="declined automated access"),
            "duckduckgo-lite": make("duckduckgo-lite"),
            "wikipedia": make(
                "wikipedia",
                [
                    {"title": "T", "url": "https://w/x", "snippet": "s"},
                    {"title": "dup", "url": "https://w/x", "snippet": ""},
                ],
            ),
        },
    )
    r = p.web_search("rust", time_range="week", region="us-en")
    assert r["engine"] == "wikipedia" and len(r["results"]) == 1
    assert (
        "declined" in r["fallback_errors"]["duckduckgo"]
        and r["fallback_errors"]["duckduckgo-lite"] == "no results"
    )
    assert calls[0] == ("duckduckgo", "rust", "week", "us-en")


def test_site_filter_and_configured_engines_first(engines, monkeypatch):
    calls, make = engines
    monkeypatch.setenv("FIH_BRAVE_API_KEY", "k")
    monkeypatch.setenv("FIH_SEARXNG_URL", "http://searx.local")
    monkeypatch.setattr(
        p,
        "ENGINES",
        {
            "brave": make("brave", [{"title": "a", "url": "https://a", "snippet": ""}]),
            "searxng": make("searxng"),
            "duckduckgo": make("duckduckgo"),
            "duckduckgo-lite": make("duckduckgo-lite"),
            "wikipedia": make("wikipedia"),
        },
    )
    r = p.web_search("timeout", site="docs.python.org")
    assert r["engine"] == "brave" and calls[0][1] == "timeout site:docs.python.org"
    with pytest.raises(ValueError):
        p.web_search("x", engine="bing")


def test_main_content_passages_and_paging(monkeypatch):
    page = (
        "<html><head><title>City</title></head><body><nav>Home • About • Menu • Links</nav><article>"
        + "<p>The city lies beside a lake and is known for its mountain views.</p>"
        + "<p>The population was 518,452 at the 2021 census, making it the second largest city.</p>"
        + "".join(
            f"<p>Filler paragraph number {i} about unrelated history and architecture details here.</p>"
            for i in range(40)
        )
        + "</article><footer>Copyright</footer></body></html>"
    ).encode()
    monkeypatch.setattr(p, "_download", lambda url: (url, 200, "text/html", page, "utf-8"))
    found = p.web_fetch("https://example.org/city", find="population census")
    assert found["title"] == "City" and "518,452" in found["passages"][0]
    first = p.web_fetch("https://example.org/city", max_characters=500)
    assert "Home • About" not in first["text"] and first["truncated"] and first["next_offset"] == 500
    second = p.web_fetch("https://example.org/city", offset=500, max_characters=500)
    assert second["text"] and second["text"] != first["text"]


def test_research_reads_sources_and_reports_failures(monkeypatch):
    monkeypatch.setattr(
        p,
        "web_search",
        lambda *a, **k: {
            "engine": "test",
            "results": [
                {"title": "A", "url": "https://a.org", "snippet": "sa"},
                {"title": "B", "url": "https://b.org", "snippet": "sb"},
                {"title": "Bin", "url": "https://c.org/file.zip", "snippet": ""},
            ],
        },
    )

    def document(url):
        if "b.org" in url:
            raise ValueError("403 Forbidden")
        return {
            "url": url,
            "title": "A page",
            "text": "Mount Everest is 8,849 metres tall according to the 2020 survey.\n\nOther text.",
        }

    monkeypatch.setattr(p, "_document", document)
    r = p.web_research("How tall is Mount Everest in metres?", sources=3)
    assert [s["url"] for s in r["sources"]] == ["https://a.org", "https://b.org"]
    assert "8,849" in r["sources"][0]["passages"][0] and "403" in r["sources"][1]["error"]


def test_private_addresses_blocked_before_any_request():
    with pytest.raises(PermissionError):
        p.web_fetch("http://localhost:8787/api/health")
    with pytest.raises(ValueError):
        p.web_fetch("file:///etc/passwd")
