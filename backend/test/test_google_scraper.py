from __future__ import annotations

from google_scraper import parse_google_html


def test_parse_google_html_extracts_public_links():
    html = """
    <html><body>
      <a href="/url?q=https://example.com/article&amp;sa=U">
        <h3>Example Article</h3>
      </a>
      <div>Example snippet text</div>
      <a href="https://www.google.com/search?q=other">Google link</a>
    </body></html>
    """
    results = parse_google_html(html)
    assert results[0]["title"] == "Example Article"
    assert results[0]["url"] == "https://example.com/article"
