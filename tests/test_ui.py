"""The pages are served with strict headers, load only local files, and never use innerHTML."""

import re

import pytest
from test_api import serve  # noqa: F401  (fixture)

from support_agent.api.app import STATIC

PAGES = {"/": "chat.js", "/review": "review.js"}


@pytest.mark.parametrize(("path", "script"), PAGES.items())
def test_pages_are_served_with_strict_headers(serve, path, script):  # noqa: F811
    with serve([]) as client:
        page = client.get(path)
        assert page.status_code == 200
        assert f'src="/static/{script}"' in page.text
        csp = page.headers["content-security-policy"]
        assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
        for asset in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
            assert client.get(asset).status_code == 200, asset


def test_api_docs_keep_working(serve):  # noqa: F811
    with serve([]) as client:
        assert "content-security-policy" not in client.get("/docs").headers


def test_every_imported_module_exists():
    for script in STATIC.glob("*.js"):
        for name in re.findall(r'from "/static/([^"]+)"', script.read_text()):
            assert (STATIC / name).exists(), f"{script.name} imports missing {name}"


def test_no_html_is_built_from_text():
    """Agent and customer text must only ever reach the page as text."""
    for script in STATIC.glob("*.js"):
        source = script.read_text()
        for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert risky not in source, f"{risky} in {script.name}"


def test_pages_have_no_inline_script_or_style():
    """The Content-Security-Policy would block them."""
    for page in STATIC.glob("*.html"):
        html = page.read_text()
        assert not re.search(r"<script(?![^>]*\bsrc=)", html), page.name
        assert " style=" not in html and "<style" not in html, page.name
        assert not re.search(r"<[^>]*\son[a-z]+\s*=", html), f"inline handler in {page.name}"


def test_reviewer_key_is_not_kept_after_the_tab_closes():
    source = (STATIC / "review.js").read_text()
    assert 'sessionStorage.setItem("reviewerKey"' in source
    assert 'localStorage.setItem("reviewerKey"' not in source
