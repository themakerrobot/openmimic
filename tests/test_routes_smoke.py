"""모든 화면·API 경로가 빈 값이나 엉뚱한 값을 받아도 500(서버 오류)이나 traceback 을 내지 않는지."""
import re

import pytest

from conftest import ORIGIN

BAD_BODIES = ({}, {"name": "../x", "ds": "../../etc", "path": "/etc/passwd"}, {"name": 1, "ds": [], "steps": "abc"})


def _routes(app, method):
    out = []
    for r in app.routes:
        if method in (getattr(r, "methods", None) or set()):
            out.append(getattr(r, "path", ""))
    return sorted(set(out))


def test_get_routes(main_mod, client):
    paths = [p for p in _routes(main_mod.app, "GET") if "{" not in p]
    assert len(paths) > 30
    bad = []
    for p in paths:
        r = client.get(p, follow_redirects=False)
        if r.status_code >= 500 or "Traceback" in r.text:
            bad.append((p, r.status_code, r.text[:200]))
    assert bad == []


@pytest.mark.timeout(600)
def test_post_routes_reject_bad_input(main_mod, client):
    posts = _routes(main_mod.app, "POST")
    assert len(posts) > 40
    bad = []
    for p in posts:
        pp = re.sub(r"\{[^}]+\}", "x", p)
        for body in BAD_BODIES:
            r = client.post(pp, json=body, headers=ORIGIN)
            if r.status_code >= 500:
                bad.append((pp, body, r.status_code, r.text[:160]))
    assert bad == []
