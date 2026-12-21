"""web/ 화면 조각 — main.py · openmimic_routes_*.py 의 WEB.render 호출마다 넘기는 이름과 파일의 @@자리@@ 가 정확히 같은지 (그려 보지 않아도),
안 쓰는 파일이 없는지, render 의 자리 채우기 규칙."""
import ast
from pathlib import Path

import pytest

import openmimic_web as WEB

ROOT = Path(__file__).resolve().parents[1]


def _calls():
    for f in [ROOT / "main.py", *sorted(ROOT.glob("openmimic_routes_*.py"))]:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "render" \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "WEB":
                at = f"{f.name}:{n.lineno}"
                assert n.args and isinstance(n.args[0], ast.Constant), f"{at} 파일 이름은 글자 그대로"
                assert not any(k.arg is None for k in n.keywords), f"{at} **kw 는 쓰지 않음"
                yield at, n.args[0].value, {k.arg for k in n.keywords}


def test_every_render_call_matches_its_file():
    seen = set()
    for line, name, kw in _calls():
        assert (WEB.WEB_DIR / name).is_file(), f"{line} web/{name} 없음"
        assert WEB.slots(name) == kw, f"{line} web/{name}: 자리 {sorted(WEB.slots(name))} ≠ 인자 {sorted(kw)}"
        seen.add(name)
    unused = sorted(p.name for p in WEB.WEB_DIR.iterdir() if p.is_file())
    assert [u for u in unused if u not in seen] == []


def test_render_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(WEB, "WEB_DIR", tmp_path)
    (tmp_path / "t.html").write_text("<p>@@a@@ {x} \\n @@b@@ @@a@@</p>", encoding="utf-8")
    assert WEB.render("t.html", a=1, b="<i>") == "<p>1 {x} \\n <i> 1</p>"     # 중괄호·역슬래시는 그대로
    with pytest.raises(TypeError, match="빠진 자리"):
        WEB.render("t.html", a=1)
    with pytest.raises(TypeError, match="없는 자리"):
        WEB.render("t.html", a=1, b=2, c=3)
