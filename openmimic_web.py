"""화면 HTML·CSS·JS 조각 (web/) 읽기 — main.py 의 페이지 함수가 WEB.render("<파일>", 이름=값, ...) 으로 씁니다.

- 파일 안의 @@이름@@ 자리에 키워드 인자 값(format(값, ""))이 들어갑니다. 그 밖의 글자는 그대로 나갑니다
  (f-string 이 아니므로 JS 의 { } · \\n 을 두 번 쓰거나 escape 하지 않습니다).
- 파일에 있는 자리와 넘긴 인자가 하나라도 다르면 KeyError/TypeError — 빠뜨리거나 잘못 쓴 이름을 바로 알 수 있게.
- 한/영 전환은 이 결과(응답) 위에서 그대로 됩니다 (main.py 의 i18n_middleware).
- 파일을 고치면 재시작 없이 다음 요청부터 반영됩니다 (수정 시각 확인).
"""
import re
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"
_SLOT = re.compile(r"@@([A-Za-z_][A-Za-z0-9_]*)@@")
_CACHE = {}


def _parts(name):
    p = WEB_DIR / name
    mt = p.stat().st_mtime_ns
    hit = _CACHE.get(name)
    if hit and hit[0] == mt:
        return hit[1], hit[2]
    text = p.read_text(encoding="utf-8")
    parts = _SLOT.split(text)                  # [글, 이름, 글, 이름, ..., 글]
    slots = frozenset(parts[1::2])
    _CACHE[name] = (mt, parts, slots)
    return parts, slots


def slots(name):
    """파일에 있는 자리 이름들 (시험용)."""
    return _parts(name)[1]


def render(name, **kw):
    parts, need = _parts(name)
    if need != kw.keys():
        missing, extra = sorted(need - kw.keys()), sorted(kw.keys() - need)
        raise TypeError(f"web/{name}: 빠진 자리 {missing} · 없는 자리 {extra}")
    return "".join(p if i % 2 == 0 else format(kw[p], "") for i, p in enumerate(parts))
