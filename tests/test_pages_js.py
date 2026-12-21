"""모든 화면의 인라인 JS 가 문법적으로 깨지지 않았는지 (한국어 원문 · 영어 사전 치환 후). node 가 필요합니다."""
import os
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT

NODE = os.environ.get("NODE") or shutil.which("node") or shutil.which("nodejs")


@pytest.mark.skipif(NODE is None, reason="node 가 없습니다 (NODE=/path/to/node 로 지정)")
@pytest.mark.parametrize("lang", ["ko", "en"])
def test_inline_js_parses(lang):
    argv = [sys.executable, str(ROOT / "tools_jscheck.py")] + (["--en"] if lang == "en" else [])
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "NODE": NODE})
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
