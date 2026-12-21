"""openmimic_routes_*.py — main 의 전역은 om.X 로만 읽는지, om.X 가 모두 main 에 있는지 (오타·지운 이름은 누를 때가 아니라 여기서 잡힘),
경로가 원래 순서대로 main 의 app 에 붙는지."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODS = sorted(ROOT.glob("openmimic_routes_*.py"))


def test_route_modules_exist():
    assert MODS


def test_om_names_exist_in_main(main_mod):
    missing = []
    for f in MODS:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "main":
                missing.append(f"{f.name}:{n.lineno} from main import … (om.X 로 쓰세요 — 다시 대입되는 전역이 낡은 값이 됩니다)")
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "om" \
                    and not hasattr(main_mod, n.attr):
                missing.append(f"{f.name}:{n.lineno} om.{n.attr}")
    assert missing == []


def test_routes_registered_once_in_module_order(main_mod):
    import importlib
    order = []
    for r in main_mod.app.routes:
        mod = getattr(getattr(r, "endpoint", None), "__module__", "")
        if mod.startswith("openmimic_routes_") and (not order or order[-1] != mod):
            order.append(mod)
    assert len(order) == len(set(order)), order          # 모듈마다 한 덩어리 (import 두 번 = 경로 두 번)
    for f in MODS:
        assert f.stem in order, f.stem
        assert importlib.import_module(f.stem).app is main_mod.app
