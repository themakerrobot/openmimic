#!/usr/bin/env python3
"""예전 OpenMimic 폴더의 데이터·모델·설정을 이 폴더로 가져옵니다 (Windows 압축판을 새 버전으로 옮길 때).

    ImportOldData.bat 을 더블클릭하거나, 예전 폴더를 그 위에 끌어다 놓습니다.
    python tools_import.py [예전 폴더] [--yes]

- 예전 폴더는 읽기만 합니다. 옮기지 않고 복사하므로 그만큼 디스크 여유가 필요합니다.
- 이 폴더에 이미 있는 데이터셋·학습 결과·작업 기록은 건너뜁니다 (덮어쓰지 않음).
- 설정·캘리브레이션은 예전 것으로 바꾸고, 바뀌기 전 파일은 openmimic_before_import\\<시각> 에 남깁니다
  (새 버전을 한 번이라도 켜면 기본 설정 파일이 생기므로 '있으면 건너뜀' 으로는 설정이 안 옮겨집니다).
- 하다가 끊겨도 다시 실행하면 이어집니다 — 파일·폴더는 다른 이름으로 다 복사한 뒤에 제 이름을 붙입니다.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import openmimic_platform as P

HERE = Path(__file__).resolve().parent
SKIP = {"openmimic_bundle.json", "openmimic_i18n_en.json"}      # 새 버전에 든 파일
# 데이터셋·모델 이름이 키인 기록 — 두 폴더의 것을 합칩니다 (같은 키는 이 폴더 것)
MERGE = {"openmimic_marks.json", "openmimic_dsmeta.json", "openmimic_trials.json"}
SETTINGS_TXT = ("openmimic_token.txt", "openmimic_allowed_hosts.txt")
UNITS = ("data/hf/lerobot/local", "outputs")      # 이 아래 폴더 하나 = 데이터셋 하나 · 학습 결과 하나
SETTING_DIRS = ("openmimic_envs", "data/hf/lerobot/calibration")
TMP = ".importing"


def looks_like_openmimic(d):
    return (d / "main.py").is_file() and ((d / "openmimic_config.json").is_file() or (d / "data" / "hf").is_dir())


def find_old(here):
    """이 폴더 근처(위 두 단계 안)의 다른 OpenMimic 폴더. 최근에 쓴 것부터."""
    found = {}
    for base in (here.parent, here.parent.parent):
        try:
            subs = [d for d in base.iterdir() if d.is_dir()]
        except OSError:
            continue
        for d in subs[:200]:
            for c in (d, d / "OpenMimic"):
                try:
                    if c.resolve() != here and looks_like_openmimic(c):
                        cfg = c / "openmimic_config.json"
                        found[c.resolve()] = (cfg if cfg.is_file() else c).stat().st_mtime
                except OSError:
                    continue
    return sorted(found, key=found.get, reverse=True)


def running_from(dirs):
    """이 폴더들의 파이썬으로 돌고 있는 OpenMimic (서버·작업). psutil 이 없으면 확인하지 않습니다."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = p.info["cmdline"] or []
        if p.info["pid"] == os.getpid() or not any(Path(a).name in ("main.py", "openmimic_rollout.py") for a in cmd):
            continue
        try:
            where = [Path(p.cwd()).resolve()] + [Path(a).resolve().parent for a in cmd if os.path.isabs(a)]
        except (psutil.Error, OSError):
            continue
        if any(d == w or d in w.parents for d in dirs for w in where):
            out.append(p.info["pid"])
    return out


def walk_files(root):
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.endswith(TMP) and not P.is_link(Path(base) / d)]
        for f in files:
            if not f.endswith(TMP):
                yield Path(base) / f


def size_of(path):
    return sum(f.stat().st_size for f in walk_files(path)) if path.is_dir() else path.stat().st_size


def make_plan(old, new):
    """[(종류, 원본, 대상)] 과 건너뛸 이름들. 종류: copy(없는 것만) · set(설정 — 있으면 백업하고 바꿈) · merge(기록 합치기)."""
    plan, skipped = [], []
    for unit in UNITS:
        for s in sorted((old / unit).iterdir()) if (old / unit).is_dir() else []:
            if s.name.endswith(TMP):
                continue
            d = new / unit / s.name
            if d.exists():
                skipped.append(f"{unit}/{s.name}")
            else:
                plan.append(("copy", s, d))
    # 작업 기록(학습 그래프·실행 이력)과 받아 둔 HF 모델은 파일 단위로, 없는 것만
    for sub in ("openmimic_jobs", "data/hf"):
        for f in walk_files(old / sub):
            rel = f.relative_to(old)
            if any(rel.as_posix().startswith(p + "/") for p in (*UNITS, *SETTING_DIRS)) or (new / rel).exists():
                continue
            plan.append(("copy", f, new / rel))
    for sub in SETTING_DIRS:
        for f in walk_files(old / sub):
            plan.append(("set", f, new / f.relative_to(old)))
    for f in sorted(old.glob("openmimic_*.json")) + [old / n for n in SETTINGS_TXT if (old / n).is_file()]:
        if f.name not in SKIP:
            plan.append(("merge" if f.name in MERGE else "set", f, new / f.name))
    return plan, skipped


def copy_file(src, dst):
    if os.path.islink(src):          # 받아 둔 HF 모델은 상대 링크로 한 파일을 가리킴 — 링크를 못 만들면(권한) 내용을 복사
        try:
            os.symlink(os.readlink(src), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def copy_tree(src, dst):
    """폴더 복사. 폴더 링크(checkpoints/last)는 건너뛰고 목록으로 돌려줍니다 — Windows 정션은 절대 경로라
    그대로 옮기면 예전 폴더를 가리키고, 내용을 복사하면 이어 학습이 'last' 를 바꾸지 못합니다."""
    links = []
    dst.mkdir(parents=True)
    for e in os.scandir(src):
        s, d = Path(e.path), dst / e.name
        if e.is_dir():
            if P.is_link(s):
                links.append((s, Path(os.path.realpath(s)).name))
            else:
                links += copy_tree(s, d)
        else:
            copy_file(s, d)
    return links


def put(src, dst):
    """옆에 다 복사한 뒤 이름을 바꿉니다 — 끊겨도 반쪽짜리가 진짜 이름으로 남지 않게."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + TMP)
    if tmp.is_dir():
        shutil.rmtree(tmp)
    if src.is_dir():
        links = copy_tree(src, tmp)
        os.replace(tmp, dst)
        for s, target in links:          # 제 이름이 된 뒤에 — 정션은 절대 경로라 임시 이름으로 만들면 끊깁니다
            link = dst / s.relative_to(src)
            if (link.parent / target).is_dir():
                P.link_dir(link, target)
    else:
        tmp.unlink(missing_ok=True)
        copy_file(src, tmp)
        os.replace(tmp, dst)


def _dict(path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def apply(plan, new, log=print):
    backup = new / "openmimic_before_import" / time.strftime("%Y%m%d_%H%M%S")
    backed, failed, last = False, [], 0.0
    for i, (kind, src, dst) in enumerate(plan, 1):
        try:
            if kind == "copy":
                if src.is_dir():
                    log(f"  [{i}/{len(plan)}] {src.name}  ({size_of(src) / 1e6:,.0f} MB)")
                elif time.monotonic() - last > 2:
                    last = time.monotonic()
                    log(f"  [{i}/{len(plan)}] {src.name}")
                put(src, dst)
                continue
            if dst.is_file():
                if dst.read_bytes() == src.read_bytes():
                    continue
                b = backup / dst.relative_to(new)
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, b)
                backed = True
            if kind == "merge" and dst.is_file():
                tmp = dst.with_name(dst.name + TMP)
                tmp.write_text(json.dumps({**_dict(src), **_dict(dst)}, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, dst)
            else:
                put(src, dst)
        except (OSError, shutil.Error) as e:
            failed.append(f"{src}: {str(e)[:200]}")
    return (backup if backed else None), failed


def ask_folder(here):
    olds = find_old(here)[:5]
    if olds:
        print("예전 OpenMimic 폴더를 찾았습니다:")
        for i, d in enumerate(olds, 1):
            print(f"  {i}) {d}")
        print("번호를 누르거나, 다른 폴더를 이 창에 끌어다 놓고 Enter 를 누르세요 (그냥 Enter = 1번)")
    else:
        print("예전 OpenMimic 폴더를 이 창에 끌어다 놓고 Enter 를 누르세요")
    a = input("> ").strip().strip('"')
    if olds and (a == "" or (a.isdigit() and 1 <= int(a) <= len(olds))):
        return olds[int(a or 1) - 1]
    return Path(a) if a else None


def main(argv):
    yes = "--yes" in argv
    args = [a.strip().strip('"') for a in argv if a != "--yes" and a.strip().strip('"')]
    old = Path(args[0]) if args else (None if yes else ask_folder(HERE))
    if old is None:
        print("가져올 폴더를 고르지 않았습니다")
        return 1
    old = old.resolve()
    if not looks_like_openmimic(old) and looks_like_openmimic(old / "OpenMimic"):
        old = old / "OpenMimic"              # 압축을 풀 때 생긴 바깥 폴더를 준 경우
    if not looks_like_openmimic(old):
        print(f"OpenMimic 폴더가 아니거나 한 번도 쓰지 않은 폴더입니다: {old}")
        return 1
    if old == HERE or old in HERE.parents or HERE in old.parents:
        print("지금 이 폴더와 다른, 예전 폴더를 고르세요")
        return 1
    pids = running_from([old, HERE])
    if pids:
        print(f"OpenMimic 이 켜져 있습니다 (pid {', '.join(map(str, pids))}) — 작업을 끝내고 창에서 Ctrl+C 로 끈 뒤 다시 실행하세요")
        return 1
    print(f"\n가져올 곳: {old}\n넣을 곳  : {HERE}\n확인하는 중…")
    plan, skipped = make_plan(old, HERE)
    if not plan:
        print("새로 가져올 것이 없습니다")
        return 0
    need, free = sum(size_of(s) for _k, s, _d in plan), shutil.disk_usage(HERE).free
    n = {u: sum(1 for k, s, _d in plan if k == "copy" and s.parent == old / u) for u in UNITS}
    print(f"데이터셋 {n[UNITS[0]]}개 · 학습 결과 {n[UNITS[1]]}개 · 설정·캘리브레이션 · 작업 기록 — 모두 {need / 1e9:.1f} GB (디스크 여유 {free / 1e9:.1f} GB)")
    if skipped:
        print(f"이 폴더에 이미 있어 건너뜀: {', '.join(skipped[:8])}" + (f" 외 {len(skipped) - 8}개" if len(skipped) > 8 else ""))
    if free < need + 1e9:
        print("디스크 여유가 모자랍니다 — 공간을 비운 뒤 다시 실행하세요. 아무것도 바꾸지 않았습니다")
        return 1
    if not yes and input("가져올까요? 예전 폴더는 그대로 둡니다 [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("그만뒀습니다")
        return 1
    backup, failed = apply(plan, HERE)
    if backup:
        print(f"바뀌기 전 설정: {backup}")
    if failed:
        print("가져오지 못한 것이 있습니다 — 원인을 해결하고 다시 실행하면 나머지만 이어서 가져옵니다:")
        for f in failed[:20]:
            print("  " + f)
        return 1
    print("\n다 가져왔습니다. OpenMimic.bat 으로 켜서 데이터와 캘리브레이션이 보이는지 확인한 뒤에 예전 폴더를 지우세요.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        print("\n그만뒀습니다 — 다시 실행하면 이어서 가져옵니다")
        sys.exit(1)
