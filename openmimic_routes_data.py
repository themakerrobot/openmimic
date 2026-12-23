"""프로젝트 · 데이터셋(내려받기 · 편집 · 합치기) · 수집 화면과 API.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값
import openmimic_platform as P
import openmimic_web as WEB

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- 프로젝트 --------------------------------------------------------
def dataset_thumb(ds):
    """썸네일용: 첫 에피소드의 첫 카메라 영상 URL 과 시작 시각. 프레임은 브라우저가 뽑습니다
    (서버에서 디코딩하지 않으므로 AV1 등 코덱과 무관)."""
    try:
        segs = om.ep_video_segments(om.episodes_df(ds), 0)
    except Exception:
        return None
    if not segs:
        return None
    s0 = segs[0]
    return {"url": f"/videos/{ds}/{s0['path']}", "t": s0["from"]}


def projects_view():
    d = om.load_projects()
    dsets = {x["name"]: x for x in om.list_datasets()}
    ckpt_runs = {r.split("/checkpoints/")[0] for r in om.list_checkpoints()}
    runs = {p.name for p in om.OUT_ROOT.iterdir() if p.is_dir()} if om.OUT_ROOT.exists() else set()
    assigned = set()
    meta = om.load_dsmeta()
    envs = {e["name"]: e for e in om.list_envs()}
    out = []
    for name, pr in d["projects"].items():
        ds = [dsets[x] for x in pr["datasets"] if x in dsets]
        assigned.update(x["name"] for x in ds)
        latest = max(ds, key=lambda x: meta.get(x["name"], {}).get("created", ""), default=None)
        ei = envs.get(pr["env"]) or {}
        out.append({"name": name, "task": pr["task"], "env": pr["env"],
                    "env_robot": ei.get("robot", ""), "env_mode": ei.get("mode", ""),
                    "env_missing": bool(pr["env"]) and not ei,
                    "datasets": [{"name": x["name"], "episodes": x["episodes"]} for x in ds],
                    "episodes": sum(x["episodes"] for x in ds if isinstance(x["episodes"], int)),
                    "models": [{"name": m, "has_ckpt": m in ckpt_runs} for m in pr["models"] if m in runs],
                    "updated": pr.get("updated", ""), "created": pr.get("created", ""),
                    "thumb": dataset_thumb(latest["name"]) if latest else None})
    out.sort(key=lambda x: x["updated"], reverse=True)
    unassigned = [{"name": n, "episodes": x["episodes"]} for n, x in dsets.items() if n not in assigned]
    return {"active": d["active"], "projects": out, "unassigned": unassigned,
            "envs": list(envs), "env": om.env_name(),
            "robots": {k: v["label"] for k, v in om.ROBOT_KINDS.items()}, "robot_now": om.robot_key(),
            "all": {"datasets": len(dsets),
                    "episodes": sum(x["episodes"] for x in dsets.values() if isinstance(x["episodes"], int)),
                    "models": len(runs)}}


@app.get("/api/projects")
def api_projects():
    return projects_view()


@app.post("/api/projects/save")
async def api_project_save(req: Request):
    b = await om.jbody(req)
    name = om.bstr(b, "name")
    old = om.bstr(b, "old")
    if not om.safe_name(name):
        return JSONResponse({"error": "프로젝트 이름은 영문/숫자/._- 만"}, status_code=400)
    d = om.load_projects()
    if old and old not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {old}"}, status_code=400)
    if name != old and name in d["projects"]:
        return JSONResponse({"error": f"이미 있는 프로젝트: {name}"}, status_code=400)
    task = om.bstr(b, "task")[:300]
    # 프로젝트 = 환경 하나. 새 프로젝트는 같은 이름의 빈 환경을 만들고, 이름을 바꾸면 그 환경 이름도 같이 바꿉니다
    if not old or name != old:
        if om._env_file(name).exists():
            return JSONResponse({"error": f"같은 이름의 환경 '{name}' 이 이미 있습니다 — 다른 프로젝트 이름을 쓰거나 "
                                          "로봇 › 포트·카메라 맨 아래 고급에서 그 구성을 지운 뒤 만드세요"}, status_code=400)
    busy = om.robot_busy()
    if busy and (b.get("activate") or (old and name != old and d["projects"][old].get("env") == om.env_name())):
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 하세요"}, status_code=400)
    if not old:
        robot = b.get("robot") or om.robot_key()
        mode = b.get("mode") or "single"
        if robot not in om.ROBOT_KINDS or mode not in ("single", "bimanual"):
            return JSONResponse({"error": "기종·구성 값이 잘못됐습니다"}, status_code=400)
        try:
            await asyncio.to_thread(om.create_env, name, robot, mode, task)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        pr = {"datasets": [], "models": [], "created": time.strftime("%Y-%m-%d %H:%M"), "env": name}
    else:
        pr = d["projects"].pop(old)
    pr["task"] = task
    om._touch(pr)
    d["projects"][name] = pr
    if old and d["active"] == old:
        d["active"] = name
    if not old and b.get("activate"):
        d["active"] = name
    om.save_projects(d)
    try:
        if old and name != old and pr.get("env") == old and om._env_file(old).exists():
            await asyncio.to_thread(om.rename_env, old, name)       # 프로젝트·데이터셋의 환경 기록도 같이 바뀝니다
        if not old and b.get("activate"):
            await asyncio.to_thread(om.activate_env, name)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return await asyncio.to_thread(projects_view)


@app.post("/api/projects/activate")
async def api_project_activate(req: Request):
    b = await om.jbody(req)
    name = om.bstr(b, "name")
    d = om.load_projects()
    if name and name not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {name}"}, status_code=400)
    env = d["projects"][name].get("env", "") if name else ""
    if env and env != om.env_name():
        # 프로젝트를 열면 그 프로젝트의 환경(포트·캘리브레이션·카메라)으로 바꿉니다. 환경 파일이 지워졌으면 빈 환경을 다시 만듭니다
        busy = om.robot_busy()
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 여세요 (프로젝트를 열면 환경이 바뀝니다)"},
                                status_code=400)
        try:
            if not om._env_file(env).exists() and om.safe_name(env):
                await asyncio.to_thread(om.create_env, env, om.robot_key(), om.CFG["mode"], d["projects"][name].get("task", ""))
            await asyncio.to_thread(om.activate_env, env)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
    d["active"] = name
    om.save_projects(d)
    return await asyncio.to_thread(projects_view)


@app.post("/api/projects/delete")
async def api_project_delete(req: Request):
    b = await om.jbody(req)
    d = om.load_projects()
    name = om.bstr(b, "name")
    if name not in d["projects"]:
        return JSONResponse({"error": f"프로젝트 없음: {name}"}, status_code=400)
    env = d["projects"][name].get("env", "")
    # 프로젝트 자기 환경(같은 이름, 다른 프로젝트가 안 씀)이면 같이 지웁니다. 캘리브레이션 파일·데이터셋·모델은 남깁니다
    own = (env == name and om._env_file(env).exists()
           and not any(p.get("env") == env for n, p in d["projects"].items() if n != name))
    note = ""
    if own:
        busy = om.robot_busy() if env == om.env_name() else None
        if busy:
            return JSONResponse({"error": f"{busy['id']} 실행 중 — 끝난 뒤 지우세요"}, status_code=400)
        try:
            await asyncio.to_thread(om.delete_env, env)
        except ValueError as e:
            note = f"프로젝트는 지웠고 환경은 남겼습니다 ({env}): {e}"
    del d["projects"][name]
    if d["active"] == name:
        d["active"] = ""
    om.save_projects(d)
    v = await asyncio.to_thread(projects_view)
    v["note"] = note
    return v


@app.post("/api/projects/assign")
async def api_project_assign(req: Request):
    b = await om.jbody(req)
    kind = b.get("kind")
    item = om.bstr(b, "item")
    if kind not in ("datasets", "models") or not om.safe_name(item):
        return JSONResponse({"error": "잘못된 요청"}, status_code=400)
    try:
        om.assign_to_project(kind, item, om.bstr(b, "project"))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return await asyncio.to_thread(projects_view)


@app.get("/projects", response_class=HTMLResponse)
def projects_page():
    return om.CSS + om.nav_html("pj") + om.PROJECTS_HTML


GS_COOKIE = "openmimic_gs"            # "hide" = 시작하기 안내 숨김


def getting_started():
    """처음 쓰는 사람용 5단계 — (이름, 설명, 링크, 버튼 글, 완료 여부)."""
    cal = om.calib_status()
    return [
        ("셋업", "팔(보드)을 USB 에 꽂고 리더·팔로워 포트를 정합니다",
         "/setup/wizard", "셋업 마법사", om.ports_configured()),
        ("캘리브레이션", "관절을 손으로 움직여 범위를 기록합니다 — 셋업 마법사에서 이어서 합니다", "/setup/wizard", "캘리브레이션",
         all(c["ok"] for sd in cal.values() for c in sd.values())),
        ("수집", "리더 팔로 시연해 데이터셋을 만듭니다 (보통 에피소드 50개 안팎)", "/collect", "수집하러 가기",
         any(isinstance(d["episodes"], int) and d["episodes"] > 0 for d in om.list_datasets())),
        ("학습", "모은 데이터셋으로 정책(ACT 등)을 학습합니다", "/train", "학습하러 가기", bool(om.list_checkpoints())),
        ("실행", "학습한 모델로 팔을 자율 구동하고 성공률을 기록합니다", "/rollout", "실행하러 가기",
         any(j["kind"] == "rollout" for j in om.jobs_index())),
    ]


def getting_started_html(request):
    steps = getting_started()
    done = sum(1 for st in steps if st[4])
    if done == len(steps):
        return ""
    if request.cookies.get(GS_COOKIE) == "hide":
        return ('<p class=muted style="margin:-8px 0 14px"><a href="#" onclick="document.cookie=\'openmimic_gs=; path=/; max-age=0\';'
                'location.reload();return false">시작하기 안내 다시 보기</a></p>')
    nxt = next(i for i, st in enumerate(steps) if not st[4])
    lis = ""
    for i, (name, desc, href, btn, ok) in enumerate(steps):
        state = "done" if ok else ("next" if i == nxt else "todo")
        mark = "✓" if ok else str(i + 1)
        action = (f'<a class="btnlink{" primary" if state == "next" else ""}" href="{href}">{btn}</a>'
                  if not ok else '<span class="badge b-ok">완료</span>')
        lis += (f'<li class={state}><span class=gsn>{mark}</span><div class=gst><b class=gsname>{name}</b>'
                f'<span class=muted>{desc}</span></div>{action}</li>')
    return (f'<div class="card gs"><div class=gshead><b>시작하기</b><span class=muted>{done} / {len(steps)} 완료 — '
            f'위에서부터 차례로 하면 됩니다</span><button class=gshide onclick="document.cookie=\'openmimic_gs=hide; path=/; '
            f'max-age=31536000\';location.reload()">숨기기</button></div><ol class=gsteps>{lis}</ol></div>')


@app.get("/", response_class=HTMLResponse)
def index(request: Request, all: int = 0):
    # 처음 실행(포트 미설정 · 데이터셋·모델 없음)이고 이 브라우저가 셋업 마법사를 연 적이 없으면 마법사부터
    if (not request.cookies.get(om.WIZ_COOKIE) and not om.ports_configured()
            and not om.list_datasets() and not om.list_checkpoints()):
        return RedirectResponse("/setup/wizard", status_code=303)
    pname, pr = om.active_project()
    projects = om.load_projects()["projects"]
    owner = {x: n for n, pj in projects.items() for x in pj["datasets"]}
    dsets = om.list_datasets()
    show_all = bool(all) or not pname
    view = dsets if show_all else [d for d in dsets if owner.get(d["name"]) == pname]
    for d in view:                         # 크기는 보이는 줄만 셉니다
        d["bytes"], d["files"] = om.dir_size(om.DATA_ROOT / d["name"])
    cur_env = om.env_name()

    def _row(d):
        n = d["name"]
        mismatch = ' <span class="badge b-warn">모드 불일치</span>' \
            if not om.robot_type_ok(d["robot_type"]) else ""
        broken = om.dataset_unfinalized(n)
        if broken:
            # 문제 표시와 고치는 버튼을 한 덩어리로 — 줄마다 버튼이 하나 더 늘지 않게
            mismatch += (f' <button class="badge b-bad fixbadge" onclick="repairDs({om.jsattr(n)})" '
                         f'title="녹화가 끊겨 에피소드 색인이 없습니다 — 열리지 않습니다. 누르면 복구">마무리 안 됨 · 복구</button>')
        if d["virtual"]:
            mismatch += ' <span class="badge b-virtual">가상 팔</span>'
        if d["version"] != "v3.0":           # 예전 형식만 표시 (v3.0 이 기본)
            mismatch += f' <span class="badge b-warn">{om.esc(d["version"])}</span>'
        projcell = ""
        if show_all and projects:
            opts = "".join(f'<option value="{om.esc(x)}"{" selected" if owner.get(n) == x else ""}>{om.esc(x)}</option>'
                           for x in projects)
            projcell = (f'<td><select onchange="moveDs({om.jsattr(n)},this.value)">'
                        f'<option value="">미분류</option>{opts}</select></td>')
        menu = om.row_menu([("리뷰", f"/ds/{n}", None, False, ""),
                         ("다운로드", f"/api/download/{n}", None, False, f"폴더를 그대로 tar 로 내려받습니다 ({d['files']}개 파일)"),
                         ("삭제", None, f"delDs({om.jsattr(n)})", True, "")])
        return (f'<tr><td><a href="/ds/{om.esc(n)}" class=mono>{om.esc(n)}</a></td>'
                f'<td class=num>{om.esc(d["episodes"])}</td>'
                f'<td class=num title="{om.esc(d["fps"])} fps">{om.esc(d["frames"])}</td>'
                f'<td class=mono style="color:var(--muted)">{om.esc(d["robot_type"])}{mismatch}</td>{projcell}'
                f'<td class=num style="color:var(--muted)">{om.esc(om.human_bytes(d["bytes"]))}</td>'
                f'<td style="text-align:right;white-space:nowrap">{menu}</td></tr>')
    rows = "".join(_row(d) for d in view)
    ncol = 6 + (1 if show_all and projects else 0)
    if rows:
        empty = ""
    elif show_all:
        empty = f'<tr><td colspan={ncol} class=muted>데이터셋이 없습니다 — 수집 탭에서 수집을 시작하세요</td></tr>'
    else:
        empty = (f'<tr><td colspan={ncol} class=muted>이 프로젝트에 데이터셋이 없습니다 — 수집에서 수집하면 자동으로 들어옵니다. '
                 f'기존 데이터셋은 <a href="/?all=1">전체 보기</a>에서 옮기세요.</td></tr>')
    if pname:
        head = (f'<h2>데이터셋</h2>'
                f'<p class=muted><b>{om.esc(pname)}</b> · {om.esc(pr["task"]) or "<i>태스크 설명 없음</i>"}'
                + (f' <span class="badge b-warn">지금 환경은 {om.esc(cur_env)}</span>' if pr["env"] and pr["env"] != cur_env else "")
                + (' · <a href="/">이 프로젝트만 보기</a>' if show_all else ' · <a href="/?all=1">전체 보기</a>')
                + ' · <a href="/projects">프로젝트 목록</a></p>')
    else:
        head = ('<h2>데이터셋</h2>'
                '<p class=muted>프로젝트 구분 없이 모두 보는 중입니다 — <a href="/projects">프로젝트</a>를 열면 그 프로젝트 기준으로 보입니다.</p>')
    projhead = '<th>프로젝트</th>' if show_all and projects else ''
    return f"""{om.CSS}{om.nav_html('ds')}<div class=wrap>
    {head}{getting_started_html(request)}
    <div class=card><table>
    <tr><th>이름</th><th class=num>에피소드</th><th class=num>프레임</th>
    <th>로봇</th>{projhead}<th class=num>크기</th><th></th></tr>
    {rows}{empty}</table></div>
    <details class=more><summary>데이터셋 가져오기 · 파일 형식</summary>
    <div class=card style="margin-top:8px"><div class=formgrid>
      <label class=f style="min-width:320px">데이터셋 가져오기 (.tar / .zip)
        <input type=file id=upf accept=".tar,.gz,.tgz,.zip"></label>
      <button class=primary onclick="upload('dataset')">가져오기</button><span class=muted id=upmsg></span></div>
      <p class=muted style="margin:6px 0 0">다른 OpenMimic 에서 다운로드한 파일이나 meta/info.json 이 든 LeRobot 데이터셋 폴더를 묶은 파일. 같은 이름이 있으면 _2 를 붙입니다.</p>
      <p class=muted style="margin:6px 0 0">다운로드 파일은 <b>LeRobotDataset v3.0</b> 폴더를 그대로 tar 로 감싼 것입니다 (압축 없음).
      <span class=mono>tar xf 이름_v3.0.tar</span> 로 풀면 lerobot 에서
      <span class=mono>LeRobotDataset(repo_id, root=풀린폴더)</span> 로 바로 열립니다.</p></div></details>
    </div>
    <script>
    {om.UPLOAD_JS}
    async function repairDs(name){{
      if(!confirm('"'+name+'" 를 복구합니다.\\n남아 있는 온전한 에피소드로 색인을 다시 만듭니다 (끊긴 마지막 에피소드는 잃을 수 있습니다).\\n고치기 전 meta·data 를 백업합니다. 계속할까요?')) return;
      const r=await fetch('/api/dataset/repair/'+encodeURIComponent(name),{{method:'POST'}}); const d=await r.json();
      if(d.error) alert(d.error); else location.href='/jobs/'+d.job;
    }}
    async function delDs(name){{
      const typed = prompt('데이터셋 "'+name+'" 을 통째로 삭제합니다.\\n확인을 위해 이름을 그대로 입력하세요:');
      if(typed !== name){{ if(typed!==null) alert('이름 불일치 — 취소됨'); return; }}
      const r = await fetch('/api/delete_dataset/'+encodeURIComponent(name), {{method:'POST'}});
      const d = await r.json();
      if(d.error) alert(d.error); else location.reload();
    }}
    async function moveDs(name, project){{
      const r = await fetch('/api/projects/assign', {{method:'POST', headers:{{'Content-Type':'application/json'}},
        body: JSON.stringify({{kind:'datasets', item:name, project:project}})}});
      const d = await r.json();
      if(d.error) alert(d.error);
    }}
    </script>"""


@app.post("/api/delete_dataset/{ds}")
def api_delete_dataset(ds: str):
    if not om.safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    p = (om.DATA_ROOT / ds).resolve()
    if not om._within(p, om.DATA_ROOT) or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    if not (p / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 폴더가 아님"}, status_code=400)
    j = om.dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    try:
        P.remove_dir(p)
    except OSError as e:
        return JSONResponse({"error": f"지우지 못했습니다 — 이 데이터셋을 보는 화면(영상)을 닫고 다시 하세요 ({e})"}, status_code=400)
    m = om.load_marks()
    m.pop(ds, None)
    om.save_marks(m)
    meta = om.load_dsmeta()
    if meta.pop(ds, None) is not None:
        om.save_dsmeta(meta)
    om.assign_to_project("datasets", ds, "")
    return {"ok": True}


# ----------------------------- 데이터셋 내려받기 ---------------------------------------------------
@app.get("/api/download/{ds}")
def api_download_dataset(ds: str):
    if not om.safe_name(ds):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    root = (om.DATA_ROOT / ds).resolve()
    if not om._within(root, om.DATA_ROOT) or not root.is_dir():
        return JSONResponse({"error": "not found"}, status_code=404)
    info = om.load_json(root / "meta/info.json", {})
    if not info:
        return JSONResponse({"error": "meta/info.json 이 없습니다 — 데이터셋 폴더가 아님"}, status_code=400)
    # 수집 중인 데이터셋은 tar 를 뜨는 동안 파일이 계속 자라 무결성이 깨집니다.
    rec = om.dataset_busy(ds)
    if rec and rec.get("kind") in ("record", "delete", "repair", "dsedit"):
        return JSONResponse({"error": f"{rec['id']} 가 이 데이터셋을 쓰는 중 — 끝난 뒤 받으세요"},
                            status_code=409)
    ver = str(info.get("codebase_version", "unknown")).replace("/", "_")
    fname = f"{ds}_{ver}.tar"
    return StreamingResponse(
        om._tar_stream(root, ds),
        media_type="application/x-tar",
        headers={"Content-Disposition": f'attachment; filename="{fname}"',
                 "X-Dataset-Version": ver,
                 "Cache-Control": "no-store"})


def _feature_names(info, key):
    f = (info.get("features") or {}).get(key) or {}
    names = f.get("names")
    if isinstance(names, dict):                      # {"motors": [...]} 형식
        names = next(iter(names.values()), [])
    return list(names) if isinstance(names, (list, tuple)) else []


def dataset_review_info(ds):
    root = om.DATA_ROOT / ds
    info = om.load_json(root / "meta/info.json", {})
    df = om.episodes_df(ds)
    fps = float(info.get("fps") or 30)
    eps = []
    for _, r in df.iterrows():
        ep = int(r["episode_index"])
        segs = [{"cam": sg["cam"], "url": f"/videos/{ds}/{sg['path']}", "from": sg["from"], "to": sg["to"]}
                for sg in om.ep_video_segments(df, ep)]
        length = int(r.get("length", 0) or 0)
        tasks = r.get("tasks", "")
        if hasattr(tasks, "tolist"):
            tasks = tasks.tolist()
        if isinstance(tasks, (list, tuple)):
            tasks = " / ".join(str(t) for t in tasks)
        dur = (segs[0]["to"] - segs[0]["from"]) if segs else (length / fps if fps else 0)
        eps.append({"ep": ep, "length": length, "dur": round(dur, 2), "task": str(tasks or "")})
        eps[-1]["segs"] = segs
    lens = sorted(e["length"] for e in eps if e["length"])
    med = lens[len(lens) // 2] if lens else 0
    for e in eps:                                     # 불량 후보 힌트: 중앙값의 절반도 안 되는 에피소드
        e["short"] = bool(med and e["length"] < med * 0.5)
    state = _feature_names(info, "observation.state")
    return {"name": ds, "fps": fps, "robot_type": info.get("robot_type", ""),
            "version": info.get("codebase_version", ""), "episodes": eps,
            "state_names": state, "action_names": _feature_names(info, "action"),
            "bimanual": any(n.startswith("left_") for n in state),
            "marks": om.load_marks().get(ds, []), "env": om.load_dsmeta().get(ds, {}).get("env", ""),
            "project": om.project_of("datasets", ds)}


@app.get("/api/ds/{ds}/info")
def api_ds_info(ds: str):
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    return dataset_review_info(ds)


@app.get("/api/ds/{ds}/ep/{ep}/data")
def api_ep_data(ds: str, ep: int):
    """관절 그래프·3D 재생용 — observation.state / action 을 에피소드 하나만."""
    if not om.safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    df = om.episodes_df(ds)
    row = df[df["episode_index"] == ep] if not df.empty else df
    if row.empty:
        return JSONResponse({"error": "에피소드 없음"}, status_code=404)
    row = row.iloc[0]
    f = (om.DATA_ROOT / ds / "data" / f"chunk-{int(row['data/chunk_index']):03d}"
         / f"file-{int(row['data/file_index']):03d}.parquet")
    info = om.load_json(om.DATA_ROOT / ds / "meta/info.json", {})
    cols = [c for c in ("episode_index", "frame_index", "timestamp", "observation.state", "action")]
    try:
        d = pd.read_parquet(f, columns=cols, filters=[("episode_index", "==", ep)])
    except Exception:
        d = pd.read_parquet(f)
        d = d[d["episode_index"] == ep]
    d = d.sort_values("frame_index")

    def mat(col):
        if col not in d:
            return []
        return [[round(float(x), 2) for x in v] for v in d[col]]
    t = [round(float(x), 4) for x in d["timestamp"]] if "timestamp" in d else []
    t0 = t[0] if t else 0.0
    return {"fps": float(info.get("fps") or 30), "t": [round(x - t0, 4) for x in t],
            "state_names": _feature_names(info, "observation.state"),
            "action_names": _feature_names(info, "action"),
            "state": mat("observation.state"), "action": mat("action")}


@app.post("/api/rename_dataset/{ds}")
async def api_rename_dataset(ds: str, req: Request):
    b = await om.jbody(req)
    new = om.bstr(b, "new")
    if not om.safe_name(ds) or not om.safe_name(new):
        return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
    src, dst = om.DATA_ROOT / ds, om.DATA_ROOT / new
    if not (src / "meta/info.json").exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    if dst.exists():
        return JSONResponse({"error": f"이미 있는 이름: {new}"}, status_code=400)
    j = om.dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    try:
        await asyncio.to_thread(P.move_dir, src, dst)
    except OSError as e:
        return JSONResponse({"error": f"이름을 바꾸지 못했습니다 — 이 데이터셋을 보는 화면(영상)을 닫고 다시 하세요 ({e})"},
                            status_code=400)
    m = om.load_marks()
    if ds in m:
        m[new] = m.pop(ds)
        om.save_marks(m)
    meta = om.load_dsmeta()
    if ds in meta:
        meta[new] = meta.pop(ds)
        om.save_dsmeta(meta)
    om.rename_in_projects("datasets", ds, new)
    return {"ok": True, "name": new}


@app.get("/ds/{ds}", response_class=HTMLResponse)
def dataset_page(ds: str):
    if not om.safe_name(ds):
        return HTMLResponse(f"{om.CSS}{om.nav_html('ds')}<div class=wrap>잘못된 데이터셋 이름</div>", 400)
    if not (om.DATA_ROOT / ds / "meta/info.json").exists():
        return HTMLResponse(f"{om.CSS}{om.nav_html('ds')}<div class=wrap>데이터셋 없음: {om.esc(ds)}</div>", 404)
    views = {sd: (a.get("view") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}) for sd, a in om.ARM_CFGS.items()}
    # 3D 는 데이터셋을 찍은 기종으로 (지금 기종과 다를 수 있음)
    rt = om.load_json(om.DATA_ROOT / ds / "meta/info.json", {}).get("robot_type", "")
    k = next((v for v in om.ROBOT_KINDS.values() if rt in v["types"]["single"] | v["types"]["bi"]), om.kind())
    k3 = om.kind3d(k)
    return (om.CSS + om.nav_html("ds")
            + f"<script>const DS={om.js(ds)}, URDF_OK={om.js((om.URDF_DIR / k3['urdf'][len('/urdf/'):]).exists())}, "
              f"VIEWS_CFG={om.js(views)}, K3={om.js(k3)};</script>"
            + om.REVIEW_HTML)


@app.get("/ds/{ds}/ep/{ep}")
def episode_page(ds: str, ep: int):
    """예전 링크 호환 — 리뷰 화면의 해당 에피소드로 보냅니다."""
    if not om.safe_name(ds):
        return HTMLResponse("잘못된 데이터셋 이름", 400)
    return RedirectResponse(f"/ds/{ds}?ep={int(ep)}")


@app.post("/api/mark/{ds}/{ep}")
def api_mark(ds: str, ep: int):
    if not om.safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    with om.META_LOCK:
        m = om.load_marks()
        lst = set(m.get(ds, []))
        lst.symmetric_difference_update({ep})
        m[ds] = sorted(lst)
        om.save_marks(m)
    return {"ok": True, "marks": m[ds]}


@app.post("/api/delete/{ds}")
def api_delete(ds: str):
    if not om.safe_name(ds):
        return JSONResponse({"error": "잘못된 데이터셋 이름"}, status_code=400)
    marks = om.load_marks().get(ds, [])
    if not marks:
        return JSONResponse({"error": "no marks"}, status_code=400)
    root = om.DATA_ROOT / ds
    if not root.exists():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
    j = om.dataset_busy(ds)
    if j:
        return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
    # lerobot 은 원본을 <ds>_old 로 옮긴 '뒤에' 번호를 검사합니다 — 잘못된 번호나 전부 지우기면 작업이 실패하고
    # 데이터셋이 목록에서 사라진 채 _old 에만 남으므로 여기서 먼저 막습니다
    total = om.load_json(root / "meta/info.json", {}).get("total_episodes")
    if not isinstance(total, int) or total <= 0:
        return JSONResponse({"error": "에피소드 수를 읽지 못했습니다 (meta/info.json) — 데이터셋 탭에서 복구부터 하세요"},
                            status_code=400)
    bad = [e for e in marks if not isinstance(e, int) or not 0 <= e < total]
    if bad:
        return JSONResponse({"error": f"없는 에피소드 번호가 표시돼 있습니다: {bad} — 표시를 풀고 다시 고르세요"}, status_code=400)
    if len(set(marks)) >= total:
        return JSONResponse({"error": "모든 에피소드를 지울 수는 없습니다 — 데이터셋 자체를 지우려면 데이터셋 삭제를 쓰세요"},
                            status_code=400)
    # --new_root 를 같은 폴더로 줘야 '제자리 편집' 이 됩니다. 안 주면 HF_HOME 설정에 따라
    # ~/.cache 쪽에 결과가 생기고 원본은 그대로 남습니다. 제자리 편집이면 lerobot 이 원본을
    # <ds>_old 로 옮겨 백업합니다 (이미 있으면 lerobot 이 지우고 새로 만듦).
    old = om.DATA_ROOT / f"{ds}_old"
    # lerobot 은 <이름>_old 가 있으면 말없이 지우고 새 백업을 만듭니다. OpenMimic 이 만든 이 데이터셋의 백업이면 괜찮지만,
    # 가져오기·허브로 받은 같은 이름의 다른 데이터셋이면 사라지므로, 백업 표시가 없으면 막습니다.
    if old.exists() and om.load_dsmeta().get(f"{ds}_old", {}).get("backup_of") != ds:
        return JSONResponse({"error": f"{ds}_old 라는 데이터셋이 따로 있습니다 — lerobot 이 백업하면서 지워버리므로 "
                                      f"먼저 이름을 바꾸세요"}, status_code=400)
    argv = [*P.LEROBOT_EDIT,
            "--repo_id", f"local/{ds}",
            "--root", str(root),
            "--new_root", str(root),
            "--operation.type", "delete_episodes",
            "--operation.episode_indices", str(sorted(marks))]
    try:
        jid = om.start_job("delete", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    meta = om.load_dsmeta()          # 이 데이터셋의 백업이라는 표시 — 다음 삭제 때 lerobot 이 덮어써도 되는 폴더인지 가립니다
    meta[f"{ds}_old"] = {"backup_of": ds, "env": meta.get(ds, {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M")}
    om.save_dsmeta(meta)
    # 표시는 바로 지웁니다 — 삭제가 끝나면 에피소드 번호가 당겨져 남은 표시가 엉뚱한 에피소드를 가리킵니다
    m = om.load_marks()
    m[ds] = []
    om.save_marks(m)
    return {"ok": True, "job": jid}


# ----------------------------- 데이터셋 편집: 태스크 설명 · 합치기 ---------------------------------------
def _old_backup_ok(ds):
    """<ds>_old 를 새 백업으로 바꿔도 되는지 — OpenMimic 이 만든 이 데이터셋의 백업이거나 없을 때만 (삭제와 같은 규칙)."""
    old = om.DATA_ROOT / f"{ds}_old"
    return not old.exists() or om.load_dsmeta().get(f"{ds}_old", {}).get("backup_of") == ds


def _backup_old(ds):
    """lerobot modify_tasks 는 제자리에서 고치고 백업을 남기지 않습니다 — 먼저 <ds>_old 로 백업합니다.
    고쳐지는 meta/·data/ 는 복사하고, 읽기만 하는 영상(videos/)은 하드링크로 (수 GB 를 다시 쓰지 않게, 안 되면 복사)."""
    src, old = om.DATA_ROOT / ds, om.DATA_ROOT / f"{ds}_old"
    tmp = om.DATA_ROOT / f".{ds}_old.tmp"
    for d in (tmp,):
        if d.exists():
            P.remove_dir(d)

    def link_or_copy(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)

    for sub in sorted(src.iterdir()):
        dst = tmp / sub.name
        if sub.is_dir():
            shutil.copytree(sub, dst, copy_function=link_or_copy if sub.name == "videos" else shutil.copy2)
        else:
            tmp.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sub, dst)
    if old.exists():
        P.remove_dir(old)
    os.replace(tmp, old)
    meta = om.load_dsmeta()
    meta[f"{ds}_old"] = {"backup_of": ds, "env": meta.get(ds, {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M")}
    om.save_dsmeta(meta)


def _ds_edit_check(ds):
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").is_file():
        return "데이터셋 없음"
    j = om.dataset_busy(ds)
    if j:
        return f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"
    if om.load_json(om.DATA_ROOT / ds / "meta/info.json", {}).get("codebase_version") != "v3.0":
        return "v3.0 데이터셋만 편집할 수 있습니다"
    if om.dataset_unfinalized(ds):
        return "마무리 안 된 데이터셋입니다 — 데이터셋 탭에서 복구부터 하세요"
    return ""


@app.post("/api/dataset/tasks/{ds}")
async def api_dataset_tasks(ds: str, req: Request):
    """태스크 설명 바꾸기 — episodes 를 주면 그 에피소드만, 없으면 전체. 원본은 <ds>_old 로 백업."""
    b = await om.jbody(req)
    err = _ds_edit_check(ds)
    if err:
        return JSONResponse({"error": err}, status_code=400)
    task = om.bstr(b, "task").strip()
    if not task or len(task) > 500 or "\n" in task or "\r" in task:
        return JSONResponse({"error": "태스크 설명은 한 줄, 500자 이하"}, status_code=400)
    total = int(om.load_json(om.DATA_ROOT / ds / "meta/info.json", {}).get("total_episodes") or 0)
    eps = b.get("episodes")
    if eps is not None:
        if (not isinstance(eps, list) or not eps
                or any(not isinstance(e, int) or isinstance(e, bool) or not 0 <= e < total for e in eps)):
            return JSONResponse({"error": f"에피소드 번호가 잘못됐습니다 (0~{total - 1})"}, status_code=400)
    if not _old_backup_ok(ds):
        return JSONResponse({"error": f"{ds}_old 라는 데이터셋이 따로 있습니다 — 백업이 그 폴더를 덮어쓰므로 먼저 이름을 바꾸세요"},
                            status_code=400)
    try:
        await asyncio.to_thread(_backup_old, ds)
    except OSError as e:
        return JSONResponse({"error": f"백업 실패 — 바꾸지 않았습니다: {e}"}, status_code=500)
    # draccus 는 값을 YAML 로 읽습니다 — JSON(ASCII 이스케이프)은 YAML 이라 따옴표·쉼표·한글이 그대로 들어갑니다
    op = ([f"--operation.episode_tasks={json.dumps({str(e): task for e in sorted(set(eps))})}"] if eps is not None
          else [f"--operation.new_task={om.cli_str(task)}"])
    argv = [*P.LEROBOT_EDIT, f"--repo_id=local/{ds}", f"--root={om.DATA_ROOT / ds}",
            "--operation.type=modify_tasks"] + op
    try:
        jid = om.start_job("dsedit", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"ok": True, "job": jid, "backup": f"{ds}_old"}


def _merge_sig(info):
    """합칠 수 있는지 가르는 값 — lerobot validate_all_metadata 와 같은 기준(fps · robot_type · 특징의 dtype/shape/names)."""
    feats = info.get("features") or {}
    return (info.get("fps"), info.get("robot_type"),
            {k: (f.get("dtype"), list(f.get("shape") or []), f.get("names")) for k, f in feats.items() if isinstance(f, dict)})


@app.get("/api/dataset/merge_candidates/{ds}")
def api_merge_candidates(ds: str):
    if not om.safe_name(ds) or not (om.DATA_ROOT / ds / "meta/info.json").is_file():
        return JSONResponse({"error": "데이터셋 없음"}, status_code=404)
    me = _merge_sig(om.load_json(om.DATA_ROOT / ds / "meta/info.json", {}))
    out = []
    for d in om.list_datasets():
        if d["name"] == ds or d["version"] != "v3.0":
            continue
        ok = _merge_sig(om.load_json(om.DATA_ROOT / d["name"] / "meta/info.json", {})) == me
        out.append({"name": d["name"], "episodes": d["episodes"], "ok": ok,
                    "why": "" if ok else "fps·기종·카메라·관절 구성이 다름"})
    return {"candidates": out}


@app.post("/api/dataset/merge")
async def api_dataset_merge(req: Request):
    """여러 데이터셋을 새 데이터셋 하나로 — 원본은 그대로 둡니다."""
    b = await om.jbody(req)
    srcs, name = b.get("sources"), om.bstr(b, "name").strip()
    if not isinstance(srcs, list) or len(srcs) < 2 or len(set(srcs)) != len(srcs):
        return JSONResponse({"error": "합칠 데이터셋을 2개 이상 고르세요"}, status_code=400)
    for d in srcs:
        err = _ds_edit_check(d) if isinstance(d, str) else "잘못된 이름"
        if err:
            return JSONResponse({"error": f"{d}: {err}"}, status_code=400)
    sigs = [_merge_sig(om.load_json(om.DATA_ROOT / d / "meta/info.json", {})) for d in srcs]
    bad = [d for d, sg in zip(srcs, sigs) if sg != sigs[0]]
    if bad:
        return JSONResponse({"error": f"{srcs[0]} 과 fps·기종·카메라·관절 구성이 다릅니다: {', '.join(bad)}"}, status_code=400)
    if not om.safe_name(name) or name.endswith("_old"):
        return JSONResponse({"error": "새 데이터셋 이름은 영문/숫자/._- 만 (_old 로 끝나지 않게)"}, status_code=400)
    if (om.DATA_ROOT / name).exists():
        return JSONResponse({"error": f"이미 있는 이름: {name}"}, status_code=400)
    argv = [*P.LEROBOT_EDIT, f"--new_repo_id=local/{name}", f"--new_root={om.DATA_ROOT / name}",
            "--operation.type=merge",
            f"--operation.repo_ids={json.dumps([f'local/{d}' for d in srcs])}",
            f"--operation.roots={json.dumps([str(om.DATA_ROOT / d) for d in srcs])}"]
    try:
        jid = om.start_job("dsedit", argv)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    meta = om.load_dsmeta()
    meta[name] = {"env": meta.get(srcs[0], {}).get("env", ""), "created": time.strftime("%Y-%m-%d %H:%M"),
                  "merged_from": srcs}
    om.save_dsmeta(meta)
    pname, _ = om.active_project()
    if pname:
        om.assign_to_project("datasets", name, pname)
    return {"ok": True, "job": jid, "name": name}


# ----------------------------- 페이지: 수집 (Collect) -------------------------------------------
@app.get("/collect", response_class=HTMLResponse)
def collect_page(resume: str = ""):
    virtual = om.VA.active()
    rec = next((j for j in om.jobs_index() if j["kind"] == "record" and j["alive"]), None)
    if rec:
        return (om.CSS + om.nav_html("co") + f"<script>const JID={om.js(rec['id'])};</script>" + om.COLLECT_RUN_HTML)
    busy = om.exclusive_busy()
    busywarn = om.busy_warn_html(busy, "수집을 시작할") + om.setup_needed_html()
    pname, pr = om.active_project()
    mine = set(pr["datasets"]) if pr else set()
    dsets = sorted(om.list_datasets(), key=lambda d: (d["name"] not in mine, d["name"]))
    resume_opts = "".join(
        f'<option value="{om.esc(d["name"])}" {"" if om.robot_type_ok(d["robot_type"]) else "disabled"}>'
        f'{om.esc(d["name"])} ({om.esc(d["episodes"])}ep{"" if om.robot_type_ok(d["robot_type"]) else " · " + om.esc(d["robot_type"]) + " — 모드 불일치"})'
        f'{" · 다른 프로젝트/미분류" if pname and d["name"] not in mine else ""}</option>'
        for d in dsets if d["virtual"] == virtual)      # 가상 데이터와 실제 데이터는 서로 이어 붙이지 않습니다
    task0 = (pr["task"] if pr and pr["task"] else om.CFG["default_task"])
    name_hint = f"{pname}_v{len(mine) + 1}" if pname else "pick_place_v2"
    if virtual:
        used = {d["name"] for d in dsets}
        name_hint = next(f"virtual_cube_v{i}" for i in range(1, len(used) + 2) if f"virtual_cube_v{i}" not in used)
        projline = '<p class=muted>가상 팔로 수집합니다 — 데이터셋 이름은 virtual_ 로 시작하고, 실제 팔 데이터와 섞이지 않습니다.</p>'
    elif pname:
        projline = (f'<p class=muted>프로젝트 <b class=mono>{om.esc(pname)}</b>'
                    f' — 새 데이터셋은 이 프로젝트에 자동으로 들어갑니다.</p>')
        if pr["env"] and pr["env"] != om.env_name():
            projline += (f'<p class="badge b-warn">이 프로젝트의 환경은 {om.esc(pr["env"])} 인데 지금은 {om.esc(om.env_name())} 입니다 — '
                         f'<a href="/projects">프로젝트</a>에서 다시 열면 그 환경으로 바뀝니다.</p>')
    else:
        projline = ('<p class=muted>프로젝트 없이 수집합니다 — '
                    '<a href="/projects">프로젝트</a>를 열면 태스크 설명과 이름이 채워지고 데이터셋이 묶입니다.</p>')
    return WEB.render(
        "collect.html",
        CSS=om.CSS,
        nav_html=om.nav_html('co'),
        kind_label=om.esc(om.kind()["label"]),
        robot_line="양팔 " + om.kind()["cli"]["bi_follower"] if om.BIMANUAL else "한팔 " + om.kind()["cli"]["follower"],
        busywarn=busywarn,
        projline=projline,
        name_hint=om.esc(name_hint),
        name_value=om.esc(name_hint) if pname or virtual else '',
        ept=om.VA.DEMO_S if virtual and om.VA.physics() else 30,
        neps=10 if virtual else 50,
        virtual_auto=om.VA.AUTO_HTML if virtual and om.VA.physics() else '',
        resume_opts=resume_opts,
        task0=om.esc(task0),
        start_disabled='' if om.ports_configured() and not busy else 'disabled',
        stream_checked='checked' if om.CFG.get("streaming_encoding", P.STREAMING_ENCODING_DEFAULT) else '',
        cam_list=om.esc(", ".join(om.CAM_SPECS)) or '없음 — <a href="/setup#cameras">로봇 › 포트·카메라</a>에서 등록',
        resume=om.js(resume if om.safe_name(resume) else ""))


@app.post("/api/record")
async def api_record(req: Request):
    busy = om.exclusive_busy()   # control 포함 — 제어 탭이 팔을 잡고 있으면 차단
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    b = await om.jbody(req)
    task = (b.get("task") or om.CFG["default_task"]).strip()
    neps = om._clamp_int(b.get("num_episodes"), 50, 1, 100000)
    ept = om._clamp_int(b.get("episode_time_s"), 30, 1, 3600)
    rst = om._clamp_int(b.get("reset_time_s"), 0, 0, 600)
    try:
        om._need_ports("follower")
        om._need_ports("leader")
        if om.BIMANUAL:
            om.bimanual_base_id("follower")
            om.bimanual_base_id("leader")
    except (NotImplementedError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    missing = [f"{side}/{role}" for side, roles in om.calib_status().items()
               for role, c in roles.items() if not c["ok"]]
    if missing:
        return JSONResponse({"error": "캘리브레이션 없음: " + ", ".join(missing) + " — 캘리브레이션 탭에서 먼저"},
                            status_code=400)
    if not om.CAM_SPECS:
        return JSONResponse({"error": "카메라가 등록되지 않았습니다 — 로봇 › 포트·카메라에서 추가하세요"}, status_code=400)
    # 워커를 띄우기 전에 포트를 먼저 열어 봅니다. 여기서 안 걸러내면 워커가
    # connect 단계에서 막히고, 화면에는 "준비 중…" 만 남습니다.
    # probe_port 는 시리얼을 실제로 여는 블로킹 호출이라 반드시 스레드로 —
    # async 핸들러에서 그냥 부르면 이벤트 루프가 멈춰 웹 전체가 먹통이 됩니다.
    bad = await asyncio.to_thread(om._preflight_ports)
    if bad:
        return JSONResponse({"error": "포트 점검 실패\n\n" + "\n".join(bad)}, status_code=400)
    pbad, pwarn = await asyncio.to_thread(om.power_preflight)
    if pbad:
        return JSONResponse({"error": "전원 점검 실패 — 시작하지 않았습니다\n\n" + "\n".join(pbad + pwarn)}, status_code=400)
    busy = om.exclusive_busy()      # 점검하는 몇 초 사이에 Control 등이 포트를 잡았을 수 있습니다
    if busy:
        return JSONResponse({"error": f"{busy['id']} 실행 중 — 종료 후 시작하세요"}, status_code=400)
    if b.get("mode") == "resume":
        ds = om.bstr(b, "resume_ds")
        if not om.safe_name(ds):
            return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
        root = om.DATA_ROOT / ds
        if not (root / "meta/info.json").exists():
            return JSONResponse({"error": "데이터셋 없음"}, status_code=400)
        rt = om.load_json(root / "meta/info.json", {}).get("robot_type", "")
        if not om.robot_type_ok(rt):
            return JSONResponse({"error": f"데이터셋은 {rt} 로 수집됨 — 현재 모드({om.robot_name()})와 다릅니다"},
                                status_code=400)
        bad_ds = om.VA.dataset_mismatch(om.load_json(root / "meta/info.json", {}))
        if bad_ds:
            return JSONResponse({"error": bad_ds}, status_code=400)
        j = om.dataset_busy(ds)
        if j:
            return JSONResponse({"error": f"실행 중인 작업({j['id']})이 이 데이터셋을 사용 중"}, status_code=400)
        resume, name = True, ds
    else:
        name = om.bstr(b, "name")
        if not om.safe_name(name):
            return JSONResponse({"error": "데이터셋 이름은 영문/숫자/._- 만"}, status_code=400)
        if om.VA.active() and not name.startswith("virtual_"):
            name = f"virtual_{name}"             # 이름만 봐도 가상 데이터인 줄 알게
        if (om.DATA_ROOT / name).exists():
            return JSONResponse({"error": f"이미 있는 데이터셋: {name} — 다른 이름을 쓰거나 '기존에 이어서' 선택"},
                                status_code=400)
        resume = False
    spec = {"robot": om.robot_key(), "mode": om.CFG["mode"], "arms": json.loads(json.dumps(om.CFG["arms"])),
            "cameras": json.loads(json.dumps(om.CFG["cameras"])), "fps": int(om.CFG["fps"]),
            "task": task, "num_episodes": neps, "episode_time_s": ept, "reset_time_s": rst,
            "repo_id": f"local/{name}", "root": str(om.DATA_ROOT / name), "resume": resume,
            "streaming_encoding": bool(b.get("streaming_encoding", om.CFG.get("streaming_encoding", P.STREAMING_ENCODING_DEFAULT))),
            "max_relative_target": om.mrt_value(om.CFG.get("max_relative_target"))}
    if om.VA.active():
        spec["virtual"] = True
        if b.get("virtual_auto") is True and om.VA.physics():      # 가상 리더가 시연하고 목표 수에서 끝냅니다
            spec.update(virtual_auto=True, episode_time_s=max(ept, om.VA.DEMO_S), reset_time_s=1)
    try:
        jid = om.start_job("record", [sys.executable, str(Path(om.__file__).resolve()), "--worker", "record", "{jid}"],
                        spec=spec)
    except om.JobStartError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    if not resume:
        meta = om.load_dsmeta()
        meta[name] = {"env": om.env_name(), "created": time.strftime("%Y-%m-%d %H:%M")}
        om.save_dsmeta(meta)
        pname, _ = om.active_project()
        if pname:
            om.assign_to_project("datasets", name, pname)
    return {"ok": True, "job": jid, "warn": pwarn}


@app.get("/api/record_status/{jid}")
def api_record_status(jid: str):
    if not om.safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    return JSONResponse({"status": om.record_status(jid), "tail": om.log_tail(jid),
                         "alive": om.job_alive(j)})


@app.post("/api/sendkey/{jid}/{key}")
def api_sendkey(jid: str, key: str):
    if key not in ("s", "n", "r", "q", "p"):
        return JSONResponse({"error": "허용되지 않은 키"}, status_code=400)
    ok = om.send_cmd(jid, key)
    return {"ok": ok} if ok else JSONResponse({"error": "키 전달 실패"}, status_code=400)


@app.get("/api/joblog/{jid}")
def api_joblog(jid: str):
    if not om.safe_name(jid):
        return JSONResponse({"error": "잘못된 작업 id"}, status_code=400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    return JSONResponse({"tail": om.log_tail(jid), "alive": om.job_alive(j)})
