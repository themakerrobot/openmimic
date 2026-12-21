"""작업 탭 · 데이터셋 영상 서빙.

main.py 의 설정·상태·도우미는 om.X 로 씁니다. 실행 중 다시 대입되는 전역(CFG · ARMS · BIMANUAL 등)도
om.X 로 읽어야 늘 최신 값이고, 테스트의 monkeypatch(main.X)도 그대로 통합니다. 'from main import X' 는 쓰지 마세요.
"""
import os

from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

import main as om  # main 의 설정·상태·도우미 — 실행 중 다시 대입되는 전역도 om.X 로 늘 최신 값

app = om.app  # 경로는 main 의 app 에 바로 붙습니다 (main 끝에서 이 모듈을 import 하는 순서 = 경로 순서)


# ----------------------------- 페이지: Jobs ---------------------------------------------------
JOBS_RECENT = 10        # 작업 탭에 펼쳐 보이는 끝난 작업 수 — 나머지는 접어 둡니다


@app.get("/jobs", response_class=HTMLResponse)
def jobs_page():
    jobs = [j for j in om.jobs_index() if j["kind"] != "sim"]       # 예전 판의 가상 장치 작업은 숨김
    jobs.sort(key=lambda j: j.get("started", ""), reverse=True)
    live = [j for j in jobs if j["alive"]]
    done = [j for j in jobs if not j["alive"]]

    def _row(j):
        label = om.JOB_KIND_LABEL.get(j["kind"], j["kind"])
        if j["alive"]:
            st = '<span class="badge b-run"><span class=jobk>실행 중</span></span>'
            act = f'<button class=danger onclick="kill({om.jsattr(j["id"])})">중지</button>'
        else:
            st = '<span class=badge><span class=jobk>끝남</span></span>'
            act = om.row_menu([("로그 보기", f"/jobs/{j['id']}", None, False, ""),
                            ("기록 삭제", None, f"delJob({om.jsattr(j['id'])})", True, "")])
        return (f'<tr><td><a href="/jobs/{om.esc(j["id"])}" class=mono title="로그 보기">{om.esc(j["id"])}</a></td>'
                f'<td><span class=jobk>{om.esc(label)}</span></td><td>{st}</td>'
                f'<td class=mono style="color:var(--muted)">{om.esc(j.get("started", ""))}</td>'
                f'<td style="text-align:right">{act}</td></tr>')
    head = '<tr><th>ID</th><th>종류</th><th>상태</th><th>시작</th><th></th></tr>'
    body = "".join(_row(j) for j in live + done[:JOBS_RECENT])
    if not body:
        body = '<tr><td colspan=5 class=muted>작업 기록 없음</td></tr>'
    older = ""
    if len(done) > JOBS_RECENT:
        older = (f'<details class=more style="margin-top:10px"><summary>이전 작업 보기 ({len(done) - JOBS_RECENT})</summary>'
                 f'<div class=card style="margin-top:8px"><table>{head}'
                 + "".join(_row(j) for j in done[JOBS_RECENT:]) + '</table></div></details>')
    ndel = sum(1 for j in done if j["kind"] not in om.JOBS_KEEP_KINDS)
    clear = (f'<button onclick="clearDone()">끝난 작업 기록 지우기 ({ndel})</button>' if ndel else '')
    return f"""{om.CSS}{om.nav_html('jb')}<div class=wrap>
    <p class=eyebrow>백그라운드 작업</p><h2>작업</h2>
    <div class=toolbar style="margin-bottom:10px">{clear}
      <span class=muted>ID 를 누르면 로그 · 중지 1회 = 정상 종료, 한 번 더 = 강제 종료</span></div>
    <div class=card><table>{head}{body}</table></div>{older}</div>
    <script>
    async function kill(id){{ await fetch('/api/kill/'+id,{{method:'POST'}}); setTimeout(()=>location.reload(),1500); }}
    async function delJob(id){{ await fetch('/api/deljob/'+id,{{method:'POST'}}); location.reload(); }}
    async function clearDone(){{
      if(!confirm('끝난 수집·편집·업로드 작업의 기록과 로그를 지웁니다. 학습·실행·변환 기록은 모델 화면에서 쓰므로 남깁니다. 계속할까요?')) return;
      const d=await (await fetch('/api/deljobs_done',{{method:'POST'}})).json();
      if(d.error) alert(d.error); location.reload();
    }}
    {'setTimeout(()=>location.reload(), 5000);' if live else ''}
    </script>"""


@app.get("/jobs/{jid}", response_class=HTMLResponse)
def job_log(jid: str):
    if not om.safe_name(jid):
        return HTMLResponse(f"{om.CSS}{om.nav_html('jb')}<div class=wrap>잘못된 작업 id</div>", 400)
    j = om.load_json(om.JOB_DIR / f"{jid}.json", {})
    txt = ""
    try:
        with open(j["log"], "rb") as f:             # 끝부분만 읽습니다 — 학습 로그는 수 MB
            f.seek(max(-65536, -os.path.getsize(j["log"])), 2)
            txt = om.collapse_cr(f.read().decode(errors="ignore"))[-8000:]
    except Exception:
        pass
    alive = om.job_alive(j) if j else False
    return f"""{om.CSS}{om.nav_html('jb')}<div class=wrap>
    <p class=eyebrow>작업 로그</p><h2 class=mono style="font-size:17px">{om.esc(jid)}</h2>
    <pre style="max-height:none">{om.esc(txt) or '(로그 없음)'}</pre>
    <p class="muted mono">cmd: {om.esc(j.get('cmd', ''))}</p>
    {'<script>setTimeout(()=>location.reload(),5000)</script>' if alive else ''}</div>"""


@app.post("/api/kill/{jid}")
def api_kill(jid: str, force: int = 0):
    ok = om.kill_job(jid, force=bool(force))
    return {"ok": ok, "signal": "SIGKILL" if force else "SIGINT"}


@app.post("/api/deljob/{jid}")
def api_deljob(jid: str):
    ok = om.delete_job(jid)
    return {"ok": ok} if ok else JSONResponse({"error": "실행 중인 작업"}, status_code=400)


@app.post("/api/deljobs_done")
def api_deljobs_done():
    """끝난 작업 기록·로그를 한 번에 지웁니다. 실행 중인 작업은 delete_job 이 거절하고, JOBS_KEEP_KINDS 는 남깁니다."""
    n = sum(1 for j in om.jobs_index() if not j["alive"] and j["kind"] not in om.JOBS_KEEP_KINDS and om.delete_job(j["id"]))
    return {"ok": True, "deleted": n}


# ----------------------------- 비디오 서빙 ------------------------------------------------------
@app.get("/videos/{ds}/{rest:path}")
def serve_video(ds: str, rest: str):
    if not om.safe_name(ds):
        return JSONResponse({"error": "not found"}, status_code=404)
    p = (om.DATA_ROOT / ds / "videos" / rest).resolve()
    if not om._within(p, om.DATA_ROOT / ds / "videos") or not p.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p, media_type="video/mp4")
