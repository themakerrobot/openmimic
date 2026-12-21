# OpenMimic 작업 규칙

- 기능·화면·설치 방법·파일 이름이 바뀌면 **같은 커밋에서** 문서를 갱신한다.
  - `README.md` 는 사용자 관점(무엇을·어떻게·화면 캡처)만. 기술 세부는 넣지 않고 docs 로 링크한다.
  - README 는 한국어 `README.md` 와 영어 `README.en.md` 두 벌이다. 한쪽을 바꾸면 다른 쪽도 같은 커밋에서 맞춘다.
  - 설치·업데이트·운영 세부는 `docs/INSTALL.md`, 학습 정책 세부는 `docs/POLICIES.md`, Intel/OpenVINO/XPU 는 `docs/INTEL.md`.
  - 구조·설계 이유가 바뀌면 `docs/DEVELOPMENT.md`.
- 화면이 바뀌었으면 `docs/img/` 의 해당 캡처를 다시 찍는다 (README 에 쓰인 이미지).
- 실행 파일은 `main.py`(켜고 끄는 도구는 `openmimic.sh`), 보조 모듈은 `openmimic_*.py`, 도구는 `tools_*.py`. 런타임 파일은 `openmimic_*` 이름으로 레포 폴더(또는 `OPENMIMIC_HOME`)에 생긴다.
- 화면 문자열을 바꾸면 영어 사전(`openmimic_i18n_en.json`)에도 반영한다.
- 화면·API 경로(`@app.get` 등)는 `openmimic_routes_*.py` 에 둔다. 그 안에서 main 의 설정·상태·도우미는 `import main as om` 후 `om.X` 로 쓰고
  `from main import X` 는 쓰지 않는다 (실행 중 다시 대입되는 전역이 낡은 값이 되고, 테스트의 monkeypatch 가 안 통함). 새 모듈은 `main.py` 끝의 import 목록에
  경로 순서대로 넣는다.
- 큰 화면 HTML·CSS·JS 는 `web/` 파일에 둔다. 파이썬 값은 `@@이름@@` 자리에 `WEB.render("<파일>", 이름=값)` 으로 넣는다 (f-string 이 아니므로 JS 의 `{}`·`\n` 을 두 번 쓰지 않는다).
- 화면·문서·안내 문구에서 기기를 나열할 때는 **Intel 을 NVIDIA(Thor·CUDA)보다 먼저** 쓴다 (표의 행 순서 포함).
- 화면에 보이는 탭·제목은 한국어 이름(셋업 · 캘리브레이션 · 제어 · 수집 · 데이터셋 · 학습 · 모델 · 실행 · 프로젝트 · 허브 · 작업)으로 쓴다.
- 커밋 메시지·문서·주석에는 **무엇이 바뀌었는지와 그 기술적 이유**만 쓴다. 요청한 사람·요청 문장·대화 내용·내부 사정
  (누가 어떤 기기를 쓰는지, 왜 요청했는지, 다른 제품과의 비교 경위)과 개인·기기 정보(시리얼·IP·계정·경로 속 사용자 이름)는 넣지 않는다.
  제목 한 줄 + 필요하면 바뀐 점을 짧게 나열.
- 커밋 전에 `python -m pytest -q` 와 `ruff check --select F,E9 --exclude vendor .` 를 돌린다. lerobot 모터 버스 내부(`_write`·`port_handler` 등)는
  `openmimic_motors.py` 에서만 쓴다.
