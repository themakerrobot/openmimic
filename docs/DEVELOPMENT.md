# OpenMimic 개발 문서

사용법은 [GUIDE.md](GUIDE.md), 설치는 [INSTALL.md](INSTALL.md) 에 있습니다. 이 문서는 구조와 "왜 이렇게 했는지" 를 적습니다.

- [파일 구성](#파일-구성)
- [기종 (SO-ARM101 / OMX)](#기종-so-arm101--omx)
- [설정 파일 `openmimic_config.json`](#설정-파일-openmimic_configjson)
- [포트 지정 — by-id / by-path](#포트-지정--by-id--by-path)
- [셋업 마법사 내부](#셋업-마법사-내부)
- [캘리브레이션 (SO-ARM101)](#캘리브레이션-so-arm101)
- [연결·토크 순서](#연결토크-순서)
- [추종 오차 감시](#추종-오차-감시)
- [서보 상태 감시 · 전원 점검](#서보-상태-감시--전원-점검)
- [수집 worker](#수집-worker)
- [팔 불량 점검 판정 근거](#팔-불량-점검-판정-근거)
- [보안·동시성](#보안동시성)
- [OpenVINO (Intel NPU / GPU / CPU)](#openvino-intel-npu--gpu--cpu)
- [롤아웃 실행기·실시간 모니터·시도 기록](#롤아웃-실행기실시간-모니터시도-기록)
- [모델·데이터셋 내보내기/가져오기, 이어서 학습, 정책](#모델데이터셋-내보내기가져오기-이어서-학습-정책)
- [학습 정책별 처리](#학습-정책별-처리-train_policies--policy_train_args)
- [Hugging Face Hub · HF Jobs](#hugging-face-hub--hf-jobs)
- [데이터셋 복구·사전 점검·수집 신호음 등](#데이터셋-복구사전-점검수집-신호음-등)
- [화면 구조 — 탭·첫 실행·막힘 안내](#화면-구조--탭첫-실행막힘-안내)
- [한/영 전환 (i18n)](#한영-전환-i18n)
- [Intel 기기 학습 (XPU, 실험적)](#intel-기기-학습-xpu-실험적)
- [lerobot 버전·설치](#lerobot-버전설치)
- [테스트](#테스트)

## 파일 구성

| 파일 | 설명 |
|---|---|
| `main.py` | 웹 툴의 본체 (FastAPI 앱 · 미들웨어, port 8080 — 설정·상태·공용 도우미). `python main.py --worker record <jid>` 로 수집 worker 도 겸함 |
| `openmimic_routes_*.py` | 화면·API 경로 — 아래 [경로 모듈](#경로-모듈-openmimic_routes_py) |
| `web/` · `openmimic_web.py` | 화면 HTML·CSS·JS 조각 — 아래 [화면 파일](#화면-파일-web) |
| `openmimic.sh` | 켜기·끄기·상태·업데이트·자동 시작(systemd --user). 항상 `activate.sh` 로 환경을 켜고 실행 |
| `tools_armcheck.py` | SO-ARM101(STS3215) 팔 점검 — 포트·카메라 탭·마법사 진단과 CLI 공용 |
| `tools_dxlcheck.py` | OMX(Dynamixel X) 팔 점검 — 같은 함수 이름·결과 형식 |
| `openmimic_rollout.py` | 롤아웃 실행기 — lerobot-rollout 을 같은 프로세스에서 돌리며 실시간 상태(카메라·관절·추론 ms·Hz)를 `RUN_DIR/<jid>/` 에 씀. `--openmimic.engine=ov` 면 openmimic_ov 로 신경망 교체 |
| `openmimic_hub.py` | Hugging Face Hub — 로그인 상태(whoami 캐시)·하드웨어 목록, 데이터셋 올리기/받기, 모델 받기, HF Jobs 클라우드 학습 래퍼 |
| `tools_dsrepair.py` | 마무리 안 된(끊긴) 데이터셋 복구 — huggingface/leLab `dataset_repair.py`(Apache-2.0)를 옮겨 와 백업·CLI 추가 |
| `tools_import.py` · `ImportOldData.bat` | Windows 압축판을 새 버전으로 옮길 때 예전 폴더의 데이터·설정을 복사 — 아래 [Windows 압축판](#windows-압축판) |
| `openmimic_ov.py` | ACT·ACT2 → OpenVINO 변환·검증(`convert`), 장치 조회(`devices`), OpenVINO 추론으로 lerobot-rollout 실행(`rollout`). OpenMimic 은 이 파일을 별도 프로세스로 띄웁니다 |
| `tools_jscheck.py` | 모든 페이지의 인라인 JS 를 `node --check` 로 파싱 검증 (`--en` 이면 영어 치환 후 검증) |
| `openmimic_i18n_en.json` | 영어 화면 사전 — 한국어 조각 → 영어 (한/EN 버튼) |
| `openmimic_health.py` | 서보 상태 감시 — 시작 전 전원 점검(`power_check` 계열)과 실행 중 온도·전압·보호 플래그 감시(`HealthGuard`) |
| `openmimic_train.py` | Windows 학습 실행기 — lerobot-train 을 그대로 돌리되 `checkpoints/last` 링크만 정션으로 (Windows 는 심볼릭 링크 권한 없음) |
| `openmimic_motors.py` | lerobot 모터 버스의 SDK 내부 기능(에러 비트를 무시한 쓰기·포트 놓기/닫기·ID 스캔·모델 표·진단용 원시 읽기/쓰기 `RawIO`)을 모은 곳 — `main.py`·`tools_armcheck.py`·`tools_dxlcheck.py` 는 이 파일만 거칩니다. lerobot 이 모터 계층을 바꾸면 이 파일만 고칩니다 |
| `tools_virtualarm.py` · `openmimic_virtual_*.py` | 가상 팔 — 아래 [가상 팔](#가상-팔) |
| `openmimic_ros2.py` | ROS2 토픽 보내기·받기 (cyclonedds) — 아래 [ROS2 연결](#ros2-연결) |
| `tests/` · `pytest.ini` | pytest 시험 모음 — 아래 [테스트](#테스트) |
| `.github/workflows/tests.yml` | GitHub Actions — Linux·Windows 에서 ruff + pytest |
| `.github/workflows/windows-bundle.yml` | GitHub Actions — 압축을 풀어 바로 쓰는 Windows 판 만들기 — 아래 [Windows 압축판](#windows-압축판) |
| `openmimic_platform.py` | Linux / Windows 차이를 모은 곳 — 시리얼 포트·카메라 나열과 식별자 해석, 작업 프로세스 띄우기·중지·생존 확인, 공유 폴더, OS 별 안내 문구 |
| `plugins/lerobot_robot_bi_omx/` | 양팔 OMX 팔로워 `bi_omx_follower` (lerobot 플러그인) |
| `plugins/lerobot_teleoperator_bi_omx/` | 양팔 OMX 리더 `bi_omx_leader` |
| `plugins/lerobot_policy_act2/` | ACT2 정책 `act2` — lerobot ACT 블록을 import 하고 증강·청크 보간·DINOv2 백본·flow 헤드를 설정으로 붙임 |
| `tools_act2bench.py` | ACT 와 ACT2 변형을 같은 step·시드로 학습해 시간·loss·추론 지연·성공률을 표로 비교 |
| `tools_policybench.py` | 데이터셋 없이 임의 입력으로 정책별 학습 step 시간·메모리(CUDA·XPU 는 torch 최대 할당량)를 이 기기에서 잼 — 정책마다 새 프로세스. 결과 `outputs/policybench_<시각>.md`·`.json` |
| `openmimic_bench.py` | 학습 탭 메모리·시간 예상 — 이 기기 `policybench` 결과(없으면 `REF` 참고 실측)를 카메라 수·배치로 어림하고 VRAM·RAM 과 비교 |
| `urdf/` | 3D 용 URDF·STL — SO-101 (TheRobotStudio), OMX-F (ROBOTIS) |
| `lerobot_conda.sh` | 새 기기 설치 스크립트 |
| `get.sh` · `get.ps1` | 한 줄 설치 — git 확인 → 레포 받기(있으면 `pull --ff-only`) → `lerobot_conda.sh`·`install.ps1` → `~/.local/bin/openmimic` 명령 · 바탕화면/시작 메뉴 바로 가기. `get.ps1` 은 `irm \| iex` 용이라 BOM 없는 UTF-8 이고 `exit` 대신 `throw` |
| `activate.sh` | conda 활성화 + `HF_HOME` + 작업 폴더 이동 (`lerobot_conda.sh` 가 생성) |
| `install.ps1` · `openmimic.ps1` · `activate.ps1` | Windows 판 설치·실행 도구·환경 켜기 (UTF-8 BOM — Windows PowerShell 5.1 이 BOM 없는 파일을 시스템 코드 페이지로 읽어 한국어가 깨짐) |
| `.gitattributes` | `*.ps1` 은 CRLF, `*.sh` 는 LF 로 체크아웃 (Windows 에서 clone 해도 bash 스크립트가 깨지지 않게) |

실행하면 `~/project/openmimic/` 아래에 생기는 파일 (전부 `.gitignore`):

| 파일 | 설명 |
|---|---|
| `openmimic_config.json` | 사용 중인 환경의 설정 |
| `openmimic_envs/<이름>.json` | 이름 붙은 환경들 — 전환하면 `openmimic_config.json` 으로 복사 |
| `openmimic_projects.json` | 프로젝트 (태스크·환경·데이터셋·모델). 프로젝트 하나 = 같은 이름의 환경 하나 — 만들 때 빈 환경(`blank_env_config`, 캘리브 id `<이름>_follower`)을 만들고, 열면 그 환경으로 전환(없어졌으면 다시 만듦), 이름을 바꾸면 환경 이름도 바꾸고, 지우면 그 환경도 지움. 사용 중인 환경을 지우면 default(없으면 다른 환경)로 먼저 전환 |
| `openmimic_dsmeta.json` | 데이터셋별 수집 환경·생성 시각 |
| `openmimic_wizard.json` | 마법사의 팔별 '확인 완료' 기록 (환경별) |
| `openmimic_virtual.json` · `openmimic_virtual/` | 가상 팔이 켜져 있는 동안의 상태·명령 |
| `openmimic_ros2.json` | ROS2 팀 번호 |
| `openmimic_jobs/` | 백그라운드 작업 기록·로그 |
| `openmimic_marks.json` | 불량 에피소드 표시 |
| `openmimic_trials.json` | 롤아웃 시도 결과 (체크포인트별 성공/실패) |
| `outputs/<run>/openmimic_import.json` | 다른 기기에서 가져온 모델 표시 |

## 기종 (SO-ARM101 / OMX)

기종마다 다른 것은 `main.py` 의 `ROBOT_KINDS` 표 한 곳에 있습니다. 나머지 코드는 `kind()` 로 꺼내 씁니다.
한팔/양팔(`mode`)과는 독립입니다.

| 항목 | SO-ARM101 | OMX |
|---|---|---|
| lerobot 클래스 | `SOFollower` / `SOLeader`, `BiSOFollower` / `BiSOLeader` | `OmxFollower` / `OmxLeader`, `BiOmxFollower` / `BiOmxLeader` (플러그인) |
| CLI type | `so101_follower`, `bi_so_follower` … | `omx_follower`, `bi_omx_follower` … |
| 버스 | `FeetechMotorsBus` (STS3215, ID 1~6) | `DynamixelMotorsBus` (팔로워 ID 11~16 XL430/XL330, 리더 ID 1~6 XL330) |
| 관절 단위 | ° (`use_degrees=True`), 그리퍼 0~100 | -100~100 (`use_degrees=False`), 그리퍼 0~100 |
| 캘리브레이션 | 범위를 손으로 기록 | lerobot 공장값 (오프셋 0, 범위 0~4095) |
| `Homing_Offset` 부호 | `Present = Actual − Homing` | `Present = Actual + Homing` |
| 리더 토크 | 없음 | 그리퍼만 (전류 제어, 손가락 트리거) |
| 캘리브레이션 폴더 | `robots/so_follower`, `teleoperators/so_leader` | `robots/omx_follower`, `teleoperators/omx_leader` |

- 장치 객체는 `make_arm(role, arm_cfg)` / `make_bi(role, arms)` 로만 만듭니다. 버스만 필요한 곳(포트 감시·모터 ID
  세팅·확인 단계)은 `make_bus(role, port)` — lerobot 장치가 만드는 버스를 그대로 써서 모터 ID·모델·정규화가 같아집니다.
- **OMX 단위**: `omx_leader` 에는 `use_degrees` 가 없고 항상 -100~100 입니다. 팔로워를 °로 두면 리더 값을 그대로 못 따라가서
  팔로워도 -100~100 으로 맞춥니다. 공장값 범위 0~4095 전체가 -100~100 이라 1 단위 ≈ 1.8° 입니다. 제어의 이동 속도 상한,
  데드밴드, 추종 오차 기준은 ° 로 정의돼 있어 `deg_per_unit` 으로 나눠 씁니다. `max_relative_target` 도 이 단위입니다.
- **양팔 OMX 플러그인**: lerobot(`e40b58a`, 2026-09 main 까지)에 양팔 OMX 가 없습니다. lerobot 의 `BimanualMixin` 과
  서드파티 플러그인 규칙(설치된 패키지 이름이 `lerobot_robot_*` / `lerobot_teleoperator_*` 이면
  `register_third_party_plugins()` 가 import)을 써서 `bi_so_follower` 와 같은 구조로 만들었습니다.
  팔별 id `{id}_left` / `{id}_right`, 키 접두사 `left_` / `right_`, 공용 카메라는 접두사 없음 — SO 양팔과 같습니다.
  OpenMimic 은 설치가 안 돼 있어도 `plugins/` 를 직접 읽지만, lerobot CLI(롤아웃)는 설치된 패키지만 찾으므로
  롤아웃 시작 때 설치 여부를 확인합니다.
- **OMX 3D**: ROBOTIS `open_manipulator` 의 `omx_f.urdf`(수정 없음). 관절 이름 `joint1~5`, `gripper_joint_1`(2 는 mimic)로
  매핑하고 -100~100 → ±π rad 로 바꿉니다. URDF 의 0 rad 가 엔코더 2048 이라고 가정했고, 그리퍼 0~100 → 0~0.9 rad 는
  URDF 에 범위가 없어서 추정값입니다 (`kind3d()` 에서 조정). 서보 메시가 따로 없어 모터 색 표시는 SO-ARM101 만 됩니다.
- 데이터셋 `robot_type` 은 기종·모드별로 달라서(`so_follower` / `bi_so_follower` / `omx_follower` / `bi_omx_follower`)
  기종이 다른 데이터셋은 이어받기·추론이 막힙니다. 리뷰 화면 3D 는 데이터셋을 찍은 기종으로 그립니다.

## 설정 파일 `openmimic_config.json`

```json
{
  "robot": "so101",
  "mode": "bimanual",
  "fps": 30,
  "default_task": "Pick up the block and place it in the box",
  "max_relative_target": null,
  "arms": [
    { "side": "left",
      "follower_port": "/dev/serial/by-id/usb-...", "follower_id": "follower_left",
      "leader_port":   "/dev/serial/by-id/usb-...", "leader_id":   "leader_left",
      "cameras": { "wrist": { "index_or_path": "/dev/v4l/by-id/usb-...-video-index0", "width": 640, "height": 480, "fps": 30 } },
      "view": { "x": 0.0, "y": 0.12, "yaw_deg": 0.0 } },
    { "side": "right", "...": "..." }
  ],
  "cameras": { "top": { "index_or_path": "/dev/v4l/by-id/usb-...", "width": 640, "height": 480, "fps": 30 } }
}
```

- `robot` — `so101` | `omx`. 없으면 `so101` (예전 파일 호환)
- `mode` 가 1차 기준. `single` 이면 `arms` 1개(`side: "main"`), `bimanual` 이면 `left`/`right`. 안 맞으면 로드 때 맞춥니다
- `follower_id` / `leader_id` → 캘리브레이션 파일 이름. 양팔은 `X_left` / `X_right` 형식이어야 합니다
  (lerobot 양팔 클래스가 `{id}_left.json` 으로 찾음)
- 양팔에서 팔 카메라 키는 `left_wrist` 처럼 접두사가 붙고, 최상위 `cameras` 는 그대로입니다.
  공용 카메라 이름이 팔 카메라 원래 이름과 같으면 lerobot 이 거부하므로 저장 때 막습니다
- `max_relative_target` — lerobot 상대 이동 제한. Control·수집·롤아웃 공통. 켜면 `send_action` 마다 위치를 한 번 더 읽습니다
- `arms[].view` — 3D 화면 배치 전용 (제어·데이터와 무관)
- 카메라 `rotation` — `0 | 90 | 180 | -90` (lerobot `Cv2Rotation` 값, 90 = 시계 방향). 없으면 0. `width`/`height` 는 카메라가 내는 **원본** 해상도이고,
  lerobot 의 `width`/`height` 는 회전 **뒤** 크기라 90°/270° 면 바꿔 넘깁니다(`cam_size_kw` · `cam_out_wh`) — 안 바꾸면 lerobot 이 세로 해상도로
  카메라를 열려다 실패합니다. 제어 미리보기·수집·롤아웃·재생이 모두 같은 함수를 거치고, 데이터셋 영상·정책 입력·적합성 검사(`policy_fit`·
  `ov_shape_problem`)는 회전 뒤 크기로 봅니다. 셋업 썸네일은 원본 프레임을 CSS 로만 돌려 보여 줍니다

## 포트 지정 — by-id / by-path

같은 보드 여러 개는 전기적으로 구분이 안 되고, `/dev/ttyACM*` 순서는 재부팅마다 바뀝니다.
보드에 USB 시리얼 번호가 있으면 `/dev/serial/by-id/…`(보드를 따라감), 없으면 `/dev/serial/by-path/…`(꽂은 USB 구멍을 따라감)를
자동으로 고릅니다. Seeed SO-ARM101 Pro 의 보드(`1a86:55d3`)는 시리얼 번호가 있어 by-id 가 잡힙니다.

리더/팔로워는 *포트 감시* 로 구분합니다 — 모든 포트를 토크 OFF 로 열고 엔코더를 읽어, 손으로 움직인 팔의 포트를 찾습니다.
OMX 는 리더(ID 1~6)·팔로워(ID 11~16) 모터 구성이 달라서 두 구성을 차례로 시험합니다.

## 플랫폼 분기 (`openmimic_platform.py`)

OS 에 따라 다른 코드는 이 모듈에만 둡니다. 다른 파일은 `os.name` · `sys.platform` 을 보지 않고 `P.<함수>` 를 부릅니다.
Linux 쪽은 원래 `main.py` 등에 있던 코드를 그대로 옮겼습니다.

| 기능 | Linux | Windows |
|---|---|---|
| 포트 나열 `list_serial_ports` | `/dev/ttyACM*` · `/dev/ttyUSB*` + `/dev/serial/by-id`·`by-path` 역매핑, USB 정보는 sysfs | pyserial `comports()` — `by_id = usb-<vid>_<pid>_<시리얼>`(시리얼 번호가 있을 때), `by_path` = USB 위치(`1-3.2`) |
| 저장된 포트 → 열 포트 `resolve_serial_port` | 그대로 (심볼릭 링크를 pyserial 이 따라감) | by-id → USB 위치 → COM 순서로 지금 연결된 COM 이름을 찾음. 없으면 `PortNotFound` |
| 같은 장치 비교 `port_key` | `realpath` | 해석한 COM 이름 |
| 카메라 `list_cameras` · `resolve_camera` | lerobot `find_cameras` + `/dev/v4l/by-id`·`by-path`, 값은 그대로 | DirectShow 장치 순서 = OpenCV `CAP_DSHOW` 인덱스. 안정 식별자는 `dshow:<장치 경로>`(pygrabber, 없으면 ffmpeg 목록), 열 때 인덱스 + `CAP_DSHOW` 로 바꿈 |
| 작업 띄우기·중지 `spawn_job` · `stop_job` | 새 세션 · 프로세스 그룹에 SIGINT / SIGKILL | 새 프로세스 그룹 · `CTRL_BREAK` / `taskkill /T /F` |
| 생존 확인 `job_alive` | `waitpid`·`kill(pid, 0)`·`/proc` 좀비 판정 | psutil (Windows 의 `os.kill(pid, 0)` 은 확인이 아니라 **종료**라 쓰면 안 됨) |
| 중지 처리기 `install_stop_handlers` · `forward_break_to_sigint` | SIGINT·SIGTERM | + SIGBREAK. lerobot 롤아웃은 SIGINT 처리기만 달기 때문에 CTRL_BREAK 를 그 처리기로 넘겨 시작 자세 복귀·토크 해제를 탑니다 |
| 공유 폴더 `shm_dir` | `/dev/shm` (없으면 레포 폴더) | 레포 폴더 |
| 안내 문구 `TEXT` | dialout · `/dev/serial/by-id` | 장치 관리자 · COM · USB 위치 |

설정 파일에는 계속 by-id 우선, 없으면 by-path(USB 위치)를 저장합니다. Windows 의 `COM5` 같은 이름은 꽂을 때마다 바뀔 수 있어 저장하지 않고,
lerobot 에 넘기기 직전(`make_arm` · CLI 인자 · 점검 도구)에만 해석합니다.

Windows 에서 따로 챙긴 것:

- **UTF-8 모드**: 작업 worker 에 `PYTHONUTF8=1`(`P.child_env_extra`), 서버는 `openmimic.ps1` 이 `-X utf8` 로 띄웁니다.
  설정·로그·표준출력에 한국어가 많아 Windows 기본 인코딩이면 깨지거나 `UnicodeEncodeError` 로 멈춥니다.
- **중지 신호**: 작업은 `CREATE_NEW_PROCESS_GROUP` 로 띄우고 `CTRL_BREAK` 를 그 그룹에 보냅니다.
  `GenerateConsoleCtrlEvent` 는 같은 콘솔에만 닿는데, `openmimic.ps1 restart` 뒤에는 서버(새 숨은 콘솔)와 남은 작업(옛 콘솔)이 갈립니다.
  그래서 콘솔 없는 도우미 프로세스가 작업 콘솔에 붙어(`AttachConsole`) 보냅니다 (`P._win_break`).
  lerobot 롤아웃은 SIGINT 처리기만 달아서 `P.forward_break_to_sigint` 로 넘깁니다.
- **COM 포트는 한 곳만 엶**: Linux 는 같은 tty 를 여러 곳이 열어도 되지만, Windows 는 두 번째 열기가 `Access is denied` 입니다.
  포트를 여는 시작 요청과 제어 탭 연결은 같은 관문(`_START_GATE`)을 지나고, '사용 중' 플래그는 포트를 닫은 뒤에 내립니다.
- **파일 잠금**: 열린 파일은 지우거나 바꿔치기할 수 없습니다.
  - 설정 등 바꿔치기는 `P.replace_file`, 읽기는 `P.read_text` 로 잠깐 다시 시도합니다.
  - 명령 파일은 `P.take_file`(이름 바꾸고 읽기)로 가져옵니다.
  - 데이터셋 이름 바꾸기·지우기는 `P.move_dir`·`P.remove_dir`(열린 파일이 있으면 통째로 실패)입니다.
- **학습 체크포인트 링크**: lerobot 은 `checkpoints/last` 를 심볼릭 링크로 만드는데 Windows 는 권한이 없어 `WinError 1314` 로 학습이 죽습니다.
  Windows 는 `openmimic_train.py`(`P.LEROBOT_TRAIN`)가 `update_last_checkpoint` 만 `P.link_dir`(심볼릭 링크 → 안 되면 디렉터리 정션)로 바꿔 lerobot 학습을 그대로 실행합니다.
- **에피소드 저장(영상 인코딩)**: lerobot 은 저장 때마다 카메라 수만큼 `ProcessPoolExecutor` 로 인코딩합니다. Windows 는 spawn 이라
  작업자마다 새 파이썬이 `main.py`·torch·lerobot 을 다시 import 합니다(Linux 시험에서도 작업자당 약 3.7 초, Windows 는 실시간 검사까지 더해 더 김).
  수집 worker 는 `P.avoid_spawn_pools()` 로 이 프로세스의 `ProcessPoolExecutor` 를 `ThreadPoolExecutor` 로 바꿉니다 — PyAV 인코딩·PNG 읽기는 GIL 을 풀어
  스레드로도 카메라별로 나란히 돕니다. 640×480 카메라 3대 · 300 프레임 시험: fork 7.4 초, spawn 11.7 초, 스레드 5.4 초 (4코어 Linux). 저장 시간은 수집 화면 '직전' 에 보입니다.
- **이름**: Windows 가 못 쓰는 이름(끝의 `.`, `con`·`nul`·`com1` 등)은 `safe_name` 이 `P.name_ok` 로 막습니다.

## 셋업 마법사 내부

셋업 흐름은 전압 → 모터 확인 → EEPROM 캘리브레이션 → 캘리브레이션 → 확인 순서입니다.
모터를 구동하는 단계는 없습니다.

| 단계 | 서보에 쓰는 것 |
|---|---|
| 포트 찾기 | 포트 감시 중 `Torque_Enable=0` |
| 진단 | 없음 (모터 ID 세팅 때만 ID·보드레이트) |
| 캘리브레이션 (SO) | 시작 때 `Homing_Offset=0`·위치 제한 해제, 저장 때 `Homing_Offset`·`Min/Max_Position_Limit`. 가져오기는 읽기만 |
| 캘리브레이션 (OMX) | lerobot `calibrate()` — `Operating_Mode`, `Drive_Mode`, 공장값 오프셋·범위 |
| 확인 | 없음 ('토크 끄기' 때만 `Torque_Enable=0`) |

- **보드에서 가져오기 (SO)**: lerobot 은 캘리브레이션을 파일과 모터 EEPROM 양쪽에 씁니다. 다른 PC 에서 캘리브레이션한 팔은
  EEPROM 만 읽어 파일을 다시 만듭니다 (`read_calibration` 과 같은 값). 공장값이거나 일부만 캘리브레이션돼 있으면 거부.
- **확인 단계 보정**: EEPROM 의 `Homing_Offset` 이 파일과 다르면, 연결 때 lerobot 이 파일 값을 써 넣은 뒤의 값으로 보여 줍니다
  (Feetech `+ (EEPROM − 파일)`, Dynamixel `+ (파일 − EEPROM)`).
- **한팔 ↔ 양팔 전환**: 한팔의 팔이 `left` 가 되고 지금 id 에 `_left` 를, 오른팔은 같은 이름에 `_right` 를 붙입니다
  (`follower` → `follower_left` / `follower_right`, `sim_follower` → `sim_follower_left` / `sim_follower_right`). 양팔 → 한팔은 `_left` 를 뗍니다. 같은 팔이 쓰던 캘리브레이션 파일을
  새 id 로 복사하고 '확인됨' 기록도 옮깁니다 (대상에 다른 파일이 있으면 `.json.bak`).
- **기종 전환**: 보드가 다르니 포트를 비웁니다. 캘리브레이션 파일은 기종별 폴더라 섞이지 않습니다.

## 캘리브레이션 (SO-ARM101)

`lerobot-calibrate` 와 같은 결과를 만들지만 **중앙 자세 단계가 없습니다.** STS3215 는 단일 회전 절대 엔코더라,
CLI 처럼 "중앙에 놓고 Enter" 로 잡은 자세가 실제 중앙에서 벗어나 있으면 반대쪽 끝에서 `4095 → 0` 으로 넘어가 범위가 망가집니다.
그래서 순서를 바꿨습니다:

1. `reset_calibration()` — `Homing_Offset=0`, 읽는 값이 원시 엔코더값
2. 쓸면서 연속 표본 차이로 언랩 (±2048 넘는 점프를 ∓4096 보정) → 진짜 min/max
3. 저장 때 `homing_offset = 중심 − 2047`, `range = 2047 ± span/2` (오프셋이 −2048 이면 2047 로 바꾸고 범위를 +1 — 부호-크기 11비트 한계)

- `wrist_roll` 은 범위를 재지 않고 0~4095. 저장하는 순간의 자세가 0° — 리더·팔로워를 같은 방향으로 두고 저장
- 취소하면 바뀐 EEPROM 을 이전 값으로 되돌립니다. 저장이 끝난 뒤(`committed`) 들어온 취소(창을 닫으며 보낸 신호 등)는 되돌리지 않습니다
- 저장은 처음 계산한 값(`pending`)을 고정하고 범위 기록을 멈춥니다. `write_calibration` 은 모터를 차례로 써서 중간에 실패하면 앞 모터는 이미
  새 `Homing_Offset` 이라, 그 뒤 위치로 다시 계산하면 `wrist_roll` 0° 같은 값이 틀어집니다. 다시 누르면 같은 값을 씁니다
- 캘리브레이션 레지스터 쓰기(`reset_calibration` · `write_calibration` · `calibrate`)는 `retrying_writes` 안에서 레지스터마다 3번 더 시도합니다.
  lerobot `bus.write` 기본은 다시 시도가 없어(`num_retry=0`), EEPROM 쓰기 직후 상태 패킷 하나가 늦으면
  (`There is no status packet`, Windows USB 지연에서 더 잦음) 저장 전체가 멈췄습니다. 같은 값을 다시 쓰는 것이라 안전합니다.

## 캘리브레이션 파일 관리 (여러 팔 세트)

- 파일 이름 = 캘리브 id. 기종·역할별 폴더(`robots/so_follower` 등, `CALIB_DIRS`)라 id 가 같아도 기종끼리 섞이지 않습니다.
- **id 변경 자동 복사** (`calib_rename_copies`): Setup 저장 때 같은 기종·같은 역할·같은 포트의 팔이 id 만 바뀌었으면
  옛 파일을 새 이름으로 복사합니다. 새 이름에 이미 파일이 있으면 **덮어쓰지 않습니다** — 다른 세트의 파일로 바꾸려는 의도일 수 있습니다.
  (한팔↔양팔 전환의 `convert_mode` 는 반대로 .bak 을 남기고 덮어씁니다 — 같은 팔이 이름만 바뀌는 경우라서)
- **내보내기** `/api/calib/export`: 모든 폴더의 `*.json` 을 `calibration/` 아래 상대경로 그대로 zip.
- **가져오기** `/api/calib/import`: zip 만, 4MB 이하. 알려진 폴더(`CALIB_DIRS`)·`safe_name` id·64KB 이하·
  lerobot `MotorCalibration` 모양(`id, drive_mode, homing_offset, range_min, range_max` 정수)만 받고 나머지는 건너뛴 목록으로 돌려줍니다.
  경로 탈출(`..`)·모르는 폴더는 이 검사로 막힙니다. 같은 이름의 다른 내용은 `overwrite=1` 일 때만 `.bak` 을 남기고 덮어씁니다.

## 연결·토크 순서

**토크 ON 전에 목표부터.** STS3215 / Dynamixel 의 `Goal_Position` 은 RAM 에 이전 값이 남아 있어, 토크만 켜면 그 목표로 튑니다.
`set_torque(True)` 는 현재 위치 → `Goal_Position` → `Torque_Enable=1` 순서이고, 한 모터라도 실패하면 전부 다시 끕니다.

**연결도 같은 문제** — lerobot `connect()` 는 `configure()` 를 `with bus.torque_disabled():` 안에서 돌리고 빠져나올 때
토크를 켭니다. 그래서 OpenMimic 은 팔로워를 `connect_follower()` 로 연결합니다 (Control·수집·Calib, 양팔은 팔마다):

1. `bus.connect()` → 모든 모터 `Torque_Enable=0` (Feetech 는 `Lock=0` 도)
2. 파일과 보드가 다르면 **토크가 꺼진 상태에서** `write_calibration`
3. `Goal_Position = Present_Position`
4. 카메라 → `configure()` (토크가 켜짐 — lerobot 과 같은 최종 상태). 카메라 워밍업(1 초 이상) 동안 토크가 꺼져 있어 팔이 처질 수 있으므로,
   `configure()` 가 토크를 켜는 바로 그 자리(`bus.enable_torque`, 모드·게인 쓰기가 끝난 뒤)에서 `Goal_Position = Present_Position` 을 한 번 더 씁니다

lerobot `bus.connect()` 는 모터 확인 실패 때 포트를 연 채로 예외를 내서, 실패하면 `close_arm()` 이 포트·카메라를 닫습니다.

**롤아웃도 같은 순서.** 롤아웃은 lerobot `robot.connect()` 를 그대로 쓰므로, 감싼 `connect` 가 먼저 팔마다 `_prepare_bus()` 로
포트를 열어 토크 끄기 → (파일과 다르면) `write_calibration` → `Goal_Position = Present_Position` 을 하고 포트를 닫습니다(토크는 꺼진 채).
이어지는 lerobot `connect()` 는 캘리브레이션이 맞으니 `calibrate()` 를 건너뛰고(OMX 가 공장값으로 덮어쓰지 않음), `configure()` 가 토크를 켤 때는
감싼 `enable_torque`(`_goal_before_torque`)가 바로 전에 Goal 을 현재 위치로 다시 맞춰 튀지 않습니다 — 이 움직임은 `send_action` 을 거치지 않아
`max_relative_target` 이 막지 못합니다. 맞추지 못하면 토크를 켜지 않고 실패로 끝냅니다.
롤아웃이 끝나거나 준비 중 실패하면 `_release()` 가 **버스마다** 토크를 풀고 닫습니다. 양팔 lerobot 로봇의 `is_connected` 는 '두 팔 모두' 라
한쪽 연결이 실패하면 `disconnect()` 가 예외를 내고, 이미 토크가 켜진 다른 팔이 남기 때문입니다.

**토크 해제는 모터마다 끝까지.** lerobot `bus.write` 는 에러 비트(과부하 등)만 있어도 예외를 내서, `disable_torque()` 는
멈춘 모터 하나에서 끝나고 나머지(양팔이면 다른 팔 전체)에 토크가 남습니다. E-STOP·해제·토크 끄기는 모터마다 따로 쓰고
통신 성공만 봅니다. E-STOP 은 팔로워부터 끕니다.

**제어 탭 WebSocket(`/ws/control`)의 E-STOP 우선.** 토크·팔로우 명령은 단일 스레드 풀(`cmd_pool`)에서 돌려 수신 루프가 계속 메시지를 읽게 하고,
`estop` 은 받는 즉시 처리합니다 — 세대 번호(`stop["n"]`)를 올려 아직 시작하지 않은 토크 켜기·팔로우 켜기를 무효로 하고(`set_torque(on, allow=)` 가
락 안에서 다시 확인), 모든 팔의 팔로우를 끈 뒤 팔마다 스레드 하나씩 동시에 토크를 끕니다(`_torque_off_parallel`, 응답 없는 팔이 다른 팔을 붙잡지 않게).
토크를 끄면 팔로우도 같이 꺼집니다. 탭을 닫거나 연결이 끊기면 세대 번호 → 팔로우 끄기 → 팔 루프 정지 → 팔 연결 해제 → 명령 풀 정리 →
리더 해제 → 카메라 닫기 순으로 정리합니다(카메라가 마지막 — 팔부터 놓음). 세대 번호·명령 풀은 팔을 연결하기 전에 만들어 두어,
연결 도중 실패하거나 탭을 닫아도 같은 정리를 끝까지 합니다. 서보 감시가 멈춘 동안(`health_stop`)은 팔로우 켜기를 거부합니다.
제어 탭 카메라가 열리다 실패하면(설정·워밍업 실패) lerobot 이 이미 띄운 읽기 스레드를 `disconnect()` 로 닫습니다 — 안 닫으면 다음 수집이 그 카메라를 못 엽니다.

**OMX 리더 연결 순서**: `bus.connect()` → 토크 끄기 → 보드 값 스냅샷 → (파일과 다르면) `write_calibration` → `configure()`.
Dynamixel 은 토크가 켜진 채로 EEPROM(`Homing_Offset` 등)에 쓰면 거부되므로 쓰기 전에 끕니다. 캘리브레이션 세션은 연결 직후 보드 값을
스냅샷해 두고(`_snapshot_calib`), 취소하면 그 값으로 되돌립니다 — 파일을 먼저 보드에 쓴 뒤의 값으로 되돌리면 취소가 아무 일도 하지 않습니다.

## 추종 오차 감시

제어의 명령 적분기는 목표 도달 후 쓰기를 멈추는데, 서보가 명령을 놓치면(막힘·보호·유실) 영원히 어긋납니다.

- 실측이 **최근 `TRACK_LAG_S`(0.3초) 동안의 명령 범위**에서 `TRACK_WARN_DEG`(6°) 넘게 벗어난 상태(`ArmCtl.off_track`)가 `STUCK_HOLD_S`(1초) 계속되면 그 관절을 빨갛게 표시.
  지금 명령과 바로 비교하면 서보가 늘 조금 늦으므로 (속도 × 지연)만큼 차이가 유지됩니다 — 리더를 1초 넘게 빨리 움직이면 정상인데도 경고가 떴습니다.
- 팔 루프는 `ARM_HZ`(40), 화면 전송은 `CONTROL_HZ`(20). 속도 상한은 °/초이고 실제로 지난 시간만큼 적용합니다(두 주기까지) —
  슬라이더 `SLIDER_DEG_S`(50), 팔로우를 켠 직후 `FOLLOW_DEG_S`(120), 모든 관절이 `FOLLOW_NEAR_DEG`(6°) 안으로 따라잡은 뒤 `FOLLOW_FAST_DEG_S`(240).
  팔로우를 끄거나 토크를 끄거나 루프가 `TRACK_LAG_S` 넘게 끊기면 다시 느린 상한부터 시작합니다.
- 통신이 느려 주기를 넘겨도 `ARM_IDLE_S`(2 ms)는 쉽니다 — 잠금을 곧바로 다시 잡으면 E-STOP 이 잠금을 못 얻고 밀립니다
- 그리퍼는 물체를 쥐면 명령보다 덜 닫히는 게 정상이라, 토크가 풀렸을 때(`Torque_Enable=0`)만 경고
- 도달 후에도 `GOAL_REFRESH_S`(1초)마다 같은 목표를 다시 씀
- 1초마다 온도·`Torque_Enable`·부하(OMX 는 `Present_Current`)를 읽어 원인을 가립니다

| Torque_Enable | 부하 | 판정 |
|---|---|---|
| 0 | — | 연결한 뒤 보호 비트가 섰으면(`HealthGuard.tripped`) 보호 동작, 아니면 전원이 순간적으로 끊겨 서보가 다시 켜졌을 가능성 (`Torque_Enable` 은 RAM 이라 켜질 때 0) |
| 1 | 큼 | 기계적으로 막혀 버티는 중 (과열 위험) |
| 1 | ~0 | 명령을 안 받음 (배선·ID·펌웨어) |

- lerobot 의 `Failed to sync read … on ids=[1, 2, 3, 4, 5, 6]` 은 **요청한** ID 를 모두 적은 것이라, 하나만 답하지 않아도 같은 문구입니다.
  `ERR_HOLD_S` 넘게 끊기면 `ArmCtl._find_fault` 가 그 팔(리더/팔로워)의 모터마다 ping 을 보내 답하지 않는 모터를 적습니다. 다시 이어져도 연결을 풀 때까지 화면에 남깁니다
- 전압은 1초에 한 번 읽은 값이라 더 짧은 강하는 `최저` 에도 안 잡힐 수 있습니다

## 서보 상태 감시 · 전원 점검

`openmimic_health.py`. 저가 서보 팔에서 실제로 고장 나는 지점(어댑터 혼용, 과열, 다채널 전원 강하)을 시작 전·실행 중에 봅니다.

**시작 전 전원 점검** — 제어(팔 연결 직후), 수집·실행(작업을 띄우기 전, `power_preflight`)에서 팔(보드)마다 서보 전압을 읽습니다.
수집·실행은 `tools_armcheck` / `tools_dxlcheck` 의 `BusIO` 로 포트를 잠깐 열어 읽기만 합니다 (쓰기 없음, 토크 무변경).

| 조건 | 결과 | 근거 |
|---|---|---|
| 서보 `Max_Voltage_Limit` 초과 / `Min_Voltage_Limit` 미만 | 막음 | [EEPROM] 서보 자신의 보호값 |
| SO-ARM101 리더가 12V 계통 (중앙값 7.0 V 이상) | 막음 — 어댑터가 바뀐 것 | [Seeed] 7.0 V 경계 |
| SO-ARM101 팔로워가 5V 계통 / 계통 범위(4.5~5.5, 10.5~13.5 V) 밖 | 경고 | [Seeed] |
| 같은 팔(역할·캘리브 id)의 지난번 전압과 20% 이상 다름 | 경고 | [경험값] `openmimic_power.json` 에 기억 |

OMX(Dynamixel)는 계통 판정 출처가 없어 EEPROM 한계값과 지난번 비교만 씁니다.

**실행 중 감시 (`HealthGuard`)** — 팔로워 버스에서 `PERIOD_S`(1 s)마다 온도·전압·보호 플래그(Feetech `Status`, Dynamixel
`Hardware_Error_Status`)를 `sync_read` 합니다. 반이중 버스라 다른 스레드에서 읽으면 패킷이 섞이므로, 제어 루프와 같은 스레드에서
`get_observation` 직후에 `poll()` 을 부릅니다 (실행 = `openmimic_rollout` 의 `get_observation` 감싸기, 수집 = worker 의 같은 감싸기,
제어 = 팔 루프의 1 초 읽기 자리). 연결 직후 EEPROM 한계값(`Max_Temperature_Limit`·`Temperature_Limit`, 전압 한계)과
기준 전압(모터마다 첫 측정값)을 잡습니다.

| 조건 | 수준 | 근거 |
|---|---|---|
| 새로 선 보호 비트 (과열·과부하·과전류·입력 전압 등) | 정지 | [SDK] / [ROBOTIS] — 시작 때 이미 서 있던 비트는 경고만 |
| 온도 ≥ 한계 − 5 °C / ≥ 한계 − 10 °C | 정지 / 경고 | [EEPROM] + [경험값] 여유 (STS3215 공장 한계 70 → 경고 60 = Seeed 권장 상한) |
| 전압 < `Min_Voltage_Limit` 또는 > `Max_Voltage_Limit` | 정지 | [EEPROM] |
| 시작 때보다 20% / 10% 이상 강하 | 정지 / 경고 | [경험값] |

EEPROM 값이 0 이면(읽지 못함·설정 없음) 그 항목은 판정하지 않습니다. 전압·온도 한계와 강하는 **모터마다 자기 EEPROM 값·시작값**과
비교합니다(`over_limits`) — 한 버스에 정격이 다른 모터가 섞여도(예: 12V 급 + 5V 급) 한 모터의 한계를 다른 모터에 대지 않게. 시작 전 점검(`judge_power`)도 같습니다.
시작 순간 이미 정지 조건이면(직전 작업으로 뜨거운 서보 등) `start()` 가 그 판정을 소비하지 않아, 첫 정기 측정에서 정지합니다. 정지하면:
- **실행** — lerobot 롤아웃의 `shutdown_event` 를 세움(`build_rollout_context` 를 감싸 잡아 둠, 없으면 자기 자신에게 SIGINT) — 작업 탭 '중지' 와 같은 경로: lerobot 이 시작 자세 복귀·토크 해제
- **수집** — `q` 와 같은 경로 (녹화 중이던 에피소드는 버리고 끝냄 — 이상 구간을 데이터에 남기지 않음)
- **제어** — 토크는 두고(팔이 떨어지지 않게) 리더 팔로우를 끄고 명령을 현재 위치로 고정, 정지 조건이 풀릴 때까지 슬라이더 명령 무시

에뮬레이터에서 잰 비용: 실행 제어 주기 29.8 Hz (목표 30). 실제 팔에서의 지연·오탐 여부는 아직 실측 전입니다.

## 수집 worker

**시작·저장 뒤 천천히 다가가기** (`SoftFollow`): `record_loop` 은 리더 값을 바로 보내므로, 자세가 벌어져 있으면 팔로워가 한 번에 튑니다. 대기에 들어갈 때마다(저장 중 리더를
옮겼을 수 있음), 또는 명령이 `TRACK_LAG_S` 넘게 끊겼을 때 `FOLLOW_DEG_S` 로 다가가고, 따라잡은 뒤에는 lerobot 그대로 보냅니다. 녹화는 따라잡은 뒤에만 시작합니다.

**E-STOP**(키 `e`): 명령 스레드가 `arm_lock` 을 잡고 바로 토크를 풉니다 — 영상 저장 중에도 듣도록 녹화 루프를 기다리지 않습니다. 그 뒤의 팔 통신은 `EStop` 예외로 끝나고
진행 중이던 에피소드만 버립니다. 화면의 강제 종료도 E-STOP 을 먼저 보냅니다 — 답이 있으면 데이터셋 마무리를 1분까지 기다리고, 2초 안에 답이 없으면 끊습니다.

**읽기 재시도** (`openmimic_motors.retry_reads`): lerobot 의 `get_observation`·`get_action` 은 `num_retry=0` 이라 USB 패킷 하나만 빠져도 수집·추론이 통째로 끝납니다. 연결 뒤 버스마다
두 번 더 읽게 합니다. 제어 탭은 다음 주기에 다시 읽으므로 재시도 없이, `ERR_HOLD_S`(0.5초) 넘게 이어질 때만 오류를 띄웁니다.

- **영상 인코더**(`RECORD_VCODEC` · `record_rgb_encoder()`): 새 데이터셋은 H.264(libx264 `veryfast`, crf 23, GOP 2). lerobot 기본 AV1
  (libsvtav1 preset 12, crf 30)과 같은 화질(PSNR 28.5 / 34.4 dB, 잡음 많은·부드러운 합성 화면)에서 640×480 30fps 카메라 1대당 CPU 0.20~0.23 코어
  (AV1 0.70~1.15 코어), 용량은 같거나 작고(3.8 / 1.6 MB vs 9.6 / 1.7 MB, 300프레임), 디코드가 3~6배 빠릅니다. PyAV 배포판(Linux·Windows 15.1)에
  libx264 가 들어 있고, 없으면 AV1 로 돌아갑니다. **이어서 수집**은 `meta/info.json` 의 영상 설정(`from_video_info`)을 그대로 써 코덱을 섞지 않습니다.
  lerobot `vcodec=auto` 는 장치가 없어도 `h264_nvenc` 를 사용 가능으로 잡아(코덱 목록만 확인) 쓰지 않습니다. 쓴 인코더는 작업 로그 첫머리에 남깁니다.
- **녹화하면서 바로 압축**(lerobot `streaming_encoding`): 수집 화면 체크박스(브라우저에 기억), 기본값 `P.STREAMING_ENCODING_DEFAULT`(모든 OS 켬).
  lerobot 은 인코더 큐가 차면 경고만 남기고 프레임을 버려 영상이 데이터보다 짧아지므로, worker 가 `lerobot.datasets.video_utils` 의
  `Encoder queue full … dropped` 경고를 세어 빠진 에피소드는 `clear_episode_buffer()` 로 버립니다.
  시험(4코어 Linux, 640×480 카메라 3대 30fps, 잡음 많은 합성 화면): 녹화 중 CPU H.264 약 1.0 코어 / AV1 1.9 코어(프레임 생성 포함),
  저장 0.14~0.28초, 빠진 프레임 0.
- **실제 수집 주기**: `_Preview` 가 `get_observation` 호출 시각을 모아 최근 2초의 주기(`status.hz`)를 씁니다. 수집 화면은 대기·녹화 중에
  `수집 주기 x / fps Hz` 를 보이고 목표의 90% 아래면 경고합니다 — 데이터셋 타임스탬프는 `프레임 번호 / fps` 라 루프가 느리면 실제보다 빨라집니다.
  흔한 원인: 무압축(YUYV) 카메라 여러 대의 USB 대역폭, Windows 실시간 검사가 프레임 PNG 를 검사하는 부하. 셋업은 카메라가 2대 이상이고 MJPG 가 아닌 것이 있으면 경고합니다.
- **카메라 실제 fps**: lerobot 은 카메라 최신 프레임을 기다리지 않고 꺼내 가므로(`read_latest`) 카메라가 느려도 수집 주기는 정상이고
  같은 프레임이 반복 저장됩니다. `_Preview` 가 카메라별로 새 프레임(새 배열 객체)이 들어온 시각을 세어 `status.cam_hz` 에 쓰고,
  수집 화면은 카메라가 루프 주기의 85% 아래면 그 카메라 이름과 fps 로 경고합니다.

`lerobot-record` 는 터미널 키보드로 조작하는데, PTY 로 키를 넣으면 X11 세션에서 pynput 이 가로채 버려집니다.
그래서 `python main.py --worker record <jid>` 가 lerobot `record_loop()` 를 직접 부르고, 웹 버튼이 `events` 를 바꿉니다.
데이터셋 생성·인코딩·저장 흐름과 인코더 기본값은 `lerobot_record.record()` / `DatasetRecordConfig` 와 같습니다.

worker ↔ 웹은 파일로 통신합니다 (`/dev/shm/openmimic/<jid>/`): `status.json`(상태), `cam_<name>.jpg`(미리보기), 키 명령(s/n/r/q).
키는 누를 때마다 파일 하나(`cmd.<시각 ns>.<pid>.k`, 임시 파일 → `os.replace`)로 쓰고 worker 가 이름순으로 하나씩 가져갑니다 — 한 파일을 덮어쓰면
빠르게 두 번 누른 키 중 앞의 것이 사라집니다. 예전 판의 `cmd` 파일도 계속 읽습니다.
미리보기 JPEG 은 가로 480 px 이하로 줄이고(`PREVIEW_W`), 새 프레임이 없으면 다시 쓰지 않습니다 — 원본 해상도는 데이터셋에만 들어갑니다.
새로 만든 데이터셋에 저장된 에피소드가 0개로 끝나면(연결 실패 등) worker 가 폴더를 지웁니다(`_drop_empty_new_dataset`) — 같은 이름으로 바로 다시 시작할 수 있게.
수집 화면은 작업이 오류·서보 이상·비정상 종료로 끝나면 새로고침하지 않고 메시지와 로그를 남깁니다.

작업 점유 검사: `robot_busy()` 는 팔을 쓰는 것(제어 탭·셋업 감시·캘리브레이션·수집·실행)만, `exclusive_busy()` 는 여기에 학습을 더합니다.
수집·실행 시작은 `exclusive_busy()`, 셋업·캘리브레이션·환경/프로젝트 전환은 `robot_busy()`, 제어 탭은 `robot_busy(control=False)` 로 봅니다.
`busy_warn_html(..., scope=)` 의 배너는 `/api/busy?scope=` 로 같은 조건을 폴링해 풀리면 새로고침합니다.
그래서 OpenMimic 을 재시작해도 진행 중인 수집에 다시 붙습니다.

- **대기(ready)** 는 `record_loop(dataset=None)` — 기록 없이 리더만 따라갑니다. 녹화는 `s` 를 눌렀을 때만
- 단계에 맞지 않는 키는 무시 (`s` 는 대기에서만, `n`/`r` 은 녹화 중에만)
- 프레임 0개 에피소드는 저장하지 않음
- 끝낼 때 팔부터 놓고(팔마다 토크 해제·포트 닫기 — `release_arms()`, 예외로 끝나도 `finally` 에서 한 번만) 데이터셋을 마무리(영상 인코딩이 길어도 팔이 토크를 잡은 채 기다리지 않게)
- 양팔 이미지 기록 스레드 수는 관측 키로 셉니다 (`robot.cameras` 는 `wrist` 이름이 겹쳐 적게 셈)
- 일시정지는 지원하지 않습니다 — v3.0 은 등간격 타임스탬프 전제
- 대기 중 2초마다 루프를 끊고 온도를 읽습니다 (반이중 버스라 녹화 루프와 동시에 읽으면 안 됨)
- **리셋 시간**(`spec.reset_time_s`, 0~600 초): 0 이면 위와 같고, 0 보다 크면 두 번째 대기부터 `status.auto=true`·`t0`·`phase_len` 을 써서
  화면이 남은 초를 보이고, 시간이 지나면 `s` 를 누른 것처럼 녹화를 시작합니다. 대기 조각은 남은 시간만큼 줄여(`min(READY_CHUNK_S, 남은 시간)`) 늦지 않게 끝냅니다.
  `p` 는 그 대기에서만 자동 시작을 끄고(`exit_early` 로 조각을 깨워 바로 반영), 다음 저장 뒤에는 다시 켜집니다. 첫 에피소드는 늘 직접 시작합니다

## 팔 불량 점검 판정 근거

**SO-ARM101 (`tools_armcheck.py`)**

| 값 | 출처 |
|---|---|
| 보호 비트 1 전압 · 2 각도센서 · 4 과열 · 8 과전류 · 32 과부하 | Feetech SDK `ERRBIT_*` |
| 전압 `Present_Voltage / 10`, 5V 계통 4.5~5.5 V / 12V 계통 10.5~13.5 V (7.0 V 미만이면 5V) | [Seeed_RoboController](https://github.com/Seeed-Projects/Seeed_RoboController) |
| 온도 60 °C 주의, 70 °C 서보 차단, Status 레지스터(65) | 같은 저장소 |
| 엔코더 흔들림 3/10 tick, 튐 400 tick, 쓸기 최소 범위, 온도 편차 8 °C | 경험값 |

**OMX (`tools_dxlcheck.py`)**

| 값 | 출처 |
|---|---|
| 모터 ID·모델 (1060 XL430-W250, 1200 XL330-M288, 1190 XL330-M077) | lerobot `omx_follower`/`omx_leader`, `dynamixel/tables.py` |
| `Hardware_Error_Status`(70) bit0 입력 전압 · bit2 과열 · bit3 모터 엔코더 · bit4 전기 충격 · bit5 과부하 | ROBOTIS DYNAMIXEL X e-Manual |
| 응답 Error 바이트 bit7 = Alert | ROBOTIS Protocol 2.0 |
| 전압은 표시만 (판정 안 함) | — |

모터를 구동하는 시험은 없습니다 (Seeed `servo_register_diag.py --move` 는 조립된 팔에 쓰면 안 됩니다 — 목표 없이 토크를 켜고
절대 위치로 보냄).

## 보안·동시성

- 인증 기본 꺼짐 (`OPENMIMIC_TOKEN` / `OPENMIMIC_AUTH=on` 으로 켬)
- 다른 사이트에서 온 POST·WebSocket 은 403 (`Sec-Fetch-Site: cross-site` 또는 `Origin` 호스트 불일치) — CSRF 방지
- 인증이 꺼져 있으면 `Host` 이름도 봅니다(`host_ok`) — IP 주소·`localhost`·점 없는 PC 이름·사설 접미사(`.local` `.lan` `.home.arpa` `.internal` 등)·
  이 PC 의 hostname·`OPENMIMIC_ALLOWED_HOSTS` 만 받습니다. 외부 페이지가 자기 공개 도메인을 이 PC IP 로 다시 풀어(DNS 리바인딩) Origin·Host 를
  둘 다 맞추는 경우를 막습니다. 인증이 켜져 있으면 토큰 쿠키가 그 도메인으로 가지 않으므로 보지 않습니다
- 본문의 문자열 값은 `bstr()` 로 읽어 숫자·배열이 오면 400 (500 이 아님)
- 팔·GPU 를 잡는 시작 요청(`/api/record`, `/api/calib/start` …)은 한 번에 하나씩 처리 (두 번 누름 경쟁 방지)
- record/rollout/train/Control/Setup 세션은 서로 배타 (학습 + Control 은 동시 허용)
- 데이터셋 사용 중 판정은 작업 spec·CLI 인자를 정확히 비교 (녹화 중 삭제 방지)
- JSON 파일은 임시 파일 + `os.replace` 로 원자적으로 씀
- 작업 PID 재사용 방지 (`/proc/<pid>/stat` starttime 비교)
- 작업 json 캐시는 (mtime, 크기, inode) 로 판정 — 시작할 때 몇 ms 안에 세 번 쓰므로 mtime 틱이 굵은 파일시스템(NTFS 등)에서
  mtime 만 보면 pid 없는 내용이 캐시에 남아 실행 중인 작업이 바쁨 판정에서 빠집니다
- 시작 요청 묶음(`_START_PATHS`·`_START_PREFIXES`)에 이어서 학습·체크포인트 삭제·데이터셋 삭제·이름 바꾸기도 넣어, 확인과 시작 사이에 다른 작업이 끼지 않게
- 요청 본문은 `jbody()` 로 읽습니다 — JSON 이 아니거나 객체가 아니면 400. `HTTPException` 도 화면이 읽는 `{"error": …}` 형식으로 돌려줌
- 작업 id 는 `O_CREAT|O_EXCL` 로 만들어 같은 초에 두 작업이 같은 id 를 갖지 않음. 프로세스를 못 띄우면 만든 json·log 를 지움
- 에피소드 삭제(제자리 편집)는 원본을 `<이름>_old` 로 옮기고 dsmeta 에 `backup_of` 를 남깁니다. 남의 것으로 표시된(또는 표시 없는) `<이름>_old` 가
  이미 있으면 덮어쓰지 않고 거부. lerobot 은 원본을 `_old` 로 옮긴 **뒤에** 번호를 검사하므로, 없는 번호가 표시돼 있거나 전부 지우려 하면
  시작 전에 거부합니다(그대로 두면 작업이 실패하고 데이터셋이 `_old` 로만 남음)
- 토큰 비교는 바이트로(`secrets.compare_digest` 가 비 ASCII 문자열에서 예외를 내지 않게). `openmimic_token.txt` 가 있으면 환경 변수 없이도 인증이 켜짐
- 카메라 스캔(`/api/setup/cameras`)은 제어 탭이 카메라를 잡고 있어도 거부 — 열려 있는 카메라를 스캔이 또 열지 않게 (수집·실행 중 거부와 같은 규칙)

## OpenVINO (Intel NPU / GPU / CPU)

목표: Intel Core Ultra(Meteor Lake 이상)의 NPU 로 ACT·ACT2 체크포인트를 추론 (학습은 Intel GPU·HF Jobs·NVIDIA 기기 어디서든).

**바꾸는 범위는 신경망 하나뿐입니다.** lerobot 체크포인트에서 정규화/역정규화는 모델 밖
(`policy_preprocessor*.json` / `policy_postprocessor*.json`)에 있으므로, 그 파이프라인은 lerobot 것을 그대로 쓰고
`ACTPolicy.model` 의 추론 경로만 IR 로 바꿉니다 (ACT2 는 `predict_action_chunk` 만 바꿔 청크 보간·큐는 PyTorch 코드 그대로). 관절 순서·단위·카메라 키가 PyTorch 경로와 같다는 게 보장됩니다.

변환 (`openmimic_ov.py convert`)
- `ACTCore(state, [env_state], *images) → actions (1, chunk, A)` 로 감싼 뒤 `openvino.convert_model` (정적 shape).
  추론 때 VAE 인코더는 안 쓰므로(잠재 = 0) IR 에도 없습니다.
- 정적 shape = 학습 데이터의 `input_features` shape. NPU 는 동적 shape 를 못 받습니다.
- FP16 가중치로 저장(`compress_to_fp16`). `--int8` 이면 NNCF `quantize(model_type=TRANSFORMER)` — 보정 데이터는
  학습 데이터셋 64 프레임을 preprocessor 에 통과시킨 것. 데이터셋을 못 찾으면 INT8 은 만들지 않습니다(임의 입력 보정은 의미 없음).
- 검증: 데이터셋 8 프레임(없으면 정규분포 임의 입력)으로 PyTorch CPU 출력과 비교. 정규화 공간 최대 오차 ≤ 0.05(FP16) / 0.25(INT8)
  이면 `parity`. 화면에는 postprocessor 로 되돌린 **관절 단위** 오차를 보여 줍니다. p95 ≤ 1000/fps 면 `realtime`.
- 산출물 `<pretrained_model>/openvino/` : `act_fp16.*`, `act_int8.*`, `ov_meta.json`(입력 이름·shape, 장치별 결과,
  `model.safetensors` 의 크기·mtime 지문), `cache/`(컴파일 캐시 — NPU 첫 컴파일 이후 빨라짐).
- 모델 생성 시 `pretrained_backbone_weights=None` — ImageNet 가중치를 내려받지 않습니다(어차피 체크포인트 가중치로 덮어씀).

추론 (`openmimic_ov.py rollout --ov.* <lerobot-rollout 인자>`)
- 같은 프로세스에서 `lerobot.scripts.lerobot_rollout.main()` 을 그대로 실행하고 `ACTPolicy.predict_action_chunk` 만 교체합니다.
  `select_action` 의 액션 큐·`n_action_steps`·temporal ensemble, `max_relative_target`, 중지(SIGINT) 시 시작 자세 복귀 + 토크 해제는
  PyTorch 경로와 같은 코드입니다.
- IR 컴파일은 로봇 연결 **전**에 끝냅니다(NPU 첫 컴파일이 길어도 팔이 연결된 채 멈춰 있지 않게).
- 장치 대체: 요청 장치 → 그보다 뒤의 NPU → GPU → CPU. 대체되면 로그에 `!!` 로 남깁니다.
- `--device=cpu`, `--policy.pretrained_backbone_weights=null` 을 붙입니다. 후자가 없으면 오프라인 기기에서 torchvision 다운로드로 죽습니다
  (PyTorch 경로는 기존 동작 유지).
- 입력 shape 가 변환 때와 다르면 첫 추론에서 예외 → lerobot teardown(시작 자세 복귀) 후 종료. OpenMimic 은 그 전에
  `ov_shape_problem()` 으로 Setup 카메라 이름·해상도를 대조해 시작 자체를 막습니다.

OpenMimic 쪽
- `openvino` 는 OpenMimic 프로세스에서 import 하지 않습니다. 장치 조회도 `openmimic_ov.py devices` 를 띄워서 합니다(2분 캐시) —
  웹 프로세스가 NPU 를 붙잡지 않게, 그리고 openvino 가 없는 Thor 에서도 그대로 뜨게.
- 작업 종류 `ovconvert` (spec 에 체크포인트). 롤아웃·다른 변환과 동시 실행 금지(지연 측정이 틀어지고 IR 을 덮어씀).
  OV 롤아웃은 작업 종류가 그대로 `rollout` 이라 배타·중지·체크포인트 삭제 보호가 기존 규칙을 따릅니다.
- `/api/ov/status?ckpt=` · `/api/ov/convert` · `/api/rollout` 의 `engine: torch | ov:NPU | ov:GPU | ov:CPU`, `precision: fp16 | int8`.
- `/api/rollout` 은 변환 때 그 장치·정밀도로 잰 결과가 컴파일 실패이거나 정합성 실패(`parity` 거짓)면 막습니다. 변환 때 없던 장치(측정 없음)는 막지 않습니다.

## 롤아웃 실행기·실시간 모니터·시도 기록

추론 중 카메라·3D 와 함께 관절 명령값·지연을 보여 주고, 시도마다 성공/실패를 기록해 체크포인트별 실기 성공률을 쌓습니다.

- 모든 롤아웃(PyTorch/OpenVINO)은 `openmimic_rollout.py` 로 띄웁니다. `lerobot.scripts.lerobot_rollout.main()` 을 그대로 부르고
  세 곳만 감쌉니다 — 관찰만 하고 로봇에 가는 명령은 바꾸지 않습니다.
  - `lerobot.rollout.context.make_robot_from_config` → 로봇 인스턴스의 `get_observation`(카메라 프레임·관절 실측·제어 주기),
    `send_action`(마지막 명령), `connect`(단계 표시)
  - `SyncInferenceEngine.get_action` → 틱별 시간. 최근 5 초 중앙값 = 보통 틱(큐에서 꺼내기), 최대 = 청크 계산
  - `RolloutStrategy._teardown_hardware` → "시작 자세로 복귀 중" 단계(E-STOP 이면 복귀·`disconnect()` 없이 엔진만 정지), 끝나면(예외로 끝나도) 로봇이 아직 연결돼 있으면 `disconnect()`(토크 해제)
  - `lerobot.rollout.build_rollout_context` → `shutdown_event` 를 잡아 두고(서보 감시 정지용), 만드는 도중 예외(정책 입력 불일치 등)면
    이미 연결된 팔을 버스마다 해제 — lerobot 은 이 경우 teardown 을 부르지 않아 토크가 켜진 채 남습니다
- 별도 스레드가 10 fps 로 `status.json`·`cam_*.jpg` 를 원자적으로 씁니다 (수집 worker 와 같은 규칙, 제어 루프에 인코딩 비용 없음).
  웹은 `/api/rollout/status/<jid>`, `/api/runstream/<jid>/<cam>`(MJPEG) 로 읽습니다.
- ACT·Diffusion 체크포인트면 `--policy.pretrained_backbone_weights=null` 을 붙입니다. 모델을 만들 때 torchvision 이
  ImageNet 가중치를 내려받는데 곧바로 체크포인트 가중치로 덮어써져 쓸모가 없고, 오프라인 기기에서는 여기서 죽습니다.
  BatchNorm/GroupNorm 구조는 `use_group_norm` 이 따로 정하므로 구조는 같습니다.
- 시작 전 확인: 팔로워 포트·(양팔) 공통 id·팔로워 캘리브레이션 파일이 없으면 작업을 띄우기 전에 거부(lerobot 이 팔을 연 뒤에 묻다 멈추지 않게).
- 시도 기록: `POST /api/rollout/trial {job, result: success|fail|undo}` → `openmimic_trials.json` 의 체크포인트(outputs 기준 상대경로) 목록에 추가.
  작업 id·엔진·환경을 같이 남깁니다. 끝난 실행도 `/rollout?job=<jid>` 로 다시 열어 기록할 수 있습니다.
- 화면 갱신은 앞 요청이 끝난 뒤 다음 요청(0.5 s) — 서버가 느려도 요청이 쌓이지 않고, 늦게 온 옛 응답은 버립니다.

### 에피소드 재생 (`openmimic_rollout.py --openmimic.mode=replay`)

데이터셋 리뷰의 **팔로 재생**. lerobot-replay 와 같은 일(에피소드 `action` → `send_action`, 데이터셋 fps × 속도 0.25/0.5/1)을 롤아웃 실행기 안에서
`replay_main()` 으로 합니다 — lerobot-replay 를 그대로 쓰지 않는 이유는 첫 `action` 을 바로 보내(현재 자세와 멀면 팔이 한 번에 튐) 끝나면
그 자리에서 토크를 풀고(팔이 떨어짐), 중지·서보 이상 처리가 없기 때문입니다.

- 연결은 롤아웃과 같은 `wrap_robot`(`_prepare_bus` → `_goal_before_torque` → `HealthGuard`). 카메라는 열지 않습니다(`robot_cli_args(cameras=False)`).
  `max_relative_target` 은 설정값 그대로 걸립니다
- 순서: 현재 자세 기억 → 첫 프레임 자세까지 직선 보간으로 천천히(`MOVE_UNITS_PER_S` 40 단위/초, 1.5~6 초) → 프레임 재생 → 시작 자세로 천천히 → 토크 해제
- **중지**(작업 '중지' = SIGINT): 재생을 끊고 시작 자세로 돌아간 뒤 해제. 복귀 중 한 번 더 중지면 곧바로 해제
- **E-STOP**: `POST /api/estop/<jid>`(수집·추론·재생 공용)가 `<run_dir>/cmd` 에 `estop` 을 쓰고, 재생은 매 프레임 확인해 복귀 없이 곧바로 해제(신호는 '중지' 몫).
  추론은 `Monitor.watch_estop` 스레드가 따로 봅니다 — 추론 계산으로 제어 루프가 수 초 멈춰 있어도 듣도록. 팔 통신은 `Monitor.lock` 안에서만 하고,
  E-STOP 뒤의 통신 호출은 `_Estop` 을 내 lerobot 루프를 끝냅니다. 포트가 닫혀 있어 lerobot 의 시작 자세 복귀는 건너뜁니다
- 서보 이상(`HealthGuard`)은 `shutdown_event` 로 받아 복귀 없이 해제하고 오류로 끝냅니다
- 토크를 푼 뒤에 `status.phase=done|error` 를 씁니다 — 화면이 끝을 보면 팔은 이미 힘이 빠진 상태
- 시작 전 점검(`_replay_check` · `api_replay`): 에피소드 범위, `robot_type`(기종·한팔/양팔), `action` 차원, 팔로워 포트·캘리브레이션, 양팔 OMX 플러그인,
  전원 점검. 작업 종류 `replay` 는 `ARM_JOB_KINDS` 에 들어 수집·실행·제어와 팔을 같이 잡지 않습니다

## 모델·데이터셋 내보내기/가져오기, 이어서 학습, 정책

- **내보내기** `GET /api/model/download?ckpt=` — `pretrained_model` 만(학습 상태 제외), tar 안 경로를 `<run>/checkpoints/<step>/pretrained_model`
  로 맞춰 받는 쪽에서 같은 구조로 풀리게 합니다. `openvino/cache`(장치별 컴파일 캐시)는 뺍니다. 데이터셋은 기존 `/api/download/<ds>`.
- **가져오기** `POST /api/import/{model|dataset}?filename=` — 원본 바이트를 그대로 스트리밍(python-multipart 의존성 없음).
  - 업로드 크기는 여유 공간의 45% 이하(압축 파일 + 풀린 내용), 풀린 총량은 여유 공간의 90% 이하
  - 절대경로·`..`·심볼릭/하드 링크·장치 파일은 거부, tar 는 `filter="data"` 로 풂. 임시 폴더(`.import_*`)는 끝나면 지움
  - 모델: `config.json + model.safetensors` 폴더를 찾아 배치, 이름이 겹치면 `_2`. 묶음 안의 OpenVINO 변환본은 가중치 크기가 같을 때만
    지문을 새로 찍어 "다시 변환 필요" 로 보이지 않게 함. 데이터셋: `meta/info.json` 이 있는 최상위 폴더
  - 열린 프로젝트가 있으면 그 프로젝트에 넣음
  - zip 안 경로의 `\` 는 `/` 로 바꿔 검사하고 직접 풉니다 (Windows PowerShell 5.1 의 `Compress-Archive` 가 `\` 구분자로 씀). 경로 어느 칸이든 `:` 가 있으면 거부
    (`ds/D:/x` 를 이어 붙이면 Windows 에서 D 드라이브로 빠짐)하고, 풀 위치가 가져오기 폴더 안인지 한 번 더 확인합니다. 잘린 tar.gz·깨진 zip 은 400 으로 알리고
    화면도 HTTP 오류를 실패로 표시합니다
- **이어서 학습** `POST /api/train/resume {run, steps}` — `lerobot_train --config_path=<run>/checkpoints/last/pretrained_model/train_config.json
  --resume=true --steps=<목표> --output_dir=<run>`. `last/training_state` 가 있어야 합니다(가져온 모델은 없음).
  설정의 `dataset.repo_id`(`local/<이름>`)로 이 기기의 데이터셋을 찾아, 없거나 다른 작업이 쓰는 중이면 거부하고, 늘 `--dataset.root=<이 기기 경로>` 를 덧붙입니다
  (설치 폴더를 옮김·다른 기기에서 가져옴 대비, 그리고 이 인자로 학습 중 그 데이터셋의 삭제·복구를 막음). HF Jobs 는 ACT2 플러그인이 파드에 없어 ACT2 학습을 거부합니다.
- **정책** `TRAIN_POLICIES` 표: ACT(`--policy.type=act`), Diffusion(`--policy.type=diffusion`, `diffusers` 필요),
  SmolVLA(`--policy.path=lerobot/smolvla_base`, `transformers`·`num2words` 필요). 시작 전에 `importlib.util.find_spec` 으로 패키지를
  확인해 lerobot 이 수십 초 뒤 ImportError 로 죽기 전에 설치 명령을 알려 줍니다. ACT2(`--policy.type=act2`)는 이 레포의 플러그인이라
  `lerobot_policy_act2` 가 없으면 설치 명령을 보여 주고 막습니다. OpenVINO 변환은 ACT·ACT2 만.
- **학습 그래프** — lerobot 로그 줄의 `loss`·`grdn`·`lr`·`smp/s` 를 읽어 loss, grad norm·학습률 그래프와 진행률·남은 시간
  (남은 step ÷ (samples/s ÷ batch))을 보여 줍니다.

## 학습 정책별 처리 (`TRAIN_POLICIES` · `policy_train_args`)

lerobot e40b58a 의 정책 19종을 조사해 원격조작 데이터 → 모방학습 흐름에 맞고 CUDA 없이도 학습·실행되는 3종(ACT · Diffusion · SmolVLA)과
이 레포의 ACT 개선 실험 플러그인 ACT2 를 화면에 둡니다. TD-MPC(보상 필요·정사각 이미지)·gaussian_actor(온라인 RL, lerobot-train 불가)는 실측으로 제외,
X-VLA·MolmoAct2·pi0 계열·GR00T 등 CUDA 전용 대형 모델은 Intel PC 에서 학습·실행할 수 없어 넣지 않습니다.

`policy_train_args(pol, ds_root, opts)` 가 데이터셋 `meta/info.json` 을 보고 인자를 만들고, lerobot 이 모델을 내려받은 **뒤에야** 내는 오류를
시작 전에 막습니다. 로컬·HF Jobs·화면 점검(`/api/train/check`)이 같은 함수를 씁니다.

- **Diffusion**: `DiffusionConfig.validate_features` 가 resize 설정과 관계없이 카메라 해상도가 모두 같아야 통과시킵니다 → 미리 거부.
  `ddim` 선택지(기본 켬)는 `--policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10`. 시험 서버(CPU 4코어)에서 동작 묶음 하나가
  23 s(DDPM 100회) → 2.4 s 로 줄었습니다.
- **ACT2**: 선택지 `aug` → `aug_shift=0.06 aug_color=0.2 state_dropout=0.1`, `interp` → `n_action_steps=30 interp_steps=10`,
  `dino` → `vision_backbone=dinov2_small image_size=224`(`transformers` 필요), `flow` → `action_head=flow use_vae=false flow_steps=5`.
  DINOv2 를 허브 가중치에서 시작하면 백본 구조가 허브 설정(`image_size=518`, 위치 임베딩 1+37×37)을 따릅니다. 가중치를 못 받는 경우(오프라인)의
  빈 백본도 같은 구조로 만들어야 체크포인트가 읽힙니다. OpenVINO 변환·벤치마크는 경로를 비우지 않고 `DINOV2_LOCAL_ONLY` 로 내려받기만 막습니다.
  아무것도 안 켜면 ACT 와 같은 모델이라 같은 데이터·step 으로 나란히 비교할 수 있습니다.
- **ImageNet 백본**: ACT·Diffusion 은 학습 시작 때 torchvision ResNet18 가중치를 `download.pytorch.org` 에서 받습니다.
  `nobb` 선택지는 `--policy.pretrained_backbone_weights=null`. 캐시(`$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth`)가 없거나 40 MB 이하(빈·잘린 파일 — 그대로 두면 학습이 `EOFError` 로 죽음)면 경고.
- **장치 확인**: OpenMimic 본체는 torch 를 import 하지 않으므로 `local_cuda()` 가 하위 프로세스로 `torch.cuda`·`torch.xpu` 를 묻고
  10분 캐시합니다. 학습 탭 점검에 학습 장치(GPU / XPU / CPU)를 표시만 하고 막지는 않습니다.
- **메모리·시간 예상**: `/api/train/check` 가 `ds_train_shape(info)`(카메라 수·동작 차원·첫 카메라 해상도)와 배치·step 으로
  `openmimic_bench.estimate()` 를 불러 `estimate` 를 돌려줍니다 (이 기기 학습일 때만). 정책·선택지는 측정 변형으로 바꿉니다
  (ACT2 선택지 없음 = `act`, `dino` → `act2-dino`, `flow` → `act2-flow`, 둘 다면 `act2-dino` 로 어림). 값은 이 기기 `outputs/policybench_*.json`
  (예전 판 `.md` 도 정규식으로 읽음) → `REF[장치 종류]` 순. 카메라 수는 두 점 직선 보간·연장, 한 점뿐이면 같은 종류 → CUDA 참고값의 비율,
  배치는 비례. 메모리를 VRAM(CUDA) 또는 전체 RAM + 0.8 GB(XPU·CPU)와 비교해 75% / 95% 에서 warn / bad — 표시만 하고 막지 않습니다.
  XPU 메모리는 잰 적이 없어 CUDA 값으로 어림하고 출처에 "확인 필요" 를 붙입니다.
- **SmolVLA**: `lerobot/smolvla_base` 의 영상 입력은 `observation.images.camera1~3` 이라, 데이터셋 카메라 이름(top·wrist …)이 다르면
  lerobot `validate_visual_features_consistency` 가 학습 시작 때 거부합니다. `cam_order` 순(전경 → 손목)으로 `--rename_map` 을 붙이고,
  4대 이상이면 앞 3대만 쓴다고 경고합니다. 영상 정규화가 IDENTITY 라 통계 키 이름은 상관없고, 매핑은 `train_config.json` 에 남아 롤아웃이 다시 씁니다.
  HF Jobs 에서는 `--policy.path` 정책이 `submit_to_hf` 가 repo id 를 채우기 전에 `validate()` 에서 `save_checkpoint_to_hub requires --policy.repo_id`
  로 거부되므로 `cloud-train` 이 `--policy.repo_id=<user>/<이름>` 을 붙입니다(원격 설정의 repo id 는 lerobot 이 `<user>/<job_name>_<시각>` 으로 다시 씀).

### 롤아웃 카메라 연결 (`rollout_rename_map`)

1. 체크포인트 `train_config.json` 에 `rename_map` 이 있고 그 카메라가 지금 셋업에 있으면 그대로 `--rename_map` 으로 넘깁니다.
2. 아니면 정책 카메라(`image_keys` 또는 VISUAL 입력)가 셋업에 없을 때, 이름이 같은 카메라는 그대로 두고 남은 것끼리 **양쪽 모두**
   `cam_order` 순(전경 → 손목)으로 연결합니다 — 허브에서 받은, 카메라 이름이 다른 모델을 쓰는 경우. 카메라 수가 모자라면 연결하지 않고 오류.
3. SmolVLA 는 `smolvla_base` 의 입력 칸(`camera1~3`, 관절 6개)을 그대로 물려받습니다. 비어 있는 카메라 칸은 건너뛰고 관절은 `max_state_dim` 까지
   0 으로 채우므로, `policy_fit` 은 카메라가 하나라도 연결되면 빈 칸을 경고로만 두고 관절 수는 `output_features.action` 으로 대조합니다.

`policy_fit` 은 이 연결로 카메라를 대조하고, 스스로 resize 하는 정책(`RESIZING_POLICIES`)은 해상도 경고를 건너뜁니다.
허브에서 받은 CUDA 용 모델(`GPU_POLICIES`)·디노이징 많은 Diffusion 을 GPU 없는 기기에서 고르면 경고합니다.

## Hugging Face Hub · HF Jobs

구현은 `openmimic_hub.py`.

- 토큰: `huggingface_hub.login(add_to_git_credential=False)` — `HF_HOME/token`(activate.sh 가 `data/hf` 로 지정). `/whoami-v2` 는 사용량
  제한이 있어 5 분 캐시, 하드웨어 목록(`HfApi.list_jobs_hardware`, 로그인 없이도 됨)은 10 분 캐시. `unit_cost_usd`·`unit_label` 로 $/h 계산.
- 오래 걸리는 일은 작업으로: `hub`(push-dataset / pull-dataset / pull-model), `cloudtrain`.
- **클라우드 학습**: lerobot e40b58a 의 원격 학습(`lerobot-train --job.target=<flavor>`)을 씁니다. 그 경로의
  `ensure_dataset_available` 은 `HF_LEROBOT_HOME/<repo_id>` 의 로컬 데이터셋을 그 repo id 로 올리는데, OpenMimic 데이터셋은 `local/<이름>` 이라
  남의 네임스페이스(`local`)로 올리려다 실패합니다. 그래서 `cloud-train` 이 먼저 `LeRobotDataset(<user>/<이름>, root=...).push_to_hub(private=True)`
  로 내 계정에 올리고(매번 — 이어서 수집한 에피소드 반영), `--dataset.repo_id=<user>/<이름>` 으로 `lerobot_train` 을 **exec** 합니다
  (PID 유지 → 작업 추적·중지 그대로). `--output_dir`·`--dataset.root` 는 뺍니다(파드에 없는 경로). `--save_checkpoint_to_hub=true`,
  `--job.tags=["openmimic"]`.
- lerobot 은 Ctrl-C 를 "로그 분리" 로 처리해 원격 학습이 계속 과금됩니다. `kill_job` 이 `cloudtrain` 이면 로그의 `Job submitted: <id>` 를 찾아
  `HfApi.cancel_job` 도 부릅니다. 작업 종류를 `train` 과 나눈 이유: 이 기기 GPU·팔을 안 쓰므로 수집·추론·로컬 학습과 배타가 아님.
  학습 그래프(`/api/trainlog`)는 원격 로그 줄이 같은 형식이라 그대로 그려집니다.
  데이터셋 사용 중 판정은 업로드하는 동안만입니다 — 작업 로그에 `[hub] HF Jobs 제출` 이 찍힌 뒤에는(`cloud_pushed`, 새로 붙은 로그만 읽음)
  원격 학습이 몇 시간 돌아도 그 데이터셋의 삭제·복구·이어서 수집을 막지 않습니다.
- **모델 받기**: repo 파일 목록에서 `checkpoints/<step>/pretrained_model/config.json` 을 찾아 마지막(또는 지정) step 만
  `snapshot_download(allow_patterns=...)`, 없으면 루트의 `config.json + model.safetensors` 를 step `hub` 로. `outputs/<repo이름>/checkpoints/<step>/`
  에 놓고 `openmimic_import.json` 에 출처 기록.
- **데이터셋 올리기**: lerobot `push_to_hub` 는 올리기만 하므로, 올린 뒤 저장소의 `data/`·`meta/`·`videos/` 중 이 기기에 없는 파일을 지웁니다
  (`_drop_stale`). 같은 이름으로 다시 수집했거나 에피소드를 지워 파일이 줄었을 때 예전 파일이 섞여 클라우드 학습이 엉뚱한 데이터를 읽지 않게.
- **데이터셋 받기**: `LeRobotDataset(repo_id, root=임시)` 로 받아(코드베이스 버전 태그 기준) 끝나면 `DATA_ROOT/<이름>` 으로 옮깁니다.
  실패하면 임시 폴더를 지웁니다.
- 실패 로그 끝에 원인 한 줄(네트워크면 `huggingface.co`·`*.xethub.hf.co` 접속 확인, 권한이면 토큰).

## 데이터셋 복구·사전 점검·수집 신호음 등

- **데이터셋 복구** (`tools_dsrepair.py`, LeLab 코드 기반): `finalize()` 전에 끊긴 v3.0 데이터셋은 `meta/episodes/` 가 없어 열리지 않습니다.
  읽을 수 있는 parquet·영상 길이로 색인을 다시 만들고, 꼬리 없는 parquet 는 `.unreadable` 로 치우고, 잃은 에피소드가 있으면 data 를 잘라내고
  stats 를 다시 계산합니다. OpenMimic 쪽 변경: 백업(`DATA_ROOT/.repair_backup/<이름>_<시각>/` — 폴더 밖이라 다운로드·업로드에 안 섞임), 작업(`repair`)으로 실행,
  목록에서 v3.0 이고 수집 중이 아닌데 `meta/episodes/*.parquet` 가 없거나, 색인 행 수가 `info.json` 의 `total_episodes` 와 다르거나, 색인 파일이
  꼬리(footer) 없이 남았으면 **마무리 안 됨** 표시 — 이어서 수집하다 끊긴 경우입니다(lerobot 은 에피소드마다 `total_episodes` 를 올리지만 색인은
  10개씩 모아 씀). `tools_dsrepair.needs_repair` 도 같은 개수 비교를 합니다.
- **롤아웃 사전 점검** `policy_fit()`: 체크포인트 `config.json` 의 `input_features` 로 카메라 이름(없으면 거부)·해상도(다르면 경고)·
  `observation.state` 차원(한팔 6 / 양팔 12, 다르면 거부)을 대조. 가져온 모델처럼 학습 데이터셋 정보가 없어도 됩니다.
  언어 정책(smolvla·pi0·pi05 등)은 태스크 설명 필수.
- **실패 원인 추정** `FAILURE_HINTS`: 로그 끝의 예외 문구 → 한국어 안내 (정규식 표, 위에서부터 첫 일치).
- **캘리브레이션 프롬프트**: lerobot 이 모터 값 ≠ 파일일 때 `input()` 으로 묻는 것을 `openmimic_rollout.py` 가 "파일을 모터에 쓰기"(ENTER) 로만 답합니다.
  제어 탭 연결과 같은 동작. 처음부터 하는 캘리브레이션 질문이면 `EOFError` 로 멈추고 캘리브레이션 탭 안내.
- **수집 신호음·키**: WebAudio 사인파(파일 없음). 녹화 시작 660→880 Hz, 저장 660→440 Hz, 최대 길이 마지막 3 초 880 Hz.
  Space/→ = 다음 단계, ←/Backspace = 버리고 다시, Esc = 수집 끝내기(대기 중). 음소거는 localStorage.
- **리뷰**: 재생 속도(영상 `playbackRate` + 벽시계 보정), `,` `.` 한 프레임.
- **패키지 설치 버튼** `/api/install/<정책>`: `lerobot[extra]` 대신 그 extra 의 패키지만(e40b58a pyproject 범위) 설치 — 소스 설치가 아닌 환경에서
  PyPI 의 다른 lerobot 이 덮어쓰지 않게. torch·torchvision 은 `-c` 제약 파일로 지금 버전 고정. 끝나면 `importlib.invalidate_caches()` 로 재시작 없이 반영.
- **데이터셋 편집**(작업 종류 `dsedit`, `lerobot-edit-dataset`):
  - 태스크 설명 바꾸기(`POST /api/dataset/tasks/<ds>`, `modify_tasks`): lerobot 은 제자리에서 고치고 백업을 남기지 않아 OpenMimic 이 먼저
    `<ds>_old` 로 백업합니다 — 고쳐지는 `meta/`·`data/` 는 복사, 읽기만 하는 `videos/` 는 하드링크(안 되면 복사). `<ds>_old` 가 이 데이터셋의
    백업(`openmimic_dsmeta.json` 의 `backup_of`)이 아니면 거부합니다(에피소드 삭제와 같은 규칙)
  - 합치기(`POST /api/dataset/merge`, `merge`): 원본은 그대로 두고 새 데이터셋을 만듭니다. lerobot `validate_all_metadata` 와 같은 기준
    (fps · robot_type · 특징의 dtype/shape/names)으로 먼저 거르고(`_merge_sig`), `--operation.roots` 의 원본들도 `job_uses_dataset` 이 사용 중으로 봅니다
  - 마무리 안 된·v3.0 이 아닌·사용 중인 데이터셋은 거부
- **CLI 문자열 값**(`cli_str`): draccus 는 `--key=value` 의 값을 YAML 로 읽어 `a: b` 는 사전, `yes` 는 참, ` #` 뒤는 주석이 됩니다.
  태스크 설명처럼 사람이 쓴 글은 JSON 문자열로 감싸 넘깁니다(롤아웃 `--task`, `modify_tasks` 의 `new_task`·`episode_tasks`, 합치기 목록)
- **카메라 FOURCC**: `fourcc: MJPG|YUYV` (선택). Control 미리보기·수집 worker·롤아웃 CLI 모두 전달하고, 안 정했으면 아예 넘기지 않아 예전과 같습니다.

## 화면 구조 — 탭·첫 실행·막힘 안내

- **탭 구조**(`NAV_GROUPS` · `nav_html`): 큰 탭 4개 **로봇 · 데이터 · 학습 · 실행** 이 작업 순서이고, 페이지가 넘기는 화면 키
  (`wz` `st` `cb` `ct` / `ds` `co` `hb` / `tr` `md` / `ro`)로 그룹을 찾아 그 아래 `.subnav` 하위 탭 줄을 그립니다(하위 탭이 하나면 생략).
  `.nav` 는 줄어들 수 있고(`min-width:0`) 오른쪽 칩은 줄지 않아, 좁은 화면에서 탭이 칩 밑으로 숨지 않습니다.
- **상단바 오른쪽**: 열린 프로젝트 칩 하나(기종·한팔/양팔은 작게, 장비 구성 이름은 툴팁, 누르면 프로젝트 목록)와
  `<details class="navmore appmenu">` **☰** 메뉴(작업 · 한국어/English · 전체화면, 바깥을 누르면 닫힘)만 늘 보입니다.
  **포트 미설정** 은 포트가 비었을 때만, **● 작업 이름** 은 작업이 돌 때만 뜹니다 — 대기 중에는 상태 표시가 없습니다.
- **목록 줄 동작**: 줄마다 보이는 버튼은 하나(또는 없음)이고, 부가 동작은 `row_menu()` 가 그리는 `<details class=rowmenu>` **⋯** 메뉴에 넣습니다
  (바깥을 누르면 닫힘). 고칠 수 있는 문제 표시는 표시 자체를 버튼으로 둡니다(`button.fixbadge`, 예: 마무리 안 됨 · 복구).
- **작업 탭**: 끝난 작업은 최근 `JOBS_RECENT`(10)개만 펼치고 나머지는 접습니다. `POST /api/deljobs_done` 은 끝난 작업 기록을 지우되
  학습 그래프·모델 이력·실행 기록·OpenVINO 변환 결과가 읽는 `JOBS_KEEP_KINDS`(train · cloudtrain · rollout · ovconvert)는 남깁니다.
- **작업 표시**: 상단바의 **● 작업 이름** 과 작업 탭의 작업 종류는 `JOB_KIND_LABEL` 의 한국어 이름(학습·수집…)으로 보입니다.
- **첫 실행**: `/` 는 포트 미설정 · 데이터셋 없음 · 모델 없음이고 이 브라우저가 마법사를 연 적이 없으면(쿠키 `openmimic_wiz`) 셋업 마법사로 보냅니다.
  그다음부터는 데이터셋 화면 위에 **시작하기**(`getting_started()` — 포트 · 캘리브레이션 파일 · 에피소드 있는 데이터셋 · 체크포인트 · 실행 기록)가
  남은 단계를 보여 줍니다. 다 끝나면 사라지고, 숨기면 쿠키 `openmimic_gs=hide`.
- **막힘 안내**(`need_html`): 먼저 할 일이 남으면 그 화면의 시작 버튼을 끄고 다음에 갈 곳을 큰 버튼으로 보여 줍니다 —
  포트 미설정(수집·실행·제어·캘리브레이션 → 셋업 마법사), 캘리브레이션 파일 없음(제어), 데이터셋 없음(학습 → 수집), 체크포인트 없음(실행 → 학습).
  서버 쪽 검사(`/api/record` 등)는 그대로 두고 화면에서 한 번 더 막는 것입니다.
- **자리 옮김**: 체크포인트 삭제는 실행 화면에서 빼고 모델 화면에만 둡니다(시작 버튼 옆의 파괴적 버튼 제거). OpenVINO 변환은 학습 화면에서
  모델 화면으로 옮겼습니다 — 체크포인트 줄의 **OpenVINO 변환** 버튼이 아래 변환 칸에 그 체크포인트를 골라 줍니다.
- **셋업 화면**: 맨 위가 마법사 안내 카드이고, 모터 ID 세팅(2b) · 팔 불량 점검(2c) · 포트 경로 설명 · 설정 JSON 은 `<details>` 로 접혀 있습니다.
- **캘리브레이션 폴더 경고**(`calib_root_warning`): `HF_LEROBOT_CALIBRATION`·`HF_LEROBOT_HOME` 을 일부러 주지 않았는데
  `CALIB_ROOT` 가 `설치 폴더/data/hf/lerobot/calibration` 이 아니면, 모든 화면 위 경고 띠와 시작 로그(`!!`)로 알립니다.
  `activate.sh` 없이 `python main.py` 로 켜면 lerobot 이 `~/.cache/huggingface` 를 써서 다른 캘리브레이션 파일을 조용히 읽기 때문입니다.
- **실행 도구**(`openmimic.sh`): 항상 `activate.sh` 로 환경을 켠 뒤 `main.py` 를 띄워 위 문제가 생기지 않게 합니다. pid 는
  `openmimic_server.pid`, 로그는 `openmimic.log`. 자동 시작은 `~/.config/systemd/user/openmimic.service` (이 계정만, `Restart=on-failure`).
  끌 때 SIGTERM 만 보내므로 `start_job` 이 새 세션으로 띄운 수집·학습 작업은 그대로 돌고, 다시 켜면 작업 목록에 보입니다.
  시작 로그의 접속 주소는 `hostname -I`(없으면 기본 경로의 내 주소)로 찾습니다.
- **모바일**(820px 이하): 넓은 표는 카드 안에서만 가로로 밀리고(`.card{overflow-x:auto}`), 긴 경고 배지(`p.badge`)는 줄바꿈합니다.
  상단바 오른쪽은 프로젝트 칩 · ☰ 메뉴(와 뜰 때만 포트 미설정 · ● 작업)뿐입니다. 390px 폭에서 전 화면 가로 넘침 0 을 확인했습니다.

## 화면 색과 3D

색은 `web/css.html` 의 `:root` 토큰으로만 씁니다. 페이지·JS 에 색을 직접 적으면 어두운 화면에서 깨집니다. 캔버스·그래프는 `cssv('--s1')` 로 읽습니다.

- **노랑(`--arm`, `button.arm`)** 은 누르면 팔에 토크가 들어가거나 팔이 움직이는 버튼과, 팔이 움직이는 중 표시(`.appbar.armlive`)에만 씁니다.
  수집·추론·재생 작업은 서버가(`nav_html`), 제어 탭은 WebSocket 의 토크 상태로 켭니다. 그 밖의 주 버튼은 청록(`button.primary`), 비상 정지는 `button.estop`.
- **밝기**: 처음엔 `prefers-color-scheme`, ☰ 메뉴에서 바꾸면 `localStorage.theme`. `<html data-theme>` 를 `css.html` 맨 앞의 스크립트가 그리기 전에 정합니다.
  바꿀 때 새로고침하지 않습니다(제어 탭은 새로고침하면 팔 연결이 풀림) — 그래프·3D 는 `themechange` 이벤트에서 다시 칠합니다.
- **눈부심**: 밝은 화면도 순백을 쓰지 않습니다 — 카드 `--surface` 휘도 약 78%, 바탕 `--bg` 약 64%, 화면 평균 70% 아래. 색을 바꾸면
  글자 대비 4.5:1, 입력칸 테두리·그래프 선 3:1 이상을 다시 재세요. 3D 는 `toneMappingExposure` 로 맞춥니다.
- **로봇팔 표시**: 상단바 `BRAND_ARM`(main.py, 흰색), 브라우저 탭 `css.html` 의 `rel=icon`, 앱 아이콘 `icon_png` 가 같은 24 칸 좌표를 씁니다 — 고칠 때 셋을 같이 고치세요.
- **제목**: 화면 제목 `h2`, 묶음 제목 `h3.sec`. 고정폭 글자는 경로·ID·로그에만 씁니다.
- **3D**(`web/arm3d.js`, `window.mountArm3D`): 제어·데이터셋 검토·셋업 마법사·실행 화면이 같은 장면을 씁니다. 매트는 실제 치수(1 cm / 5 cm 칸)이고 윗면을
  받침 링크의 아랫면에 맞춥니다. 반사광은 코드로 만든 조명 방에서 뽑아(PMREM) 이미지 파일이 필요 없고, STL 은 35° 안쪽으로 이어진 면끼리 법선을 평균해
  곡면만 매끈하게 합니다. 그림자까지 매 프레임 그리면 무거우므로 관절값·시점·색·크기가 바뀐 때만 그립니다. 같은 STL(서보)은 한 번만 받아 같이 씁니다.

## 화면 파일 (`web/`)

화면의 큰 HTML·CSS·JS 는 `web/` 아래 파일이고, 파이썬은 값만 넣습니다 — `WEB.render("train.html", ds_opts=..., pol=...)`.

- 파일 안의 `@@이름@@` 자리에 같은 이름의 키워드 인자가 `format(값, "")` 으로 들어갑니다. 나머지 글자는 그대로 나갑니다.
  f-string 이 아니라서 JS 의 `{ }` 를 `{{ }}` 로, `\n` 을 `\\n` 으로 두 번 쓰지 않습니다 (예전 판에서 JS 문법 오류가 나던 원인).
- 파일의 자리와 넘긴 인자가 다르면 `TypeError` 로 바로 멈춥니다. `tests/test_web_templates.py` 가 `main.py`·경로 모듈의 모든 `WEB.render` 호출을
  그려 보지 않고 정적으로 대조합니다 (잘 안 그려지는 분기의 오타까지).
- 인자는 그 자리에서 계산해 넘기므로, 예전 f-string 과 평가 순서·횟수가 같습니다. 모듈 수준 조각(`CSS`, `ARM3D_JS`, `SETUP_HTML` …)은
  import 때 한 번 그려 두고 다른 조각에 자리 값으로 넘깁니다.
- 파일을 고치면 재시작 없이 다음 요청부터 반영됩니다 (수정 시각 확인). 줄바꿈은 `.gitattributes` 로 어느 OS 에서나 LF 입니다.
- 한/영 전환은 응답 위에서 하므로 그대로입니다. `web/` 파일의 한국어도 사전 키 조각이 됩니다.
- 옮길 때 모든 GET 화면(한·영, 대기·작업 중 상태)의 응답을 옮기기 전과 바이트 단위로 대조했습니다.

## 경로 모듈 (`openmimic_routes_*.py`)

화면·API 경로(`@app.get` · `@app.post` · `@app.websocket`)는 탭별 모듈에 있고, 그 경로만 쓰는 도우미·상수도 같이 있습니다.

| 모듈 | 경로 |
|---|---|
| `openmimic_routes_data.py` | 프로젝트 · 데이터셋(검토·내려받기·올리기·태스크 설명 바꾸기·합치기) · 수집 |
| `openmimic_routes_train.py` | 학습 · 모델(내보내기·가져오기·이어서 학습) · 허브(HF Jobs 클라우드 학습 포함) · OpenVINO 변환 |
| `openmimic_routes_run.py` | 실행(rollout 실시간 모니터·시도 기록) · 에피소드 재생 |
| `openmimic_routes_control.py` | 제어 (팔 연결·수동 제어 WebSocket · 카메라 · 3D 미리보기 파일) |
| `openmimic_routes_setup.py` | 셋업(포트·카메라) · 셋업 마법사 · 환경 · 캘리브레이션 · 캘리브레이션 파일 모음 |
| `openmimic_routes_virtual.py` | 가상 팔 켜기·끄기 · 화면 막대 · 성공 판정 (`om.VA`) |
| `openmimic_routes_jobs.py` | 작업 · 데이터셋 영상(`/videos`) |

- main 의 설정·상태·도우미는 `import main as om` 후 `om.X` 로 씁니다. `CFG` · `ARMS` · `BIMANUAL` · `SIDES` 처럼 실행 중 다시
  대입되는 전역이 있어서, `from main import X` 로 가져오면 import 때의 낡은 값을 계속 쓰게 됩니다 (낡은 팔 객체로 팔을 다룰 수 있음).
  `om.X` 는 늘 지금 값을 읽고, 테스트의 `monkeypatch.setattr(main, ...)` 도 그대로 통합니다. 예전에 함수 안에서 `global X` 로 바꾸던 곳은
  `om.X = ...` 입니다.
- 경로는 모듈이 import 될 때 main 의 `app` 에 바로 붙습니다(`app = om.app`). `APIRouter` + `include_router` 를 쓰지 않는 것은
  FastAPI 판에 따라 `app.routes` 모양이 달라지기 때문입니다 (0.168 은 묶음 하나로 넣음). 모듈은 `main.py` 맨 끝에서 원래 경로 순서대로
  import 합니다 — 경로는 먼저 붙은 것부터 맞춰 보므로 순서가 바뀌면 다른 함수가 응답할 수 있습니다.
- `python main.py` 로 켜면 이 파일의 모듈 이름이 `__main__` 이라, 맨 위에서 `sys.modules["main"]` 에도 같은 모듈을 넣습니다.
  그러지 않으면 경로 모듈의 `import main` 이 main.py 를 한 번 더 실행해 상태가 둘로 갈라집니다.
- `tests/test_routes_modules.py` 가 모든 `om.X` 가 main 에 있는지(오타·지운 이름), `from main import` 가 없는지, 모듈마다 경로가 한 덩어리로
  한 번씩 붙었는지 확인합니다.
- 옮길 때 경로 표(경로·메서드·함수 이름·응답 종류)가 같고, 순서가 바뀐 경로끼리 같은 요청에 맞을 수 없음을 확인했고, 모든 GET 화면(한·영,
  대기·작업 중 상태)의 응답을 옮기기 전과 바이트 단위로 대조했습니다.

## 한/영 전환 (i18n)

화면 문자열은 소스에 한국어로 그대로 둡니다. 영어 모드(쿠키 `openmimic_lang=en`, 기본값은 `OPENMIMIC_LANG`)면 서버가 응답을 내보내기
직전에 사전 `openmimic_i18n_en.json` 으로 한국어 조각을 바꿉니다. 화면마다 번역 키를 다는 방식보다 소스 변경이 적고,
번역이 빠진 곳은 한국어로 남을 뿐 깨지지 않습니다.

- **어디서**: HTTP 미들웨어(`i18n_middleware`)가 `text/html`·`application/json` 응답을, Control WebSocket 은 `send_text` 를 감싸서 바꿉니다.
  영상·MJPEG·다운로드는 건드리지 않습니다. `/lang` 은 쿠키를 뒤집고 같은 사이트의 직전 경로로 되돌립니다(외부 referer 는 `/`).
- **어떻게**: 사전 키를 묶은 정규식 하나로 한 번에 치환합니다. 정규식은 키를 글자 트리(trie)로 접어 만들어 긴 키가 먼저 맞고
  (길이 내림차순 OR 과 결과가 같음), 후보를 훨씬 빨리 거릅니다. 키는 소스 문자열 리터럴(주석·docstring 제외)을
  따옴표·태그·`{}`·이스케이프·`+=;|` 경계로 잘라 만든 조각이라, 화면 문자열은 조각 단위로 정확히 맞습니다. 사전 파일이 바뀌면
  (mtime, 2 초마다 확인) 다시 읽습니다. 같은 응답 본문은 LRU 캐시(4096개, 16 KB 이하 조각만 — 작업 로그처럼 매번 다른 긴 페이지는 담지 않음)에서 꺼내고, 4 KB 이상 본문은 스레드에서 바꿔
  이벤트 루프(Control WebSocket 등)를 막지 않습니다.
- **문법 안전**: 사전 값에는 따옴표(`'` `"` `` ` ``)·역슬래시·`<` `>` `{` `}`·줄바꿈을 넣지 않습니다 — JS 문자열·JSON·HTML 속성 안에서 치환해도 문법이 깨지지
  않습니다. `\n` 이스케이프 뒤의 조각은 키가 `n삭제할까요` 처럼 `n` 으로 시작하므로 값도 `n` 으로 시작해야 합니다.
  `tools_jscheck.py --en` 으로 치환 후 JS 를 검증합니다.
- **띄어쓰기 보정**: 한국어는 조사를 닫는 태그·영문 바로 뒤에 붙여 쓰므로(`</b>을 누르면`, `ACT로`) 치환 결과 앞에 공백을 넣습니다
  (`</…>`·`)]}`·영숫자 뒤, 또는 따옴표 뒤인데 키가 조사로 시작할 때). 뒤가 영숫자면 뒤에도 넣습니다.
- **사용자 글 보호**: HTML 의 `value="…"` 속성과 `<textarea>` 내용, JSON 의 `task`·`tasks`·`default_task`·`config`·`note(s)`·`memo`·`desc(ription)`
  키 아래 값은 바꾸지 않습니다(`I18N_KEEP_KEYS`). 영어 화면에서 불러와 그대로 저장해도 한국어 태스크 설명이 망가지지 않습니다.
- **짧은 낱말**: 탭 이름·작업 상태·페이지 제목·표 머리·입력칸 이름표·작은 제목·시작하기 단계 이름·탭 링크
  (`<span class=tl>` · `<span class=jobk>` · `<h2>` · `<th>` · `<label class=f>` · `<h3 class=sec>` · `<b class=gsname>` · `<a …>`)이
  `NAV_EN` 의 낱말과 **통째로 같을 때만** 그 자리를 바꿉니다. 사전에는 한 낱말짜리 키를 새로 넣지 않습니다.
  예전부터 있는 한 글자 키(`대` `분` `초` `회` `예` `의`)는 앞뒤에 한글이 붙어 있으면 바꾸지 않습니다(`2대`·`3분` 만 — `그대로`·`초기화` 는 그대로).
  `수집`·`실행` 같은 낱말을 사전에 넣으면 번역이 빠진 문장 속 낱말까지 바뀌기 때문입니다.
- **화면 문자열을 고치면** 사전도 고칩니다(CLAUDE.md). 새 조각은 소스에서 다시 뽑아 사전에 없는 키만 번역해 넣으면 됩니다.

## Intel 기기 학습 (XPU, 실험적)

- `lerobot_conda.sh`: `intel` 플랫폼에서 `OPENMIMIC_TORCH=xpu` 면 `download.pytorch.org/whl/xpu` → `whl/cpu` → PyPI 순으로 torch 를 받습니다.
  받은 휠의 꼬리표(`TORCH_LOCAL`)를 기억해 두고, 4-4 재확인에서 XPU 휠이 다른 휠로 바뀌었으면 멈춥니다. 제약 파일은 꼬리표를 떼므로
  (`torch==2.11.0`) 이후 lerobot·정책 패키지 설치가 XPU 휠을 그대로 유지합니다 (PEP 440 로컬 버전 규칙, CUDA 휠과 같은 원리).
- OpenMimic 은 학습 인자를 바꾸지 않습니다. lerobot-train 의 Accelerate 가 CUDA → XPU → CPU 를 자동 감지하고,
  Thor 에서 학습한 체크포인트(`device: cuda`)도 `PreTrainedConfig.__post_init__` 이 쓸 수 있는 장치로 바꿉니다.
- `local_cuda()` 는 CUDA 가 없을 때 `torch.xpu` 도 물어 학습 탭 점검에 장치를 표시합니다.
- 실기(Ubuntu 26.04, Core Ultra 내장 GPU): XPU 휠(torch 2.11.0+xpu, intel-opencl-rt·oneMKL 등 pip 런타임 동반) 설치 후 `torch.xpu.is_available()` True 확인.
  ACT 52M · batch 8 학습이 XPU 로 돌고(`'device': 'xpu'`) updt_s 1.166 / data_s 0.009 (GPU 계산 병목). 메모리 한계는 아직 확인 전.
  확인한 것: 스크립트 문법, 휠 꼬리표 판정 스크립트(바뀐 휠 → 실패), 화면 점검 문구.

## lerobot 버전·설치

설치 스크립트는 공용 PC 를 전제로 사용자 환경을 바꾸지 않습니다: miniforge 는 `-b`(배치) 설치만 하고 `conda init`·`conda config` 를
부르지 않습니다(`~/.bashrc`·`~/.condarc` 무변경). 파이썬 패키지는 전부 env 안, 캐시는 `activate.sh` 의 `HF_HOME`·`TORCH_HOME`(레포 `data/`).
apt 는 `apt_one` 으로 한 개씩·대체 이름 순서로 설치하고 실패해도 경고만 합니다 (24.04+ 의 `*t64` 개명, 26.04 이름 변화 대비).
Intel NPU·GPU 드라이버는 설치하지 않고 점검·안내만 합니다. sudo 가 필요한 일은 nohup 중 인증 만료를 피하려고 시작 직후에 몰아 둡니다.

- lerobot commit `e40b58a8dfa9e7b86918c374791599d070518d11` 에 맞춰져 있습니다 (`lerobot_conda.sh` 의 `LEROBOT_COMMIT`)
- `pip install -e "lerobot-src[feetech,dynamixel,training,diffusion,smolvla]"`, 그다음 `torchcodec` 제거 + `av>=15,<16` (pyav 디코딩)
- 양팔 OMX: `pip install --no-deps -e plugins/lerobot_robot_bi_omx -e plugins/lerobot_teleoperator_bi_omx`
- Python 3.12, torch 2.11 cu130 (Thor 는 `https://pypi.jetson-ai-lab.io/sbsa/cu130` — 받는 버전은 그 인덱스를 따름)
- lerobot 이 `torch<2.12, torchvision<0.27` 을 요구합니다. `cuda`·`intel` 플랫폼은 이 범위로 받습니다(`thor` 는 기존 인덱스 그대로).
- torch 고정용 `PIP_CONSTRAINT` 에서 로컬 버전 꼬리표(`+cu130`, `+cpu`)는 뗍니다 — 붙어 있으면 pip 가
  `Cannot install None … ResolutionImpossible` 로 lerobot 설치를 포기합니다. `torch==2.11.0` 은 설치된 `2.11.0+cu130` 을 그대로 만족합니다.
- `intel` 플랫폼: `openvino>=2025.4`, `nncf>=2.19`, `render`·`video` 그룹. NPU/GPU 드라이버는 점검·안내만 합니다.
- **업데이트 알림** (`check_update` · `start_update_checker`): `python main.py` 로 켰을 때만(import 로는 안 돎) 데몬 스레드가 1분 뒤 · 6시간마다
  `git rev-parse @{u}` → `git fetch --quiet --no-tags <remote> <branch>` → `git rev-list --count HEAD..@{u}` 를 돌려 `UPDATE` 에 적고,
  `nav_html` 이 0 보다 크면 '업데이트 있음' 칩을 붙입니다. 작업 폴더·HEAD 는 바꾸지 않습니다. `GIT_TERMINAL_PROMPT=0` 이라 인증을 묻지 않고,
  Windows 는 `CREATE_NO_WINDOW`. 끄기: `OPENMIMIC_UPDATE_CHECK=0`.

## Windows 압축판

`.github/workflows/windows-bundle.yml` 이 conda·git 없이 압축만 풀면 켜지는 판을 세 가지로 만듭니다.

| 파일 | PyTorch | 쓰는 곳 |
|---|---|---|
| `openmimic-<버전>-win64.zip` | CPU + OpenVINO | 일반 PC, Intel NPU·GPU·CPU 추론 |
| `openmimic-<버전>-win64-intel-gpu.zip` | XPU + OpenVINO | 위와 같고 Intel GPU 학습까지 |
| `openmimic-<버전>-win64-nvidia.zip` | CUDA 13 | NVIDIA GPU |

- **올리기**: 저장소 secret `HF_TOKEN`(write)을 등록하고 Actions → `windows-bundle` → Run workflow 에 버전(`0.1.0`)을 넣습니다.
  Hugging Face `leeyunjai/openmimic` 의 `release/` 에 zip 과 `.sha256` 을 올리고, `latest.json` 을 바꾸고, 최근 3개 버전만 남기고 오래된 zip 을 지우고,
  내려받기 링크를 적은 GitHub Release `v<버전>` 을 만들고, zip 을 지운 버전의 Release 도 지웁니다(태그는 남김). 남길 개수는 workflow 의 `KEEP_VERSIONS`. GitHub Release 는 파일 하나가 2 GiB 를 못 넘어 zip 을 직접 붙이지 않습니다.
- **시험 빌드**: 버전을 비우고 실행하거나 workflow 파일을 고쳐 `main` 에 올리면 업로드 없이 zip 이 artifact 로 5일간 남습니다.
- **검사**: 만든 zip 을 한글·공백이 든 폴더에 새로 풀어, 인터넷을 막고 `OpenMimic.bat` 으로 켜서 화면을 열고, `ImportOldData.bat` 으로 예전 폴더 흉내에서 가져와 보고, 그 파이썬으로 `tests/` 를 돌립니다.
- **구조**: 레포 파일 + `python\`(NuGet CPython + 패키지) + `data\torch`(ResNet18) + `openmimic_bundle.json`. `activate.ps1`·`openmimic.ps1` 은
  폴더 안에 `python\python.exe` 가 있으면 conda 대신 그것을 씁니다. torch·lerobot 버전은 `install.ps1` 에서 읽습니다.
- pip 이 만드는 `Scripts\*.exe` 에는 빌드한 PC 의 경로가 박혀 있어 빼고 넣습니다 — 앱에서 도구를 부를 때는 `sys.executable -m …` 로 부르세요.
- **예전 폴더에서 가져오기** (`tools_import.py`): 데이터셋·학습 결과는 폴더 단위, 작업 기록·HF 캐시는 파일 단위로 없는 것만 복사합니다. 설정·캘리브레이션은 예전 것으로 바꾸고 원래 파일은
  `openmimic_before_import\` 에 둡니다 — 새 버전을 한 번 켜면 기본 `openmimic_config.json` 이 생겨 '있으면 건너뜀' 으로는 옮겨지지 않기 때문입니다. 마크·데이터셋 메모·시도 기록은 합칩니다.
  `checkpoints\last` 정션은 절대 경로라 복사하지 않고 새 폴더 기준으로 다시 만듭니다. 새 버전 파일(`openmimic_bundle.json`·`openmimic_i18n_en.json`·`data\torch`)은 건드리지 않습니다.
  실행 때 새로 생기는 파일의 종류를 늘리면 `openmimic_*.json` 이름을 쓰거나 이 도구에 추가하세요.
- **업데이트 알림**: `openmimic_bundle.json` 이 있으면 git 대신 거기 적힌 `latest.json` 의 버전과 비교합니다 (`check_bundle_update`).

## 가상 팔

기본은 꺼짐이고, 꺼져 있으면 시리얼·카메라 클래스를 포함해 아무것도 바꾸지 않습니다.

| 파일 | 하는 일 |
|---|---|
| `tools_virtualarm.py` | 가상 보드 프로세스 — Feetech·Dynamixel 패킷에 답하고(`PortServer`), 자동 시연·큐브 과제를 돌림. `openmimic_virtual.json` 에 0.5초마다 상태, `openmimic_virtual/cmd` 로 명령 |
| `openmimic_virtual_world.py` | MuJoCo 물리 — 팔·큐브·카메라 그림, 시연 궤적, 성공 판정. SO-ARM101 한팔만 |
| `openmimic_virtual_serial.py` · `openmimic_virtual_cam.py` | `virtual://…` 포트·카메라를 pyserial·OpenCV 로 열 수 있게 하는 대체 클래스. 가상 팔을 쓰는 프로세스에서만 `install()` |
| `openmimic_routes_virtual.py` | 켜기·끄기, 화면 막대·카드, 규칙, 성공 기록 |

- 켜면 작업(`virtual`)으로 프로세스를 띄우고 환경 `virtual-<기종>-<구성>` 으로 바꿉니다. 설정의 `"virtual": {"prev": 이전 환경}` 이 '쓰는 중' 표시입니다.
  끄거나 서버를 다시 켜면(`VA.boot`) 이전 환경으로 돌아가고 가상 환경 파일을 지웁니다. 수집·실행이 도는 중에 서버만 다시 켜졌으면 이어 갑니다
- 실제 팔 설정을 바꾸는 요청(`VA.LOCKED`)은 `guard_middleware` 에서 막고, 포트 목록은 가상 것만, 열린 프로젝트는 없음으로 봅니다
- 가상 데이터·모델인지는 카메라 이름(`observation.images.virtual_*`)으로 판단합니다 — 데이터셋 이름을 바꾸거나 다른 기기로 옮겨도 유지됩니다
- 자동 시연 수집(`spec.virtual_auto`)은 에피소드마다 `reset` → 1초 대기 → 녹화와 함께 `demo` 를 보내고, 과제가 성공이 아니면 버립니다. 이어서 5번 실패하면 끝냅니다
- 실행 판정(`VA.watch`)은 서버 스레드가 합니다. 큐브를 새로 놓은 횟수(`resets`)가 늘어난 뒤의 성공만 셉니다
- 모델 파일은 Python 이 읽어 넘깁니다 — MuJoCo 는 Windows 에서 한글이 든 경로의 파일을 못 엽니다
- Linux 에서 화면 없이 그릴 때 EGL → OSMesa 순으로 시험합니다(`P.setup_mujoco_gl`). PyOpenGL 4 는 mujoco 와 맞지 않아 `<4` 로 고정합니다

## ROS2 연결

`openmimic_ros2.py` 가 ROS2 없이 cyclonedds(DDS)로 토픽을 직접 주고받습니다 — 토픽 이름은 앞에 `rt/`, 형식 이름은 `sensor_msgs::msg::dds_::JointState_`.
ROS2 Jazzy(`rmw_fastrtps_cpp`, Linux)의 `ros2 topic list · echo · pub` 와 주고받는 것을 확인했습니다 — 같은 PC, 그리고 네트워크 네임스페이스로 나눈 두 쪽(veth)에서. Windows 는 CI 에서 한 PC 안의 송수신만 봅니다. 실제 PC 두 대(방화벽·공유기)는 확인 필요.

- 제어 탭의 `ArmCtl` 을 그대로 씁니다. 보내기는 `actual`(보내는 동안만 `fb_hz` = 30), 받기는 `target` 에만 넣으므로 `step()` 의 속도 제한·관절 한계가 걸립니다
- 받기는 `토크 켜짐 · 서보 이상 없음 · 리더 팔로우 아님` 일 때만 넣고, 숫자가 아닌 값과 모르는 이름은 버립니다. E-STOP 은 명령 스레드를 기다리지 않고 바로 끕니다
- 라디안 변환은 화면 3D 와 같은 `kind3d()` 를 씁니다. OMX 그리퍼 범위(0~0.9 rad)는 추정값입니다 (확인 필요)
- cyclonedds 는 어댑터를 하나만 골라 Hyper-V·WSL·VPN 이 있는 PC 에서 다른 PC 가 안 보일 수 있습니다. `open_domain()` 이 켜져 있는 IPv4 어댑터를
  (기본 경로가 먼저) 최대 4개 적어 줍니다 — cyclonedds 의 한도. `CYCLONEDDS_URI` 를 직접 정하면 그 설정을 그대로 씁니다
- 멀티캐스트가 막힌 네트워크에서는 양쪽에 상대 IP 를 적어야 합니다 (한쪽만 적으면 안 보임). OpenMimic 쪽
  `CYCLONEDDS_URI="<CycloneDDS><Domain><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers><Peer address='ROS2 PC'/></Peers></Discovery></Domain></CycloneDDS>"`,
  ROS2 쪽 `ROS_STATIC_PEERS=<OpenMimic PC>`
- 팀 번호는 0~101 만 받습니다 — 그보다 크면 OS 가 임시로 쓰는 포트와 겹칠 수 있습니다

## 테스트

### 자동 시험 (`tests/`, 하드웨어 없음)

```bash
pip install pytest pytest-timeout mock-serial   # mock-serial 은 Linux·macOS 만 (Windows 는 모터 시험을 건너뜀)
python -m pytest -q                              # 전체 (Hub 접속 시험 포함)
python -m pytest -q -m "not network"             # Hub 접속 없이
ruff check --select F,E9 --exclude vendor .      # 이름 오류·문법 오류
```

- `tests/conftest.py` 가 `OPENMIMIC_HOME` 을 임시 폴더로 바꾸고 `HF_HUB_OFFLINE=1` 로 시작합니다 — 사용 중인 설정·데이터셋을 건드리지 않습니다.
- 모터 시험은 lerobot 소스 트리의 `tests/mocks/mock_feetech.py`·`mock_dynamixel.py`(가상 시리얼 모터)를 `lerobot_tests` 이름으로 불러 씁니다.
  `pip install -e` 로 설치한 lerobot 소스가 없거나 `mock-serial` 이 없으면 그 시험만 건너뜁니다.
- JS 문법 시험은 `node` 가 있어야 돌고(`tools_jscheck.py` 한국어·영어), 없으면 건너뜁니다.

| 파일 | 확인하는 것 |
|---|---|
| `test_motors.py` | 과부하 비트가 있어도 토크 끄기가 성공·모든 모터에 도달, 응답 없는 모터 보고, ID 스캔·포트 정리, `RawIO`, 빠진 패킷 다시 읽기 |
| `test_follow_loop.py` | 제어 탭 팔 루프 — 정상 지연은 경고하지 않고 막힌 관절은 경고, 팔로우 직후·따라잡은 뒤 속도 상한, 주기를 넘겨도 토크 끄기가 밀리지 않는지 |
| `test_arm_safety.py` | 연결·롤아웃 준비의 'Goal → 토크 ON' 순서, 한 팔 실패 시 다른 팔 해제, 제어 탭 카메라 실패 시 팔 해제, 추론 계산 중·통신 중 E-STOP |
| `test_calibration.py` | 엔코더 경계(4095→0)를 넘는 범위, 저장 대기 중 범위 고정, 저장 재시도 |
| `test_lerobot_cli.py` | OpenMimic 이 만드는 lerobot-train·lerobot-rollout·재생 인자를 실제 lerobot 설정 파서(validate 포함)로 파싱 — 정책 변형별, 이어서 학습, SO·OMX × 한팔·양팔, 카메라 회전, 특수문자 태스크 설명 |
| `test_api_guards.py` | 교차 출처 POST·외부 Host 거부, 삭제 범위, 압축 해제 경로 탈출, 잘린 tar, 카메라 이름 매핑·정책 적합성 |
| `test_routes_smoke.py` | 모든 GET 경로·잘못된 본문의 POST 경로가 5xx·Traceback 을 내지 않음 |
| `test_hub_and_policies.py` | Hub 올리기의 낡은 파일 정리, ACT2 DINOv2 대체 가중치 로드 |
| `test_pages_js.py` | 모든 페이지 인라인 JS 문법 (한·영) |
| `test_replay.py` | 에피소드 재생 — 첫 자세까지 천천히·프레임 순서·시작 자세 복귀, 중지·E-STOP·서보 이상 때 복귀 여부, 시작 전 거부 |
| `test_record_worker.py` | 수집 worker 상태 기계 — 리셋 시간 자동 시작·멈춤(`p`), 0 이면 직접 시작, 리더 자세로 천천히 다가가기, 대기·녹화·저장 중 E-STOP |
| `test_dataset_edit.py` | 태스크 설명 바꾸기(한 에피소드·백업·하드링크), 합치기(구성 다른 데이터셋 거부·결과 에피소드 수) — 실제 `lerobot-edit-dataset` |
| `test_bench.py` | 메모리·시간 예상 — 참고값, 카메라 수·배치 어림, VRAM·RAM 경고, 이 기기 `.md`(예전 판)·`.json` 우선, `tools_policybench` 저장 형식, `/api/train/check` |
| `test_update_check.py` | 업데이트 알림 — 원격에 새 커밋 2개면 2, 작업 폴더는 그대로, git 저장소가 아니면 조용히, `OPENMIMIC_UPDATE_CHECK=0` |
| `test_import_old.py` | 예전 폴더에서 가져오기 — 덮어쓰지 않음, 설정 백업, `last` 링크, 끊긴 뒤 이어하기, 켜져 있거나 공간이 모자라면 거부 |
| `test_web_templates.py` | `web/` 조각 — `main.py`·경로 모듈의 모든 `WEB.render` 호출의 인자 이름 = 파일의 자리, 안 쓰는 파일 없음, 자리 채우기 규칙 |
| `test_routes_modules.py` | 경로 모듈 — 모든 `om.X` 가 main 에 있음, `from main import` 없음, 모듈마다 경로가 한 덩어리로 한 번씩 붙음 |
| `test_virtual_arm.py` | 가상 팔 — 꺼져 있을 때 아무것도 바꾸지 않음, 켜고 끄면 실제 환경이 그대로, 켜진 동안 막는 요청, 다시 켰을 때 복귀, 가상·실제 데이터 구분, 자동 판정, 한글 경로의 모델로 자동 시연 성공(mujoco), 카메라 화면·리더 팔로우·큐브 성공(OpenGL — CI 는 `OPENMIMIC_TEST_GL=1` 과 Mesa) |
| `test_ros2.py` | ROS2 — 3D 와 같은 단위 변환, 명령을 받지 않는 조건·한계 자르기, 양팔 이름, 팀 번호, cyclonedds 가 없을 때, 실제 주고받기(cyclonedds 가 있을 때) |
| `test_get_scripts.py` | 한 줄 설치 — `get.sh`(Linux, root 아닐 때) · `get.ps1`(Windows, `iex`) 를 이 레포를 원격 삼아 설치 단계 없이: 받기·명령·바로 가기·다시 실행·고친 파일이 있으면 멈춤 |

CI(`.github/workflows/tests.yml`)는 push·PR 마다 Ubuntu 24.04 와 Windows 에서 같은 일을 합니다 — `lerobot_conda.sh` 의 `LEROBOT_COMMIT` 을
그대로 받아 CPU torch(`<2.12`)로 설치하고 ruff → pytest. 실제 팔·카메라·NPU/GPU 는 CI 로 확인할 수 없으므로 아래 수동 점검이 계속 필요합니다.

### 수동·과거 점검

하드웨어 없이 다음으로 검증했습니다 (아래 스크립트는 레포에 넣지 않았습니다):
아래의 '가상 팔' 은 시험용 에뮬레이터 또는 예전 판의 가상 장치이고, 지금 판의 [가상 팔](#가상-팔)과는 다른 코드입니다.

- STS3215 / Dynamixel X(Protocol 2.0) **에뮬레이터**(시험용 — 레포에는 넣지 않음) + 실제 lerobot 버스 — 진단, 캘리브레이션(범위·공장값·가져오기),
  확인 단계, Control 연결 순서·E-STOP·과부하 모터, 포트 감시, 모터 ID 세팅, 양팔 OMX 플러그인
- lerobot API 스텁 — Collect 상태 기계, 양팔 녹화 worker, 강제 종료, 환경·프로젝트
- 헤드리스 Chromium — SO 한팔·양팔, OMX 한팔·양팔 네 구성에서 전 페이지 JS 오류 0
- `tools_jscheck.py` — 인라인 JS 문법 (한국어·영어 두 모드)
- 영어 모드 — 헤드리스 Chromium 으로 전 페이지 순회: 한/EN 버튼 전환·복귀, JS 오류 0, 화면에 남은 한국어 없음(버튼 글자 제외),
  한국어 태스크 설명이 입력칸·`/api/setup/state`·`/api/projects` 에서 그대로 유지
- OpenVINO: 실제 lerobot(e40b58a)·torch 2.11·OpenVINO 2026.4 로 합성 데이터셋 → CPU 학습 20 step 체크포인트 → 변환(FP16/INT8, CPU) →
  가상 SO-ARM101 팔 + 가상 카메라로 OpenMimic 에서 OV 롤아웃(정상 종료·SIGINT 중지·NPU/GPU 없음 → CPU 대체·해상도 불일치·낡은 IR 거부),
  PyTorch 롤아웃 회귀. **NPU·내장 GPU 실측은 하지 못했습니다** (시험 서버에 장치 없음)
- Hub: 실제 Hub API 로 하드웨어·가격 목록, 잘못된 토큰 거부, 체크포인트 찾기(루트형), 클라우드 학습 인자를 lerobot 이 받아 제출 직전
  ("Not logged in")까지 진행 확인(과금 없음). 대용량 파일 다운로드는 시험 환경에서 `*.xethub.hf.co` 가 막혀 실제 전송은 확인 못 함(실패 시 정리는 확인)
- 복구(색인 삭제 → 2 에피소드 복구 → LeRobotDataset 로드), 사전 점검(해상도 경고·양팔 거부), 실패 힌트(포트 없음), 공장 상태 가상 팔에서
  캘리브레이션 프롬프트 자동 응답, 패키지 설치(transformers 설치 후 torch 2.11 유지), FOURCC 가 lerobot 카메라 설정까지 전달
- 정책: 실제 lerobot 으로 ACT·Diffusion(DDIM)·VQ-BeT 학습 → 가상 팔 롤아웃. 정책 인자 전부를 lerobot-train 설정 파서(validate 포함)로 파싱.
- 롤아웃 모니터·시도 기록(브라우저: 카메라·3D·관절표·S/F/U 키·중지 후 화면), 모델 내보내기→가져오기 왕복(OV 상태 유지),
  악성 tar/zip(경로 탈출·링크) 거부, 데이터셋 왕복, 이어서 학습(20→30 step, 데이터 순서 이어짐), Diffusion 학습·롤아웃(오프라인)
