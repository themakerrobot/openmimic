<h1 align="center">OpenMimic</h1>

<p align="center">
  <b>한국어</b> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <b>로봇팔 모방학습, 브라우저 하나로.</b><br>
  셋업부터 데이터 수집 · 학습 · NPU 실행까지 — 명령어 없이<br>
  <b>기본은 전부 온디바이스 · 오프라인</b> — 학습이 무거울 때만 클라우드 GPU 를 골라 씁니다
</p>

<p align="center">
  SO-ARM101 · ROBOTIS OMX · 한팔 / 양팔 &nbsp;·&nbsp; Windows 네이티브 · Ubuntu &nbsp;·&nbsp; Intel NPU · NVIDIA · Jetson Thor
</p>

<p align="center">
  <img alt="Windows native" src="https://img.shields.io/badge/Windows-native-0078D6">
  <img alt="Single and bimanual" src="https://img.shields.io/badge/arms-single%20%7C%20bimanual-2ea44f">
  <img alt="Intel NPU" src="https://img.shields.io/badge/Intel%20NPU-OpenVINO%20FP16%20%7C%20INT8-0071C5">
</p>

<p align="center">
  <img src="docs/img/arms.gif" alt="SO-ARM101 과 OMX" width="880">
</p>

---

HuggingFace [lerobot](https://github.com/huggingface/lerobot) 위에서 돌아갑니다.
팔을 꽂은 PC 에서 OpenMimic 을 켜고, 같은 네트워크의 노트북·태블릿 브라우저로 접속하면 끝입니다.

## 네 단계, 한 화면

| ① 셋업 | ② 수집 |
|:---:|:---:|
| <img src="docs/img/readme_setup.png" width="420"> | <img src="docs/img/readme_collect.png" width="420"> |
| 팔을 손으로 움직이면 포트 · 캘리브레이션이 끝 | 리더 팔로 시연, 키 하나로 녹화 |
| **③ 학습** | **④ 실행** |
| <img src="docs/img/readme_train.png" width="420"> | <img src="docs/img/readme_run.png" width="420"> |
| ACT · ACT2 · Diffusion · SmolVLA, 학습 시간 예상 | 카메라 · 3D 를 보며 자율 구동, 성공률 기록 |

## 무엇이 다른가

- **Windows 에서 바로** — WSL 도 가상 머신도 필요 없습니다. 압축을 풀고 더블클릭하면 셋업부터 수집 · 학습 · 실행까지 Ubuntu 와 똑같이 됩니다.
- **명령어 0줄** — 포트 찾기부터 자율 구동까지 전부 브라우저 화면에서. 셋업 마법사가 한 단계씩 안내합니다.
- **GPU 없는 노트북에서도 실행** — 학습한 모델을 OpenVINO FP16 · INT8 로 바꿔 Intel **NPU** 에서 구동합니다.
- **온디바이스 · 오프라인** — PC 한 대로 끝나고 데이터가 밖으로 나가지 않습니다. 클라우드 GPU 학습을 직접 고를 때만 데이터셋이 내 계정의 비공개 저장소로 올라갑니다.
- **한팔도 양팔도** — SO-ARM101 · ROBOTIS OMX. 전환은 버튼 하나.
- **팔을 지키는 안전장치** — 잘못 꽂은 어댑터를 시작 전에 잡아내고, 실행 중 과열 · 전압 이상이면 자동으로 멈춥니다.
- **팔이 없어도 시작** — **가상 팔**로 제어 · 수집 · 학습 · 실행을 미리 해 봅니다. 화면 속 팔이 큐브를 집어 옮기고, 성공 여부도 스스로 기록합니다.
- **ROS2 와 바로 연결** — ROS2 를 설치하지 않은 Windows 노트북에서도 관절 각도를 `/joint_states` 로 내보내고 `/joint_commands` 로 명령을 받습니다.
- **데이터 정리까지** — 카메라 · 3D 로 에피소드를 다시 보고, 불량 삭제 · 합치기 · 복구를 화면에서 합니다.

## 지원

| | |
|---|---|
| 로봇팔 | **SO-ARM101** (Feetech STS3215) · **ROBOTIS OMX** (Dynamixel) — 한팔 / 양팔 |
| OS | **Windows** 10 · 11 (네이티브) · **Ubuntu** 22.04 · 24.04 · 26.04 |
| 학습 | 온디바이스: Intel 내장 GPU(XPU) · NVIDIA GPU · Jetson Thor · 선택: HF Jobs 클라우드 GPU(시간 단위) |
| 실행 (온디바이스) | Intel Core Ultra **NPU** / GPU / CPU (OpenVINO FP16 · INT8) · NVIDIA GPU · Jetson Thor |
| 정책 | ACT · ACT2 · Diffusion · SmolVLA — [비교](docs/POLICIES.md) |

> **실기로 확인** — Lunar Lake 노트북(Core Ultra 200V · RAM 32 GB · Windows 11) 한 대로 SO-ARM101 양팔 · 카메라 3대를
> 셋업 → 수집 → 학습 → OpenVINO FP16 / INT8 변환 → **NPU 실행**까지 한 번에 돌렸습니다.

## 시작하기

**Windows — 압축만 풀어 쓰기** (설치 과정 없음)

**[Hugging Face 에서 내려받기](https://huggingface.co/leeyunjai/openmimic/tree/main/release)** — PC 에 맞는 zip 하나를 받습니다.

| 파일 이름 끝 | PC | 크기 |
|---|---|---|
| `-win64.zip` | 일반 PC · Intel NPU / GPU 추론 | 0.5 GB |
| `-win64-intel-gpu.zip` | Intel GPU 로 학습까지 | 1.6 GB |
| `-win64-nvidia.zip` | NVIDIA GPU | 2.2 GB |

압축을 **모두 푼 뒤** 폴더 안의 **`OpenMimic.bat`** 을 더블클릭합니다. 이 PC 에서는 `http://127.0.0.1:8080` 으로 엽니다.

**Windows — 한 줄 설치** (PowerShell)

```powershell
irm https://raw.githubusercontent.com/themakerrobot/openmimic/main/get.ps1 | iex   # 설치 — 바탕화면에 OpenMimic 바로 가기가 생깁니다
```

한 줄 설치가 끝나면 바탕화면의 **OpenMimic** 을 더블클릭해 켭니다.

**Ubuntu** (터미널)

```bash
curl -fsSL https://raw.githubusercontent.com/themakerrobot/openmimic/main/get.sh | bash   # 설치 — 끝나면 한 번 로그아웃 후 다시 로그인
openmimic start                                                                            # 켜기 — 접속 주소가 나옵니다
```

브라우저로 **`http://<PC IP>:8080`** 에 들어가면 셋업 마법사가 나머지를 안내합니다.
직접 받아 설치하는 방법과 설치 선택지는 [설치 · 운영](docs/INSTALL.md) 에 있습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [사용 설명서](docs/GUIDE.md) | 셋업 마법사, 화면별 사용법, 팔 여러 세트, 안전장치, 문제 해결 |
| [설치 · 운영](docs/INSTALL.md) | OS 별 설치, 켜기·끄기·자동 시작, 업데이트, 파일 위치, 보안 |
| [Intel NPU](docs/INTEL.md) | OpenVINO 변환 · NPU 실행, Intel 내장 GPU 학습, 실측값 |
| [학습 정책](docs/POLICIES.md) | ACT · ACT2 · Diffusion · SmolVLA 비교, 양팔 지원 |
| [Windows 지원](docs/WINDOWS_PORT.md) | OS 차이를 메운 방법, 실기 확인 기록 |
| [개발 문서](docs/DEVELOPMENT.md) | 구조, 설계 이유, 설정 파일 형식, 판정 근거 |

## License

- 코드: MIT — [LICENSE](LICENSE)
- `urdf/` SO-101 URDF·STL: [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0) — [urdf/LICENSE.md](urdf/LICENSE.md)
- `urdf/omx_f.urdf`, `urdf/open_manipulator_description/`: [ROBOTIS open_manipulator](https://github.com/ROBOTIS-GIT/open_manipulator) (Apache 2.0) — [urdf/LICENSE-omx.md](urdf/LICENSE-omx.md)
- `plugins/`: 양팔 OMX 는 lerobot `bi_so_follower` / `bi_so_leader` 구조를 따르고, ACT2 는 lerobot ACT 를 바탕으로 한 코드 (Apache 2.0)
- `tools_dsrepair.py`: [huggingface/leLab](https://github.com/huggingface/leLab) `dataset_repair.py` 를 옮겨 고친 코드 (Apache 2.0, 파일 머리에 표기)
