#!/usr/bin/env bash
# ============================================================================
#  OpenMimic 한 줄 설치 (Ubuntu 22.04 · 24.04 · 26.04)
#
#    curl -fsSL https://raw.githubusercontent.com/themakerrobot/openmimic/main/get.sh | bash
#
#  하는 일
#    1) git 이 없으면 apt 로 설치
#    2) ~/project/openmimic 에 레포를 받음 (이미 있으면 git pull --ff-only — 고친 파일이 있으면 멈춤)
#    3) lerobot_conda.sh 실행 (conda·torch·lerobot·udev 권한 — 수십 분). 화면에 진행 로그를 보여 줍니다.
#       터미널이 끊겨도 설치는 계속됩니다 (nohup). 다시 보려면: tail -f ~/project/openmimic/lerobot_conda.log
#    4) ~/.local/bin/openmimic 명령을 만듦 → openmimic start · stop · status · log · update · autostart on
#
#  설정 (환경 변수): OPENMIMIC_PLATFORM=intel|thor|cuda · OPENMIMIC_TORCH=xpu (lerobot_conda.sh 로 그대로 넘어감)
#                   OPENMIMIC_BRANCH=main · OPENMIMIC_REPO=<git 주소> · OPENMIMIC_NO_INSTALL=1 (받기·명령만, 설치 생략)
#  설치 경로는 ~/project/openmimic 로 고정입니다 (lerobot_conda.sh 가 이 경로를 씁니다).
# ============================================================================
set -Eeuo pipefail

# 내려받는 도중 끊겨도 반쯤 받은 스크립트가 실행되지 않게 전부 함수 안에 두고 마지막 줄에서 부릅니다.
main() {
  local repo="${OPENMIMIC_REPO:-https://github.com/themakerrobot/openmimic.git}"
  local branch="${OPENMIMIC_BRANCH:-main}"
  local dir="${HOME}/project/openmimic"
  local bin="${HOME}/.local/bin"

  say() { printf '\n== %s\n' "$*"; }
  die() { printf '\nXX %s\n' "$*" >&2; exit 1; }

  [[ "$(uname -s)" == "Linux" ]] || die "Linux 전용입니다 — Windows 는 PowerShell 에서: irm https://raw.githubusercontent.com/themakerrobot/openmimic/main/get.ps1 | iex"
  [[ "${EUID}" -ne 0 ]] || die "root 가 아닌 내 계정으로 실행하세요 (필요할 때 sudo 를 묻습니다)"

  if ! command -v git >/dev/null 2>&1; then
    say "git 설치 (sudo)"
    sudo apt-get update -qq && sudo apt-get install -y -qq git || die "git 을 설치하지 못했습니다 — sudo apt-get install git"
  fi

  if [[ -d "${dir}/.git" ]]; then
    say "이미 받은 레포가 있습니다: ${dir} — 최신으로 맞춥니다"
    if ! git -C "${dir}" diff --quiet || ! git -C "${dir}" diff --cached --quiet; then
      die "${dir} 에 고친 파일이 있어 멈춥니다 — git -C ${dir} status 로 확인하세요"
    fi
    git -C "${dir}" pull --ff-only || die "git pull 실패 — 위 메시지를 확인하세요"
  elif [[ -e "${dir}" ]]; then
    die "${dir} 가 이미 있고 git 레포가 아닙니다 — 옮기거나 지운 뒤 다시 실행하세요"
  else
    say "레포 받기: ${repo} (${branch}) → ${dir}"
    mkdir -p "$(dirname "${dir}")"
    git clone --branch "${branch}" "${repo}" "${dir}" || die "git clone 실패 — 인터넷 연결을 확인하세요"
  fi
  chmod +x "${dir}/lerobot_conda.sh" "${dir}/openmimic.sh"

  # openmimic.sh 는 자기 위치로 레포를 찾으므로 링크가 아닌 작은 실행 파일을 둡니다
  mkdir -p "${bin}"
  printf '#!/usr/bin/env bash\nexec "%s/openmimic.sh" "$@"\n' "${dir}" > "${bin}/openmimic"
  chmod +x "${bin}/openmimic"

  if [[ -n "${OPENMIMIC_NO_INSTALL:-}" ]]; then
    say "OPENMIMIC_NO_INSTALL — 설치는 건너뜁니다. 나중에: cd ${dir} && ./lerobot_conda.sh"
  else
    say "환경 설치 (sudo 암호를 한 번 묻습니다 — apt·시리얼 권한·그룹 추가)"
    sudo -v || die "sudo 인증 실패"          # 암호는 sudo 가 터미널(/dev/tty)에서 직접 읽습니다 (curl | bash 에서도)
    local log="${dir}/lerobot_conda.log" from=0
    [[ -f "${log}" ]] && from="$(stat -c %s "${log}")"
    ( cd "${dir}" && nohup ./lerobot_conda.sh > /dev/null 2>&1 ) &
    local pid=$!
    sleep 2
    # 이번 실행이 쓴 부분만 보여 주고, 설치가 끝나면(프로세스 종료) 함께 끝납니다
    tail -c "+$((from + 1))" -F --pid="${pid}" "${log}" 2>/dev/null || true
    wait "${pid}" || true
    if tail -c "+$((from + 1))" "${log}" 2>/dev/null | grep -q "=== 완료 ==="; then
      say "설치 끝"
    else
      die "설치가 끝나지 않았습니다 — ${log} 끝부분의 XX/!! 줄을 확인하세요"
    fi
  fi

  local path_note=""
  case ":${PATH}:" in *":${bin}:"*) ;; *) path_note="  (지금 터미널에서는 ${bin}/openmimic — 다시 로그인하면 openmimic 로 됩니다)";; esac
  cat <<EOF

  1) 한 번 로그아웃 후 다시 로그인하세요 (시리얼·카메라 그룹 권한).
  2) 켜기:   openmimic start${path_note}
     그 밖에: openmimic stop · status · log · update · autostart on
  3) 브라우저에서 접속 주소(http://<PC IP>:8080)를 열면 셋업 마법사가 뜹니다.

EOF
}

main "$@"
