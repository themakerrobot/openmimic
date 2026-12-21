# ============================================================================
#  OpenMimic 한 줄 설치 (Windows 10 · 11, 64비트) — PowerShell 에서:
#
#    irm https://raw.githubusercontent.com/themakerrobot/openmimic/main/get.ps1 | iex
#
#  하는 일
#    1) git 이 없으면 winget 으로 설치 (Git for Windows — 설치 창·UAC 확인이 뜰 수 있음)
#    2) %USERPROFILE%\project\openmimic 에 레포를 받음 (이미 있으면 git pull --ff-only — 고친 파일이 있으면 멈춤)
#    3) install.ps1 실행 (conda·torch·lerobot — 수십 분, 로그: 레포 폴더의 lerobot_conda.log)
#    4) 바탕화면·시작 메뉴에 'OpenMimic' 바로 가기 (OpenMimic.bat 을 그 창에서 켬)
#
#  설정 (환경 변수, 실행 전에 $env:이름='값'):
#    OPENMIMIC_TORCH=xpu (Intel GPU 학습, 실험적) · OPENMIMIC_PLATFORM=win-intel|win-cuda  → install.ps1 로 그대로 넘어감
#    OPENMIMIC_DIR=<설치 폴더> · OPENMIMIC_BRANCH=main · OPENMIMIC_REPO=<git 주소>
#    OPENMIMIC_NO_INSTALL=1 (받기·바로 가기만) · OPENMIMIC_NO_SHORTCUT=1 (바로 가기 안 만듦)
#
#  iex 로 돌기 때문에 exit 를 쓰지 않습니다 (사용자의 PowerShell 창이 닫힘) — 실패는 throw 로 알리고 끝냅니다.
#  이 파일은 BOM 없는 UTF-8 입니다. irm 이 UTF-8 로 읽으므로 한국어가 깨지지 않습니다
#  (Windows PowerShell 5.1 에서 -File 로 직접 돌리면 한국어 메시지가 깨질 수 있음 — 그때는 install.ps1 을 쓰세요).
# ============================================================================
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $Repo = if ($env:OPENMIMIC_REPO) { $env:OPENMIMIC_REPO } else { 'https://github.com/themakerrobot/openmimic.git' }
    $Branch = if ($env:OPENMIMIC_BRANCH) { $env:OPENMIMIC_BRANCH } else { 'main' }
    $Dir = if ($env:OPENMIMIC_DIR) { $env:OPENMIMIC_DIR } else { Join-Path $HOME 'project\openmimic' }

    function Say([string]$m) { Write-Host ''; Write-Host "== $m" }
    function Git-Ok { [bool](Get-Command git -ErrorAction SilentlyContinue) }
    function Run-Git {
        # git 은 진행 메시지를 stderr 로 씁니다 — ErrorActionPreference=Stop 이 그것을 오류로 보지 않게 종료 코드만 봅니다
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        try { & git @args 2>&1 | ForEach-Object { Write-Host "$_" }; return $LASTEXITCODE } finally { $ErrorActionPreference = $old }
    }

    try {
        if (-not [Environment]::Is64BitOperatingSystem) { throw '64비트 Windows 만 지원합니다' }

        if (-not (Git-Ok)) {
            if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
                throw 'git 이 없고 winget 도 없습니다 — https://git-scm.com/download/win 에서 Git 을 설치한 뒤 다시 실행하세요'
            }
            Say 'git 설치 (winget · Git for Windows)'
            winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
            # 새로 설치한 git 을 이 창에서도 찾게 PATH 를 다시 읽습니다
            $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
            if (-not (Git-Ok)) { throw 'git 설치 후에도 git 을 찾지 못했습니다 — PowerShell 창을 새로 열고 다시 실행하세요' }
        }

        if (Test-Path -LiteralPath (Join-Path $Dir '.git')) {
            Say "이미 받은 레포가 있습니다: $Dir — 최신으로 맞춥니다"
            if ((Run-Git -C $Dir diff --quiet) -ne 0 -or (Run-Git -C $Dir diff --cached --quiet) -ne 0) {
                throw "$Dir 에 고친 파일이 있어 멈춥니다 — 그 폴더에서 git status 로 확인하세요"
            }
            if ((Run-Git -C $Dir pull --ff-only) -ne 0) { throw 'git pull 실패 — 위 메시지를 확인하세요' }
        } elseif (Test-Path -LiteralPath $Dir) {
            throw "$Dir 가 이미 있고 git 레포가 아닙니다 — 옮기거나 지운 뒤 다시 실행하세요"
        } else {
            Say "레포 받기: $Repo ($Branch) → $Dir"
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Dir) | Out-Null
            if ((Run-Git clone --branch $Branch $Repo $Dir) -ne 0) { throw 'git clone 실패 — 인터넷 연결을 확인하세요' }
        }

        if ($env:OPENMIMIC_NO_INSTALL) {
            Say "OPENMIMIC_NO_INSTALL — 설치는 건너뜁니다. 나중에: powershell -ExecutionPolicy Bypass -File `"$Dir\install.ps1`""
        } else {
            Say '환경 설치 (install.ps1 — 수십 분 걸립니다. 관리자 권한은 필요 없습니다)'
            $ps = (Get-Process -Id $PID).Path            # 지금 쓰는 powershell.exe 또는 pwsh.exe
            & $ps -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Dir 'install.ps1')
            if ($LASTEXITCODE -ne 0) { throw "설치가 끝나지 않았습니다 — $Dir\lerobot_conda.log 끝부분의 XX/!! 줄을 확인하세요" }
        }

        $made = @()
        if (-not $env:OPENMIMIC_NO_SHORTCUT) {
            $ws = New-Object -ComObject WScript.Shell
            $places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))   # 바탕화면 · 시작 메뉴
            foreach ($p in $places) {
                if (-not $p -or -not (Test-Path -LiteralPath $p)) { continue }
                $lnk = Join-Path $p 'OpenMimic.lnk'
                $l = $ws.CreateShortcut($lnk)
                $l.TargetPath = Join-Path $Dir 'OpenMimic.bat'
                $l.WorkingDirectory = $Dir
                $l.Description = 'OpenMimic 켜기 (이 창에서 — Ctrl+C 로 끔)'
                $l.Save()
                $made += $lnk
            }
        }

        Write-Host ''
        Write-Host '  켜기: 바탕화면·시작 메뉴의 OpenMimic (또는 레포 폴더의 OpenMimic.bat 더블클릭)'
        foreach ($m in $made) { Write-Host "        $m" }
        Write-Host "  그 밖에 (cmd 에서 $Dir 로 이동): OpenMimic.bat update · stop · status · background · log · autostart on"
        Write-Host '  처음 켤 때 Windows 방화벽 창이 뜨면 허용해야 다른 PC·태블릿에서 접속됩니다.'
        Write-Host '  브라우저에서 접속 주소(http://<PC IP>:8080)를 열면 셋업 마법사가 뜹니다.'
        Write-Host ''
    } catch {
        Write-Host ''
        Write-Host "XX $($_.Exception.Message)" -ForegroundColor Red
    }
}
