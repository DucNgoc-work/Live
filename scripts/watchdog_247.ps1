param(
    [string]$AvatarId = "minhthu",
    [string]$Model = "",
    [string]$Transport = "webrtc",
    [int]$ListenPort = 8030,
    [int]$Width = 512,
    [int]$Height = 512,
    [int]$Fps = 25,
    [int]$BatchSize = 0,
    [string]$Tts = "xtts",
    [int]$Bitrate = 3000000,
    [int]$RestartDelaySec = 5
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root "data"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }
$LogFile = Join-Path $LogDir "watchdog_247.log"

function Write-WatchdogLog([string]$Message, [string]$Color = "Cyan") {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Message"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

$PythonExe = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) { $PythonExe = "python" }

$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:COQUI_TOS_AGREED = "1"
$env:WEBRTC_WIDTH = "$Width"
$env:WEBRTC_HEIGHT = "$Height"
if (-not $env:ULTRALIGHT_OFFSET_MS) { $env:ULTRALIGHT_OFFSET_MS = "20" }
if (-not $env:WAV2LIP_OFFSET_MS) { $env:WAV2LIP_OFFSET_MS = "0" }

$RefFile = "data/avatars/$AvatarId/ref.wav"
if (-not (Test-Path (Join-Path $Root $RefFile))) {
    $RefFile = "data/avatars/$AvatarId/ref.wav"
}

$AppArgs = @(
    "app.py",
    "--host", "0.0.0.0",
    "--transport", $Transport,
    "--listenport", "$ListenPort",
    "--avatar_id", $AvatarId,
    "--W", "$Width",
    "--H", "$Height",
    "--fps", "$Fps",
    "--tts", $Tts,
    "--REF_FILE", $RefFile,
    "--bitrate", "$Bitrate",
    "--llm"
)

# Bo trong thi app.py lay model trong config.yaml va tu chon batch theo VRAM
if ($Model) { $AppArgs += @("--model", $Model) }
if ($BatchSize -gt 0) { $AppArgs += @("--batch_size", "$BatchSize") }

$HealthUrl = "http://127.0.0.1:$ListenPort/health"
$script:OpenedBrowser = $false

function Test-AppReady {
    try {
        $r = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 3 -ErrorAction Stop
        return ($r.status -eq "ok")
    } catch {
        return $false
    }
}

Write-WatchdogLog "Khoi dong LiveTalking 24/7 Watchdog (All-in-One port=$ListenPort, avatar=$AvatarId, model=$(if ($Model) { $Model } else { "config.yaml" }), tts=$Tts in-process, fps=$Fps)"

try {
    while ($true) {
        Write-WatchdogLog "Bat dau server chinh: $PythonExe $($AppArgs -join ' ')"
        $proc = Start-Process -FilePath $PythonExe -ArgumentList $AppArgs -WorkingDirectory $Root -NoNewWindow -PassThru
        Start-Sleep -Seconds 6

        for ($w = 0; $w -lt 30; $w++) {
            if ($proc.HasExited) { break }
            if (Test-AppReady) {
                if (-not $script:OpenedBrowser) {
                    $script:OpenedBrowser = $true
                    Write-WatchdogLog "=== HE THONG DA SAN SANG TAI http://localhost:$ListenPort ===" "Green"
                    try { Start-Process "http://localhost:$ListenPort" } catch {}
                }
                break
            }
            Start-Sleep -Seconds 2
        }

        $failCount = 0
        while (-not $proc.HasExited) {
            if (Test-AppReady) {
                $failCount = 0
            } else {
                $failCount += 1
                Write-WatchdogLog "Canh bao /health ($ListenPort) khong phan hoi ($failCount/3)" "Yellow"
            }

            if ($failCount -ge 3) {
                Write-WatchdogLog "Server treo >45s -> dang tat PID=$($proc.Id) de khoi dong lai..." "Red"
                try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
                break
            }

            Start-Sleep -Seconds 15
        }

        $exitCode = if ($proc.HasExited) { $proc.ExitCode } else { -1 }
        Write-WatchdogLog "Tien trinh app.py da dung (exitCode=$exitCode). Tu dong khoi dong lai sau ${RestartDelaySec}s..." "Yellow"
        Start-Sleep -Seconds $RestartDelaySec
    }
} finally {
    Write-WatchdogLog "Watchdog 24/7 da dung."
}
