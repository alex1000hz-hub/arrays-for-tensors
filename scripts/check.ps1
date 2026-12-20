# Script de verificacion todo-en-uno (TensorLang).
# Ejecutar desde cualquier carpeta:
#   powershell -NoProfile -File E:\tensorlang\scripts\check.ps1
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot   # E:\tensorlang
Set-Location $root

$failed = $false

function Write-Step($msg) {
    Write-Host ""
    Write-Host "==> $msg"
}

# cargo fmt --check (estricto si rustfmt esta disponible)
if (Get-Command cargo -ErrorAction SilentlyContinue) {
    Write-Step "cargo fmt --check"
    $fmtVersion = cargo fmt --version 2>&1 | Select-Object -First 1
    if ($fmtVersion -match 'rustfmt') {
        cargo fmt --all --check
        if ($LASTEXITCODE -ne 0) {
            $failed = $true
            Write-Host "FMT CHECK FALLO"
        }
    } else {
        Write-Host "WARN: rustfmt no esta instalado; se omite fmt --check"
    }
}

# cargo clippy -- -D warnings (estricto si clippy esta disponible)
Write-Step "cargo clippy -- -D warnings"
$clippyVersion = cargo clippy --version 2>&1 | Select-Object -First 1
if ($clippyVersion -match 'clippy') {
    cargo clippy --all-targets -- -D warnings
    if ($LASTEXITCODE -ne 0) {
        $failed = $true
        Write-Host "CLIPPY FALLO"
    }
} else {
    Write-Host "WARN: clippy no esta instalado; se omite clippy"
}

# Backend CUDA opcional: debe compilar con y sin la feature, y caer a
# CPU sin GPU (no compilar aca no significa que haya GPU: solo check).
Write-Step "cargo check --features cuda"
cargo check --features cuda
if ($LASTEXITCODE -ne 0) { $failed = $true }

# cargo test
Write-Step "cargo test"
cargo test --manifest-path (Join-Path $root 'Cargo.toml')
if ($LASTEXITCODE -ne 0) { $failed = $true }

# Tests de estabilidad (recursion/bucles) estan incluidos en cargo test

# Smoke de la GUI
Write-Step "gui\smoke.ps1"
$p = Start-Process -FilePath powershell -ArgumentList @('-NoProfile', '-File', (Join-Path $root 'gui\smoke.ps1')) -PassThru -NoNewWindow
$null = $p.Handle
if (-not $p.WaitForExit(600000)) {
    $p.Kill()
    $failed = $true
    Write-Host "TIMEOUT en smoke de GUI"
} else {
    $p.WaitForExit()
    $exitCode = $p.ExitCode
    if ($null -eq $exitCode -or $exitCode -ne 0) {
        $failed = $true
        Write-Host "SMOKE DE GUI FALLO (exit $exitCode)"
    } else {
        Write-Host "SMOKE DE GUI OK"
    }
}

if ($failed) { Write-Host "RESULTADO: FALLO"; exit 1 } else { Write-Host "RESULTADO: OK"; exit 0 }
