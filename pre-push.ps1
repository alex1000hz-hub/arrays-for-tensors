<#
.SYNOPSIS
    Gate pre-push de TensorLang: formato, clippy y suite completa.

.DESCRIPTION
    Corre, desde la raíz del repo:
      1. cargo fmt --all --check
      2. cargo clippy --all-targets -- -D warnings
      3. cargo test (salvo -SkipTests)
    Sale con código 1 si cualquier paso falla. Pensado para correr
    antes de hacer push:  .\pre-push.ps1
    (los mismos gates que el CI de GitHub, sin esperar a subir).

.PARAMETER SkipTests
    Saltea la suite de tests (solo fmt + clippy), para apuros.
#>
[CmdletBinding()]
param(
    [switch]$SkipTests
)

# No usar Stop global: con stderr redirigido, PowerShell 5.1 convierte
# cada línea de cargo en ErrorRecord y abortaría al primer aviso. Acá
# mandan los $LASTEXITCODE explícitos, paso por paso.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$results = [System.Collections.Generic.List[string]]::new()
$failed = 0

function Invoke-Step([string]$Name, [scriptblock]$Body) {
    Write-Host "==> $Name"
    & $Body
    $code = $LASTEXITCODE
    if ($code -eq 0) {
        $script:results.Add("PASS: $Name")
        Write-Host "PASS: $Name"
    } else {
        $script:failed++
        $script:results.Add("FAIL: $Name (exit $code)")
        Write-Host "FAIL: $Name (exit $code)"
    }
}

Invoke-Step 'cargo fmt --all --check' {
    cargo fmt --all --check
}

Invoke-Step 'cargo clippy --all-targets -- -D warnings' {
    cargo clippy --all-targets -- -D warnings
}

if (-not $SkipTests) {
    Invoke-Step 'cargo test' {
        $log = Join-Path $env:TEMP ("tensorlang_prepush_{0}.log" -f [guid]::NewGuid().ToString('N'))
        cargo test > $log 2>&1
        $code = $LASTEXITCODE
        $text = Get-Content -LiteralPath $log -Raw
        Remove-Item -LiteralPath $log -ErrorAction SilentlyContinue
        if ($code -ne 0) {
            # Solo lo útil: qué falló y dónde.
            ($text -split "`r?`n") | Where-Object { $_ -match 'FAILED|failures:|panicked at|test result: FAILED' } | ForEach-Object { Write-Host $_ }
        } else {
            $sum = 0
            ([regex]::Matches($text, 'test result: ok\. (\d+) passed')).ForEach({ $sum += [int]$_.Groups[1].Value })
            Write-Host "tests pasados: $sum"
        }
        # Restaurar el código para Invoke-Step (cargo test ya terminó).
        $global:LASTEXITCODE = $code
    }
}

Write-Host ''
Write-Host '--- Resumen pre-push ---'
$results | ForEach-Object { Write-Host $_ }
if ($failed -gt 0) {
    Write-Host "RESULTADO: FAIL ($failed paso(s))"
    exit 1
}
Write-Host 'RESULTADO: OK'
exit 0
