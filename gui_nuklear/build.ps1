# Compila la GUI Nuklear (C, un solo .exe sin runtime GTK).
# Uso: .\build.ps1 [-MsyRoot E:\msys64-gtk]
[CmdletBinding()]
param([string]$MsyRoot = 'E:\msys64-gtk')

$ErrorActionPreference = 'Stop'

$bin = Join-Path $MsyRoot 'ucrt64\bin'
$gcc = Join-Path $bin 'gcc.exe'
if (-not (Test-Path $gcc)) {
    throw "No se encontro gcc en $MsyRoot (instala mingw-w64-ucrt-x86_64-gcc en MSYS2 UCRT64)."
}

# cc1 y el resto de la cadena necesitan sus DLLs de ucrt64\bin en el PATH.
$env:PATH = "$bin;$env:PATH"

Push-Location $PSScriptRoot
try {
    & $gcc -O2 -Wall -Wextra -std=c11 -mwindows -o tensorlang-nuklear.exe main.c -lgdi32 -lcomdlg32 -lmsimg32 -luser32 -lkernel32
    if ($LASTEXITCODE -ne 0) { throw "gcc termino con codigo $LASTEXITCODE" }
    Write-Host "Compilado: $PSScriptRoot\tensorlang-nuklear.exe"
} finally {
    Pop-Location
}
