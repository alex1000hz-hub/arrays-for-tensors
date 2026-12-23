# Compila la GUI GTK4 (C) con el gcc de MSYS2 UCRT64.
# Uso: .\build.ps1 [-MsyRoot E:\msys64-gtk]
[CmdletBinding()]
param([string]$MsyRoot = 'E:\msys64-gtk')

$ErrorActionPreference = 'Stop'

$bin = Join-Path $MsyRoot 'ucrt64\bin'
$gcc = Join-Path $bin 'gcc.exe'
$pkgconf = Join-Path $bin 'pkgconf.exe'
$gtkPc = Join-Path $MsyRoot 'ucrt64\lib\pkgconfig\gtk4.pc'

if (-not (Test-Path $gcc) -or -not (Test-Path $pkgconf) -or -not (Test-Path $gtkPc)) {
    throw @"
No se encontro GTK4 en $MsyRoot.
Instalalo dentro de MSYS2 (entorno UCRT64) con:
  pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-pkgconf mingw-w64-ucrt-x86_64-gtk4
"@
}

$env:PATH = "$bin;$env:PATH"
$env:PKG_CONFIG_PATH = Join-Path $MsyRoot 'ucrt64\lib\pkgconfig'

Push-Location $PSScriptRoot
try {
    $cflags = ((& $pkgconf --cflags gtk4) -split '\s+') | Where-Object { $_ }
    $libs = ((& $pkgconf --libs gtk4) -split '\s+') | Where-Object { $_ }
    & $gcc -O2 -Wall -Wextra -std=c11 -mwindows -o tensorlang-gui.exe main.c copy_code.c @cflags @libs
    if ($LASTEXITCODE -ne 0) { throw "gcc termino con codigo $LASTEXITCODE" }
    Write-Host "Compilado: $PSScriptRoot\tensorlang-gui.exe"
} finally {
    Pop-Location
}
