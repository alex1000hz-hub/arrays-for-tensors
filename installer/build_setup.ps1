# Compila el instalador TensorLang-Setup-<version>.exe sin Inno Setup:
# embebe el ZIP de la distribucion en un stub en C (installer/setup_stub.c)
# con `ld -b binary`. El .exe resultante extrae el ZIP y copia todo a
# %LOCALAPPDATA%\TensorLang creando accesos directos.
# Uso: .\installer\build_setup.ps1 [-Zip <ruta.zip>] [-Out <ruta.exe>]
# Por defecto usa target\TensorLang-<version>-windows.zip del Cargo.toml.
[CmdletBinding()]
param(
    [string]$Zip,
    [string]$Out,
    [string]$MsyRoot = 'E:\msys64-gtk'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

if (-not $Zip) {
    $version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
    $Zip = Join-Path $root "target\TensorLang-$version-windows.zip"
}
if (-not $Out) {
    $stem = [IO.Path]::GetFileNameWithoutExtension($Zip) -replace '-windows$', ''
    $Out = Join-Path $root "target\$stem.exe"
}
if (-not (Test-Path $Zip)) { throw "Falta el ZIP de la distribucion: $Zip (compilalo con el empaquetado de Windows)" }

$bin = Join-Path $MsyRoot 'ucrt64\bin'
$gcc = Join-Path $bin 'gcc.exe'
$ld = Join-Path $bin 'ld.exe'
if (-not (Test-Path $gcc) -or -not (Test-Path $ld)) { throw "Falta gcc/ld de MSYS2 UCRT64 en $bin" }
$env:PATH = "$bin;$env:PATH"

$work = Join-Path $root 'target\setup_build'
New-Item -ItemType Directory -Force $work | Out-Null
# Nombre fijo payload.zip: asi los simbolos quedan _binary_payload_zip_*.
Copy-Item -Force $Zip (Join-Path $work 'payload.zip')

# Version para el mensaje y la entrada de registro del instalador:
# se pasa por version.h (con -D, PowerShell/GCC se comen las comillas y
# llegaria 1.5.14 sin comillas).
$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
if (-not $version) { throw "No se pudo leer la version de Cargo.toml" }
[IO.File]::WriteAllText((Join-Path $work 'version.h'),
    "#define TENSORLANG_VERSION `"$version`"",
    (New-Object System.Text.UTF8Encoding($false)))

Push-Location $work
try {
    # Desinstalador primero: se embebe en el Setup y se escribe en la
    # carpeta de instalacion (ver setup_stub.c).
    & $gcc -O2 -Wall -Wextra -std=c11 -mwindows -o uninstall.exe (Join-Path $root 'installer\uninstall_stub.c') -lshell32 -lole32 -luuid -ladvapi32
    if ($LASTEXITCODE -ne 0) { throw "gcc (uninstall) termino con codigo $LASTEXITCODE" }

    & $ld -r -b binary -o payload.o payload.zip
    if ($LASTEXITCODE -ne 0) { throw "ld termino con codigo $LASTEXITCODE" }
    & $ld -r -b binary -o uninstall.o uninstall.exe
    if ($LASTEXITCODE -ne 0) { throw "ld (uninstall) termino con codigo $LASTEXITCODE" }

    & $gcc -O2 -Wall -Wextra -std=c11 -mwindows -I. -o $Out (Join-Path $root 'installer\setup_stub.c') payload.o uninstall.o -lole32 -luuid -lshell32 -ladvapi32
    if ($LASTEXITCODE -ne 0) { throw "gcc termino con codigo $LASTEXITCODE" }
} finally {
    Pop-Location
}
Write-Host "Instalador compilado: $Out (v$version, con uninstall.exe embebido)"
