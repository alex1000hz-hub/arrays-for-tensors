# Compila (si hace falta) y lanza la GUI con las DLL de GTK en el PATH.
# Uso: .\run.ps1 [archivo.tlang]
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string[]]$GuiArgs,
    [Parameter(Position = 1)]
    [string]$MsyRoot = 'E:\msys64-gtk'
)

$ErrorActionPreference = 'Stop'

& (Join-Path $PSScriptRoot 'build.ps1') -MsyRoot $MsyRoot

$env:PATH = "$(Join-Path $MsyRoot 'ucrt64\bin');$env:USERPROFILE\.cargo\bin;$env:PATH"
$share = Join-Path $MsyRoot 'ucrt64\share'
$env:XDG_DATA_DIRS = if ($env:XDG_DATA_DIRS) { "$share;$env:XDG_DATA_DIRS" } else { $share }
if (-not $env:XDG_CACHE_HOME) {
    $cacheDir = Join-Path $PSScriptRoot '.cache'
    New-Item -ItemType Directory -Force $cacheDir | Out-Null
    $env:XDG_CACHE_HOME = $cacheDir
}

Push-Location $PSScriptRoot
try {
    & .\tensorlang-gui.exe @GuiArgs
    if ($LASTEXITCODE -ne 0) { throw "tensorlang-gui termino con codigo $LASTEXITCODE" }
} finally {
    Pop-Location
}
