# Empaqueta TensorLang para Windows: UNICO camino para armar el ZIP.
# (Nacido de 1.5.12/1.5.13: un helper de GLib faltaba y la GUI instalada
# no podia ejecutar nada. Ahora si falta una pieza, este script falla
# antes de publicar.)
#
# Valida antes de comprimir: las 61 DLLs del runtime GTK, lib\ (loaders
# de pixbuf), share\ (iconos), requirements.txt, CLI, GUI GTK4, GUI
# Nuklear y el script tkinter (con la version de Cargo.toml donde
# aplica) y los helpers gspawn de GLib. Reabre el ZIP y vuelve a
# verificar que cada pieza requerida este adentro.
#
# Uso:
#   powershell -NoProfile -File scripts\package_windows.ps1 `
#       [-Src <dlls+lib+share>] [-Cli <exe>] [-Gui <exe>] [-Out <zip>]
#
# -Src: carpeta con las DLLs en la raiz mas lib\, share\ y
#       requirements.txt (default: la raiz del repo, p. ej. el repo
#       publico que los tiene).
# -Cli/-Gui: los exe a empaquetar (default: target\release y gui\).
[CmdletBinding()]
param(
    [string]$Src,
    [string]$Cli,
    [string]$Gui,
    [string]$NuklearGui,
    [string]$MsyRoot = 'E:\msys64-gtk',
    [string]$Out
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Src) { $Src = $root }

$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
if (-not $version) { throw "No se pudo leer la version de Cargo.toml" }
if (-not $Cli) { $Cli = Join-Path $root 'target\release\tensorlang.exe' }
if (-not $Gui) { $Gui = Join-Path $root 'gui\tensorlang-gui.exe' }
if (-not $NuklearGui) { $NuklearGui = Join-Path $root 'gui_nuklear\tensorlang-nuklear.exe' }
$TkScript = Join-Path $root 'gui_tk\tensorlang_tk.py'
if (-not $Out) { $Out = Join-Path $root "target\TensorLang-$version-windows.zip" }

# Cierre transitivo medido con objdump (61 DLLs) + los helpers de spawn
# de GLib, que GSubprocess necesita en Windows para lanzar el CLI.
$requiredDlls = @(
    'libbrotlicommon.dll', 'libbrotlidec.dll', 'libbz2-1.dll', 'libcairo-2.dll',
    'libcairo-gobject-2.dll', 'libcairo-script-interpreter-2.dll', 'libdatrie-1.dll',
    'libdeflate.dll', 'libepoxy-0.dll', 'libexpat-1.dll', 'libffi-8.dll',
    'libfontconfig-1.dll', 'libfreetype-6.dll', 'libfribidi-0.dll',
    'libgcc_s_seh-1.dll', 'libgdk_pixbuf-2.0-0.dll', 'libgio-2.0-0.dll',
    'libglib-2.0-0.dll', 'libgmodule-2.0-0.dll', 'libgobject-2.0-0.dll',
    'libgraphene-1.0-0.dll', 'libgraphite2.dll', 'libgstallocators-1.0-0.dll',
    'libgstaudio-1.0-0.dll', 'libgstbase-1.0-0.dll', 'libgstd3d12-1.0-0.dll',
    'libgstd3dshader-1.0-0.dll', 'libgstgl-1.0-0.dll', 'libgstpbutils-1.0-0.dll',
    'libgstplay-1.0-0.dll', 'libgstreamer-1.0-0.dll', 'libgsttag-1.0-0.dll',
    'libgstvideo-1.0-0.dll', 'libgtk-4-1.dll', 'libharfbuzz-0.dll',
    'libharfbuzz-subset-0.dll', 'libiconv-2.dll', 'libintl-8.dll', 'libjbig-0.dll',
    'libjpeg-8.dll', 'libLerc.dll', 'liblzma-5.dll', 'liblzo2-2.dll',
    'liborc-0.4-0.dll', 'libpango-1.0-0.dll', 'libpangocairo-1.0-0.dll',
    'libpangoft2-1.0-0.dll', 'libpangowin32-1.0-0.dll', 'libpcre2-8-0.dll',
    'libpixman-1-0.dll', 'libpng16-16.dll', 'libsharpyuv-0.dll', 'libstdc++-6.dll',
    'libthai-0.dll', 'libtiff-6.dll', 'libwebp-7.dll', 'libwinpthread-1.dll',
    'libz-1.dll', 'libzstd.dll', 'vulkan-1.dll', 'zlib1.dll'
)
$requiredLoaders = @(
    'libpixbufloader-ani.dll', 'libpixbufloader-bmp.dll', 'libpixbufloader-gif.dll',
    'libpixbufloader-icns.dll', 'libpixbufloader-ico.dll', 'libpixbufloader-jpeg.dll',
    'libpixbufloader-png.dll', 'libpixbufloader-pnm.dll', 'libpixbufloader-qtif.dll',
    'libpixbufloader-tga.dll', 'libpixbufloader-tiff.dll', 'libpixbufloader-xbm.dll',
    'libpixbufloader-xpm.dll', 'pixbufloader_svg.dll'
)
$requiredHelpers = @('gspawn-win64-helper.exe', 'gspawn-win64-helper-console.exe')
$binMsy = Join-Path $MsyRoot 'ucrt64\bin'

$fail = @()
function Require-File([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { $script:fail += "falta $What : $Path" }
}
function Require-Dir([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { $script:fail += "falta $What : $Path" }
}

Write-Host "=== Empaquetado TensorLang $version ==="
Write-Host "Src=$Src  Cli=$Cli  Gui=$Gui"

# 1) Piezas fuente.
Require-File $Cli 'el CLI'
Require-File $Gui 'la GUI'
Require-File $NuklearGui 'la GUI Nuklear'
Require-File $TkScript 'la GUI tkinter (gui_tk\tensorlang_tk.py)'

# Guarda anti-binario-viejo: si el fuente es más nuevo que el exe, el
# ZIP llevaría una GUI sin los cambios (pasó de verdad: se empaquetó
# un exe anterior a Configuraciones). Recompilar antes de empaquetar.
foreach ($pair in @(@((Join-Path $root 'gui\main.c'), $Gui), @((Join-Path $root 'gui_nuklear\main.c'), $NuklearGui))) {
    if ((Test-Path -LiteralPath $pair[0]) -and (Test-Path -LiteralPath $pair[1]) -and
        (Get-Item -LiteralPath $pair[1]).LastWriteTime -lt (Get-Item -LiteralPath $pair[0]).LastWriteTime) {
        $fail += "GUI vieja: $pair[1] es mas viejo que $pair[0]; recompilala (gui\\build.ps1 o gui_nuklear\\build.ps1)"
    }
}
Require-File (Join-Path $Src 'requirements.txt') 'requirements.txt'
Require-Dir (Join-Path $Src 'lib') 'lib\ (loaders de pixbuf)'
Require-Dir (Join-Path $Src 'share') 'share\ (iconos del tema)'
foreach ($d in $requiredDlls) { Require-File (Join-Path $Src $d) "DLL $d" }
foreach ($h in $requiredHelpers) { Require-File (Join-Path $binMsy $h) "helper $h" }
foreach ($l in $requiredLoaders) { Require-File (Join-Path $Src "lib\gdk-pixbuf-2.0\2.10.0\loaders\$l") "loader $l" }

if ($fail.Count -gt 0) {
    Write-Host "FALTAN PIEZAS:" -ForegroundColor Red
    $fail | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}

# 2) Versiones: CLI y GUI deben reportar la de Cargo.toml (la GUI busca
#    sus DLLs junto al Src, por eso el PATH lo antecede).
$env:PATH = "$Src;$binMsy;$env:PATH"
$cliVer = (& $Cli --version 2>&1 | Out-String).Trim()
$guiVer = (& $Gui --version 2>&1 | Out-String).Trim()
if ($cliVer -ne "TensorLang $version") {
    $fail += "CLI reporta '$cliVer', se esperaba 'TensorLang $version'"
}
if ($guiVer -notlike "TensorLang GUI $version*") {
    $fail += "GUI reporta '$guiVer', se esperaba 'TensorLang GUI $version*'"
}
$nkVer = (& $NuklearGui --version 2>&1 | Out-String).Trim()
if ($nkVer -notlike "TensorLang GUI $version (Nuklear*") {
    $fail += "GUI Nuklear reporta '$nkVer', se esperaba 'TensorLang GUI $version (Nuklear*'"
}
if ($fail.Count -gt 0) {
    Write-Host "FALLO LA VALIDACION:" -ForegroundColor Red
    $fail | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}
Write-Host "Versiones OK: $cliVer / $guiVer / $nkVer"

# 3) Staging limpio.
$stage = Join-Path $root 'target\dist'
if (Test-Path -LiteralPath $stage) { Remove-Item -Recurse -Force -LiteralPath $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$nDll = 0
foreach ($d in (Get-ChildItem -LiteralPath $Src -Filter '*.dll' -File)) {
    Copy-Item -LiteralPath $d.FullName -Destination (Join-Path $stage $d.Name)
    $nDll++
}
Copy-Item -Recurse -Force (Join-Path $Src 'lib') (Join-Path $stage 'lib')
Copy-Item -Recurse -Force (Join-Path $Src 'share') (Join-Path $stage 'share')
Copy-Item -Force (Join-Path $Src 'requirements.txt') (Join-Path $stage 'requirements.txt')
Copy-Item -Force $Cli (Join-Path $stage 'tensorlang.exe')
Copy-Item -Force $Gui (Join-Path $stage 'tensorlang-gui.exe')
Copy-Item -Force $NuklearGui (Join-Path $stage 'tensorlang-nuklear.exe')
Copy-Item -Recurse -Force (Join-Path $root 'gui_tk') (Join-Path $stage 'gui_tk')
foreach ($h in $requiredHelpers) { Copy-Item -Force (Join-Path $binMsy $h) (Join-Path $stage $h) }
Write-Host "Staging: $nDll DLLs + lib + share + CLI + GUI + helpers"

# 4) ZIP con entradas en forward slash (estandar zip).
Add-Type -AssemblyName System.IO.Compression | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
if (Test-Path -LiteralPath $Out) { Remove-Item -Force -LiteralPath $Out }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Out) | Out-Null
$zip = [System.IO.Compression.ZipFile]::Open($Out, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    $stageLen = $stage.Length
    Get-ChildItem -LiteralPath $stage -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($stageLen + 1).Replace('\', '/')
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $_.FullName, $rel, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally {
    $zip.Dispose()
}

# 5) Reabrir y verificar el ZIP: si falta cualquier pieza, exit 1.
$zip2 = [System.IO.Compression.ZipFile]::OpenRead($Out)
try {
    $names = @{}
    foreach ($e in $zip2.Entries) { $names[$e.FullName] = $true }
} finally {
    $zip2.Dispose()
}
$missing = @()
foreach ($d in $requiredDlls) { if (-not $names.ContainsKey($d)) { $missing += $d } }
foreach ($h in $requiredHelpers) { if (-not $names.ContainsKey($h)) { $missing += $h } }
foreach ($l in $requiredLoaders) { if (-not $names.ContainsKey("lib/gdk-pixbuf-2.0/2.10.0/loaders/$l")) { $missing += "lib/.../$l" } }
foreach ($must in @('tensorlang.exe', 'tensorlang-gui.exe', 'tensorlang-nuklear.exe', 'gui_tk/tensorlang_tk.py', 'requirements.txt')) {
    if (-not $names.ContainsKey($must)) { $missing += $must }
}
if (-not ($names.Keys | Where-Object { $_ -like 'share/*' })) { $missing += 'share/ (iconos)' }
if (-not ($names.Keys | Where-Object { $_ -like 'lib/*' })) { $missing += 'lib/ (loaders)' }

if ($missing.Count -gt 0) {
    Write-Host "EL ZIP ESTA INCOMPLETO, falta:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}

$sha = (Get-FileHash -LiteralPath $Out -Algorithm SHA256).Hash.ToLower()
$size = (Get-Item -LiteralPath $Out).Length
Write-Host "ZIP OK: $Out"
Write-Host "  entradas: $($names.Count)  bytes: $size  sha256: $sha"
exit 0
