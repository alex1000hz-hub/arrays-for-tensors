# Verificacion de instalacion real (gate de release de TensorLang).
#
# Nacido de 1.5.12/1.5.13: la GUI instalada desde la web no podia
# ejecutar nada y nadie lo vio hasta que el usuario lo pruebo. Este
# script automatiza esa prueba de punta a punta:
#   1. Instala el Setup en una carpeta temporal (modo test: sin
#      accesos ni registro).
#   2. Verifica contenido (CLI, GUI, helpers gspawn, uninstall, loaders,
#      iconos) y versiones contra Cargo.toml.
#   3. Lanza la GUI instalada SIN MSYS2 ni cargo en el PATH.
#   4. Compila un harness GLib al momento (replica el spawn de la GUI)
#      y lo corre dentro de la carpeta instalada con PATH limpio:
#        - con helpers  -> debe spawneal y dar "TensorLang <version>"
#        - sin helpers  -> debe FALLAR con "helper" (control negativo)
#   5. Desinstala (uninstall.exe --yes) y verifica que borre la carpeta.
#   6. Modos de interfaz (TENSORLANG_SETUP_GUI=cli|tkinter|nuklear):
#      instala cada modo en temporal y verifica que poda lo no elegido.
#
# Uso:
#   powershell -NoProfile -File scripts\check_install.ps1 `
#       [-Setup <exe>] [-MsyRoot E:\msys64-gtk]
[CmdletBinding()]
param(
    [string]$Setup,
    [string]$MsyRoot = 'E:\msys64-gtk'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
if (-not $version) { throw "No se pudo leer la version de Cargo.toml" }
if (-not $Setup) { $Setup = Join-Path $root "target\TensorLang-Setup-$version.exe" }
if (-not (Test-Path -LiteralPath $Setup)) { throw "No existe el Setup: $Setup" }

$binMsy = Join-Path $MsyRoot 'ucrt64\bin'
$gcc = Join-Path $binMsy 'gcc.exe'
$pkgconf = Join-Path $binMsy 'pkgconf.exe'

$script:Pass = 0
$script:Fail = 0
function Ok([string]$Name, [string]$Detail = '') {
    $script:Pass++
    if ($Detail) { Write-Host "PASS: $Name - $Detail" } else { Write-Host "PASS: $Name" }
}
function Bad([string]$Name, [string]$Detail = '') {
    $script:Fail++
    if ($Detail) { Write-Host "FAIL: $Name - $Detail" -ForegroundColor Red } else { Write-Host "FAIL: $Name" -ForegroundColor Red }
}
function Summary() {
    Write-Host ''
    Write-Host "--- Resumen check_install ---"
    Write-Host "PASS: $script:Pass  FAIL: $script:Fail"
    if ($script:Fail -gt 0) { Write-Host 'Resultado: FAIL'; exit 1 }
    Write-Host 'Resultado: PASS'; exit 0
}

Write-Host "=== check_install: TensorLang $version ==="
Write-Host "Setup: $Setup"

# ---------------------------------------------------------------
# 1) Instalacion en carpeta temporal (TENSORLANG_SETUP_DIR = modo
#    test: instala ahi y no crea accesos ni registro ni mensajes).
# ---------------------------------------------------------------
$install = Join-Path ([IO.Path]::GetTempPath()) ("tl_check_install_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
$env:TENSORLANG_SETUP_DIR = $install
try {
    $p = Start-Process -FilePath $Setup -PassThru
    if (-not $p.WaitForExit(180000)) { $p.Kill(); throw "El Setup no termino en 180 s" }
    if ($p.ExitCode -ne 0) { throw "El Setup salio con codigo $($p.ExitCode)" }
} finally {
    $env:TENSORLANG_SETUP_DIR = $null
}
if (-not (Test-Path -LiteralPath $install)) { Bad 'Instalacion en carpeta temporal' "no se creo $install"; Summary }

# ---------------------------------------------------------------
# 2) Contenido y versiones.
# ---------------------------------------------------------------
$required = @(
    'tensorlang.exe', 'tensorlang-gui.exe', 'uninstall.exe',
    'gspawn-win64-helper.exe', 'gspawn-win64-helper-console.exe',
    'requirements.txt',
    'lib\gdk-pixbuf-2.0\2.10.0\loaders\libpixbufloader-png.dll',
    'lib\gdk-pixbuf-2.0\2.10.0\loaders\pixbufloader_svg.dll'
)
$missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $install $_)) })
if ($missing.Count -gt 0) { Bad 'Contenido requerido del paquete' ($missing -join ', ') }
else { Ok 'Contenido requerido del paquete' ($required.Count.ToString() + ' piezas') }

$dllCount = (Get-ChildItem -LiteralPath $install -Filter '*.dll' -File -ErrorAction SilentlyContinue).Count
if ($dllCount -ge 61) { Ok 'DLLs del runtime GTK' "$dllCount DLLs" } else { Bad 'DLLs del runtime GTK' "$dllCount (se esperaban >= 61)" }

$iconCount = (Get-ChildItem -LiteralPath (Join-Path $install 'share') -Recurse -File -ErrorAction SilentlyContinue).Count
if ($iconCount -gt 0) { Ok 'share\ (iconos del tema)' "$iconCount archivos" } else { Bad 'share\ (iconos del tema)' 'vacio o ausente' }

$cliVer = (& (Join-Path $install 'tensorlang.exe') --version 2>&1 | Out-String).Trim()
if ($cliVer -eq "TensorLang $version") { Ok 'CLI instalada --version' $cliVer } else { Bad 'CLI instalada --version' "obtuvo '$cliVer'" }

# La GUI busca sus DLLs junto al exe (orden de busqueda de Windows),
# asi que corre con PATH limpio sin MSYS2.
$oldPath = $env:PATH
$env:PATH = "C:\Windows\System32;C:\Windows"
$guiVer = (& (Join-Path $install 'tensorlang-gui.exe') --version 2>&1 | Out-String).Trim()
$env:PATH = $oldPath
if ($guiVer -like "TensorLang GUI $version*") { Ok 'GUI instalada --version (PATH sin MSYS2)' $guiVer } else { Bad 'GUI instalada --version (PATH sin MSYS2)' "obtuvo '$guiVer'" }

# ---------------------------------------------------------------
# 3) GUI instalada: lanza viva con PATH sin MSYS2 ni cargo.
# ---------------------------------------------------------------
$env:PATH = "C:\Windows\System32;C:\Windows;$env:USERPROFILE\.cargo\bin"
$guiProc = $null
try {
    $guiProc = Start-Process -FilePath (Join-Path $install 'tensorlang-gui.exe') -PassThru
    Start-Sleep -Seconds 6
    $guiProc.Refresh()
    if ($guiProc.HasExited) {
        Bad 'GUI instalada lanza (PATH sin MSYS2)' "salio antes de tiempo (exit $($guiProc.ExitCode))"
    } else {
        Ok 'GUI instalada lanza (PATH sin MSYS2)' "PID $($guiProc.Id)"
    }
} catch {
    Bad 'GUI instalada lanza (PATH sin MSYS2)' $_.Exception.Message
} finally {
    if ($guiProc -and -not $guiProc.HasExited) {
        $guiProc.CloseMainWindow() | Out-Null
        if (-not $guiProc.WaitForExit(10000)) { $guiProc.Kill(); $guiProc.WaitForExit(5000) | Out-Null }
    }
    if ($guiProc) { try { $guiProc.Dispose() } catch { } }
    $env:PATH = $oldPath
}

# ---------------------------------------------------------------
# 4) Harness de spawn (replica GSubprocess de la GUI) compilado al
#    momento y corrido DENTRO de la carpeta instalada con PATH limpio.
# ---------------------------------------------------------------
if (-not (Test-Path $gcc) -or -not (Test-Path $pkgconf)) {
    Bad 'Harness GLib' "falta gcc/pkg-config en $binMsy"
    Summary
}

$harnessSrc = Join-Path $install 'check_spawn.c'
$harnessExe = Join-Path $install 'check_spawn.exe'
@'
/* Harness: replica el spawn de tensorlang-gui.exe (GSubprocess) para
 * verificar en la carpeta instalada, sin MSYS2 en el PATH. */
#include <gio/gio.h>
#include <glib/gstdio.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    char *dir, *cli;
    const char *av[3];
    GError *err = NULL;
    GSubprocessLauncher *launcher;
    GSubprocess *proc;
    gchar *out = NULL, *errs = NULL;
    int code;

    (void)argc;
    dir = g_path_get_dirname(argv[0]);
    cli = g_build_filename(dir, "tensorlang.exe", NULL);
    if (!g_file_test(cli, G_FILE_TEST_IS_EXECUTABLE)) {
        printf("RESOLVE FALLO: %s\n", cli);
        return 2;
    }
    printf("resolve -> %s\n", cli);

    av[0] = cli;
    av[1] = "--version";
    av[2] = NULL;
    launcher = g_subprocess_launcher_new(
        (GSubprocessFlags)(G_SUBPROCESS_FLAGS_STDIN_PIPE |
                           G_SUBPROCESS_FLAGS_STDOUT_PIPE |
                           G_SUBPROCESS_FLAGS_STDERR_PIPE |
                           G_SUBPROCESS_FLAGS_SEARCH_PATH_FROM_ENVP));
    proc = g_subprocess_launcher_spawnv(launcher, (const char * const *)av, &err);
    g_object_unref(launcher);
    if (proc == NULL) {
        printf("SPAWN FALLO: %s\n", err != NULL ? err->message : "?");
        return 1;
    }
    if (!g_subprocess_communicate_utf8(proc, NULL, NULL, &out, &errs, &err)) {
        printf("COMMUNICATE FALLO: %s\n", err != NULL ? err->message : "?");
        return 1;
    }
    code = g_subprocess_get_if_exited(proc)
               ? g_subprocess_get_exit_status(proc)
               : -1;
    printf("communicate=1 out=%s err=%s exit=%d\n",
           out != NULL ? out : "", errs != NULL ? errs : "", code);
    g_free(out);
    g_free(errs);
    g_object_unref(proc);
    g_free(cli);
    g_free(dir);
    return 0;
}
'@ | Set-Content -LiteralPath $harnessSrc -Encoding UTF8

$env:PATH = "$binMsy;$env:PATH"
$cflags = ((& $pkgconf --cflags gio-2.0) -split '\s+') | Where-Object { $_ }
$libs = ((& $pkgconf --libs gio-2.0) -split '\s+') | Where-Object { $_ }
& $gcc -O2 -Wall -Wextra -std=c11 -o $harnessExe $harnessSrc @cflags @libs
if ($LASTEXITCODE -ne 0) { $env:PATH = $oldPath; Bad 'Harness GLib compila' "gcc exit $LASTEXITCODE"; Summary }
Ok 'Harness GLib compila' $harnessExe

function Invoke-Harness {
    # PATH sin MSYS2: las DLLs salen de la propia carpeta (orden de
    # busqueda del exe) y los helpers tienen que estar ahi.
    $saved = $env:PATH
    $env:PATH = "C:\Windows\System32;C:\Windows"
    try {
        $out = & $harnessExe 2>&1 | Out-String
        return @{ Code = $LASTEXITCODE; Out = $out.Trim() }
    } finally {
        $env:PATH = $saved
    }
}

# 4a) Con helpers (el caso bueno): debe spawneal el CLI bundled.
$r = Invoke-Harness
if ($r.Code -eq 0 -and $r.Out -like "*TensorLang $version*") {
    Ok 'Spawn con helpers (PATH sin MSYS2)' ($r.Out -replace "`r?`n", ' | ')
} else {
    Bad 'Spawn con helpers (PATH sin MSYS2)' "exit $($r.Code): $($r.Out -replace "`r?`n", ' | ')"
}

# 4b) Control negativo: sin helpers debe fallar con "helper" (asi era
#     el bug de 1.5.13: reproducirlo garantiza que el test detecta la
#     regresion).
$helpers = @('gspawn-win64-helper.exe', 'gspawn-win64-helper-console.exe')
foreach ($h in $helpers) { Rename-Item -LiteralPath (Join-Path $install $h) -NewName "$h.bak" }
try {
    $r2 = Invoke-Harness
    if ($r2.Code -ne 0 -and $r2.Out -like '*helper*') {
        Ok 'Control negativo sin helpers' ($r2.Out -replace "`r?`n", ' | ')
    } else {
        Bad 'Control negativo sin helpers' "exit $($r2.Code): $($r2.Out -replace "`r?`n", ' | ')"
    }
} finally {
    foreach ($h in $helpers) { Rename-Item -LiteralPath (Join-Path $install "$h.bak") -NewName $h }
}

# Saneamiento: el harness vive en la carpeta que vamos a borrar.
Remove-Item -LiteralPath $harnessSrc, $harnessExe -Force -ErrorAction SilentlyContinue

# ---------------------------------------------------------------
# 5) Desinstalador: --yes (sin dialogo) y la carpeta debe desaparecer.
#    (rd es diferido ~2 s por el ping de uninstall_stub.c).
# ---------------------------------------------------------------
Set-Location $root
$unins = Join-Path $install 'uninstall.exe'
if (-not (Test-Path -LiteralPath $unins)) {
    Bad 'Desinstalador presente' "no existe $unins"
} else {
    $up = Start-Process -FilePath $unins -ArgumentList '--yes' -PassThru
    if (-not $up.WaitForExit(30000)) { $up.Kill(); Bad 'Desinstalador corre' 'no termino en 30 s' }
    elseif ($up.ExitCode -ne 0) { Bad 'Desinstalador corre' "exit $($up.ExitCode)" }
    else { Ok 'Desinstalador corre' 'exit 0' }

    $gone = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        if (-not (Test-Path -LiteralPath $install)) { $gone = $true; break }
    }
    if ($gone) { Ok 'Desinstalador borra la carpeta' $install }
    else { Bad 'Desinstalador borra la carpeta' "sigue existiendo $install" }
}

# ---------------------------------------------------------------
# 6) Modos de interfaz (TENSORLANG_SETUP_GUI): el Setup ofrece
#    Default GTK / Nuklear / tkinter / Solo CLI. El default ya se
#    verifico arriba; aca cada modo alternativo instala en temporal
#    y tiene que podar lo no elegido (sin GUI ajena ni runtime GTK).
# ---------------------------------------------------------------
function Invoke-SetupMode([string]$Mode) {
    $dest = Join-Path ([IO.Path]::GetTempPath()) ("tl_check_mode_" + $Mode + "_" + [guid]::NewGuid().ToString('N').Substring(0, 8))
    $env:TENSORLANG_SETUP_DIR = $dest
    $env:TENSORLANG_SETUP_GUI = $Mode
    try {
        $p = Start-Process -FilePath $Setup -PassThru
        if (-not $p.WaitForExit(180000)) { $p.Kill(); throw "timeout en modo $Mode" }
        if ($p.ExitCode -ne 0) { throw "Setup modo $Mode salio con $($p.ExitCode)" }
    } finally {
        $env:TENSORLANG_SETUP_DIR = $null
        $env:TENSORLANG_SETUP_GUI = $null
    }
    return $dest
}

$modeDirs = @()
try {
    $cliDir = Invoke-SetupMode 'cli'
    $modeDirs += $cliDir
    $cliOk = (Test-Path (Join-Path $cliDir 'tensorlang.exe')) -and
             -not (Test-Path (Join-Path $cliDir 'tensorlang-gui.exe')) -and
             -not (Test-Path (Join-Path $cliDir 'tensorlang-nuklear.exe')) -and
             -not (Test-Path (Join-Path $cliDir 'gui_tk')) -and
             -not (Test-Path (Join-Path $cliDir 'lib')) -and
             ((Get-ChildItem -LiteralPath $cliDir -Filter '*.dll' -File -ErrorAction SilentlyContinue).Count -eq 0)
    if ($cliOk) { Ok 'Modo CLI: instala sin GUI ni runtime GTK' $cliDir } else { Bad 'Modo CLI: instala sin GUI ni runtime GTK' $cliDir }
    $env:PATH = "C:\Windows\System32;C:\Windows"
    $cliModeVer = (& (Join-Path $cliDir 'tensorlang.exe') --version 2>&1 | Out-String).Trim()
    $env:PATH = $oldPath
    if ($cliModeVer -eq "TensorLang $version") { Ok 'Modo CLI: tensorlang.exe anda solo' $cliModeVer } else { Bad 'Modo CLI: tensorlang.exe anda solo' "'$cliModeVer'" }

    $nkDir = Invoke-SetupMode 'nuklear'
    $modeDirs += $nkDir
    $nkExe = Join-Path $nkDir 'tensorlang-nuklear.exe'
    $env:PATH = "C:\Windows\System32;C:\Windows"
    $nkVer = (& $nkExe --version 2>&1 | Out-String).Trim()
    $env:PATH = $oldPath
    if ((Test-Path $nkExe) -and -not (Test-Path (Join-Path $nkDir 'tensorlang-gui.exe')) -and $nkVer -like "TensorLang GUI $version*") {
        Ok 'Modo Nuklear: exe presente y --version' $nkVer
    } else { Bad 'Modo Nuklear: exe presente y --version' "'$nkVer'" }
    if (Select-String -LiteralPath $nkExe -Pattern 'Configuraciones' -List -ErrorAction SilentlyContinue) {
        Ok 'Modo Nuklear: Configuraciones en el exe'
    } else { Bad 'Modo Nuklear: Configuraciones en el exe' }

    $pyw = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if (-not $pyw) { $pyw = Get-Command python.exe -ErrorAction SilentlyContinue }
    if ($pyw) {
        $tkDir = Invoke-SetupMode 'tkinter'
        $modeDirs += $tkDir
        if ((Test-Path (Join-Path $tkDir 'gui_tk\tensorlang_tk.py')) -and -not (Test-Path (Join-Path $tkDir 'tensorlang-gui.exe'))) {
            Ok 'Modo tkinter: script presente, sin GUI GTK' $tkDir
        } else { Bad 'Modo tkinter: script presente, sin GUI GTK' $tkDir }
        if (Select-String -LiteralPath (Join-Path $tkDir 'gui_tk\tensorlang_tk.py') -Pattern 'Configuraciones' -List -ErrorAction SilentlyContinue) {
            Ok 'Modo tkinter: Configuraciones en el script'
        } else { Bad 'Modo tkinter: Configuraciones en el script' }
    } else {
        Ok 'Modo tkinter' 'salteado: sin Python en esta maquina'
    }

    if ($pyw) {
        $allDir = Invoke-SetupMode 'all'
        $modeDirs += $allDir
        $allOk = (Test-Path (Join-Path $allDir 'tensorlang.exe')) -and
                 (Test-Path (Join-Path $allDir 'tensorlang-gui.exe')) -and
                 (Test-Path (Join-Path $allDir 'tensorlang-nuklear.exe')) -and
                 (Test-Path (Join-Path $allDir 'gui_tk\tensorlang_tk.py')) -and
                 ((Get-ChildItem -LiteralPath $allDir -Filter '*.dll' -File -ErrorAction SilentlyContinue).Count -ge 61)
        if ($allOk) { Ok 'Modo Install-all: todo presente con runtime' $allDir } else { Bad 'Modo Install-all: todo presente con runtime' $allDir }
    }
} catch {
    Bad 'Modos de interfaz (Setup)' $_.Exception.Message
} finally {
    foreach ($d in $modeDirs) { Remove-Item -Recurse -Force -LiteralPath $d -ErrorAction SilentlyContinue }
}

Summary
