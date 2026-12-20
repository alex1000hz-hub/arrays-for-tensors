# Smoke test de la GUI GTK4 de TensorLang.
# Uso: .\smoke.ps1 [-MsyRoot E:\msys64-gtk]
# Compila, abre la GUI con un ejemplo, verifica ventana/titulo y cierre limpio.
[CmdletBinding()]
param([string]$MsyRoot = 'E:\msys64-gtk')

$ErrorActionPreference = 'Stop'

# Contadores de chequeos (los WARN no cuentan como FAIL).
$script:PassCount = 0
$script:FailCount = 0
$script:WarnCount = 0

function Write-CheckPass {
    param([string]$Name, [string]$Detail = '')
    $script:PassCount += 1
    if ($Detail) { Write-Host "PASS: $Name - $Detail" } else { Write-Host "PASS: $Name" }
}

function Write-CheckFail {
    param([string]$Name, [string]$Detail = '')
    $script:FailCount += 1
    if ($Detail) { Write-Host "FAIL: $Name - $Detail" } else { Write-Host "FAIL: $Name" }
}

function Write-CheckWarn {
    param([string]$Name, [string]$Detail = '')
    $script:WarnCount += 1
    if ($Detail) { Write-Host "WARN: $Name - $Detail" } else { Write-Host "WARN: $Name" }
}

function Show-Summary {
    Write-Host ''
    Write-Host '--- Resumen ---'
    Write-Host "PASS: $script:PassCount  FAIL: $script:FailCount  WARN: $script:WarnCount"
    if ($script:FailCount -gt 0) {
        Write-Host 'Resultado: FAIL'
    } else {
        Write-Host 'Resultado: PASS'
    }
}

# Busca texto literal en un archivo; si no existe, devuelve $false.
function Test-ContainsText {
    param([string]$Path, [string]$Text)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        return [bool](Select-String -LiteralPath $Path -Pattern $Text -SimpleMatch -Quiet)
    } catch {
        return $false
    }
}

Write-Host '=== Smoke test TensorLang GUI ==='

# Rutas locales: .\build.ps1, el exe y ..\examples\tensores.tlang.
$buildScript = Join-Path $PSScriptRoot 'build.ps1'
$exePath = Join-Path $PSScriptRoot 'tensorlang-gui.exe'
$mainCPath = Join-Path $PSScriptRoot 'main.c'
$copyCodePath = Join-Path $PSScriptRoot 'copy_code.c'
$exampleArg = '..\examples\tensores.tlang'
$examplePath = Join-Path $PSScriptRoot $exampleArg

# 1) Compilar con .\build.ps1; si falla, FAIL y salir 1 (no usar un exe viejo).
$buildOk = $true
$buildExitCode = $null
$buildError = ''
try {
    & $buildScript -MsyRoot $MsyRoot
    $buildExitCode = $LASTEXITCODE
} catch {
    $buildOk = $false
    $buildError = $_.Exception.Message
}
if ($buildOk -and $null -ne $buildExitCode -and $buildExitCode -ne 0) {
    $buildOk = $false
    $buildError = "build.ps1 termino con codigo $buildExitCode"
}
if ($buildOk -and -not (Test-Path -LiteralPath $exePath)) {
    $buildOk = $false
    $buildError = "build.ps1 no genero $exePath"
}
if ($buildOk) {
    Write-CheckPass 'Compilacion con .\build.ps1' $exePath
} else {
    $detail = $buildError
    if (-not $detail) { $detail = "exit code $buildExitCode" }
    Write-CheckFail 'Compilacion con .\build.ps1' $detail
    Show-Summary
    exit 1
}

# 2) Entorno para lanzar: bin de GTK y de cargo al frente del PATH, mas XDG_*.
$binDir = Join-Path $MsyRoot 'ucrt64\bin'
$cargoBinDir = Join-Path $env:USERPROFILE '.cargo\bin'
$shareDir = Join-Path $MsyRoot 'ucrt64\share'
$cacheDir = Join-Path $PSScriptRoot '.cache'

$envOk = $true
$envError = ''
try {
    $env:PATH = "$binDir;$cargoBinDir;$env:PATH"
    $env:XDG_DATA_DIRS = $shareDir
    New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
    $env:XDG_CACHE_HOME = $cacheDir
    if (-not (Test-Path -LiteralPath $cacheDir)) { throw "no se pudo crear $cacheDir" }
} catch {
    $envOk = $false
    $envError = $_.Exception.Message
}
if ($envOk) {
    Write-CheckPass 'Entorno de lanzamiento PATH/XDG_DATA_DIRS/XDG_CACHE_HOME' "cache=$cacheDir"
} else {
    Write-CheckFail 'Entorno de lanzamiento PATH/XDG_DATA_DIRS/XDG_CACHE_HOME' $envError
    Show-Summary
    exit 1
}

# 3) Chequeos estaticos baratos (WARN sin abortar: pueden estar en curso en paralelo).
$copyCodeFoundIn = @()
if (Test-ContainsText $copyCodePath 'Copy code') { $copyCodeFoundIn += 'copy_code.c' }
if (Test-ContainsText $mainCPath 'Copy code') { $copyCodeFoundIn += 'main.c' }
if ($copyCodeFoundIn.Count -gt 0) {
    Write-CheckPass "Estatico: texto 'Copy code' presente" ("en " + ($copyCodeFoundIn -join ', '))
} else {
    Write-CheckWarn "Estatico: texto 'Copy code' no encontrado en copy_code.c ni main.c" 'puede estar en curso en paralelo; no aborta'
}
if (Test-ContainsText $copyCodePath 'gdk_clipboard_set_text') {
    Write-CheckPass "Estatico: 'gdk_clipboard_set_text' presente" 'en copy_code.c'
} else {
    Write-CheckWarn "Estatico: 'gdk_clipboard_set_text' no encontrado en copy_code.c" 'puede estar en curso en paralelo; no aborta'
}

# P/Invoke user32 para buscar la ventana por PID y cerrarla con WM_CLOSE.
$win32Code = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class SmokeWin32
{
    private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

    [DllImport("user32.dll")]
    private static extern int GetWindowTextLength(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

    [DllImport("user32.dll")]
    public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);

    public static IntPtr FindVisibleWindowByPid(uint pid, out string title)
    {
        IntPtr foundHwnd = IntPtr.Zero;
        string foundTitle = null;
        EnumWindowsProc callback = delegate(IntPtr hWnd, IntPtr lParam)
        {
            uint windowPid;
            GetWindowThreadProcessId(hWnd, out windowPid);
            if (windowPid != pid) { return true; }
            if (!IsWindowVisible(hWnd)) { return true; }
            int length = GetWindowTextLength(hWnd);
            if (length <= 0) { return true; }
            StringBuilder sb = new StringBuilder(length + 1);
            GetWindowText(hWnd, sb, sb.Capacity);
            string text = sb.ToString();
            if (foundHwnd == IntPtr.Zero)
            {
                foundHwnd = hWnd;
                foundTitle = text;
            }
            if (text.IndexOf("TensorLang", StringComparison.Ordinal) >= 0)
            {
                foundHwnd = hWnd;
                foundTitle = text;
                return false;
            }
            return true;
        };
        EnumWindows(callback, IntPtr.Zero);
        title = foundTitle;
        return foundHwnd;
    }
}
'@
$win32Ok = $false
try {
    if ($null -eq ('SmokeWin32' -as [type])) {
        Add-Type -TypeDefinition $win32Code
    }
    $win32Ok = $true
} catch {
    Write-CheckFail 'P/Invoke user32 (EnumWindows, IsWindowVisible, GetWindowText, PostMessage)' $_.Exception.Message
}

# 4) y 5) Lanzar con ..\examples\tensores.tlang, buscar la ventana y cerrar con WM_CLOSE.
$proc = $null
$hwnd = [IntPtr]::Zero
$windowTitle = ''
$windowFound = $false
$launchOk = $false

try {
    # Lanzamiento: el proceso debe seguir vivo tras 6 segundos.
    if (-not (Test-Path -LiteralPath $exePath)) {
        Write-CheckFail 'Lanzamiento de tensorlang-gui.exe (vivo tras 6 s)' "no existe $exePath"
    } elseif (-not (Test-Path -LiteralPath $examplePath)) {
        Write-CheckFail 'Lanzamiento de tensorlang-gui.exe (vivo tras 6 s)' "no existe $examplePath"
    } else {
        $launchError = ''
        try {
            $proc = Start-Process -FilePath $exePath -ArgumentList $exampleArg -WorkingDirectory $PSScriptRoot -PassThru
            Write-Host "INFO: lanzado '$exampleArg' (PID $($proc.Id))"
        } catch {
            $launchError = $_.Exception.Message
        }
        if ($null -eq $proc) {
            Write-CheckFail 'Lanzamiento de tensorlang-gui.exe (vivo tras 6 s)' $launchError
        } else {
            Start-Sleep -Seconds 6
            try { $proc.Refresh() } catch { }
            if ($proc.HasExited) {
                $earlyCode = $null
                try { $earlyCode = $proc.ExitCode } catch { }
                Write-CheckFail 'Lanzamiento de tensorlang-gui.exe (vivo tras 6 s)' "termino antes de tiempo (exit code $earlyCode)"
            } else {
                $launchOk = $true
                Write-CheckPass 'Lanzamiento de tensorlang-gui.exe (vivo tras 6 s)' "PID $($proc.Id)"
            }
        }
    }

    # Ventana visible por PID (EnumWindows) y titulo que contiene TensorLang.
    if (-not $launchOk) {
        Write-CheckFail 'Ventana visible por PID (EnumWindows)' 'sin proceso vivo para buscar la ventana'
        Write-CheckFail 'Titulo de ventana contiene TensorLang' 'sin ventana para verificar'
    } else {
        if (-not $win32Ok) {
            Write-CheckFail 'Ventana visible por PID (EnumWindows)' 'P/Invoke de user32 no cargado'
        } else {
            try {
                $windowTitle = ''
                # El arranque GTK puede tardar en mapear la ventana: polling hasta 30 s.
                $deadline = (Get-Date).AddSeconds(30)
                while ((Get-Date) -lt $deadline) {
                    $hwnd = [SmokeWin32]::FindVisibleWindowByPid([uint32]$proc.Id, [ref]$windowTitle)
                    if ($hwnd -ne [IntPtr]::Zero) { break }
                    if ($proc.HasExited) { break }
                    Start-Sleep -Seconds 1
                }
                if ($hwnd -ne [IntPtr]::Zero) {
                    $windowFound = $true
                    Write-CheckPass 'Ventana visible por PID (EnumWindows)' "titulo '$windowTitle'"
                } else {
                    Write-CheckFail 'Ventana visible por PID (EnumWindows)' "EnumWindows no encontro ventana visible para PID $($proc.Id)"
                }
            } catch {
                Write-CheckFail 'Ventana visible por PID (EnumWindows)' $_.Exception.Message
            }
        }
        if ($windowFound -and $windowTitle -like '*TensorLang*') {
            Write-CheckPass 'Titulo de ventana contiene TensorLang' "'$windowTitle'"
        } else {
            Write-CheckFail 'Titulo de ventana contiene TensorLang' "titulo '$windowTitle'"
        }
    }

    # Cierre: WM_CLOSE (0x0010), salida en hasta 15 s y exit code 0.
    if (-not $windowFound) {
        Write-CheckFail 'Cierre con WM_CLOSE en <= 15 s' 'sin ventana para enviar WM_CLOSE'
        Write-CheckFail 'Exit code 0 al cerrar' 'sin salida limpia tras WM_CLOSE'
    } else {
        $posted = $false
        $closeError = ''
        try {
            $posted = [SmokeWin32]::PostMessage($hwnd, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)
        } catch {
            $closeError = $_.Exception.Message
        }
        $exited = $false
        try {
            $exited = $proc.WaitForExit(15000)
        } catch {
            $closeError = $_.Exception.Message
        }
        if ($exited) {
            Write-CheckPass 'Cierre con WM_CLOSE en <= 15 s' 'la GUI salio tras WM_CLOSE'
            $exitCode = $null
            try { $exitCode = $proc.ExitCode } catch { }
            if ($exitCode -eq 0) {
                Write-CheckPass 'Exit code 0 al cerrar' 'exit code 0'
            } else {
                Write-CheckFail 'Exit code 0 al cerrar' "exit code $exitCode (esperado 0)"
            }
        } else {
            $reason = 'no salio en 15 s tras WM_CLOSE; el finally terminara el proceso'
            if ($closeError) {
                $reason = $closeError
            } elseif (-not $posted) {
                $reason = 'PostMessage(WM_CLOSE) devolvio false y la GUI no salio en 15 s; el finally terminara el proceso'
            }
            Write-CheckFail 'Cierre con WM_CLOSE en <= 15 s' $reason
            Write-CheckFail 'Exit code 0 al cerrar' "sin salida limpia ($reason)"
        }
    }
} catch {
    # Red de seguridad: el finally igual limpia el proceso si quedo vivo.
    Write-CheckFail 'Error inesperado durante el smoke' $_.Exception.Message
} finally {
    # Limpieza siempre: si quedo vivo (p. ej. timeout tras WM_CLOSE), matarlo.
    if ($null -ne $proc) {
        $stillAlive = $false
        try {
            $proc.Refresh()
            $stillAlive = -not $proc.HasExited
        } catch { }
        if ($stillAlive) {
            try {
                $proc.Kill()
                $proc.WaitForExit(5000) | Out-Null
                Write-Host 'INFO: el proceso seguia vivo al finalizar; terminado forzosamente.'
            } catch {
                Write-Host "WARN: no se pudo terminar el proceso $($proc.Id): $($_.Exception.Message)"
            }
        }
        try { $proc.Dispose() } catch { }
    }
}

# Resumen final: exit 0 solo si no hubo FAIL (los WARN estaticos no abortan).
Show-Summary
if ($script:FailCount -gt 0) { exit 1 } else { exit 0 }
