/*
 * Instalador mínimo de TensorLang para Windows (sin Inno Setup).
 *
 * El ZIP de la distribución va embebido en el propio .exe (payload.o,
 * generado con `ld -b binary` desde build_setup.ps1). Al ejecutarse:
 *   1. Vuelca el ZIP a un temporal y lo extrae con Expand-Archive.
 *   2. Copia el contenido a %LOCALAPPDATA%\TensorLang.
 *   3. Crea accesos directos en Escritorio y menú Inicio.
 * Compilar ver build_setup.ps1. Variable TENSORLANG_SETUP_DIR: si está
 * definida, instala ahí y no crea accesos ni muestra mensajes (para
 * pruebas automáticas).
 */
#include <windows.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const unsigned char _binary_payload_zip_start[];
extern const unsigned char _binary_payload_zip_end[];
extern const unsigned char _binary_uninstall_exe_start[];
extern const unsigned char _binary_uninstall_exe_end[];

/* La escribe build_setup.ps1 en el dir de build (version.h); sin ella
   (compilacion manual) queda "dev". */
#ifdef __has_include
#if __has_include("version.h")
#include "version.h"
#endif
#endif
#ifndef TENSORLANG_VERSION
#define TENSORLANG_VERSION "dev"
#endif

static int g_test_mode = 0;

static void show_error(const char *message)
{
    if (!g_test_mode)
        MessageBoxA(NULL, message, "TensorLang - Instalador",
                    MB_OK | MB_ICONERROR);
}

static int create_shortcut(const char *lnk_path, const char *target,
                           const char *workdir)
{
    IShellLinkW *link = NULL;
    IPersistFile *persist = NULL;
    WCHAR wtarget[1024];
    WCHAR wwork[1024];
    WCHAR wlnk[1024];
    HRESULT hr;

    MultiByteToWideChar(CP_ACP, 0, target, -1, wtarget, 1024);
    MultiByteToWideChar(CP_ACP, 0, workdir, -1, wwork, 1024);
    MultiByteToWideChar(CP_ACP, 0, lnk_path, -1, wlnk, 1024);

    hr = CoCreateInstance(&CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER,
                          &IID_IShellLinkW, (void **)&link);
    if (FAILED(hr) || link == NULL)
        return 0;
    link->lpVtbl->SetPath(link, wtarget);
    link->lpVtbl->SetWorkingDirectory(link, wwork);
    if (SUCCEEDED(link->lpVtbl->QueryInterface(link, &IID_IPersistFile,
                                               (void **)&persist)) &&
        persist != NULL)
    {
        persist->lpVtbl->Save(persist, wlnk, TRUE);
        persist->lpVtbl->Release(persist);
    }
    link->lpVtbl->Release(link);
    return 1;
}

static int run_quiet(const char *command)
{
    return system(command);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
                   LPSTR lpCmdLine, int nCmdShow)
{
    char dest[MAX_PATH];
    char temp_dir[MAX_PATH];
    char zip_path[MAX_PATH];
    char extract_dir[MAX_PATH];
    char command[4096];
    const char *override_dir = getenv("TENSORLANG_SETUP_DIR");
    DWORD written = 0;
    FILE *zip_file = NULL;
    size_t payload_size;

    (void)hInstance;
    (void)hPrevInstance;
    (void)lpCmdLine;
    (void)nCmdShow;

    g_test_mode = override_dir != NULL;

    if (override_dir != NULL)
    {
        lstrcpynA(dest, override_dir, MAX_PATH);
    }
    else if (FAILED(SHGetFolderPathA(NULL, CSIDL_LOCAL_APPDATA, NULL, 0,
                                     dest)) ||
             lstrlenA(dest) == 0)
    {
        lstrcpyA(dest, "C:\\TensorLang");
    }
    else
    {
        lstrcatA(dest, "\\TensorLang");
    }
    CreateDirectoryA(dest, NULL);

    payload_size = (size_t)(_binary_payload_zip_end - _binary_payload_zip_start);
    if (GetTempPathA(MAX_PATH, temp_dir) == 0)
    {
        show_error("No se pudo obtener la carpeta temporal.");
        return 1;
    }
    lstrcpyA(zip_path, temp_dir);
    lstrcatA(zip_path, "tensorlang_setup.zip");
    zip_file = fopen(zip_path, "wb");
    if (zip_file == NULL)
    {
        show_error("No se pudo escribir el paquete temporal.");
        return 1;
    }
    written = (DWORD)fwrite(_binary_payload_zip_start, 1, payload_size,
                            zip_file);
    fclose(zip_file);
    if (written != payload_size)
    {
        show_error("No se pudo escribir el paquete temporal.");
        DeleteFileA(zip_path);
        return 1;
    }

    lstrcpyA(extract_dir, temp_dir);
    lstrcatA(extract_dir, "tensorlang_extract");
    CreateDirectoryA(extract_dir, NULL);

    _snprintf(command, sizeof(command) - 1,
              "powershell -NoProfile -ExecutionPolicy Bypass -Command "
              "\"Expand-Archive -LiteralPath '%s' -DestinationPath '%s' -Force\"",
              zip_path, extract_dir);
    if (run_quiet(command) != 0)
    {
        show_error("No se pudo descomprimir el paquete.");
        DeleteFileA(zip_path);
        return 1;
    }

    _snprintf(command, sizeof(command) - 1, "xcopy \"%s\\*\" \"%s\\\" /E /I /Y >nul",
              extract_dir, dest);
    if (run_quiet(command) != 0)
    {
        show_error("No se pudo copiar TensorLang a su carpeta.");
        DeleteFileA(zip_path);
        return 1;
    }

    if (!g_test_mode)
    {
        char target[MAX_PATH];
        char lnk[MAX_PATH];

        CoInitialize(NULL);
        lstrcpyA(target, dest);
        lstrcatA(target, "\\tensorlang-gui.exe");

        /* Acceso "TensorLang" (el nombre viejo "TensorLang GUI" se
           elimina para que actualizar no deje dos accesos). */
        if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_DESKTOPDIRECTORY, NULL, 0,
                                       lnk)))
        {
            lstrcatA(lnk, "\\TensorLang.lnk");
            create_shortcut(lnk, target, dest);
            lstrcatA(lnk, "\\TensorLang GUI.lnk"); /* legacy */
            DeleteFileA(lnk);
        }
        if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_STARTMENU, NULL, 0, lnk)))
        {
            lstrcatA(lnk, "\\Programs\\TensorLang.lnk");
            create_shortcut(lnk, target, dest);
            lstrcatA(lnk, "\\Programs\\TensorLang GUI.lnk"); /* legacy */
            DeleteFileA(lnk);
        }
        CoUninitialize();
    }

    /* Desinstalador: se escribe junto al resto del contenido. */
    {
        char unins_path[MAX_PATH];
        FILE *unins_file;
        size_t unins_size;

        lstrcpyA(unins_path, dest);
        lstrcatA(unins_path, "\\uninstall.exe");
        unins_file = fopen(unins_path, "wb");
        if (unins_file != NULL)
        {
            unins_size = (size_t)(_binary_uninstall_exe_end -
                                  _binary_uninstall_exe_start);
            if (fwrite(_binary_uninstall_exe_start, 1, unins_size,
                       unins_file) != unins_size)
            {
                /* sin desinstalador no se aborta la instalacion */
            }
            fclose(unins_file);
        }
    }

    /* Entrada en "Aplicaciones instaladas" (HKCU, sin admin). El
       desinstalador solo la borra si el UninstallString apunta a esta
       misma carpeta. */
    if (!g_test_mode)
    {
        HKEY key;
        char uninstall_string[MAX_PATH + 32];
        char icon_path[MAX_PATH];
        DWORD one = 1;

        _snprintf(uninstall_string, sizeof(uninstall_string) - 1,
                  "\"%s\\uninstall.exe\"", dest);
        lstrcpyA(icon_path, dest);
        lstrcatA(icon_path, "\\tensorlang-gui.exe");

        if (RegCreateKeyExA(HKEY_CURRENT_USER,
                            "Software\\Microsoft\\Windows\\CurrentVersion\\"
                            "Uninstall\\TensorLang",
                            0, NULL, 0, KEY_WRITE, NULL, &key, NULL) ==
            ERROR_SUCCESS)
        {
            RegSetValueExA(key, "DisplayName", 0, REG_SZ,
                           (const BYTE *)"TensorLang", 11);
            RegSetValueExA(key, "DisplayVersion", 0, REG_SZ,
                           (const BYTE *)TENSORLANG_VERSION,
                           (DWORD)strlen(TENSORLANG_VERSION) + 1);
            RegSetValueExA(key, "Publisher", 0, REG_SZ,
                           (const BYTE *)"TensorLang", 11);
            RegSetValueExA(key, "UninstallString", 0, REG_SZ,
                           (const BYTE *)uninstall_string,
                           (DWORD)strlen(uninstall_string) + 1);
            RegSetValueExA(key, "DisplayIcon", 0, REG_SZ,
                           (const BYTE *)icon_path,
                           (DWORD)strlen(icon_path) + 1);
            RegSetValueExA(key, "InstallLocation", 0, REG_SZ,
                           (const BYTE *)dest, (DWORD)lstrlenA(dest) + 1);
            RegSetValueExA(key, "NoModify", 0, REG_DWORD, (const BYTE *)&one,
                           sizeof(one));
            RegSetValueExA(key, "NoRepair", 0, REG_DWORD, (const BYTE *)&one,
                           sizeof(one));
            RegCloseKey(key);
        }
    }

    DeleteFileA(zip_path);
    _snprintf(command, sizeof(command) - 1, "rd /s /q \"%s\"", extract_dir);
    run_quiet(command);

    if (!g_test_mode)
    {
        char message[MAX_PATH + 256];
        _snprintf(message, sizeof(message) - 1,
                  "TensorLang %s fue instalado en:\r\n%s\r\n\r\n"
                  "Se crearon accesos directos en el Escritorio y el menu "
                  "Inicio.\r\n\r\n"
                  "Para desinstalar: uninstall.exe en esa carpeta o "
                  "\"Aplicaciones instaladas\".",
                  TENSORLANG_VERSION, dest);
        MessageBoxA(NULL, message, "TensorLang - Instalador",
                    MB_OK | MB_ICONINFORMATION);
    }
    return 0;
}
