/*
 * Desinstalador de TensorLang para Windows.
 *
 * El Setup lo genera (ver build_setup.ps1) y lo deja en la carpeta de
 * instalacion. Al ejecutarlo:
 *   1. Pide confirmacion (o --yes, para tests automaticos).
 *   2. Verifica que no haya procesos de TensorLang corriendo desde esta
 *      carpeta (si los hay, pide cerrarlos).
 *   3. Borra los accesos directos de Escritorio y menu Inicio SOLO si
 *      su destino apunta a esta misma carpeta (no toca otra instalacion).
 *   4. Borra la entrada HKCU Uninstall solo si el UninstallString
 *      apunta a esta carpeta.
 *   5. Borra la carpeta de instalacion: como el propio exe esta ahi,
 *      difiere la tarea con `cmd /c ping & rd` y sale.
 * Compilar ver build_setup.ps1.
 */
#include <windows.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <string.h>

static char g_dir[MAX_PATH];

/* 1 si el path (exe en uso) esta dentro de g_dir. */
static int path_in_dir(const char *path)
{
    size_t n = strlen(g_dir);
    return _strnicmp(path, g_dir, n) == 0 &&
           (path[n] == '\\' || path[n] == '/' || path[n] == '\0');
}

/* Hay un tensorlang.exe / tensorlang-gui.exe corriendo de esta carpeta? */
static int running_from_dir(void)
{
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE)
        return 0;
    PROCESSENTRY32 pe;
    pe.dwSize = sizeof(pe);
    int found = 0;
    if (Process32First(snap, &pe)) {
        do {
            if (_stricmp(pe.szExeFile, "tensorlang.exe") != 0 &&
                _stricmp(pe.szExeFile, "tensorlang-gui.exe") != 0)
                continue;
            HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                                   pe.th32ProcessID);
            if (h == NULL)
                continue;
            char path[MAX_PATH];
            DWORD size = MAX_PATH;
            if (QueryFullProcessImageNameA(h, 0, path, &size) &&
                path_in_dir(path))
                found = 1;
            CloseHandle(h);
            if (found)
                break;
        } while (Process32Next(snap, &pe));
    }
    CloseHandle(snap);
    return found;
}

/* Borra un .lnk solo si su destino apunta a g_dir. */
static void remove_shortcut(const char *lnk_path)
{
    IShellLinkW *link = NULL;
    IPersistFile *persist = NULL;
    WCHAR wlnk[1024];
    WCHAR wtarget[1024];
    char target[MAX_PATH];

    MultiByteToWideChar(CP_ACP, 0, lnk_path, -1, wlnk, 1024);
    if (FAILED(CoCreateInstance(&CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER,
                                &IID_IShellLinkW, (void **)&link)) ||
        link == NULL)
        return;
    if (SUCCEEDED(link->lpVtbl->QueryInterface(link, &IID_IPersistFile,
                                               (void **)&persist)) &&
        persist != NULL &&
        SUCCEEDED(persist->lpVtbl->Load(persist, wlnk, STGM_READ)) &&
        SUCCEEDED(link->lpVtbl->GetPath(link, wtarget, 1024, NULL, 0)))
    {
        WideCharToMultiByte(CP_ACP, 0, wtarget, -1, target, MAX_PATH, NULL,
                            NULL);
        if (path_in_dir(target))
            DeleteFileA(lnk_path);
        persist->lpVtbl->Release(persist);
    }
    else if (persist != NULL)
    {
        persist->lpVtbl->Release(persist);
    }
    link->lpVtbl->Release(link);
}

/* Borra la entrada de registro solo si el UninstallString es de g_dir. */
static void remove_registry(void)
{
    HKEY key = NULL;
    char value[1024];
    DWORD size = sizeof(value);
    DWORD type = 0;

    if (RegOpenKeyExA(HKEY_CURRENT_USER,
                      "Software\\Microsoft\\Windows\\CurrentVersion\\"
                      "Uninstall\\TensorLang",
                      0, KEY_QUERY_VALUE | KEY_SET_VALUE, &key) != ERROR_SUCCESS)
        return;
    if (RegQueryValueExA(key, "UninstallString", NULL, &type,
                         (LPBYTE)value, &size) == ERROR_SUCCESS &&
        (type == REG_SZ) && strstr(value, g_dir) != NULL)
    {
        RegCloseKey(key);
        RegDeleteKeyA(HKEY_CURRENT_USER,
                      "Software\\Microsoft\\Windows\\CurrentVersion\\"
                      "Uninstall\\TensorLang");
        return;
    }
    RegCloseKey(key);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
                   LPSTR lpCmdLine, int nCmdShow)
{
    char self[MAX_PATH];
    char lnk[MAX_PATH];
    char command[2048];
    int yes = lpCmdLine != NULL && strstr(lpCmdLine, "--yes") != NULL;
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;

    (void)hInstance;
    (void)hPrevInstance;
    (void)nCmdShow;

    if (GetModuleFileNameA(NULL, self, MAX_PATH) == 0)
        return 1;
    lstrcpynA(g_dir, self, MAX_PATH);
    {
        char *slash = strrchr(g_dir, '\\');
        if (slash != NULL)
            *slash = '\0';
    }

    if (!yes)
    {
        int r = MessageBoxA(NULL,
                            "Se desinstalara TensorLang de esta computadora\n"
                            "(carpeta, accesos directos y registro).\n\n"
                            "Continuar?",
                            "TensorLang - Desinstalar",
                            MB_YESNO | MB_ICONQUESTION);
        if (r != IDYES)
            return 0;
    }

    if (running_from_dir())
    {
        if (!yes)
            MessageBoxA(NULL,
                        "TensorLang esta en uso. Cerralo (ventana o barra "
                        "de tareas) y vuelve a ejecutar el desinstalador.",
                        "TensorLang - Desinstalar", MB_OK | MB_ICONERROR);
        return 1;
    }

    CoInitialize(NULL);
    if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_DESKTOPDIRECTORY, NULL, 0, lnk)))
    {
        lstrcatA(lnk, "\\TensorLang.lnk");
        remove_shortcut(lnk);
        lstrcatA(lnk, "\\TensorLang GUI.lnk"); /* nombre legacy */
        remove_shortcut(lnk);
    }
    if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_STARTMENU, NULL, 0, lnk)))
    {
        lstrcatA(lnk, "\\Programs\\TensorLang.lnk");
        remove_shortcut(lnk);
        lstrcatA(lnk, "\\Programs\\TensorLang GUI.lnk"); /* nombre legacy */
        remove_shortcut(lnk);
    }
    CoUninitialize();
    remove_registry();

    /* La carpeta contiene al propio exe: diferir el borrado con cmd
       (ping espera ~2 s, suficiente para que este proceso salga). La
       ruta viaja por variable de entorno: con CreateProcess, las
       comillas escapadas \" no las entiende cmd y el rd fallaba. */
    SetEnvironmentVariableA("TENSORLANG_UNINSTALL_DIR", g_dir);
    lstrcpyA(command,
             "cmd.exe /c ping -n 3 127.0.0.1 >nul & "
             "rd /s /q \"%TENSORLANG_UNINSTALL_DIR%\"");
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessA(NULL, command, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                        NULL, NULL, &si, &pi))
        return 1;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
