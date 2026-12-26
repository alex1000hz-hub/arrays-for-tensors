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
                           const char *workdir, const char *args)
{
    IShellLinkW *link = NULL;
    IPersistFile *persist = NULL;
    WCHAR wtarget[1024];
    WCHAR wwork[1024];
    WCHAR wlnk[1024];
    WCHAR wargs[1024];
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
    if (args != NULL && args[0] != '\0')
    {
        MultiByteToWideChar(CP_ACP, 0, args, -1, wargs, 1024);
        link->lpVtbl->SetArguments(link, wargs);
    }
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

/* --- Elección de interfaz al instalar ---------------------------------
 * 0 = Default (GTK4), 1 = Nuklear, 2 = tkinter (Python), 3 = Solo CLI.
 * Sale del diálogo (o de TENSORLANG_SETUP_GUI) antes de copiar nada;
 * las opciones no elegidas se podan de la carpeta instalada. */
static int g_gui_choice = 0;
static char g_python_exe[MAX_PATH] = "";

static int parse_gui_choice(const char *s)
{
    if (s == NULL)
        return 0;
    if (strcmp(s, "nuklear") == 0)
        return 1;
    if (strcmp(s, "tkinter") == 0 || strcmp(s, "tk") == 0)
        return 2;
    if (strcmp(s, "cli") == 0 || strcmp(s, "solo") == 0)
        return 3;
    if (strcmp(s, "all") == 0 || strcmp(s, "todo") == 0 ||
        strcmp(s, "todos") == 0)
        return 4;
    return 0;
}

static const char *gui_choice_label(void)
{
    switch (g_gui_choice)
    {
    case 1:
        return "Nuklear";
    case 2:
        return "tkinter (Python)";
    case 3:
        return "Solo CLI (sin GUI)";
    case 4:
        return "Install all (Default + Nuklear + tkinter + CLI)";
    default:
        return "Default (GTK4)";
    }
}

/* Busca pythonw.exe (o python.exe/pyw.exe/pip... no: python) en el PATH
 * y deja la ruta completa en g_python_exe. 1 = encontrado. */
static int find_pythonw(void)
{
    const char *names[] = {"pythonw.exe", "python.exe", "pyw.exe", "py.exe"};
    const char *path_env = getenv("PATH");
    int ni;
    if (path_env == NULL)
        return 0;
    for (ni = 0; ni < 4; ni++)
    {
        const char *p = path_env;
        while (*p != '\0')
        {
            const char *semi = strchr(p, ';');
            size_t len = semi ? (size_t)(semi - p) : strlen(p);
            if (len > 0 && len < MAX_PATH - 32)
            {
                char candidate[MAX_PATH];
                memcpy(candidate, p, len);
                candidate[len] = '\0';
                if (candidate[len - 1] != '\\')
                    lstrcatA(candidate, "\\");
                lstrcatA(candidate, names[ni]);
                if (GetFileAttributesA(candidate) != INVALID_FILE_ATTRIBUTES)
                {
                    lstrcpynA(g_python_exe, candidate, MAX_PATH);
                    return 1;
                }
            }
            if (semi == NULL)
                break;
            p = semi + 1;
        }
    }
    return 0;
}

static int g_dialog_cancelled = 0;

static LRESULT CALLBACK gui_choice_wndproc(HWND hwnd, UINT msg, WPARAM wparam,
                                           LPARAM lparam)
{
    switch (msg)
    {
    case WM_COMMAND:
        if (LOWORD(wparam) == IDOK)
        {
            if (IsDlgButtonChecked(hwnd, 1002))
                g_gui_choice = 1;
            else if (IsDlgButtonChecked(hwnd, 1003))
                g_gui_choice = 2;
            else if (IsDlgButtonChecked(hwnd, 1004))
                g_gui_choice = 3;
            else if (IsDlgButtonChecked(hwnd, 1005))
                g_gui_choice = 4;
            else
                g_gui_choice = 0;
            DestroyWindow(hwnd);
            return 0;
        }
        if (LOWORD(wparam) == IDCANCEL)
        {
            g_dialog_cancelled = 1;
            DestroyWindow(hwnd);
            return 0;
        }
        break;
    case WM_CLOSE:
        g_dialog_cancelled = 1;
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

/* Ventana modal de elección construida con CreateWindowEx (sin
 * plantilla de diálogo en memoria: más código, cero formatos
 * frágiles). Devuelve la elección (0..3), -1 si el usuario canceló,
 * o 0 (default) si la ventana no se pudo crear. */
static int choose_gui_dialog(HINSTANCE inst)
{
    static int class_registered = 0;
    WNDCLASSW wc;
    HWND hwnd;
    MSG msg;
    RECT rc;
    int i;
    static const WCHAR *radio_labels[] = {
        L"Default (GTK4, completa)",
        L"Nuklear (liviana, un solo .exe)",
        L"tkinter (liviana, requiere Python 3)",
        L"Solo CLI (sin interfaz gráfica)",
        L"Install all (Default + Nuklear + tkinter + CLI)",
    };

    g_dialog_cancelled = 0;
    g_gui_choice = 0;
    if (!class_registered)
    {
        memset(&wc, 0, sizeof(wc));
        wc.style = CS_DBLCLKS;
        wc.lpfnWndProc = gui_choice_wndproc;
        wc.hInstance = inst;
        wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
        wc.lpszClassName = L"TensorLangGuiChoice";
        if (!RegisterClassW(&wc) &&
            GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
            return 0;
        class_registered = 1;
    }

    hwnd = CreateWindowExW(WS_EX_DLGMODALFRAME, L"TensorLangGuiChoice",
                           L"TensorLang - Instalador",
                           WS_POPUP | WS_CAPTION | WS_SYSMENU, 0, 0, 470, 300,
                           NULL, NULL, inst, NULL);
    if (hwnd == NULL)
        return 0;

    CreateWindowExW(0, L"STATIC",
                    L"¿Qué interfaz querés instalar? (podés cambiarla reinstalando)",
                    WS_CHILD | WS_VISIBLE | SS_LEFT, 20, 14, 430, 36, hwnd, NULL,
                    inst, NULL);
    for (i = 0; i < 5; i++)
    {
        DWORD style = WS_CHILD | WS_VISIBLE | BS_AUTORADIOBUTTON;
        if (i == 0)
            style |= WS_GROUP | WS_TABSTOP;
        CreateWindowExW(0, L"BUTTON", radio_labels[i], style, 32, 60 + i * 26,
                        410, 20, hwnd, (HMENU)(INT_PTR)(1001 + i), inst, NULL);
    }
    CheckDlgButton(hwnd, 1001, BST_CHECKED);
    CreateWindowExW(0, L"BUTTON", L"Aceptar",
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON, 248, 226,
                    100, 28, hwnd, (HMENU)(INT_PTR)IDOK, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Cancelar",
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON, 358, 226,
                    100, 28, hwnd, (HMENU)(INT_PTR)IDCANCEL, inst, NULL);

    GetWindowRect(hwnd, &rc);
    SetWindowPos(hwnd, NULL,
                 (GetSystemMetrics(SM_CXSCREEN) - (rc.right - rc.left)) / 2,
                 (GetSystemMetrics(SM_CYSCREEN) - (rc.bottom - rc.top)) / 2, 0, 0,
                 SWP_NOSIZE | SWP_NOZORDER);
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    while (GetMessageW(&msg, NULL, 0, 0) > 0)
    {
        if (!IsDialogMessageW(hwnd, &msg))
        {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    return g_dialog_cancelled ? -1 : g_gui_choice;
}

static void delete_tree(const char *path)
{
    char cmd[1024];
    _snprintf(cmd, sizeof(cmd) - 1, "rd /s /q \"%s\"", path);
    run_quiet(cmd);
}

static void delete_by_pattern(const char *dir, const char *pattern)
{
    char full[MAX_PATH];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    _snprintf(full, sizeof(full) - 1, "%s\\%s", dir, pattern);
    h = FindFirstFileA(full, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return;
    do
    {
        char one[MAX_PATH];
        _snprintf(one, sizeof(one) - 1, "%s\\%s", dir, fd.cFileName);
        DeleteFileA(one);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

static void prune_gtk_runtime(const char *dest)
{
    char sub[MAX_PATH];
    delete_by_pattern(dest, "*.dll");
    delete_by_pattern(dest, "gspawn-*.exe");
    lstrcpyA(sub, dest);
    lstrcatA(sub, "\\lib");
    delete_tree(sub);
    lstrcpyA(sub, dest);
    lstrcatA(sub, "\\share");
    delete_tree(sub);
}

/* Deja instalado solo lo de la interfaz elegida. En modo "Install
 * all" (4) no se poda nada: quedan las tres interfaces + el CLI. */
static void apply_gui_choice(const char *dest)
{
    char sub[MAX_PATH];
    if (g_gui_choice != 1 && g_gui_choice != 4)
    {
        lstrcpyA(sub, dest);
        lstrcatA(sub, "\\tensorlang-nuklear.exe");
        DeleteFileA(sub);
    }
    if (g_gui_choice != 2 && g_gui_choice != 4)
    {
        lstrcpyA(sub, dest);
        lstrcatA(sub, "\\gui_tk");
        delete_tree(sub);
    }
    if (g_gui_choice != 0 && g_gui_choice != 4)
    {
        lstrcpyA(sub, dest);
        lstrcatA(sub, "\\tensorlang-gui.exe");
        DeleteFileA(sub);
        prune_gtk_runtime(dest);
    }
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

    /* Elección de interfaz: TENSORLANG_SETUP_GUI manda si está (tests
     * y modo silencioso); sin eso y fuera del modo test, va el diálogo. */
    {
        const char *env_gui = getenv("TENSORLANG_SETUP_GUI");
        if (env_gui != NULL)
        {
            g_gui_choice = parse_gui_choice(env_gui);
        }
        else if (!g_test_mode)
        {
            int chosen = choose_gui_dialog(hInstance);
            if (chosen < 0)
                return 0; /* cancelado por el usuario: no se instaló nada */
            g_gui_choice = chosen;
        }
    }
    if ((g_gui_choice == 2 || g_gui_choice == 4) && !find_pythonw())
    {
        show_error("Las opciones con tkinter requieren Python 3 en el PATH\n"
                   "(pythonw.exe). Instalalo desde python.org y volvé a\n"
                   "correr el Setup, o elegí otra interfaz.");
        return 1;
    }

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

    /* Poda según la interfaz elegida (en default se sacan las
     * alternativas para no inflar la instalación). */
    apply_gui_choice(dest);

    if (!g_test_mode && g_gui_choice != 3)
    {
        char target[MAX_PATH];
        char target_args[MAX_PATH] = "";
        char lnk[MAX_PATH];

        CoInitialize(NULL);
        if (g_gui_choice == 1)
        {
            lstrcpyA(target, dest);
            lstrcatA(target, "\\tensorlang-nuklear.exe");
        }
        else if (g_gui_choice == 2)
        {
            lstrcpyA(target, g_python_exe);
            _snprintf(target_args, sizeof(target_args) - 1,
                      "\"%s\\gui_tk\\tensorlang_tk.py\"", dest);
        }
        else
        {
            lstrcpyA(target, dest);
            lstrcatA(target, "\\tensorlang-gui.exe");
        }

        /* Acceso "TensorLang" (el nombre viejo "TensorLang GUI" se
           elimina para que actualizar no deje dos accesos). */
        if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_DESKTOPDIRECTORY, NULL, 0,
                                       lnk)))
        {
            lstrcatA(lnk, "\\TensorLang.lnk");
            create_shortcut(lnk, target, dest, target_args);
            lstrcatA(lnk, "\\TensorLang GUI.lnk"); /* legacy */
            DeleteFileA(lnk);
        }
        if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_STARTMENU, NULL, 0, lnk)))
        {
            lstrcatA(lnk, "\\Programs\\TensorLang.lnk");
            create_shortcut(lnk, target, dest, target_args);
            lstrcatA(lnk, "\\Programs\\TensorLang GUI.lnk"); /* legacy */
            DeleteFileA(lnk);
        }
        if (g_gui_choice == 4)
        {
            /* Install all: accesos extra para Nuklear y tkinter en el
             * Escritorio (el principal apunta a la Default). */
            char desk[MAX_PATH];
            char nk_target[MAX_PATH];
            char tk_args[MAX_PATH];
            if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_DESKTOPDIRECTORY,
                                           NULL, 0, desk)))
            {
                lstrcpyA(nk_target, dest);
                lstrcatA(nk_target, "\\tensorlang-nuklear.exe");
                lstrcpyA(lnk, desk);
                lstrcatA(lnk, "\\TensorLang Nuklear.lnk");
                create_shortcut(lnk, nk_target, dest, "");

                _snprintf(tk_args, sizeof(tk_args) - 1,
                          "\"%s\\gui_tk\\tensorlang_tk.py\"", dest);
                lstrcpyA(lnk, desk);
                lstrcatA(lnk, "\\TensorLang tkinter.lnk");
                create_shortcut(lnk, g_python_exe, dest, tk_args);
            }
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
        if (g_gui_choice == 1)
            lstrcatA(icon_path, "\\tensorlang-nuklear.exe");
        else if (g_gui_choice == 0 || g_gui_choice == 4)
            lstrcatA(icon_path, "\\tensorlang-gui.exe");
        else
            lstrcatA(icon_path, "\\tensorlang.exe");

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
        const char *shortcuts_msg = (g_gui_choice == 3)
                                        ? "No se crearon accesos directos (solo CLI)."
                                        : "Se crearon accesos directos en el Escritorio y el menu "
                                          "Inicio.";
        _snprintf(message, sizeof(message) - 1,
                  "TensorLang %s fue instalado en:\r\n%s\r\n\r\n"
                  "%s\r\n"
                  "Interfaz elegida: %s.\r\n\r\n"
                  "Para desinstalar: uninstall.exe en esa carpeta o "
                  "\"Aplicaciones instaladas\".",
                  TENSORLANG_VERSION, dest, shortcuts_msg,
                  gui_choice_label());
        MessageBoxA(NULL, message, "TensorLang - Instalador",
                    MB_OK | MB_ICONINFORMATION);
    }
    return 0;
}
