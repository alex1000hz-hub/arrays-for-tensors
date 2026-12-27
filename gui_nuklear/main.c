/*
 * TensorLang GUI — variante Nuklear (liviana, un solo .exe).
 *
 * Misma idea que la GUI GTK4 (gui/main.c) pero sin runtime: editor de
 * código arriba, botón Ejecutar, salida abajo (stdout+stderr en vivo
 * vía pipes). Usa Nuklear (header público, ver nuklear.h) con el
 * backend Win32/GDI de su demo (nuklear_gdi.h, vendorizado acá).
 *
 * Compilar: ver build.ps1 (gcc de MSYS2, sin GTK).
 * --version/--help funcionan desde terminal pegándose a la consola
 * del padre, igual que la GUI GTK.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WINDOW_WIDTH 960
#define WINDOW_HEIGHT 640

#define NK_INCLUDE_FIXED_TYPES
#define NK_INCLUDE_STANDARD_IO
#define NK_INCLUDE_STANDARD_VARARGS
#define NK_INCLUDE_STANDARD_MATH
#define NK_INCLUDE_DEFAULT_ALLOCATOR
#define NK_IMPLEMENTATION
#define NK_GDI_IMPLEMENTATION
#include "nuklear.h"
#include "nuklear_gdi.h"

#define EDITOR_CAP (64 * 1024)
#define OUTPUT_CAP (256 * 1024)

static char g_editor[EDITOR_CAP];
static char g_output[OUTPUT_CAP];
static char g_out_snap[OUTPUT_CAP];
static char g_current_path[MAX_PATH];
static char g_cli[MAX_PATH];
static char g_tmp_file[MAX_PATH];
static volatile LONG g_running = 0;
static int g_show_config = 0;
static CRITICAL_SECTION g_lock;

/* Igual que en la GUI GTK: sin esto, --version no se ve desde una
 * terminal porque el binario no tiene consola (-mwindows). */
static void attach_parent_console(void)
{
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != NULL && h != INVALID_HANDLE_VALUE)
        return;
    if (AttachConsole(ATTACH_PARENT_PROCESS))
    {
        freopen("CONOUT$", "w", stdout);
        freopen("CONOUT$", "w", stderr);
    }
}

static void resolve_cli(void)
{
    const char *env = getenv("TENSORLANG_CLI");
    if (env != NULL && env[0] != '\0')
    {
        lstrcpynA(g_cli, env, MAX_PATH);
        return;
    }
    GetModuleFileNameA(NULL, g_cli, MAX_PATH);
    char *slash = strrchr(g_cli, '\\');
    if (slash != NULL)
        *slash = '\0';
    lstrcatA(g_cli, "\\tensorlang.exe");
}

static void append_output_locked(const char *text, size_t len)
{
    size_t cur = strlen(g_output);
    size_t room = OUTPUT_CAP - 1 - cur;
    if (len > room)
        len = room;
    memcpy(g_output + cur, text, len);
    g_output[cur + len] = '\0';
}

static DWORD WINAPI run_thread(void *unused)
{
    (void)unused;
    HANDLE read_pipe = NULL, write_pipe = NULL;
    SECURITY_ATTRIBUTES sa;
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    char cmdline[MAX_PATH * 2 + 16];
    char chunk[4096];
    DWORD nread = 0;

    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle = TRUE;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0))
    {
        EnterCriticalSection(&g_lock);
        append_output_locked("[no se pudo crear el pipe de salida]\n",
                             strlen("[no se pudo crear el pipe de salida]\n"));
        LeaveCriticalSection(&g_lock);
        g_running = 0;
        return 1;
    }
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_pipe;
    si.hStdError = write_pipe;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    _snprintf(cmdline, sizeof(cmdline) - 1, "\"%s\" \"%s\"", g_cli, g_tmp_file);
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi))
    {
        EnterCriticalSection(&g_lock);
        append_output_locked("[no se pudo ejecutar el CLI]\n",
                             strlen("[no se pudo ejecutar el CLI]\n"));
        LeaveCriticalSection(&g_lock);
        CloseHandle(read_pipe);
        CloseHandle(write_pipe);
        DeleteFileA(g_tmp_file);
        g_running = 0;
        return 1;
    }
    CloseHandle(write_pipe);
    while (ReadFile(read_pipe, chunk, sizeof(chunk) - 1, &nread, NULL) && nread > 0)
    {
        EnterCriticalSection(&g_lock);
        append_output_locked(chunk, nread);
        LeaveCriticalSection(&g_lock);
    }
    CloseHandle(read_pipe);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code != 0)
    {
        char suffix[64];
        _snprintf(suffix, sizeof(suffix) - 1,
                  "\n[El programa terminó con código %lu]\n", (unsigned long)code);
        EnterCriticalSection(&g_lock);
        append_output_locked(suffix, strlen(suffix));
        LeaveCriticalSection(&g_lock);
    }
    DeleteFileA(g_tmp_file);
    InterlockedExchange(&g_running, 0);
    return 0;
}

static void start_run(void)
{
    static int counter = 0;
    char temp_dir[MAX_PATH];
    FILE *f;

    if (!g_running)
    {
        if (GetFileAttributesA(g_cli) == INVALID_FILE_ATTRIBUTES)
        {
            EnterCriticalSection(&g_lock);
            append_output_locked("[no se encontró el CLI tensorlang.exe junto a la GUI]\n",
                                 strlen("[no se encontró el CLI tensorlang.exe junto a la GUI]\n"));
            LeaveCriticalSection(&g_lock);
            return;
        }
        GetTempPathA(MAX_PATH, temp_dir);
        _snprintf(g_tmp_file, MAX_PATH - 1, "%stensorlang_nuklear_%lu_%d.tlang",
                  temp_dir, (unsigned long)GetCurrentProcessId(), counter++);
        f = fopen(g_tmp_file, "wb");
        if (f == NULL)
            return;
        fwrite(g_editor, 1, strlen(g_editor), f);
        if (strstr(g_editor, "<end>") == NULL)
            fputs("\n<end>\n", f);
        fclose(f);

        EnterCriticalSection(&g_lock);
        g_output[0] = '\0';
        LeaveCriticalSection(&g_lock);
        InterlockedExchange(&g_running, 1);
        HANDLE th = CreateThread(NULL, 0, run_thread, NULL, 0, NULL);
        if (th != NULL)
            CloseHandle(th);
        else
            InterlockedExchange(&g_running, 0);
    }
}

static int ask_open_path(char *path, DWORD cap)
{
    OPENFILENAMEA ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = "Programas TensorLang (*.tlang)\0*.tlang\0Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = path;
    ofn.nMaxFile = cap;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    path[0] = '\0';
    return GetOpenFileNameA(&ofn) ? 1 : 0;
}

static int ask_save_path(char *path, DWORD cap)
{
    OPENFILENAMEA ofn;
    memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = "Programas TensorLang (*.tlang)\0*.tlang\0Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = path;
    ofn.nMaxFile = cap;
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    return GetSaveFileNameA(&ofn) ? 1 : 0;
}

static void load_into_editor(const char *path)
{
    FILE *f = fopen(path, "rb");
    size_t n;
    if (f == NULL)
        return;
    n = fread(g_editor, 1, EDITOR_CAP - 1, f);
    g_editor[n] = '\0';
    fclose(f);
    lstrcpynA(g_current_path, path, MAX_PATH);
}

static void save_editor(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL)
        return;
    fwrite(g_editor, 1, strlen(g_editor), f);
    fclose(f);
    lstrcpynA(g_current_path, path, MAX_PATH);
}

static LRESULT CALLBACK WindowProc(HWND wnd, UINT msg, WPARAM wparam, LPARAM lparam)
{
    switch (msg)
    {
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    if (nk_gdi_handle_event(wnd, msg, wparam, lparam))
        return 0;
    return DefWindowProcW(wnd, msg, wparam, lparam);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
                   LPSTR lpCmdLine, int nCmdShow)
{
    (void)hPrevInstance;
    (void)nCmdShow;

    if (lpCmdLine != NULL && (strstr(lpCmdLine, "--version") != NULL ||
                              (lpCmdLine[0] == '-' && lpCmdLine[1] == 'V')))
    {
        attach_parent_console();
        printf("TensorLang GUI 1.6.0 (Nuklear, C)\n");
        return 0;
    }
    if (lpCmdLine != NULL && (strstr(lpCmdLine, "--help") != NULL ||
                              (lpCmdLine[0] == '-' && lpCmdLine[1] == 'h')))
    {
        attach_parent_console();
        printf("TensorLang GUI 1.6.0 (Nuklear, C)\n\n"
               "Uso: tensorlang-nuklear [archivo.tlang]\n"
               "  --version  muestra la versión\n"
               "  --help     muestra esta ayuda\n");
        return 0;
    }

    InitializeCriticalSection(&g_lock);
    resolve_cli();
    g_current_path[0] = '\0';
    lstrcpyA(g_editor,
             "write(\"hola mundo\")\n"
             "write(2 + 2)\n");

    WNDCLASSW wc;
    memset(&wc, 0, sizeof(wc));
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = hInstance;
    wc.hIcon = LoadIcon(NULL, IDI_APPLICATION);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = L"TensorLangNuklearWindow";
    RegisterClassW(&wc);

    RECT rect = {0, 0, WINDOW_WIDTH, WINDOW_HEIGHT};
    DWORD style = WS_OVERLAPPEDWINDOW;
    AdjustWindowRectEx(&rect, style, FALSE, WS_EX_APPWINDOW);
    HWND wnd = CreateWindowExW(WS_EX_APPWINDOW, wc.lpszClassName,
                               L"TensorLang AFT (Nuklear)", style | WS_VISIBLE,
                               CW_USEDEFAULT, CW_USEDEFAULT,
                               rect.right - rect.left, rect.bottom - rect.top,
                               NULL, NULL, hInstance, NULL);
    if (wnd == NULL)
        return 1;
    HDC dc = GetDC(wnd);

    GdiFont *font = nk_gdifont_create("Arial", 14);
    struct nk_context *ctx = nk_gdi_init(font, dc, WINDOW_WIDTH, WINDOW_HEIGHT);

    /* Archivo inicial por línea de comandos: primera palabra entre
     * comillas o hasta el primer espacio (suficiente para abrir). */
    if (lpCmdLine != NULL && lpCmdLine[0] != '\0')
    {
        char first[MAX_PATH];
        int fi = 0;
        const char *p = lpCmdLine;
        if (*p == '"')
        {
            p++;
            while (*p != '\0' && *p != '"' && fi < MAX_PATH - 1)
                first[fi++] = *p++;
        }
        else
        {
            while (*p != '\0' && *p != ' ' && fi < MAX_PATH - 1)
                first[fi++] = *p++;
        }
        first[fi] = '\0';
        if (fi > 0)
            load_into_editor(first);
    }

    int running = 1;
    int needs_refresh = 1;
    while (running)
    {
        MSG msg;
        nk_input_begin(ctx);
        if (needs_refresh == 0)
        {
            if (GetMessageW(&msg, NULL, 0, 0) <= 0)
            {
                running = 0;
            }
            else
            {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            needs_refresh = 1;
        }
        else
        {
            needs_refresh = g_running ? 1 : 0;
        }
        while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT)
                running = 0;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            needs_refresh = 1;
        }
        nk_input_end(ctx);

        if (nk_begin(ctx, "##main", nk_rect(0, 0, WINDOW_WIDTH, WINDOW_HEIGHT),
                     NK_WINDOW_NO_SCROLLBAR))
        {
            char chosen[MAX_PATH];

            nk_layout_row_dynamic(ctx, 28, 6);
            if (nk_button_label(ctx, "Abrir"))
            {
                if (ask_open_path(chosen, MAX_PATH))
                    load_into_editor(chosen);
            }
            if (nk_button_label(ctx, "Guardar"))
            {
                if (g_current_path[0] != '\0')
                    save_editor(g_current_path);
                else if (ask_save_path(chosen, MAX_PATH))
                    save_editor(chosen);
            }
            if (nk_button_label(ctx, "Guardar como"))
            {
                if (ask_save_path(chosen, MAX_PATH))
                    save_editor(chosen);
            }
            if (g_running)
            {
                nk_widget_disable_begin(ctx);
                nk_button_label(ctx, "Ejecutando...");
                nk_widget_disable_end(ctx);
            }
            else if (nk_button_label(ctx, "Ejecutar"))
            {
                start_run();
            }
            if (nk_button_label(ctx, "Limpiar salida"))
            {
                EnterCriticalSection(&g_lock);
                g_output[0] = '\0';
                LeaveCriticalSection(&g_lock);
            }
            if (nk_button_label(ctx, "Configuraciones"))
                g_show_config = !g_show_config;

            nk_layout_row_dynamic(ctx, (float)(WINDOW_HEIGHT * 0.52), 1);
            nk_edit_string_zero_terminated(ctx, NK_EDIT_EDITOR, g_editor,
                                           EDITOR_CAP, nk_filter_default);

            nk_layout_row_dynamic(ctx, 22, 1);
            nk_label(ctx, g_running ? "Salida (corriendo...)" : "Salida",
                     NK_TEXT_LEFT);

            EnterCriticalSection(&g_lock);
            lstrcpynA(g_out_snap, g_output, OUTPUT_CAP);
            LeaveCriticalSection(&g_lock);
            nk_layout_row_dynamic(ctx, (float)(WINDOW_HEIGHT * 0.32), 1);
            nk_edit_string_zero_terminated(ctx, NK_EDIT_EDITOR, g_out_snap,
                                           OUTPUT_CAP, nk_filter_default);
        }
        nk_end(ctx);

        /* Configuraciones: entornos instalados junto al exe, detectados
         * en disco (los que el Setup puede dejar). */
        if (g_show_config)
        {
            static const struct { const char *name; const char *rel; } envs[] = {
                {"CLI (tensorlang.exe)", "tensorlang.exe"},
                {"Default (GTK4)", "tensorlang-gui.exe"},
                {"Nuklear", "tensorlang-nuklear.exe"},
                {"tkinter (Python)", "gui_tk/tensorlang_tk.py"},
            };
            static char exe_dir[MAX_PATH];
            static int exe_dir_done = 0;
            int r;
            if (!exe_dir_done)
            {
                char *slash;
                GetModuleFileNameA(NULL, exe_dir, MAX_PATH);
                slash = strrchr(exe_dir, '\\');
                if (slash != NULL)
                    *slash = '\0';
                exe_dir_done = 1;
            }
            if (nk_begin(ctx, "Configuraciones", nk_rect(150, 100, 520, 280),
                         NK_WINDOW_BORDER | NK_WINDOW_MOVABLE | NK_WINDOW_TITLE))
            {
                nk_layout_row_dynamic(ctx, 24, 1);
                nk_label(ctx, "Environment", NK_TEXT_LEFT);
                nk_layout_row_dynamic(ctx, 20, 1);
                nk_label(ctx, "Detectados junto a la GUI (los del Setup). Para otro, reinstalá.",
                         NK_TEXT_LEFT);
                for (r = 0; r < 4; r++)
                {
                    char full[MAX_PATH];
                    int present;
                    _snprintf(full, sizeof(full) - 1, "%s\\%s", exe_dir, envs[r].rel);
                    present = GetFileAttributesA(full) != INVALID_FILE_ATTRIBUTES;
                    nk_layout_row_dynamic(ctx, 20, 3);
                    nk_label(ctx, envs[r].name, NK_TEXT_LEFT);
                    nk_label(ctx, present ? "Instalado" : "No instalado", NK_TEXT_LEFT);
                    nk_label(ctx, present ? full : "", NK_TEXT_LEFT);
                }
                nk_layout_row_dynamic(ctx, 26, 1);
                if (nk_button_label(ctx, "Cerrar"))
                    g_show_config = 0;
            }
            nk_end(ctx);
        }

        nk_gdi_render(nk_rgb(30, 30, 30));
    }

    nk_gdi_shutdown();
    nk_gdifont_del(font);
    ReleaseDC(wnd, dc);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    DeleteCriticalSection(&g_lock);
    return 0;
}
