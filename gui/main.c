/*
 * TensorLang GUI — GTK4 en C.
 *
 * Editor simple para programas .tlang: abre/guarda archivos y ejecuta
 * el CLI `tensorlang` sobre un temporal (agrega <end> si falta).
 * La salida del programa se muestra en el panel inferior.
 *
 * Nota: input() se responde desde la barra Entrada que aparece
 * mientras el programa corre. Todo lo demás (write, tensores,
 * librerias) funciona igual que por CLI.
 */
#include <gtk/gtk.h>
#include <glib/gstdio.h>
#include "copy_code.h"

#ifdef G_OS_WIN32
#include <windows.h>
#endif

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    GtkWidget *window;
    GtkWidget *editor;
    GtkWidget *output;
    GtkWidget *status;
    GtkWidget *run_button;
    GtkWidget *shell_popover; /* menú hamburguesa (popover con "Shell") */
    GtkWidget *config_dialog; /* diálogo de configuraciones (o NULL) */
    GtkWidget *shell_bar;     /* barra de comandos de la shell */
    GtkWidget *shell_prompt;  /* etiqueta con la carpeta actual */
    GtkWidget *shell_entry;   /* entrada de comandos /run, /list, /cd */
    GtkWidget *input_bar;     /* barra de entrada para input() (visible al correr) */
    GtkWidget *input_entry;   /* una linea -> stdin del programa */
    GOutputStream *input_stream; /* pipe de entrada del CLI en ejecucion */
    char *shell_cwd;          /* carpeta actual de la shell */
    GtkTextTag *tag_comment;
    GtkTextTag *tag_keyword;
    GtkTextTag *tag_string;
    GtkTextTag *tag_number;
    GtkTextTag *tag_function;
    char *path;          /* archivo actual o NULL */
    char *tmp_path;      /* temporal del programa en ejecucion */
    GSubprocess *process;
    int open_streams;    /* pipes de stdout/stderr que aún no llegaron a EOF */
    gboolean loading;    /* cargando un archivo (no marcar editado) */
    gboolean closing;    /* la ventana se está destruyendo */
} App;

static const char *initial_path = NULL;

/* ---------------- utilidades ---------------- */

static char *with_end(const char *source)
{
    size_t len = strlen(source);
    while (len > 0 && isspace((unsigned char)source[len - 1]))
        len--;
    if (len >= 5 && memcmp(source + len - 5, "<end>", 5) == 0)
        return g_strdup(source);
    return g_strdup_printf("%s\n\n<end>\n", source);
}

/* El modelo mini se escribe en código TensorLang (ver examples/modelo_mini.tlang). */
#ifdef G_OS_WIN32
/* Carpeta del propio ejecutable de la GUI (donde el instalador/ZIP deja
 * el CLI tensorlang.exe y las DLLs de GTK). NULL si no se puede saber. */
static char *gui_exe_dir(void)
{
    char exe_path[1024];
    DWORD exe_len = GetModuleFileNameA(NULL, exe_path, sizeof(exe_path));
    if (exe_len == 0 || exe_len >= sizeof(exe_path))
        return NULL;
    return g_path_get_dirname(exe_path);
}
#else
static char *gui_exe_dir(void)
{
    return NULL;
}
#endif

/* Log de diagnostico opt-in: si TENSORLANG_GUI_DEBUG_LOG apunta a un
 * archivo, se agregan lineas con la ruta que resolvio resolve_cli y el
 * resultado del spawn (util para soporte: "no encuentra el CLI" sin
 * adivinar). Sin la variable no escribe nada. */
static void gui_dbg(const char *what, const char *value)
{
    static const char *path_cache = NULL;
    static int initialized = 0;
    if (!initialized)
    {
        path_cache = g_getenv("TENSORLANG_GUI_DEBUG_LOG");
        initialized = 1;
    }
    if (path_cache == NULL || *path_cache == '\0')
        return;
    FILE *f = fopen(path_cache, "a");
    if (f != NULL)
    {
        fprintf(f, "%s: %s\n", what, value != NULL ? value : "(null)");
        fclose(f);
    }
}

static char *resolve_cli(void)
{
    const gchar *env = g_getenv("TENSORLANG_CLI");
    if (env != NULL && *env != '\0')
    {
        gui_dbg("resolve -> env TENSORLANG_CLI", env);
        return g_strdup(env);
    }

#ifdef G_OS_WIN32
    const char *exe_name = "tensorlang.exe";
#else
    const char *exe_name = "tensorlang";
#endif
    /* Junto al exe de la GUI (instalador/ZIP de la web): viaja con la
     * GUI y no necesita cargo ni PATH. Gana sobre ~/.cargo/bin para
     * que el CLI sea de la misma versión que la GUI instalada. */
    char *dir = gui_exe_dir();
    if (dir != NULL)
    {
        char *bundled = g_build_filename(dir, exe_name, NULL);
        g_free(dir);
        if (g_file_test(bundled, G_FILE_TEST_IS_EXECUTABLE))
        {
            gui_dbg("resolve -> junto al exe de la GUI", bundled);
            return bundled;
        }
        g_free(bundled);
    }
    char *candidate = g_build_filename(g_get_home_dir(), ".cargo", "bin",
                                       exe_name, NULL);
    if (g_file_test(candidate, G_FILE_TEST_IS_EXECUTABLE))
    {
        gui_dbg("resolve -> ~/.cargo/bin", candidate);
        return candidate;
    }
    g_free(candidate);
    gui_dbg("resolve -> PATH (sin candidatos previos)", "tensorlang");
    return g_strdup("tensorlang"); /* buscar en el PATH */
}

static void set_status(App *app, const char *text)
{
    if (app->closing || app->status == NULL)
        return;
    gtk_label_set_text(GTK_LABEL(app->status), text);
}

static void update_title(App *app)
{
    if (app->closing || app->window == NULL)
        return;
    if (app->path != NULL) {
        char *base = g_path_get_basename(app->path);
        char *title = g_strdup_printf("TensorLang AFT — %s", base);
        gtk_window_set_title(GTK_WINDOW(app->window), title);
        g_free(title);
        g_free(base);
    } else {
        gtk_window_set_title(GTK_WINDOW(app->window),
                             "TensorLang AFT — sin título");
    }
}

static void append_output(App *app, const char *text, gssize len)
{
    if (app->closing || app->output == NULL)
        return;
    GtkTextBuffer *buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->output));
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(buffer, &end);
    gtk_text_buffer_insert(buffer, &end, text, len);
}

static char *buffer_text(GtkWidget *text_view)
{
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(GTK_TEXT_VIEW(text_view));
    GtkTextIter start, end;
    gtk_text_buffer_get_start_iter(buffer, &start);
    gtk_text_buffer_get_end_iter(buffer, &end);
    return gtk_text_buffer_get_text(buffer, &start, &end, TRUE);
}

static void clear_output(App *app)
{
    if (app->closing || app->output == NULL)
        return;
    GtkTextBuffer *buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->output));
    gtk_text_buffer_set_text(buffer, "", 0);
}

/*
 * Resaltado simple del editor (tema oscuro tipo GitHub):
 * comentarios #8B949E, keywords #FF7B72, strings #A5D6FF,
 * numeros #79C0FF, funciones #D2A8FF. El resto usa el color
 * de texto del CSS (#C9D1D9).
 */
static void apply_tag_range(GtkTextBuffer *buffer, GtkTextTag *tag,
                            const char *text, size_t start, size_t end)
{
    GtkTextIter from, to;
    gtk_text_buffer_get_iter_at_offset(
        buffer, &from, (gint)g_utf8_pointer_to_offset(text, text + start));
    gtk_text_buffer_get_iter_at_offset(
        buffer, &to, (gint)g_utf8_pointer_to_offset(text, text + end));
    gtk_text_buffer_apply_tag(buffer, tag, &from, &to);
}

static gboolean is_keyword(const char *word, size_t len)
{
    static const char *keywords[] = {
        "let",   "tree",  "when",  "these", "didnt", "collect", "alias", "model",
        "for",   "in",    "while", "break", "continue", "return",
        "true",  "false", "number", "decimal", "stringt", "bool", "tensor",
        "imagen",
    };
    for (size_t i = 0; i < G_N_ELEMENTS(keywords); i++) {
        if (strlen(keywords[i]) == len &&
            strncmp(word, keywords[i], len) == 0)
            return TRUE;
    }
    return FALSE;
}

static void apply_syntax_highlight(App *app)
{
    if (app->closing || app->editor == NULL || app->tag_comment == NULL)
        return;
    GtkTextBuffer *buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->editor));
    char *text = buffer_text(app->editor);
    size_t len = strlen(text);
    if (len > 1000000) { /* MVP: no resaltar archivos enormes */
        g_free(text);
        return;
    }

    GtkTextIter start, end;
    gtk_text_buffer_get_start_iter(buffer, &start);
    gtk_text_buffer_get_end_iter(buffer, &end);
    gtk_text_buffer_remove_all_tags(buffer, &start, &end);

    size_t i = 0;
    while (i < len) {
        if (text[i] == '/' && i + 1 < len && text[i + 1] == '/') {
            size_t from = i;
            i += 2;
            while (i < len && text[i] != '\n')
                i++;
            apply_tag_range(buffer, app->tag_comment, text, from, i);
        } else if (text[i] == '"') {
            size_t from = i;
            i++;
            while (i < len && text[i] != '"') {
                if (text[i] == '\\' && i + 1 < len)
                    i++;
                i++;
            }
            if (i < len)
                i++; /* comilla de cierre */
            apply_tag_range(buffer, app->tag_string, text, from, i);
        } else if (isdigit((unsigned char)text[i])) {
            size_t from = i;
            while (i < len && isdigit((unsigned char)text[i]))
                i++;
            if (i < len && text[i] == '.' && i + 1 < len &&
                isdigit((unsigned char)text[i + 1])) {
                i++;
                while (i < len && isdigit((unsigned char)text[i]))
                    i++;
            }
            apply_tag_range(buffer, app->tag_number, text, from, i);
        } else if (isalpha((unsigned char)text[i]) || text[i] == '_') {
            size_t from = i;
            while (i < len &&
                   (isalnum((unsigned char)text[i]) || text[i] == '_'))
                i++;
            if (is_keyword(text + from, i - from)) {
                apply_tag_range(buffer, app->tag_keyword, text, from, i);
            } else {
                size_t next = i;
                while (next < len && (text[next] == ' ' || text[next] == '\t'))
                    next++;
                if (next < len && text[next] == '(')
                    apply_tag_range(buffer, app->tag_function, text, from, i);
            }
        } else {
            i++;
        }
    }
    g_free(text);
}

/* ---------------- ejecucion del CLI ---------------- */

/*
 * Lectura de pipes con hilos dedicados (lectura bloqueante), no con
 * g_input_stream_read_async: con dos pipes async a la vez, GLib en
 * Windows perdía la salida de los programas rápidos (terminaban con
 * código 0 pero Salida quedaba vacía; reproducido en la GUI real).
 * Cada hilo lee su pipe hasta EOF y vuelca los trozos a la UI por
 * idle, en orden de llegada de ese mismo hilo.
 */
typedef struct {
    App *app;
    GInputStream *stream; /* ref propia del hilo */
} StreamThreadData;

typedef struct {
    App *app;
    char *text;
    gssize len;
} OutputChunk;

static void on_process_wait(GObject *source, GAsyncResult *result,
                            gpointer user_data);

static gboolean append_chunk_idle(gpointer user_data)
{
    OutputChunk *chunk = (OutputChunk *)user_data;

    append_output(chunk->app, chunk->text, chunk->len);
    g_free(chunk->text);
    g_free(chunk);
    return G_SOURCE_REMOVE;
}

static gboolean stream_done_idle(gpointer user_data)
{
    App *app = (App *)user_data;

    /* EOF en este stream: esperar a que terminen stdout y stderr */
    if (app->open_streams > 0)
        app->open_streams--;
    if (app->open_streams == 0 && app->process != NULL)
        g_subprocess_wait_async(app->process, NULL, on_process_wait, app);
    return G_SOURCE_REMOVE;
}

static void queue_output_chunk(App *app, const char *text, gssize len)
{
    OutputChunk *chunk = g_new0(OutputChunk, 1);

    chunk->app = app;
    chunk->len = len;
    chunk->text = g_memdup2(text, (gsize)len);
    g_idle_add(append_chunk_idle, chunk);
}

static gpointer stream_read_thread(gpointer user_data)
{
    StreamThreadData *data = (StreamThreadData *)user_data;
    char buffer[4096];

    for (;;)
    {
        GError *error = NULL;
        gssize n = g_input_stream_read(data->stream, buffer,
                                       sizeof(buffer), NULL, &error);

        if (n > 0)
        {
            queue_output_chunk(data->app, buffer, n);
            continue;
        }
        if (error != NULL)
        {
            queue_output_chunk(data->app, error->message,
                               (gssize)strlen(error->message));
            queue_output_chunk(data->app, "\n", 1);
            g_error_free(error);
        }
        break;
    }
    g_idle_add(stream_done_idle, data->app);
    g_object_unref(data->stream);
    g_free(data);
    return NULL;
}

static void start_stream_thread(App *app, GInputStream *stream,
                                const char *name)
{
    StreamThreadData *data = g_new0(StreamThreadData, 1);
    GThread *thread;

    data->app = app;
    data->stream = g_object_ref(stream);
    thread = g_thread_new(name, stream_read_thread, data);
    if (thread == NULL)
    {
        /* Sin hilo: marcar el stream como terminado para no colgar. */
        g_object_unref(data->stream);
        g_free(data);
        g_idle_add(stream_done_idle, app);
    }
}

static void cleanup_run(App *app)
{
    if (app->tmp_path != NULL) {
        g_unlink(app->tmp_path);
        g_clear_pointer(&app->tmp_path, g_free);
    }
    if (app->input_stream != NULL) {
        g_output_stream_close(app->input_stream, NULL, NULL);
        app->input_stream = NULL;
    }
    g_clear_object(&app->process);
    if (app->input_bar != NULL)
        gtk_widget_set_visible(app->input_bar, FALSE);
    if (app->run_button != NULL)
        gtk_widget_set_sensitive(app->run_button, TRUE);
    if (app->editor != NULL)
        gtk_widget_grab_focus(app->editor);
}

typedef struct {
    App *app;
    char *error_message; /* mensaje del wait, o NULL */
    int exit_code;       /* código de salida si el proceso terminó normalmente */
    gboolean exited;
} ProcessWaitCleanup;

static gboolean on_process_wait_cleanup(gpointer user_data)
{
    ProcessWaitCleanup *cleanup = (ProcessWaitCleanup *)user_data;
    App *app = cleanup->app;
    if (cleanup->error_message != NULL) {
        append_output(app, cleanup->error_message, -1);
        append_output(app, "\n", 1);
        g_free(cleanup->error_message);
    }
    if (cleanup->exited && cleanup->exit_code != 0) {
        char msg[80];
        g_snprintf(msg, sizeof msg,
                   "\n[El programa terminó con código %d]\n",
                   cleanup->exit_code);
        append_output(app, msg, -1);
    }
    cleanup_run(app);
    if (cleanup->exited && cleanup->exit_code != 0) {
        char msg[80];
        g_snprintf(msg, sizeof msg, "Terminado con código %d.",
                   cleanup->exit_code);
        set_status(app, msg);
    } else {
        set_status(app, "Terminado.");
    }
    g_free(cleanup);
    return G_SOURCE_REMOVE;
}

static void on_process_wait(GObject *source, GAsyncResult *result,
                            gpointer user_data)
{
    App *app = (App *)user_data;
    GSubprocess *process = G_SUBPROCESS(source);
    GError *error = NULL;
    g_subprocess_wait_finish(process, result, &error);
    /* No soltar app->process (cleanup_run/g_clear_object) desde el
       propio callback del subprocess: diferir la limpieza al idle. */
    ProcessWaitCleanup *cleanup = g_new0(ProcessWaitCleanup, 1);
    cleanup->app = app;
    if (error != NULL) {
        cleanup->error_message =
            error->message != NULL ? g_strdup(error->message) : NULL;
        g_error_free(error);
    }
    if (g_subprocess_get_if_exited(process)) {
        cleanup->exited = TRUE;
        cleanup->exit_code = g_subprocess_get_exit_status(process);
    }
    g_idle_add(on_process_wait_cleanup, cleanup);
}

static gboolean spawn_cli(App *app, const char *target_path, const char *cwd,
                          const char *banner)
{
    char *cli = resolve_cli();
    char *argv[3];
    argv[0] = cli;
    argv[1] = (char *)target_path;
    argv[2] = NULL;

    GError *error = NULL;
    /* STDERR_MERGE con STDOUT_PIPE pierde stderr en Windows (GLib/GIO):
       se capturan los dos pipes y se leen en paralelo. */
    GSubprocessLauncher *launcher = g_subprocess_launcher_new(
        (GSubprocessFlags)(G_SUBPROCESS_FLAGS_STDIN_PIPE |
                           G_SUBPROCESS_FLAGS_STDOUT_PIPE |
                           G_SUBPROCESS_FLAGS_STDERR_PIPE |
                           G_SUBPROCESS_FLAGS_SEARCH_PATH_FROM_ENVP));
    if (cwd != NULL)
        g_subprocess_launcher_set_cwd(launcher, cwd);
    {
        char joined[2048];
        g_snprintf(joined, sizeof(joined), "%s %s (cwd=%s)",
                   cli, target_path, cwd != NULL ? cwd : "(hereda)");
        gui_dbg("spawn", joined);
    }
    app->process = g_subprocess_launcher_spawnv(launcher, (const char * const *)argv, &error);
    g_object_unref(launcher);
    gui_dbg("spawn ->", app->process != NULL ? "OK"
                                             : (error != NULL ? error->message
                                                              : "fallo desconocido"));
    g_free(cli);

    if (app->process == NULL) {
        append_output(app,
                      "Error: no se encontró el CLI `tensorlang`.\n"
                      "Dejalo junto a tensorlang-gui.exe, instalalo con cargo install --path . --force,\n"
                      "(o definí la variable TENSORLANG_CLI con su ruta)\n",
                      -1);
        if (error != NULL) {
            append_output(app, error->message, -1);
            append_output(app, "\n", 1);
            g_error_free(error);
        }
        cleanup_run(app);
        set_status(app, "Error al ejecutar.");
        return FALSE;
    }

    /* stdin queda abierto: la barra Entrada le escribe lineas al
       programa cuando este llama a input(). */
    app->input_stream = g_subprocess_get_stdin_pipe(app->process);
    if (app->input_bar != NULL) {
        gtk_editable_set_text(GTK_EDITABLE(app->input_entry), "");
        gtk_widget_set_visible(app->input_bar, TRUE);
    }

    append_output(app, banner, -1);
    set_status(app, "Ejecutando…");
    gtk_widget_set_sensitive(app->run_button, FALSE);

    GInputStream *out_stream = g_subprocess_get_stdout_pipe(app->process);
    GInputStream *err_stream = g_subprocess_get_stderr_pipe(app->process);
    app->open_streams = 0;
    if (out_stream != NULL)
        app->open_streams++;
    if (err_stream != NULL)
        app->open_streams++;

    if (app->open_streams == 0) {
        g_subprocess_wait_async(app->process, NULL, on_process_wait, app);
    } else {
        if (out_stream != NULL)
            start_stream_thread(app, out_stream, "tl-stdout");
        if (err_stream != NULL)
            start_stream_thread(app, err_stream, "tl-stderr");
    }
    return TRUE;
}

static void run_program(App *app)
{
    if (app->closing || app->editor == NULL)
        return;
    if (app->process != NULL) {
        set_status(app, "Ya hay un programa en ejecución.");
        return;
    }

    char *source = buffer_text(app->editor);
    char *program = with_end(source);
    g_free(source);

    char *tmpl = g_build_filename(g_get_tmp_dir(),
                                  "tensorlang-gui-XXXXXX", NULL);
    int fd = g_mkstemp(tmpl);
    if (fd < 0) {
        append_output(app, "Error: no se pudo crear el archivo temporal.\n", -1);
        g_free(program);
        g_free(tmpl);
        return;
    }
    g_close(fd, NULL);
    GError *write_error = NULL;
    if (!g_file_set_contents(tmpl, program, -1, &write_error)) {
        append_output(app, "Error: no se pudo escribir el temporal.\n", -1);
        if (write_error != NULL) {
            append_output(app, write_error->message, -1);
            append_output(app, "\n", 1);
            g_error_free(write_error);
        }
        g_unlink(tmpl);
        g_free(program);
        g_free(tmpl);
        return;
    }
    g_free(program);
    app->tmp_path = tmpl;

    if (!spawn_cli(app, app->tmp_path, NULL, "\n--- Ejecutar tensorlang ---\n")) {
        return;
    }
}

/* ---------------- shell: /run, /list, /cd (estilo VMC) ---------------- */

static void shell_print(App *app, const char *text)
{
    append_output(app, text, -1);
    append_output(app, "\n", 1);
}

static void update_shell_prompt(App *app)
{
    if (app->shell_prompt == NULL || app->shell_cwd == NULL)
        return;
    char *text = g_strdup_printf("%s> ", app->shell_cwd);
    gtk_label_set_text(GTK_LABEL(app->shell_prompt), text);
    g_free(text);
}

static gboolean shell_exec(App *app, const char *segment)
{
    char *seg = g_strdup(segment);
    g_strstrip(seg);
    if (seg[0] == '\0') {
        g_free(seg);
        return TRUE;
    }
    if (seg[0] != '/') {
        char *msg =
            g_strdup_printf("Error: comando desconocido '%s' (probá /help)\n", seg);
        append_output(app, msg, -1);
        g_free(msg);
        g_free(seg);
        return FALSE;
    }
    char *arg = seg + strlen(seg);
    char *space = strchr(seg, ' ');
    if (space != NULL) {
        *space = '\0';
        arg = space + 1;
        while (*arg == ' ' || *arg == '\t')
            arg++;
        char *end = arg + strlen(arg);
        while (end > arg && isspace((unsigned char)end[-1]))
            *--end = '\0';
    }
    const char *cmd = seg;
    gboolean ok = TRUE;
    if (strcmp(cmd, "/run") == 0) {
        if (arg[0] == '\0') {
            shell_print(app, "Error: uso: /run <archivo>");
            ok = FALSE;
        } else if (app->process != NULL) {
            shell_print(app, "Error: ya hay un programa en ejecución.");
            ok = FALSE;
        } else {
            char *abs_path = g_canonicalize_filename(arg, app->shell_cwd);
            if (!g_file_test(abs_path, G_FILE_TEST_IS_REGULAR)) {
                char *msg = g_strdup_printf("Error: no existe el archivo '%s'\n", arg);
                append_output(app, msg, -1);
                g_free(msg);
                ok = FALSE;
            } else {
                char *banner = g_strdup_printf("\n--- /run %s ---\n", abs_path);
                ok = spawn_cli(app, abs_path, app->shell_cwd, banner);
                g_free(banner);
            }
            g_free(abs_path);
        }
    } else if (strcmp(cmd, "/cd") == 0) {
        if (arg[0] == '\0') {
            char *msg = g_strdup_printf("Carpeta actual: %s\n", app->shell_cwd);
            append_output(app, msg, -1);
            g_free(msg);
        } else {
            char *abs_path = g_canonicalize_filename(arg, app->shell_cwd);
            if (!g_file_test(abs_path, G_FILE_TEST_IS_DIR)) {
                char *msg = g_strdup_printf("Error: no se pudo ir a '%s'\n", arg);
                append_output(app, msg, -1);
                g_free(msg);
                ok = FALSE;
            } else {
                g_free(app->shell_cwd);
                app->shell_cwd = abs_path;
                abs_path = NULL;
                update_shell_prompt(app);
                char *msg = g_strdup_printf("Carpeta actual: %s\n", app->shell_cwd);
                append_output(app, msg, -1);
                g_free(msg);
            }
            g_free(abs_path);
        }
    } else if (strcmp(cmd, "/list") == 0) {
        const char *target = arg;
        if (strcmp(target, "files") == 0) {
            target = "";
        } else if (strncmp(target, "files ", 6) == 0) {
            target += 6;
            while (*target == ' ' || *target == '\t')
                target++;
        }
        char *dir = NULL;
        if (target[0] == '\0')
            dir = g_strdup(app->shell_cwd);
        else
            dir = g_canonicalize_filename(target, app->shell_cwd);
        GError *error = NULL;
        GDir *dir_handle = g_dir_open(dir, 0, &error);
        if (dir_handle == NULL) {
            char *msg = g_strdup_printf("Error: no se pudo listar '%s': %s\n", dir,
                                        error ? error->message : "?");
            append_output(app, msg, -1);
            g_free(msg);
            if (error != NULL)
                g_error_free(error);
            ok = FALSE;
        } else {
            GPtrArray *lines = g_ptr_array_new_with_free_func(g_free);
            const char *name;
            while ((name = g_dir_read_name(dir_handle)) != NULL) {
                char *full = g_build_filename(dir, name, NULL);
                const char *suffix = g_file_test(full, G_FILE_TEST_IS_DIR) ? "\\" : "";
                char *line = g_strdup_printf("%s%s\n", name, suffix);
                g_ptr_array_add(lines, line);
                g_free(full);
            }
            g_dir_close(dir_handle);
            if (lines->len == 0) {
                shell_print(app, "(carpeta vacia)");
            } else {
                g_ptr_array_sort(lines, (GCompareFunc)g_strcmp0);
                for (guint i = 0; i < lines->len; i++)
                    append_output(app, (const char *)g_ptr_array_index(lines, i), -1);
            }
            g_ptr_array_free(lines, TRUE);
        }
        g_free(dir);
    } else if (strcmp(cmd, "/help") == 0) {
        append_output(app,
                      "Comandos shell:\n"
                      "  /run <archivo>      Ejecuta un archivo .tlang\n"
                      "  /list files [ruta]  Lista los archivos de la carpeta actual (o de <ruta>)\n"
                      "  /cd <ruta>          Cambia la carpeta actual\n"
                      "  /help               Esta ayuda\n"
                      "  /exit               Cierra esta barra\n",
                      -1);
    } else if (strcmp(cmd, "/exit") == 0 || strcmp(cmd, "/quit") == 0 ||
               strcmp(cmd, "/salir") == 0) {
        if (app->shell_bar != NULL)
            gtk_widget_set_visible(app->shell_bar, FALSE);
        if (app->editor != NULL)
            gtk_widget_grab_focus(app->editor);
    } else {
        char *msg =
            g_strdup_printf("Error: comando desconocido '%s' (probá /help)\n", seg);
        append_output(app, msg, -1);
        g_free(msg);
        ok = FALSE;
    }
    g_free(seg);
    return ok;
}

static void run_shell_line(App *app, const char *line)
{
    char **parts = g_strsplit(line, "&&", -1);
    for (int i = 0; parts[i] != NULL; i++) {
        if (!shell_exec(app, parts[i]))
            break;
    }
    g_strfreev(parts);
}

static void on_shell_entry_activate(GtkEntry *entry, gpointer user_data)
{
    App *app = (App *)user_data;
    const char *text = gtk_editable_get_text(GTK_EDITABLE(entry));
    char *line = g_strdup(text);
    gtk_editable_set_text(GTK_EDITABLE(entry), "");
    run_shell_line(app, line);
    g_free(line);
    if (app->shell_bar != NULL && gtk_widget_get_visible(app->shell_bar))
        gtk_widget_grab_focus(app->shell_entry);
}

static gboolean on_shell_key(GtkEventControllerKey *controller, guint keyval,
                             guint keycode, GdkModifierType state,
                             gpointer user_data)
{
    (void)controller;
    (void)keycode;
    (void)state;
    App *app = (App *)user_data;
    if (keyval == GDK_KEY_Escape) {
        if (app->shell_bar != NULL)
            gtk_widget_set_visible(app->shell_bar, FALSE);
        if (app->editor != NULL)
            gtk_widget_grab_focus(app->editor);
        return TRUE;
    }
    return FALSE;
}

static void on_config_dialog_destroy(GtkWidget *window, gpointer user_data)
{
    App *app = (App *)user_data;
    (void)window;
    app->config_dialog = NULL;
}

static void on_config_close_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    gtk_window_destroy(GTK_WINDOW(user_data));
}

/* Configuraciones: muestra los entornos instalados junto al exe de
 * la GUI (los que el Setup puede dejar: Default GTK4, Nuklear,
 * tkinter y el CLI). Solo lectura: para cambiar de interfaz se
 * reinstala eligiendo otra en el Setup. */
static void on_config_menu_clicked(GtkButton *button, gpointer user_data)
{
    App *app = (App *)user_data;
    GtkWidget *win, *box, *grid, *title, *hint, *close_btn;
    char *dir;
    int row;
    static const struct {
        const char *name;
        const char *rel;
    } envs[] = {
        {"CLI (tensorlang.exe)", "tensorlang.exe"},
        {"Default (GTK4)", "tensorlang-gui.exe"},
        {"Nuklear", "tensorlang-nuklear.exe"},
        {"tkinter (Python)", "gui_tk/tensorlang_tk.py"},
    };
    (void)button;
    if (app->shell_popover != NULL)
        gtk_popover_popdown(GTK_POPOVER(app->shell_popover));
    if (app->config_dialog != NULL)
    {
        gtk_window_present(GTK_WINDOW(app->config_dialog));
        return;
    }

    win = gtk_window_new();
    app->config_dialog = win;
    gtk_window_set_title(GTK_WINDOW(win), "Configuraciones");
    gtk_window_set_default_size(GTK_WINDOW(win), 460, 300);
    gtk_window_set_modal(GTK_WINDOW(win), TRUE);
    if (app->window != NULL)
        gtk_window_set_transient_for(GTK_WINDOW(win), GTK_WINDOW(app->window));
    g_signal_connect(win, "destroy", G_CALLBACK(on_config_dialog_destroy), app);

    box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_margin_start(box, 16);
    gtk_widget_set_margin_end(box, 16);
    gtk_widget_set_margin_top(box, 16);
    gtk_widget_set_margin_bottom(box, 16);
    gtk_window_set_child(GTK_WINDOW(win), box);

    title = gtk_label_new("Environment");
    gtk_widget_add_css_class(title, "title-2");
    gtk_label_set_xalign(GTK_LABEL(title), 0.0);
    gtk_box_append(GTK_BOX(box), title);

    hint = gtk_label_new("Entornos detectados junto a la GUI (los que haya instalado el Setup). Para instalar otro, reinstalá y elegilo ahí.");
    gtk_label_set_xalign(GTK_LABEL(hint), 0.0);
    gtk_label_set_wrap(GTK_LABEL(hint), TRUE);
    gtk_box_append(GTK_BOX(box), hint);

    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 8);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 16);
    gtk_box_append(GTK_BOX(box), grid);

    dir = gui_exe_dir();
    for (row = 0; row < 4; row++)
    {
        char *full = g_build_filename(dir, envs[row].rel, NULL);
        gboolean present = g_file_test(full, G_FILE_TEST_EXISTS);
        GtkWidget *name_l = gtk_label_new(envs[row].name);
        GtkWidget *state_l = gtk_label_new(present ? "Instalado" : "No instalado");
        GtkWidget *path_l = gtk_label_new(present ? full : "");
        gtk_label_set_xalign(GTK_LABEL(name_l), 0.0);
        gtk_label_set_xalign(GTK_LABEL(path_l), 0.0);
        gtk_label_set_ellipsize(GTK_LABEL(path_l), PANGO_ELLIPSIZE_MIDDLE);
        gtk_grid_attach(GTK_GRID(grid), name_l, 0, row, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), state_l, 1, row, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), path_l, 2, row, 1, 1);
        gtk_widget_set_hexpand(path_l, TRUE);
        g_free(full);
    }
    g_free(dir);

    close_btn = gtk_button_new_with_label("Cerrar");
    gtk_widget_set_halign(close_btn, GTK_ALIGN_END);
    g_signal_connect(close_btn, "clicked", G_CALLBACK(on_config_close_clicked), win);
    gtk_box_append(GTK_BOX(box), close_btn);

    gtk_window_present(GTK_WINDOW(win));
}

static void on_shell_menu_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->shell_popover != NULL)
        gtk_popover_popdown(GTK_POPOVER(app->shell_popover));
    if (app->shell_bar != NULL) {
        gtk_widget_set_visible(app->shell_bar, TRUE);
        gtk_widget_grab_focus(app->shell_entry);
    }
}

static void on_input_entry_activate(GtkEntry *entry, gpointer user_data)
{
    App *app = (App *)user_data;
    const char *text = gtk_editable_get_text(GTK_EDITABLE(entry));
    char *line = g_strdup_printf("%s\n", text);
    gtk_editable_set_text(GTK_EDITABLE(entry), "");
    if (app->input_stream != NULL) {
        GError *error = NULL;
        if (!g_output_stream_write_all(app->input_stream, line, strlen(line),
                                       NULL, NULL, &error)) {
            append_output(app, "Error al enviar la entrada: ", -1);
            append_output(app, error ? error->message : "?", -1);
            append_output(app, "\n", 1);
            if (error != NULL)
                g_error_free(error);
            app->input_stream = NULL;
        }
    }
    g_free(line);
}

/* ---------------- archivo: abrir / guardar / nuevo ---------------- */

static void load_path_into_editor(App *app, const char *path)
{
    if (app->closing || app->editor == NULL)
        return;
    char *contents = NULL;
    gsize length = 0;
    GError *error = NULL;
    if (!g_file_get_contents(path, &contents, &length, &error)) {
        char *msg = g_strdup_printf("Error al abrir '%s': %s\n", path,
                                    error ? error->message : "?");
        append_output(app, msg, -1);
        g_free(msg);
        if (error != NULL)
            g_error_free(error);
        return;
    }
    app->loading = TRUE;
    GtkTextBuffer *buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->editor));
    gtk_text_buffer_set_text(buffer, contents, (gssize)length);
    app->loading = FALSE;
    g_free(contents);

    g_free(app->path);
    app->path = g_strdup(path);
    update_title(app);
    set_status(app, "Archivo cargado.");
}

static void save_to_path(App *app, const char *path)
{
    if (app->closing || app->editor == NULL)
        return;
    char *text = buffer_text(app->editor);
    GError *error = NULL;
    if (!g_file_set_contents(path, text, -1, &error)) {
        char *msg = g_strdup_printf("Error al guardar '%s': %s\n", path,
                                    error ? error->message : "?");
        append_output(app, msg, -1);
        g_free(msg);
        if (error != NULL)
            g_error_free(error);
    } else {
        g_free(app->path);
        app->path = g_strdup(path);
        update_title(app);
        set_status(app, "Guardado.");
    }
    g_free(text);
}

static void on_open_done(GObject *dialog_object, GAsyncResult *result,
                         gpointer user_data)
{
    App *app = (App *)user_data;
    GError *error = NULL;
    GFile *file = gtk_file_dialog_open_finish(GTK_FILE_DIALOG(dialog_object),
                                              result, &error);
    /* GIR Gtk-4.0: self transfer-ownership="none" (no "full"): la ref
       del caller se suelta aca tras finish, nunca tras open(). */
    g_object_unref(dialog_object);
    if (app->closing) {
        if (file != NULL)
            g_object_unref(file);
        if (error != NULL)
            g_error_free(error);
        return;
    }
    if (file == NULL) {
        if (error != NULL) {
            if (!g_error_matches(error, GTK_DIALOG_ERROR, GTK_DIALOG_ERROR_DISMISSED))
                set_status(app, "Apertura cancelada o con error.");
            g_error_free(error);
        }
        return;
    }
    char *path = g_file_get_path(file);
    if (path != NULL)
        load_path_into_editor(app, path);
    g_free(path);
    g_object_unref(file);
}

static void open_file(App *app)
{
    if (app->closing || app->window == NULL)
        return;
    GtkFileDialog *dialog = gtk_file_dialog_new();
    gtk_file_dialog_set_title(dialog, "Abrir programa TensorLang");
    gtk_file_dialog_open(dialog, GTK_WINDOW(app->window), NULL, on_open_done, app);
    /* Sin unref aca: la ref se libera en on_open_done tras *_finish. */
}

static void on_save_done(GObject *dialog_object, GAsyncResult *result,
                         gpointer user_data)
{
    App *app = (App *)user_data;
    GError *error = NULL;
    GFile *file = gtk_file_dialog_save_finish(GTK_FILE_DIALOG(dialog_object),
                                              result, &error);
    /* Idem open: ref del caller liberada tras finish, no tras save(). */
    g_object_unref(dialog_object);
    if (app->closing) {
        if (file != NULL)
            g_object_unref(file);
        if (error != NULL)
            g_error_free(error);
        return;
    }
    if (file == NULL) {
        if (error != NULL) {
            if (!g_error_matches(error, GTK_DIALOG_ERROR, GTK_DIALOG_ERROR_DISMISSED))
                set_status(app, "Guardado cancelado o con error.");
            g_error_free(error);
        }
        return;
    }
    char *path = g_file_get_path(file);
    if (path != NULL)
        save_to_path(app, path);
    g_free(path);
    g_object_unref(file);
}

static void save_as_file(App *app)
{
    if (app->closing || app->window == NULL)
        return;
    GtkFileDialog *dialog = gtk_file_dialog_new();
    gtk_file_dialog_set_title(dialog, "Guardar programa TensorLang");
    if (app->path != NULL) {
        GFile *initial = g_file_new_for_path(app->path);
        gtk_file_dialog_set_initial_file(dialog, initial);
        g_object_unref(initial);
    }
    gtk_file_dialog_save(dialog, GTK_WINDOW(app->window), NULL, on_save_done, app);
    /* Sin unref aca: la ref se libera en on_save_done tras *_finish. */
}

static void save_file(App *app)
{
    if (app->path != NULL)
        save_to_path(app, app->path);
    else
        save_as_file(app);
}

static void new_file(App *app)
{
    if (app->closing || app->editor == NULL)
        return;
    if (app->process != NULL)
        return;
    app->loading = TRUE;
    GtkTextBuffer *buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->editor));
    gtk_text_buffer_set_text(buffer, "", 0);
    app->loading = FALSE;
    clear_output(app);
    g_clear_pointer(&app->path, g_free);
    update_title(app);
    set_status(app, "Nuevo programa. Todo programa termina en <end>.");
}

/* ---------------- acciones de botones / atajos ---------------- */

static void on_new_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    new_file(app);
}

static void on_open_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    open_file(app);
}

static void on_save_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    save_file(app);
}

static void on_run_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    run_program(app);
}

static void on_clear_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    clear_output(app);
}

static gboolean on_run_action(GtkWidget *widget, GVariant *parameter,
                              gpointer user_data)
{
    (void)widget;
    (void)parameter;
    App *app = (App *)user_data;
    if (app->closing)
        return TRUE;
    run_program(app);
    return TRUE;
}

static gboolean on_save_action(GtkWidget *widget, GVariant *parameter,
                               gpointer user_data)
{
    (void)widget;
    (void)parameter;
    App *app = (App *)user_data;
    if (app->closing)
        return TRUE;
    save_file(app);
    return TRUE;
}

static void on_buffer_changed(GtkTextBuffer *buffer, gpointer user_data)
{
    (void)buffer;
    App *app = (App *)user_data;
    if (app->closing)
        return;
    apply_syntax_highlight(app);
    if (!app->loading)
        set_status(app, "Editado… (Ctrl+Return para ejecutar)");
}

/* ---------------- ventana principal ---------------- */

static GtkWidget *make_button(const char *icon, const char *tooltip,
                              GCallback callback, App *app)
{
    GtkWidget *button = gtk_button_new_from_icon_name(icon);
    gtk_widget_set_tooltip_text(button, tooltip);
    g_signal_connect(button, "clicked", callback, app);
    return button;
}

static GtkWidget *make_scrolled_text(gboolean monospace_editable)
{
    GtkWidget *view = gtk_text_view_new();
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(view), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(view), GTK_WRAP_WORD_CHAR);
    gtk_widget_set_hexpand(view, TRUE);
    gtk_widget_set_vexpand(view, TRUE);
    if (!monospace_editable)
        gtk_text_view_set_editable(GTK_TEXT_VIEW(view), FALSE);

    GtkWidget *scroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), view);
    return scroll;
}

static void on_window_destroy(GtkWidget *widget, gpointer user_data)
{
    (void)widget;
    App *app = (App *)user_data;
    app->closing = TRUE;
    if (app->process != NULL)
        g_subprocess_force_exit(app->process);
    app->window = NULL;
    app->editor = NULL;
    app->output = NULL;
    app->status = NULL;
    app->run_button = NULL;
    app->input_stream = NULL;
    g_clear_pointer(&app->shell_cwd, g_free);
    /* Tags owned por el buffer (no se unrefean): solo anular punteros. */
    app->tag_comment = NULL;
    app->tag_keyword = NULL;
    app->tag_string = NULL;
    app->tag_number = NULL;
    app->tag_function = NULL;
}

static void activate(GtkApplication *application, gpointer user_data)
{
    (void)user_data;
    App *app = g_new0(App, 1);

    GtkCssProvider *css = gtk_css_provider_new();
    gtk_css_provider_load_from_string(
        css,
        "window, .background { background-color: #0D1117; color: #C9D1D9; }"
        "headerbar { background-color: #010409; color: #C9D1D9;"
        "  border-bottom: 1px solid #30363D; }"
        "headerbar button { background-color: #161B22; color: #C9D1D9;"
        "  border: 1px solid #30363D; }"
        "headerbar button:hover { background-color: #21262D; }"
        "headerbar button#run { background-color: #FFFFFF; color: #000000;"
        "  border-color: #FFFFFF; }"
        "headerbar button#run:hover { background-color: #E0E0E0; }"
        "button#newfile image { color: #000000; }"
        "button#openfile image { color: #F2B705; }"
        "button#savefile image { color: #1FA637; }"
        "button#copy-code image { color: #000000; }"
        "button { background-color: #161B22; color: #C9D1D9;"
        "  border: 1px solid #30363D; }"
        "button:hover { background-color: #21262D; }"
        "button#clear-output { background-color: #161B22; background-image: none;"
        "  box-shadow: none; color: #C9D1D9; border: 1px solid #30363D;"
        "  padding: 4px 10px; }"
        "button#shell-item { background-color: #000000; background-image: none;"
        "  border: 1px solid #FFFFFF; border-radius: 6px; }"
        "button#shell-item image { color: #FFFFFF; }"
        "button#shell-item label { color: #FFFFFF; }"
        "button#clear-output:hover { background-color: #21262D;"
        "  background-image: none; }"
        "textview { font-family: monospace; font-size: 11pt; color: #C9D1D9;"
        "  caret-color: #C9D1D9; }"
        "textview#editor { background-color: #161B22; }"
        "textview#output { background-color: #0A0E14; }"
        "textview selection { background-color: #264F78; color: #FFFFFF; }"
        "paned > separator { background-color: #30363D; }"
        "scrollbar trough { background-color: #0D1117; }"
        "label { color: #C9D1D9; }");
    gtk_style_context_add_provider_for_display(
        gdk_display_get_default(), GTK_STYLE_PROVIDER(css),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    /* Fuga intencional (1 objeto): no soltar el provider del display;
       vive toda la vida de la app. */

    app->window = gtk_application_window_new(application);
    gtk_window_set_default_size(GTK_WINDOW(app->window), 920, 660);
    g_signal_connect(app->window, "destroy",
                     G_CALLBACK(on_window_destroy), app);

    GtkHeaderBar *header = GTK_HEADER_BAR(gtk_header_bar_new());
    gtk_header_bar_set_title_widget(header, gtk_label_new("TensorLang AFT"));
    gtk_window_set_titlebar(GTK_WINDOW(app->window), GTK_WIDGET(header));

    GtkWidget *new_button = make_button("document-new-symbolic", "Nuevo",
                                        G_CALLBACK(on_new_clicked), app);
    GtkWidget *open_button = make_button("document-open-symbolic", "Abrir…",
                                         G_CALLBACK(on_open_clicked), app);
    GtkWidget *save_button = make_button("document-save-symbolic",
                                         "Guardar (Ctrl+S)",
                                         G_CALLBACK(on_save_clicked), app);
    app->run_button = make_button("media-playback-start-symbolic",
                                  "Ejecutar con tensorlang (Ctrl+Return)",
                                  G_CALLBACK(on_run_clicked), app);
    gtk_widget_set_name(new_button, "newfile");
    gtk_widget_set_name(open_button, "openfile");
    gtk_widget_set_name(save_button, "savefile");
    gtk_widget_set_name(app->run_button, "run");
    GtkWidget *menu_button = gtk_menu_button_new();
    gtk_menu_button_set_icon_name(GTK_MENU_BUTTON(menu_button), "open-menu-symbolic");
    gtk_widget_set_tooltip_text(menu_button, "Menu");
    GtkWidget *menu_pop = gtk_popover_new();
    app->shell_popover = menu_pop;
    GtkWidget *menu_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    GtkWidget *shell_item = gtk_button_new();
    gtk_widget_set_name(shell_item, "shell-item");
    GtkWidget *shell_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *shell_icon = gtk_image_new_from_icon_name("utilities-terminal-symbolic");
    GtkWidget *shell_label = gtk_label_new("Shell");
    gtk_box_append(GTK_BOX(shell_row), shell_icon);
    gtk_box_append(GTK_BOX(shell_row), shell_label);
    gtk_button_set_child(GTK_BUTTON(shell_item), shell_row);
    gtk_widget_set_tooltip_text(shell_item, "Abrir la shell (/run, /list, /cd)");
    g_signal_connect(shell_item, "clicked", G_CALLBACK(on_shell_menu_clicked), app);
    gtk_box_append(GTK_BOX(menu_box), shell_item);

    GtkWidget *config_item = gtk_button_new();
    gtk_widget_set_name(config_item, "shell-item");
    GtkWidget *config_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *config_icon = gtk_image_new_from_icon_name("preferences-system-symbolic");
    GtkWidget *config_label = gtk_label_new("Configuraciones");
    gtk_box_append(GTK_BOX(config_row), config_icon);
    gtk_box_append(GTK_BOX(config_row), config_label);
    gtk_button_set_child(GTK_BUTTON(config_item), config_row);
    gtk_widget_set_tooltip_text(config_item, "Configuraciones: entornos instalados");
    g_signal_connect(config_item, "clicked", G_CALLBACK(on_config_menu_clicked), app);
    gtk_box_append(GTK_BOX(menu_box), config_item);
    gtk_popover_set_child(GTK_POPOVER(menu_pop), menu_box);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu_button), menu_pop);
    gtk_header_bar_pack_start(GTK_HEADER_BAR(header), menu_button);
    gtk_header_bar_pack_start(GTK_HEADER_BAR(header), new_button);
    gtk_header_bar_pack_start(GTK_HEADER_BAR(header), open_button);
    gtk_header_bar_pack_start(GTK_HEADER_BAR(header), save_button);
    gtk_header_bar_pack_end(GTK_HEADER_BAR(header), app->run_button);

    GtkWidget *body = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_window_set_child(GTK_WINDOW(app->window), body);

    GtkWidget *paned = gtk_paned_new(GTK_ORIENTATION_VERTICAL);
    gtk_box_append(GTK_BOX(body), paned);
    gtk_widget_set_vexpand(paned, TRUE);
    gtk_paned_set_position(GTK_PANED(paned), 380);

    GtkWidget *editor_scroll = make_scrolled_text(TRUE);
    app->editor = gtk_scrolled_window_get_child(GTK_SCROLLED_WINDOW(editor_scroll));
    gtk_widget_set_name(app->editor, "editor");
    gtk_header_bar_pack_start(header, create_copy_code_button(GTK_TEXT_VIEW(app->editor)));
    gtk_paned_set_start_child(GTK_PANED(paned), editor_scroll);

    GtkWidget *bottom = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    GtkWidget *output_header = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *out_label = gtk_label_new("Salida");
    gtk_label_set_xalign(GTK_LABEL(out_label), 0.0f);
    gtk_widget_set_hexpand(out_label, TRUE);
    GtkWidget *clear_button = gtk_button_new_with_label("Limpiar salida");
    gtk_widget_set_name(clear_button, "clear-output");
    gtk_widget_set_tooltip_text(clear_button,
                                "Limpiar la salida (logs de ejecución)");
    g_signal_connect(clear_button, "clicked",
                     G_CALLBACK(on_clear_clicked), app);
    gtk_box_append(GTK_BOX(output_header), out_label);
    gtk_box_append(GTK_BOX(output_header), clear_button);
    gtk_box_append(GTK_BOX(bottom), output_header);
    GtkWidget *output_scroll = make_scrolled_text(FALSE);
    app->output = gtk_scrolled_window_get_child(GTK_SCROLLED_WINDOW(output_scroll));
    gtk_widget_set_name(app->output, "output");
    gtk_box_append(GTK_BOX(bottom), output_scroll);
    gtk_paned_set_end_child(GTK_PANED(paned), bottom);

    app->shell_cwd = g_get_current_dir();
    if (app->shell_cwd == NULL)
        app->shell_cwd = g_strdup(".");
    app->shell_bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_widget_set_margin_start(app->shell_bar, 8);
    gtk_widget_set_margin_end(app->shell_bar, 8);
    gtk_widget_set_margin_top(app->shell_bar, 4);
    gtk_widget_set_margin_bottom(app->shell_bar, 2);
    gtk_widget_set_visible(app->shell_bar, FALSE);
    app->shell_prompt = gtk_label_new("");
    update_shell_prompt(app);
    app->shell_entry = gtk_entry_new();
    gtk_widget_set_hexpand(app->shell_entry, TRUE);
    gtk_entry_set_placeholder_text(
        GTK_ENTRY(app->shell_entry),
        "Comandos: /run <archivo>   /list files   /cd <ruta>   (&& encadena, Esc oculta)");
    g_signal_connect(app->shell_entry, "activate",
                     G_CALLBACK(on_shell_entry_activate), app);
    GtkEventController *shell_keys = gtk_event_controller_key_new();
    g_signal_connect(shell_keys, "key-pressed", G_CALLBACK(on_shell_key), app);
    gtk_widget_add_controller(app->shell_entry, shell_keys);
    gtk_box_append(GTK_BOX(app->shell_bar), app->shell_prompt);
    gtk_box_append(GTK_BOX(app->shell_bar), app->shell_entry);
    gtk_box_append(GTK_BOX(body), app->shell_bar);

    app->input_bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_widget_set_margin_start(app->input_bar, 8);
    gtk_widget_set_margin_end(app->input_bar, 8);
    gtk_widget_set_margin_top(app->input_bar, 2);
    gtk_widget_set_margin_bottom(app->input_bar, 2);
    gtk_widget_set_visible(app->input_bar, FALSE);
    GtkWidget *input_label = gtk_label_new("Entrada:");
    app->input_entry = gtk_entry_new();
    gtk_widget_set_hexpand(app->input_entry, TRUE);
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->input_entry),
                                   "Linea para input() del programa (Enter envia)");
    g_signal_connect(app->input_entry, "activate",
                     G_CALLBACK(on_input_entry_activate), app);
    gtk_box_append(GTK_BOX(app->input_bar), input_label);
    gtk_box_append(GTK_BOX(app->input_bar), app->input_entry);
    gtk_box_append(GTK_BOX(body), app->input_bar);

    app->status = gtk_label_new("Listo. Todo programa termina en <end>.");
    gtk_label_set_xalign(GTK_LABEL(app->status), 0.0f);
    gtk_box_append(GTK_BOX(body), app->status);

    GtkTextBuffer *editor_buffer =
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->editor));
    app->tag_comment = gtk_text_buffer_create_tag(
        editor_buffer, "syntax-comment", "foreground", "#8B949E", "style",
        PANGO_STYLE_ITALIC, NULL);
    app->tag_keyword = gtk_text_buffer_create_tag(
        editor_buffer, "syntax-keyword", "foreground", "#FF7B72", NULL);
    app->tag_string = gtk_text_buffer_create_tag(
        editor_buffer, "syntax-string", "foreground", "#A5D6FF", NULL);
    app->tag_number = gtk_text_buffer_create_tag(
        editor_buffer, "syntax-number", "foreground", "#79C0FF", NULL);
    app->tag_function = gtk_text_buffer_create_tag(
        editor_buffer, "syntax-function", "foreground", "#D2A8FF", NULL);
    g_signal_connect(editor_buffer, "changed",
                     G_CALLBACK(on_buffer_changed), app);

    GtkShortcutController *shortcuts =
        GTK_SHORTCUT_CONTROLLER(gtk_shortcut_controller_new());
    gtk_widget_add_controller(app->window, GTK_EVENT_CONTROLLER(shortcuts));
    GtkShortcut *run_shortcut = gtk_shortcut_new(
        gtk_shortcut_trigger_parse_string("Control+Return"),
        gtk_callback_action_new(on_run_action, app, NULL));
    gtk_shortcut_controller_add_shortcut(shortcuts, run_shortcut);
    /* add_shortcut toma ownership del GtkShortcut: no unrefear. */
    GtkShortcut *save_shortcut = gtk_shortcut_new(
        gtk_shortcut_trigger_parse_string("Control+s"),
        gtk_callback_action_new(on_save_action, app, NULL));
    gtk_shortcut_controller_add_shortcut(shortcuts, save_shortcut);
    /* ídem: ownership transferido al controller. */

    update_title(app);

    const char *welcome =
        "// Bienvenido a TensorLang AFT (GTK4)\n"
        "// El modelo mini va en codigo: edita los valores y ejecuta con Ctrl+Return\n"
        "\n"
        "collect tokenizer\n"
        "collect transformer\n"
        "\n"
        "model {\n"
        "    name := \"atom-mini\"\n"
        "    steps := 3\n"
        "    tokens := 1024\n"
        "    layers := 2\n"
        "    d_model := 32\n"
        "}\n"
        "\n"
        "let tok = tokenizer.bpe()\n"
        "tok.train(\"hola hola hola mundo mundo atom\", model.tokens)\n"
        "let ids = tok.encode(\"hola atom\")\n"
        "write(tok.decode(ids))\n"
        "\n"
        "let emb = transformer.embedding(tok.vocab_size(), model.d_model)\n"
        "let pos = transformer.positional(4, model.d_model)\n"
        "let x = transformer.embed(emb, ids) + pos[0]\n"
        "\n"
        "let wq = transformer.linear_layer(model.d_model, model.d_model)\n"
        "let wk = transformer.linear_layer(model.d_model, model.d_model)\n"
        "let wv = transformer.linear_layer(model.d_model, model.d_model)\n"
        "let wo = transformer.linear_layer(model.d_model, model.d_model)\n"
        "let w1 = transformer.linear_layer(model.d_model, 64)\n"
        "let w2 = transformer.linear_layer(64, model.d_model)\n"
        "\n"
        "for step in 0..model.steps {\n"
        "    let y = transformer.block(x, wq, wk, wv, wo, w1, w2)\n"
        "    write(y.shape)\n"
        "}\n"
        "\n"
        "write(model.name)\n"
        "\n"
        "<end>\n";
    app->loading = TRUE;
    gtk_text_buffer_set_text(
        gtk_text_view_get_buffer(GTK_TEXT_VIEW(app->editor)), welcome, -1);
    app->loading = FALSE;

    if (initial_path != NULL)
        load_path_into_editor(app, initial_path);

    gtk_window_present(GTK_WINDOW(app->window));

    /* El editor arranca con el foco del teclado: sin esto hay que
       hacer clic adentro antes de poder escribir o borrar. */
    gtk_window_set_focus(GTK_WINDOW(app->window), app->editor);
    gtk_widget_grab_focus(app->editor);
}

/* La GUI se compila sin consola (-mwindows): --version/--help desde una
 * terminal no verian nada sin pegarse a la consola del padre. Si stdout
 * ya es valido (redirect a archivo/pipe), no se toca. */
static void attach_parent_console(void)
{
#ifdef G_OS_WIN32
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != NULL && h != INVALID_HANDLE_VALUE)
        return;
    if (AttachConsole(ATTACH_PARENT_PROCESS))
    {
        freopen("CONOUT$", "w", stdout);
        freopen("CONOUT$", "w", stderr);
    }
#endif
}

int main(int argc, char **argv)
{
    if (argc > 1 && (strcmp(argv[1], "--version") == 0 ||
                      strcmp(argv[1], "-V") == 0)) {
        attach_parent_console();
        printf("TensorLang GUI 1.6.0 (GTK4, C)\n");
        return 0;
    }
    if (argc > 1 && (strcmp(argv[1], "--help") == 0 ||
                      strcmp(argv[1], "-h") == 0)) {
        attach_parent_console();
        printf("TensorLang GUI 1.6.0 (GTK4, C)\n\n"
               "Uso: tensorlang-gui [archivo.tlang]\n"
               "  Sin argumentos abre con un ejemplo.\n"
               "  --version  muestra la versión\n"
               "  --help     muestra esta ayuda\n");
        return 0;
    }
    if (argc > 2) {
        fprintf(stderr, "Uso: tensorlang-gui [archivo.tlang]\n");
        return 2;
    }
    if (argc == 2)
        initial_path = argv[1];

#ifdef G_OS_WIN32
    /* Instalado: los iconos y loaders viajan junto al exe (share/ y lib/
       de esta carpeta). Se anteponen a las rutas de busqueda de GTK. */
    {
        char exe_path[1024];
        DWORD exe_len = GetModuleFileNameA(NULL, exe_path, sizeof(exe_path));
        char *pkg_dir = NULL;
        if (exe_len > 0 && exe_len < sizeof(exe_path))
            pkg_dir = g_path_get_dirname(exe_path);
        if (pkg_dir != NULL) {
            const char *old = g_getenv("XDG_DATA_DIRS");
            char *value = old != NULL
                              ? g_strdup_printf("%s%c%s", pkg_dir,
                                                G_SEARCHPATH_SEPARATOR, old)
                              : g_strdup(pkg_dir);
            g_setenv("XDG_DATA_DIRS", value, TRUE);
            g_free(value);
            char *loaders = g_build_filename(pkg_dir, "lib", "gdk-pixbuf-2.0",
                                             "2.10.0", "loaders", NULL);
            if (g_file_test(loaders, G_FILE_TEST_IS_DIR))
                g_setenv("GDK_PIXBUF_MODULEDIR", loaders, TRUE);
            g_free(loaders);
            g_free(pkg_dir);
        }
    }
    /* La GUI se compila sin consola (-mwindows), pero el subproceso
     * del CLI necesita que este proceso tenga una: sin consola,
     * GLib pierde el stdout/stderr del hijo en Windows (el programa
     * corre y termina con código 0, pero Salida queda vacía). Se
     * aloca una consola oculta solo si no había ninguna (lanzada
     * desde una terminal se respeta la suya, visible). */
    if (GetConsoleWindow() == NULL && AllocConsole())
        ShowWindow(GetConsoleWindow(), SW_HIDE);
#endif

    GtkApplication *application = gtk_application_new(
        "org.tensorlang.Gui", G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(application, "activate", G_CALLBACK(activate), NULL);
    /* El archivo inicial ya se parseo a mano (initial_path): no dejar
       que GApplication lo trate como archivo a abrir. */
    char *app_argv[] = {argv[0], NULL};
    int status = g_application_run(G_APPLICATION(application), 1, app_argv);
    g_object_unref(application);
    return status;
}
