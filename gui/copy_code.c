/*
 * TensorLang GUI — botón "Copy code" (GTK4 en C).
 *
 * Copia todo el contenido del editor al portapapeles.
 * Sin timers ni estado guardado: el callback recibe el
 * editor por user_data. El botón muestra solo el icono
 * de copiar, en negro (CSS button#copy-code en main.c).
 */
#include "copy_code.h"

static void on_copy_code_clicked(GtkButton *button, gpointer user_data)
{
    (void)button;
    if (user_data == NULL)
        return;
    GtkTextView *editor = GTK_TEXT_VIEW(user_data);
    GtkTextBuffer *buffer = gtk_text_view_get_buffer(editor);
    if (buffer == NULL)
        return;
    GdkDisplay *display = gdk_display_get_default();
    if (display == NULL)
        return;
    GdkClipboard *clipboard = gdk_display_get_clipboard(display);
    if (clipboard == NULL)
        return;
    GtkTextIter start, end;
    gtk_text_buffer_get_start_iter(buffer, &start);
    gtk_text_buffer_get_end_iter(buffer, &end);
    char *text = gtk_text_buffer_get_text(buffer, &start, &end, TRUE);
    if (text == NULL)
        return;
    gdk_clipboard_set_text(clipboard, text);
    g_free(text);
}

GtkWidget *create_copy_code_button(GtkTextView *editor)
{
    GtkWidget *button = gtk_button_new_from_icon_name("edit-copy-symbolic");
    gtk_widget_set_name(button, "copy-code");
    gtk_widget_set_tooltip_text(button,
                                "Copiar el código al portapapeles");
    g_signal_connect(button, "clicked",
                     G_CALLBACK(on_copy_code_clicked), editor);
    return button;
}
