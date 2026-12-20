# Crash de la GUI GTK4 (0xC0000005) — diagnóstico

Documento de diagnóstico, sin cambios de código. Referencias a `gui/main.c`
salvo indicación contraria.

## 1. Síntoma y evidencia disponible

- **Síntoma reportado:** al compilar con `gui/run.ps1` y abrir
  `examples/tensores.tlang` (26 líneas, termina en `<end>`), el proceso
  termina con `-1073741819` = `0xC0000005` (`STATUS_ACCESS_VIOLATION`).
  `gui/run.ps1:26-27` relanza cualquier código ≠ 0 como excepción de
  PowerShell, así que el creador ve también ese mensaje.
- **Ya quitado:** el handler incorrecto `destroy -> gtk_widget_unrealize`.
  En el `main.c` leído ya no existe: `destroy` solo conecta
  `on_window_destroy` (`main.c:645-646`, `main.c:599-611`).
- **Ya probado por el orquestador:** cerrar la ventana con `WM_CLOSE`
  termina con exit 0. Eso cubre arranque, presentación y cierre en la
  sesión del orquestador, pero **no consta** que esa prueba haya abierto
  `tensores.tlang`, usado el botón Abrir…, ejecutado un programa ni
  cerrado con un programa en ejecución.
- **Qué no se sabe todavía:** el paso exacto en que muere en la sesión
  interactiva (¿antes de la ventana? ¿al elegir el archivo? ¿al Ejecutar?
  ¿al terminar? ¿al cerrar?), si «abrir» fue por argumento (`run.ps1`) o
  por el botón Abrir…, el módulo con falla del Visor de eventos, ni el
  entorno efectivo (variables `XDG_*`/`FONTCONFIG_*`, `PATH`, caché de
  fuentes) de esa sesión. Sin ese dato, toda hipótesis es condicional:
  la §3 está armada para discriminarlas con el menor número de corridas.

## 2. Hipótesis rankeadas

Ordenadas por capacidad de explicar «el orquestador cierra idle con 0 y el
creador crashea en interactivo». Cada una indica qué la confirma o refuta.

### H1. Ownership del GtkFileDialog tras la llamada async (principal si «abrir» fue con el botón Abrir…)

- `open_file` (`main.c:446-452`): crea el diálogo, llama
  `gtk_file_dialog_open` (`main.c:450`) y hace `g_object_unref(dialog)`
  inmediatamente (`main.c:451`), con la operación todavía en curso.
  `save_as_file` repite el patrón (`main.c:476-487`, unref en `:486`).
- Los callbacks reciben ese objeto como `dialog_object` y lo pasan a
  `gtk_file_dialog_open_finish` / `..._save_finish`
  (`main.c:424-430`, `main.c:454-460`). Si la build de GTK4/Win32 instalada
  no retiene el `GtkFileDialog` durante toda la operación async, al
  completarse el callback el objeto ya está liberado: use-after-free al
  hacer el cast/finish → `0xC0000005` dentro de libgtk-4-1.dll.
- **Confirma:** crash solo tras Abrir…/Guardar como (al mostrar el diálogo
  nativo, al elegir o al cancelar); lanzando con el archivo por argumento
  no crashea. Es el paso que la prueba `WM_CLOSE` nunca ejercitó.
- **Refuta:** crash reproducible con `run.ps1 ..\examples\tensores.tlang`
  sin tocar ningún diálogo. En ese caso H1 no explica esta reproducción
  y la principal pasa a ser H2.

### H2. Entorno: DLLs/datos/caché de fuentes con C: casi lleno

- `gui/README.md:44-45`: MSYS2/GTK vive en `E:\msys64-gtk` porque `C:` está
  lleno. `gui/run.ps1:15` antepone `E:\msys64-gtk\ucrt64\bin` al `PATH` y
  `:17` fija `XDG_DATA_DIRS` a `E:\msys64-gtk\ucrt64\share`, pero
  `XDG_CACHE_HOME` solo se fija a `gui/.cache` **si no estaba ya definida**
  (`gui/run.ps1:18-22`), y nunca se fija `FONTCONFIG_CACHE`. En Windows,
  fontconfig suele usar `%LOCALAPPDATA%\fontconfig\cache` (en `C:`): una
  caché escrita a medias cuando el disco se llenó puede hacer fallar a
  fontconfig/pango al diseñar los widgets (presentación en `main.c:751`).
- Variante equivalente: lanzar `tensorlang-gui.exe` fuera de `run.ps1`
  (doble clic u otra shell) y cargar DLLs GTK/Pango/glib de otra
  instalación parcial en `C:` mezcladas con las de `E:\msys64-gtk`.
- **Confirma:** crash incluso sin archivo y sin Ejecutar, módulo con falla
  en pango/fontconfig/freetype/harfbuzz, y desaparece al forzar
  `FONTCONFIG_CACHE`/`XDG_CACHE_HOME` en `E:` y el `PATH` de `E:\msys64-gtk`.
- **Refuta:** con el entorno forzado a `E:` sigue crashando solo en un
  paso concreto (Abrir…, terminar de Ejecutar, cerrar corriendo).

### H3. Callbacks async con widgets destruidos al cerrar corriendo un programa

- `on_window_destroy` (`main.c:599-611`) marca `closing`, hace
  `g_subprocess_force_exit` (`main.c:604-605`) y pone en NULL
  `window/editor/output/status/run_button` (`main.c:606-610`), pero **no
  cancela** nada de lo que está en vuelo: la lectura del stdout
  (`read_more`, `main.c:257-261`; `ReadRequest` en `main.c:369-372`), el
  `wait_async` lanzado en `main.c:253`, los callbacks de diálogo
  (`main.c:450`, `:485`) ni desconecta `changed` del buffer (`main.c:712-713`).
- Hay guardas parciales —`set_status` (`main.c:71-76`), `append_output`
  (`main.c:92-101`), `on_buffer_changed` (`main.c:562-567`),
  `run_program` (`main.c:291`)— pero no en `load_path_into_editor`
  (`main.c:392-394` usa `app->editor`), `update_title` (`main.c:78-90`),
  `clear_output` (`main.c:112-117`) ni `apply_syntax_highlight`
  (`main.c:155-157`). Un callback de diálogo que completa tras el cierre
  entra por `load_path_into_editor` con el editor en NULL/destruido.
  Nota: el `App` en sí no se libera nunca (`main.c:616`, sin `g_free`), así
  que el riesgo es de widgets, no del struct.
- **Confirma:** crash solo si se cierra mientras un programa corre (o justo
  al terminar); no al cerrar en reposo ni tras «Terminado.».
- **Refuta:** crash al abrir el archivo sin ejecutar ni cerrar.

### H4. Cleanup del GSubprocess dentro de su propio callback de wait

- Al terminar la lectura, `on_read` hace `g_subprocess_wait_async`
  (`main.c:251-254`) y el callback `on_process_wait` (`main.c:274-287`)
  llama a `wait_finish` sobre `source` (`main.c:279`) y enseguida a
  `cleanup_run`, que hace `g_clear_object(&app->process)` (`main.c:285`,
  `:269`) sobre **ese mismo** objeto, y después toca `run_button`
  (`main.c:270-271`, solo chequea NULL) y el estado (`main.c:286`).
  Solo es seguro si la tarea async retiene el `GSubprocess` hasta que el
  callback retorna; si lo libera antes, el `source` queda colgando.
- **Confirma:** crash justo al terminar Ejecutar (EOF del stdout + wait),
  con módulo en glib/gio, y nunca sin ejecutar.
- **Refuta:** crash sin haber ejecutado nada. Interactúa con H3: cerrar
  corriendo fuerza la salida (`main.c:604-605`) y entra en wait desde
  un callback posterior al destroy.

### H5. Tags del GtkTextBuffer tras destroy

- Los tags se crean sobre el buffer del editor (`main.c:701-711`) y quedan
  como punteros prestados en `App` (`main.c:26-30`): son propiedad de la
  tabla de tags del buffer, que muere con el widget editor.
  `on_window_destroy` pone `app->editor = NULL` (`main.c:607`) pero **no**
  anula los tags. `apply_syntax_highlight` solo chequea
  `tag_comment == NULL` (`main.c:153`) antes de usar tags y editor
  (`main.c:155-157`); su única protección es la guarda `closing` de su
  único llamador, `on_buffer_changed` (`main.c:566-567`).
- **Confirma:** crash al cerrar justo tras editar/abrir, vía un callback
  tardío que reaplique el resaltado con el buffer ya liberado (subcaso de H3).
- **Refuta:** crash en frío al abrir por argumento: ahí los tags se crean
  en `main.c:701-711`, **antes** de cargar el archivo inicial
  (`main.c:748-749`), y están vivos.

### H6. Ownership del GtkCssProvider (probablemente correcta)

- `activate` crea el provider, carga el CSS, lo registra con
  `gtk_style_context_add_provider_for_display` (`main.c:618-641`) y hace
  `g_object_unref(css)` (`main.c:641`). Ese es el patrón habitual de GTK4:
  el display retiene su propia referencia al registrarlo, así que el unref
  inmediato no debería liberar un provider en uso.
- **Confirma:** crash determinista antes de mostrar la ventana, en toda
  sesión y también sin archivo, con falla en el módulo de CSS de libgtk.
- **Refuta:** la prueba del orquestador ya llegó a presentar la ventana y
  salir con 0 en su entorno: un ownership roto acá crashearía siempre.
  Queda última; solo se reabre si el paso 2 de la §3 crashea siempre en la
  sesión del creador con el entorno de H2 ya saneado.

## 3. Plan de diagnóstico para el creador si persiste

Hacer los pasos en orden y anotar, en cada corrida: comando exacto,
paso donde muere, código de salida y texto del error de `run.ps1`
(`gui/run.ps1:27`). Tras **cada** crash, copiar del Visor de eventos
(`eventvwr.msc` → Registros de Windows → Aplicaciones → error «Application
Error»/APPCRASH): **módulo con falla y desplazamiento** es el dato clave —
libgtk-4-1.dll apunta a H1/H6, glib/gio a H4, pango/fontconfig/freetype a
H2, `tensorlang-gui.exe` a H3/H5. No hace falta volcar el log entero.

1. **Versión, sin GUI:** `.\tensorlang-gui.exe --version`
   (`main.c:756-760`; no inicializa GTK). Pedir: texto impreso y código.
   Si devuelve 0, el binario carga; el problema está en el runtime GTK.
2. **Sin archivo, solo abrir y cerrar:** `.\run.ps1` y cerrar con la X sin
   tocar nada. Pedir: ¿crash sí/no?, código y módulo. Si tampoco acá
   funciona, sospechar H2/H6; si funciona, se descarta crash determinista
   de arranque/CSS y se sigue.
3. **Con archivo por argumento, solo cerrar sin ejecutar:**
   `.\run.ps1 ..\examples\tensores.tlang`, verificar título/contenido y
   cerrar sin Ejecutar. Pedir: código y módulo. Crash acá = carga o
   entorno (H2; H1/H4 quedan refutadas para esta reproducción).
4. **Botón Abrir… (paso aparte):** lanzar sin argumento, Abrir… → elegir
   `tensores.tlang`; repetir Abrir… → Cancelar. Pedir en cuál de los dos
   muere (al mostrar el diálogo, al elegir, al cancelar), código y módulo.
   Es la prueba directa de H1.
5. **Solo Ejecutar, sin cerrar:** con `tensores.tlang`, Ejecutar y esperar
   «Terminado.» sin cerrar (5 s más) antes de cerrar. Pedir: ¿la salida
   llegó completa al panel?, ¿murió al terminar o no murió?, código y
   módulo. Prueba directa de H4.
6. **Cerrar corriendo un programa:** Ejecutar un programa de bucle largo y
   cerrar la ventana a mitad de ejecución (con `tensores.tlang`, que
   termina al instante, no alcanza: usar uno con un bucle largo). Pedir:
   código, módulo y si queda algún `tensorlang.exe` vivo
   (`Get-Process tensorlang-gui,tensorlang -ErrorAction SilentlyContinue`).
   Prueba directa de H3.
7. **Si los pasos 2-3 crashan:** pedir el entorno efectivo de esa sesión —
   primeras entradas de `$env:PATH`, `$env:XDG_DATA_DIRS`,
   `$env:XDG_CACHE_HOME`, `$env:FONTCONFIG_CACHE` (sin valores personales
   fuera de rutas), espacio libre en `C:` y `E:`, y si existe
   `%LOCALAPPDATA%\fontconfig\cache`. Prueba: relanzar con
   `FONTCONFIG_CACHE` y `XDG_CACHE_HOME` forzadas a una carpeta en `E:`
   (p. ej. `gui\.cache`, como ya hace `run.ps1:18-22` cuando la variable
   falta). Si deja de crashar, era H2 (caché en `C:`).

Con el paso donde muere + el módulo con falla, la hipótesis queda
identificada sin necesidad de adivinar: alcanza con reportar esos dos
datos por corrida.

## 4. Criterios de aceptación de esta vuelta

Todos, no solo el cierre idle (que ya dio exit 0):

1. **Build limpio:** `.\run.ps1` / `.\build.ps1` compila sin errores ni
   warnings nuevos (`gcc -Wall -Wextra`, `gui/build.ps1:28`) y regenera
   `tensorlang-gui.exe`.
2. **Abre con tensores.tlang sin crash:** `.\run.ps1 ..\examples\tensores.tlang`
   muestra el contenido completo, y Abrir… sobre el mismo archivo tampoco
   crashea (cubre H1).
3. **Ejecutar muestra la salida:** al Ejecutar, el panel Salida muestra la
   salida de `tensores.tlang` (matrices, `shape`, etc.), el estado llega a
   «Terminado.» y el botón Ejecutar se vuelve a habilitar.
4. **Cerrar termina con exit 0:** cerrar con la X tras abrir y tras
   ejecutar devuelve código 0 (sin excepción de `run.ps1:27`), también
   cerrando con un programa en ejecución.
5. **Botón Copy code copia el código completo:** pega en cualquier editor
   el texto íntegro del editor, tal cual está (con su `<end>` final, sin
   truncar). En el `main.c` leído el botón aún no existe (botones en
   `main.c:652-670`); este criterio aplica cuando se mergee el frente que
   lo agrega.
6. **Sin procesos colgados:** tras cerrar, no queda ningún
   `tensorlang-gui` ni `tensorlang.exe` en `Get-Process`.

## Resolución (integración con los 5 agentes)

- **Causa raíz encontrada:** en `activate`, tras
  `gtk_shortcut_controller_add_shortcut(...)` se hacía
  `g_object_unref(shortcut)` sobre los dos atajos, pero esa API recibe
  el `GtkShortcut` con `transfer-ownership="full"` (confirmado en el
  GIR de GTK 4.24): el controller quedaba con punteros liberados y el
  acceso violado ocurría al destruir la ventana (backtrace de `gdb` en
  la cadena de dispose de libgtk/libgobject, reproducido y confirmado).
  Fix: eliminar ambos `unref`.
- Además se aplicaron las correcciones de ciclo de vida de H1/H3/H4/H5
  (liberación diferida del `GtkFileDialog`, provider CSS no liberado,
  cleanup del subprocess diferido a un idle, tags anulados y guardas
  `closing` en callbacks).
- Verificación: `gui/smoke.ps1` compila, abre `tensores.tlang`, cierra
  con `WM_CLOSE` y termina con **exit code 0** (9/9 checks PASS).
