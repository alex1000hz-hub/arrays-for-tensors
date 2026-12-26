# TensorLang GUI (GTK4 en C)

Ventana GTK4 escrita en C para programar en TensorLang sin consola:
editor de codigo arriba, salida del programa abajo.

## Que hace

- Editor de texto con fuente monoespaciada (`.tlang`), con
  resaltado de sintaxis en vivo (ver **Tema** abajo).
- **Ejecutar** (boton blanco en la barra de titulo o `Ctrl+Return`): guarda el buffer en un
  temporal (agrega `<end>` si falta), corre el CLI `tensorlang` y
  vuelca stdout **y stderr** en el panel **Salida**, en vivo. Si el
  programa termina con codigo distinto de 0 se agrega
  `[El programa terminó con código N]` al final de la salida y el estado
  muestra `Terminado con código N.` (los errores de sintaxis o de
  ejecucion del CLI ya no quedan ocultos).
- Abrir / guardar / guardar como (`Ctrl+S`), nuevo y botón **Limpiar salida**
  en el panel **Salida** (borra los logs mostrados de la última ejecución).
- Boton de copiar (icono de copiar en negro, en la barra de titulo): copia todo el código del editor al portapapeles, listo para pegar en otro lado.
- **Shell** (menu hamburguesa, esquina superior izquierda -> **Shell**): abre una barra de comandos sobre el estado donde se escriben `/run <archivo>`, `/list files` y `/cd <ruta>` (encadenables con `&&`); la salida va al panel **Salida**. `Esc` o `/exit` la oculta. Tras `/cd`, `/run archivo` alcanza con el nombre del archivo.
- **Configuraciones** (mismo menú, debajo de Shell): abre el diálogo de configuraciones con la sección **Environment**, que lista los entornos instalados junto a la GUI (CLI, Default GTK4, Nuklear, tkinter) detectados en disco, con su ruta. Solo lectura: para cambiar de interfaz se reinstala eligiendo otra en el Setup.
- **Entrada para `input()`**: mientras corre un programa aparece la barra **Entrada:** sobre el estado; escribís una línea y Enter se la envía al programa (su prompt se ve en **Salida**).
- **Modelo mini en codigo**: al abrir sin archivo, el editor trae un
  modelo mini escrito en TensorLang: un bloque `model { ... }` con
  `name` entre comillas, `steps`, `tokens`, `layers` y `d_model`, que
  el propio codigo usa vía `model.steps`, `model.tokens`, etc. El
  mismo programa completo vive en
  [`../examples/modelo_mini.tlang`](../examples/modelo_mini.tlang):
  se cambian los valores en el codigo y se vuelve a ejecutar.
- Acepta un archivo al arrancar: `tensorlang-gui mi_programa.tlang`.
- **`--version` / `--help` visibles desde terminal**: el binario se
  compila sin consola (`-mwindows`), así que al arrancar se pega a la
  consola del padre (`AttachConsole`); si stdout ya está redirigido a
  archivo o pipe no se toca. `--version` imprime
  `TensorLang GUI <versión>`.

## Icono y version del exe

`build.ps1` compila los recursos con `windres` (`app.rc`) antes de
linkear:

- `tensorlang.ico` — icono propio (5 tamaños: 16/32/48/64/256, cuadrado
  azul con el grid 3×3 del tensor). Es el que ven Escritorio, menú
  Inicio y «Aplicaciones instaladas».
- `VERSIONINFO` — `FileVersion`/`ProductVersion` 1.5.14.0, ProductName
  TensorLang (visible en Propiedades del archivo de Windows).

## Diagnostico: log de spawn

Si la GUI no encuentra el CLI o falla al lanzarlo, definir la variable
de entorno `TENSORLANG_GUI_DEBUG_LOG` con la ruta de un archivo y
repetir la acción:

```powershell
$env:TENSORLANG_GUI_DEBUG_LOG = "$env:TEMP\tg.log"
.\tensorlang-gui.exe mi_programa.tlang
Get-Content "$env:TEMP\tg.log"
```

El archivo acumula una línea por evento: qué ruta resolvió
`resolve_cli` (env `TENSORLANG_CLI` / junto al exe / `~/.cargo/bin` /
`PATH`) y el resultado del spawn (OK o el mensaje de error de GLib).
Apagado por defecto: sin la variable no escribe nada.

## Tema

Tema oscuro estilo GitHub, aplicado con un `GtkCssProvider` en
`main.c` más tags de color en el buffer del editor:

| Elemento | Color |
|---|---|
| Fondo principal / barra de título | `#0D1117` / `#010409` |
| Fondo del editor / de la salida | `#161B22` / `#0A0E14` |
| Texto principal | `#C9D1D9` |
| Comentarios (`//`) | `#8B949E` (itálica) |
| Keywords (`let`, `when`, `collect`, `for`, …) | `#FF7B72` |
| Strings | `#A5D6FF` |
| Números | `#79C0FF` |
| Funciones (identificador seguido de `(`) | `#D2A8FF` |
| Bordes / separadores | `#30363D` |
| Botón Ejecutar (fondo) | `#FFFFFF` (texto `#000000`) |
| Icono Guardar (flecha de descarga) | figura verde `#1FA637` |
| Icono Nuevo (papel con +) | figura negra `#000000` |
| Icono Abrir (carpeta) | figura amarilla `#F2B705` |
| Icono copiar (sin texto) | negro `#000000` |

## Requisitos

- MSYS2 con el entorno **UCRT64** y estos paquetes:
  `mingw-w64-ucrt-x86_64-gcc`, `mingw-w64-ucrt-x86_64-pkgconf`,
  `mingw-w64-ucrt-x86_64-gtk4`.
- El CLI de TensorLang: **ya no hace falta cargo para usar la GUI**.
  La GUI lo busca, en este orden: la variable de entorno
  `TENSORLANG_CLI`; **junto al exe de la GUI** (`tensorlang.exe` en
  la misma carpeta — asi lo deja el instalador/ZIP de la web, sin
  instalar nada mas); `%USERPROFILE%\.cargo\bin\tensorlang.exe`
  (el de `cargo install --path . --force`); y por ultimo el `PATH`.
- En Windows, el spawn del CLI via `GSubprocess` usa los helpers
  `gspawn-win64-helper.exe` (+ variante `-console`) de GLib, que
  busca junto a `libglib` o en el `PATH`. El instalador/ZIP los
  incluye junto a la GUI: sin ellos, en una maquina sin MSYS2 en
  el `PATH`, Ejecutar falla con «Failed to execute helper
  program» aunque el `tensorlang.exe` este al lado.

En esta maquina, MSYS2/GTK vive en `E:\msys64-gtk` porque `C:` esta
lleno. Se puede cambiar con `-MsyRoot`.

## Compilar y correr

Desde esta carpeta (`gui/`), en PowerShell:

```powershell
.\build.ps1                 # genera tensorlang-gui.exe
.\run.ps1                   # compila y abre la GUI (DLLs en el PATH)
.\run.ps1 ..\examples\tensores.tlang
```

Alternativa con make (dentro de una shell UCRT64 de MSYS2):

```sh
make
./tensorlang-gui.exe
```

Para que arranque sin `run.ps1`, el binario necesita las DLL de GTK en
el `PATH` (la carpeta `ucrt64\bin` del MSYS2 usado).

## Si la GUI se cierra sola

Esta version incluye correcciones de ciclo de vida en el cierre.
Si el cierre con fallo persiste (por ejemplo, `exit -1073741819`),
conviene aislar en que paso ocurre antes de reportarlo:

1. Ejecutar `.\build.ps1` y confirmar que compila sin errores.
2. Probar `tensorlang-gui.exe --version` (deberia responder sin abrir ventana).
3. Abrir la GUI sin archivo y cerrarla.
4. Abrir con `tensores.tlang` (por ejemplo, `.\run.ps1 ..\examples\tensores.tlang`) y solo cerrarla, sin ejecutar.
5. Abrir la GUI y solo pulsar **Ejecutar**, sin cerrarla enseguida.
6. Revisar el Visor de eventos de Windows (Registros de Windows >
   Aplicacion) y buscar el evento «Fallo de aplicacion»: anotar el
   nombre del modulo con falla y el codigo para reportarlo junto con
   el paso en que fallo (3, 4 o 5).

## Limitaciones de esta primera version

- La salida se limita a mostrar el texto; no hay debugger ni terminal
  integrada.

## Archivos

| Archivo | Que es |
|---|---|
| `main.c` | Toda la GUI (GTK4, C11, sin dependencias extra) |
| `copy_code.c` | Modulo del boton **Copy code**: copia todo el codigo del editor al portapapeles (GTK4/GDK clipboard) |
| `copy_code.h` | Declaracion del modulo del boton **Copy code** |
| `build.ps1` | Compila con el gcc de MSYS2 UCRT64 (incluye `windres` para icono/versión) |
| `app.rc` | Recursos del exe: icono + `VERSIONINFO` |
| `tensorlang.ico` | Icono propio de la GUI (5 tamaños) |
| `run.ps1` | Compila y lanza con las DLL en el PATH |
| `Makefile` | Equivalente con `make` en UCRT64 |
