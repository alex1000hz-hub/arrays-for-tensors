# Instalador TensorLang

Dos caminos para armar `TensorLang-Setup-<version>.exe`:

1. **`build_setup.ps1` (principal, sin Inno Setup)** — embebe el ZIP de
   la distribución en un stub en C (`setup_stub.c`) con `ld -b binary`,
   igual que el desinstalador (`uninstall_stub.c`). Es el que se usó
   desde la 1.5.14 y el que valida `scripts/check_install.ps1`.
2. **`tensorlang.iss` (alternativa con Inno Setup)** — requiere
   `iscc.exe` de [Inno Setup](https://jrsoftware.org/isinfo.php).

## Compilar el Setup (camino principal)

Primero el ZIP de la distribución (desde la raíz del repo):

```powershell
powershell -NoProfile -File scripts\package_windows.ps1
```

Ese script valida que no falte ninguna pieza (61 DLLs, `lib/`, `share/`,
helpers gspawn, CLI, GUI GTK4, GUI Nuklear y script tkinter) y reabre el
ZIP para comprobarlo. Luego:

```powershell
powershell -NoProfile -File installer\build_setup.ps1
```

Genera `target\TensorLang-Setup-<version>.exe` (lee la versión de
`Cargo.toml`). Parámetros: `-Zip`, `-Out`, `-MsyRoot`.

## Interfaz a instalar (elección en el Setup)

Al correr, el Setup pregunta qué interfaz instalar (diálogo propio,
sin Inno):
- **Default (GTK4, completa)** — el flujo de siempre: GUI GTK4 +
  runtime completo (61 DLLs). Las alternativas no quedan instaladas.
- **Nuklear** — `tensorlang-nuklear.exe` (un solo .exe, sin runtime):
  editor + Ejecutar + salida, con el mismo motor de pipes. No se
  instala la GUI GTK ni su runtime.
- **tkinter** — `gui_tk\tensorlang_tk.py` (Python): la misma idea en
  tkinter, sin runtime GTK. Requiere Python 3 en el PATH
  (`pythonw.exe`); si no está, el Setup avisa y no instala.
- **Solo CLI** — solo `tensorlang.exe` (+ `uninstall.exe`): sin GUI,
  sin runtime, sin accesos directos.
- **Install all** — todo junto: Default + Nuklear + tkinter (con
  accesos extra `TensorLang Nuklear` y `TensorLang tkinter` en el
  Escritorio; el principal apunta a la Default). Requiere Python 3
  igual que tkinter.

La variable `TENSORLANG_SETUP_GUI=default|nuklear|tkinter|cli|all` saltea
el diálogo (instalaciones silenciosas y `scripts/check_install.ps1`,
que verifica los cuatro modos podando lo no elegido).

Las tres interfaces gráficas traen el botón **Configuraciones** con
su sección **Environment** (entornos detectados junto al exe); el
modo Solo CLI no tiene ventana, así que no aplica.

## Qué instala

En `%LOCALAPPDATA%\TensorLang` (sin pedir administrador):

- `tensorlang.exe` (CLI) y `tensorlang-gui.exe` (GUI GTK4), el runtime
  GTK completo (61 DLLs, `lib/` loaders de pixbuf, `share/` iconos,
  `requirements.txt` y los helpers `gspawn-win64-helper[.exe|-console.exe]`).
- **`uninstall.exe`**: desinstalador escrito por el propio Setup.
- Accesos directos **`TensorLang.lnk`** en Escritorio y menú Inicio
  (apuntan a la GUI). Al actualizar borra el acceso legacy
  «TensorLang GUI.lnk» para que no queden duplicados.
- Entrada en **Aplicaciones instaladas** (HKCU Uninstall, sin admin):
  DisplayName, versión, publisher, `UninstallString`, icono.

Modo de prueba automática: con la variable de entorno
`TENSORLANG_SETUP_DIR` apuntando a una carpeta, el Setup instala ahí y
no crea accesos ni registro ni muestra mensajes (lo usa
`scripts/check_install.ps1`).

## El desinstalador

`uninstall_stub.c` (compilado y embebido por `build_setup.ps1`):

1. Pide confirmación (o `--yes`, para tests automáticos).
2. Verifica que no haya procesos de TensorLang corriendo **desde su
   propia carpeta** (Toolhelp32 + `QueryFullProcessImageName`); si los
   hay, pide cerrarlos y sale con 1.
3. Borra los accesos directos **solo si su destino apunta a su carpeta**
   (nunca toca otra instalación).
4. Borra la entrada de registro **solo si el `UninstallString` apunta a
   su carpeta**.
5. Borra la carpeta de instalación: como el propio exe está ahí, difiere
   el `rd` con `ping` (~2 s) pasando la ruta por **variable de entorno**
   (`%TENSORLANG_UNINSTALL_DIR%`): con `CreateProcess`, las comillas
   escapadas `\"` no las entiende `cmd` y el borrado fallaba en silencio.

## Verificación

```powershell
powershell -NoProfile -File scripts\check_install.ps1
```

Instala el Setup en una carpeta temporal **sin MSYS2 ni cargo en el
`PATH`**, verifica contenido y versiones, lanza la GUI instalada, compila
un harness GLib que replica el spawn de la GUI (con helpers debe dar
`TensorLang <versión>`; sin helpers debe fallar con «Failed to execute
helper program»: control negativo que reproduce el bug de la 1.5.13) y
desinstala comprobando que la carpeta desaparezca.

## Notas

- El ZIP/Setup de la web transporta el runtime GTK completo junto a los
  exe. Para abrir la GUI sin instalador se usa `.\run.ps1` desde
  `E:\tensorlang\gui` (pone el `PATH` de MSYS2, por eso en dev el
  helper nunca faltó).
- No se incluye el notebook math (`run.math`, que usa el engine Python
  de MathNote/SymPy); es opcional.
- Alternativa Inno Setup: `iscc.exe /O".." tensorlang.iss` desde
  `installer/`.
