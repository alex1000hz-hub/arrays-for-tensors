# Instalador TensorLang (Inno Setup)

Archivo: `tensorlang.iss` (fuente .iss).

Requiere [Inno Setup](https://jrsoftware.org/isinfo.php) (`iscc.exe`).

## Compilar

Desde una terminal (cmd) dentro de `E:\tensorlang\installer`:

```sh
iscc.exe /O".." tensorlang.iss
```

Genera `E:\tensorlang\TensorLang-Setup.exe`.

## Qué instala

- `tensorlang.exe` (CLI) y `tensorlang-gui.exe` (GUI GTK4) en el
  directorio de instalación elegido por el wizard (por defecto
  `{pf}\TensorLang`).
- Menú Inicio: acceso a TensorLang y a TensorLang GUI.

## Notas

- El ZIP/Setup de la web transporta el runtime GTK completo junto a
  los exe (61 DLLs, `lib/`, `share/` y los helpers de spawn de GLib
  `gspawn-win64-helper.exe` + `gspawn-win64-helper-console.exe`, que
  `GSubprocess` necesita para lanzar el CLI en Windows: sin ellos,
  en una máquina sin MSYS2 en el `PATH`, Ejecutar falla con
  «Failed to execute helper program»). Para abrir la GUI sin el
  instalador se usa `.\run.ps1` desde `E:\tensorlang\gui` (pone el
  `PATH` de MSYS2, por eso en dev el helper nunca faltó).
- No se incluye el notebook math (`run.math`, que usa el engine Python
  de MathNote/SymPy); es opcional.
- Rutas fuente ajustadas en el archivo: la CLI está en
  `%USERPROFILE%\.cargo\bin\tensorlang.exe` y la GUI en
  `E:\tensorlang\gui\tensorlang-gui.exe`.
