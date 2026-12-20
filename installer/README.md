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

- La GUI GTK4 necesita las DLLs de GTK en el `PATH` (el instalador
  no las copia; ver `gui/README.md`). Para abrirla sin el instalador
  se usa `.\run.ps1` desde `E:\tensorlang\gui`.
- No se incluye el notebook math (`run.math`, que usa el engine Python
  de MathNote/SymPy); es opcional.
- Rutas fuente ajustadas en el archivo: la CLI está en
  `%USERPROFILE%\.cargo\bin\tensorlang.exe` y la GUI en
  `E:\tensorlang\gui\tensorlang-gui.exe`.
