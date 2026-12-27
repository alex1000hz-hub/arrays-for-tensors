#!/usr/bin/env python3
"""TensorLang GUI — variante tkinter (liviana, para equipos sin el
runtime GTK). Misma idea que las otras GUI: editor arriba, botón
Ejecutar, salida abajo con stdout+stderr del CLI en vivo.

Requiere Python 3 con tkinter (casi siempre viene incluido). El CLI
se busca en este orden: $TENSORLANG_CLI, junto a este script
(``../tensorlang.exe`` en la instalación), junto al script, y por
último en el PATH.

Uso: tensorlang_tk.py [archivo.tlang] [--version]
"""
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading

VERSION = "1.6.0"

SAMPLE = 'write("hola mundo")\nwrite(2 + 2)\n'


def resolve_cli():
    env = os.environ.get("TENSORLANG_CLI")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), "tensorlang.exe"),
        os.path.join(here, "tensorlang.exe"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return shutil.which("tensorlang") or "tensorlang"


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--version", "-V"):
        print(f"TensorLang GUI {VERSION} (tkinter, Python)")
        return 0
    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        print(f"TensorLang GUI {VERSION} (tkinter, Python)\n")
        print("Uso: tensorlang_tk.py [archivo.tlang]\n")
        print("  --version  muestra la versión\n")
        print("  --help     muestra esta ayuda\n")
        return 0

    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.title("TensorLang AFT (tkinter)")
    root.geometry("960x640")

    state = {"path": None, "running": False}
    out_queue = queue.Queue()

    toolbar = tk.Frame(root)
    toolbar.pack(side="top", fill="x")

    editor = tk.Text(root, wrap="none", undo=True, font=("Consolas", 11))
    editor.pack(side="top", fill="both", expand=True)
    editor.insert("1.0", SAMPLE)

    out_frame = tk.Frame(root)
    out_frame.pack(side="bottom", fill="both", expand=False)
    tk.Label(out_frame, text="Salida", anchor="w").pack(side="top", fill="x")
    output = tk.Text(out_frame, wrap="word", height=10, state="disabled",
                     font=("Consolas", 11))
    output.pack(side="top", fill="both", expand=True)

    def set_output(text):
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", text)
        output.configure(state="disabled")

    def append_output(text):
        output.configure(state="normal")
        output.insert("end", text)
        output.see("end")
        output.configure(state="disabled")

    def open_file():
        path = filedialog.askopenfilename(
            title="Abrir",
            filetypes=[("Programas TensorLang", "*.tlang"), ("Todos", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                editor.delete("1.0", "end")
                editor.insert("1.0", fh.read())
            state["path"] = path
            root.title(f"TensorLang AFT (tkinter) — {os.path.basename(path)}")
        except OSError as exc:
            messagebox.showerror("Abrir", f"No se pudo leer:\n{exc}")

    def save_to(path):
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(editor.get("1.0", "end-1c"))
            state["path"] = path
            root.title(f"TensorLang AFT (tkinter) — {os.path.basename(path)}")
        except OSError as exc:
            messagebox.showerror("Guardar", f"No se pudo guardar:\n{exc}")

    def save_file():
        if state["path"]:
            save_to(state["path"])
        else:
            save_as()

    def save_as():
        path = filedialog.asksaveasfilename(
            title="Guardar como",
            defaultextension=".tlang",
            filetypes=[("Programas TensorLang", "*.tlang"), ("Todos", "*.*")],
        )
        if path:
            save_to(path)

    def open_config():
        # Configuraciones: entornos instalados junto a la GUI (los que
        # haya dejado el Setup), detectados en disco. Solo lectura.
        win = tk.Toplevel(root)
        win.title("Configuraciones")
        win.geometry("560x280")
        win.transient(root)
        win.grab_set()
        tk.Label(win, text="Environment", font=("", 12, "bold")).pack(
            anchor="w", padx=12, pady=(12, 4))
        tk.Label(
            win,
            text="Detectados junto a la GUI (los del Setup). Para instalar otro, reinstalá y elegilo ahí.",
            wraplength=520,
            justify="left",
        ).pack(anchor="w", padx=12, pady=(0, 10))
        install_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        envs = [
            ("CLI (tensorlang.exe)", "tensorlang.exe"),
            ("Default (GTK4)", "tensorlang-gui.exe"),
            ("Nuklear", "tensorlang-nuklear.exe"),
            ("tkinter (Python)", os.path.join("gui_tk", "tensorlang_tk.py")),
        ]
        grid = tk.Frame(win)
        grid.pack(fill="x", padx=12)
        for i, (name, rel) in enumerate(envs):
            full = os.path.join(install_root, rel)
            present = os.path.isfile(full)
            tk.Label(grid, text=name, anchor="w").grid(
                row=i, column=0, sticky="w", pady=2)
            tk.Label(grid, text="Instalado" if present else "No instalado",
                     anchor="w").grid(row=i, column=1, sticky="w", padx=(12, 0), pady=2)
            tk.Label(grid, text=full if present else "", anchor="w").grid(
                row=i, column=2, sticky="w", padx=(12, 0), pady=2)
        tk.Button(win, text="Cerrar", command=win.destroy).pack(
            anchor="e", padx=12, pady=12)

    def run_program():
        if state["running"]:
            return
        cli = resolve_cli()
        source = editor.get("1.0", "end-1c")
        if "<end>" not in source:
            source += "\n<end>\n"
        fd, tmp = tempfile.mkstemp(suffix=".tlang", prefix="tensorlang_tk_")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(source)
        set_output("")
        run_btn.configure(state="disabled")
        state["running"] = True

        def worker():
            try:
                proc = subprocess.Popen(
                    [cli, tmp],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    out_queue.put(line)
                code = proc.wait()
                if code != 0:
                    out_queue.put(f"\n[El programa terminó con código {code}]\n")
            except OSError as exc:
                out_queue.put(f"[no se pudo ejecutar el CLI: {exc}]\n")
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                out_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()

    def drain_output():
        try:
            while True:
                item = out_queue.get_nowait()
                if item is None:
                    state["running"] = False
                    run_btn.configure(state="normal")
                else:
                    append_output(item)
        except queue.Empty:
            pass
        root.after(50, drain_output)

    tk.Button(toolbar, text="Abrir", command=open_file).pack(side="left", padx=2, pady=2)
    tk.Button(toolbar, text="Guardar", command=save_file).pack(side="left", padx=2, pady=2)
    tk.Button(toolbar, text="Guardar como", command=save_as).pack(side="left", padx=2, pady=2)
    run_btn = tk.Button(toolbar, text="Ejecutar", command=run_program)
    run_btn.pack(side="left", padx=2, pady=2)
    tk.Button(
        toolbar, text="Limpiar salida", command=lambda: set_output("")
    ).pack(side="left", padx=2, pady=2)
    tk.Button(toolbar, text="Configuraciones", command=open_config).pack(
        side="left", padx=2, pady=2)

    if len(sys.argv) > 1:
        try:
            with open(sys.argv[1], encoding="utf-8") as fh:
                editor.delete("1.0", "end")
                editor.insert("1.0", fh.read())
            state["path"] = sys.argv[1]
            root.title(f"TensorLang AFT (tkinter) — {os.path.basename(sys.argv[1])}")
        except OSError:
            pass

    root.after(50, drain_output)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
