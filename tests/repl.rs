//! Tests del modo interactivo (`tensorlang` sin argumentos): los
//! bloques terminados en `<end>`769 comparten UN intérprete, así que
//! variables, funciones y exports persisten entre bloques.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "tensorlang_repl_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    dir
}

fn run_repl(input: &str, cwd: &Path) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("lanzar el binario");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(input.as_bytes())
        .expect("escribir stdin");
    child.wait_with_output().expect("esperar salida")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn has_line(text: &str, expected: &str) -> bool {
    // El prompt (`>>> `/`... `) va sin salto de línea, pegado a la
    // salida del programa: basta con que aparezca como token.
    text.split_whitespace().any(|token| token == expected)
}

#[test]
fn estado_persiste_entre_bloques() {
    let dir = unique_dir("persiste");
    let input = concat!(
        "let x = 40\n",
        "<end>\n",
        "let doble(n) { return n * 2 }\n",
        "<end>\n",
        "write(x + doble(1))\n",
        "<end>\n",
    );
    let output = run_repl(input, &dir);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert!(
        has_line(&stdout_of(&output), "42"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn error_en_un_bloque_no_corta_la_sesion() {
    let dir = unique_dir("error_sesion");
    let input = concat!(
        "write(noexiste)\n",
        "<end>\n",
        "write(\"sigo\")\n",
        "<end>\n"
    );
    let output = run_repl(input, &dir);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert!(
        has_line(&stdout_of(&output), "sigo"),
        "stdout: {:?}",
        stdout_of(&output)
    );
    assert!(
        stderr_of(&output).contains("Error en línea"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn export_en_repl_comparte_estado() {
    let dir = unique_dir("export_repl");
    fs::write(
        dir.join("hijo.tlang"),
        "let doble(n) { return n * 2 }\n<end>\n",
    )
    .expect("escribir hijo");
    let input = "export \"hijo.tlang\"\n<end>\nwrite(doble(21))\n<end>\n";
    let output = run_repl(input, &dir);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert!(
        has_line(&stdout_of(&output), "42"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}
