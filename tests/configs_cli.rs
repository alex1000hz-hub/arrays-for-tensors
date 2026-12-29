//! Tests de `<<configs>>` en CLI: sentencia del lenguaje, subcomando
//! `tensorlang <<configs>> [/environment]`, sección desconocida y
//! uso dentro del REPL/shell interactivo.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_source(label: &str, source: &str) -> Output {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_cfg_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar el binario tensorlang")
}

fn run_repl(input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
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

#[test]
fn sentencia_environment() {
    let output = run_source("stmt_env", "<<configs>>\n/environment\n<<end>>\n<end>\n");
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("Environment:"), "stdout: {:?}", stdout);
    assert!(
        stdout.contains("CLI (tensorlang.exe): Instalado"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn sentencia_vacia_imprime_todo() {
    let output = run_source("stmt_vacio", "<<configs>>\n<<end>>\n<end>\n");
    assert!(output.status.success(), "exit {:?}", output.status);
    let stdout = stdout_of(&output);
    assert!(stdout.contains("TensorLang"), "stdout: {:?}", stdout);
    assert!(stdout.contains("Environment:"), "stdout: {:?}", stdout);
}

#[test]
fn cli_sin_secciones() {
    let output = run_bin(&["<<configs>>"]);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("Environment:"), "stdout: {:?}", stdout);
    assert!(stdout.contains("tensorlang.exe"), "stdout: {:?}", stdout);
}

#[test]
fn cli_con_environment() {
    let output = run_bin(&["<<configs>>", "/environment"]);
    assert!(output.status.success(), "exit {:?}", output.status);
    let stdout = stdout_of(&output);
    assert!(
        stdout.contains("CLI (tensorlang.exe): Instalado"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn cli_subargumento_malo_es_uso() {
    let output = run_bin(&["<<configs>>", "/foo"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(
        stderr_of(&output).contains("uso:"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn seccion_desconocida_es_error() {
    let output = run_source("desconocida", "<<configs>>\n/foo\n<<end>>\n<end>\n");
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("desconocida"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn repl_configs_y_environment() {
    // Sentencia en el buffer (con su <end>) + comando shell suelto.
    let output = run_repl("<<configs>>\n/environment\n<<end>>\n<end>\n/environment\n");
    let stdout = stdout_of(&output);
    assert!(
        stdout.contains("Environment:"),
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );
    assert!(
        stdout.contains("CLI (tensorlang.exe): Instalado"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn configs_despues_de_una_expresion() {
    // Regresión VMC: tras una sentencia-expresión, el `<` de
    // `<<configs>>` no debe parsearse como operador menor-que.
    let output = run_source(
        "tras_expr",
        "write(\"antes\")\n<<configs>>\n/environment\n<<end>>\nwrite(\"despues\")\n<end>\n",
    );
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("antes"), "stdout: {:?}", stdout);
    assert!(stdout.contains("Environment:"), "stdout: {:?}", stdout);
    assert!(stdout.contains("despues"), "stdout: {:?}", stdout);
}
