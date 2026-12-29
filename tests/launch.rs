//! Tests de `launch`: el `exec` de TensorLang como bloque
//! (`launch { ... }`) y como código en un stringt
//! (`launch("...")`), con su semántica de scope y propagación de
//! flujo, y la convivencia con variables/funciones llamadas launch.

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
        "tensorlang_launch_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    cmd.arg(&path).stdin(Stdio::null());
    let result = cmd.output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
}

fn assert_error_contains(output: &Output, needle: &str) {
    let stderr = stderr_of(output);
    assert!(
        !output.status.success() && stderr.contains(needle),
        "se esperaba error con {:?}\nexit={:?}\nstdout: {:?}\nstderr: {:?}",
        needle,
        output.status,
        stdout_of(output),
        stderr
    );
}

#[test]
fn bloque_ejecuta_en_orden() {
    let stdout = assert_success(&run_source(
        "bloque",
        "write(\"antes\")\nlaunch {\n    write(\"hola\")\n}\nwrite(\"despues\")\n<end>\n",
    ));
    assert_eq!(stdout, "antes\nhola\ndespues\n");
}

#[test]
fn bloque_comparte_scope() {
    // El exec de Python corre en el scope actual: lo declarado adentro
    // se ve afuera y viceversa.
    let stdout = assert_success(&run_source(
        "scope",
        "let x = 1\nlaunch {\n    x = x + 41\n    let y = 7\n}\nwrite(x, y)\n<end>\n",
    ));
    assert_eq!(stdout, "42 7\n");
}

#[test]
fn string_literal_ejecuta_codigo() {
    let stdout = assert_success(&run_source(
        "strlit",
        "launch(\"write(\\\"desde string\\\")\")\n<end>\n",
    ));
    assert_eq!(stdout, "desde string\n");
}

#[test]
fn anidado_bloque_en_bloque_y_string_en_bloque() {
    let stdout = assert_success(&run_source(
        "anidado",
        "launch {\n    launch {\n        write(\"anidado\")\n    }\n}\n<end>\n",
    ));
    assert_eq!(stdout, "anidado\n");

    let stdout = assert_success(&run_source(
        "strenbloque",
        "launch {\n    launch(\"write(\\\"en bloque\\\")\")\n}\n<end>\n",
    ));
    assert_eq!(stdout, "en bloque\n");
}

#[test]
fn retorno_atraviesa_el_launch() {
    let stdout = assert_success(&run_source(
        "retorno",
        "let f() {\n    launch {\n        return 7\n    }\n    return 1\n}\nwrite(f())\n<end>\n",
    ));
    assert_eq!(stdout, "7\n");
}

#[test]
fn break_atraviesa_el_launch() {
    let stdout = assert_success(&run_source(
        "break",
        "for i in 0..5 {\n    launch {\n        when i == 2 {\n            break\n        }\n        write(i)\n    }\n}\nwrite(\"fin\")\n<end>\n",
    ));
    assert_eq!(stdout, "0\n1\nfin\n");
}

#[test]
fn error_de_sintaxis_en_el_string() {
    let output = run_source("synerr", "launch(\"write(\")\n<end>\n");
    assert_error_contains(&output, "launch: error de sintaxis");
}

#[test]
fn no_pisa_variable_ni_funcion_launch() {
    // `launch` es contextual: una variable y una función propias con
    // ese nombre siguen funcionando (la forma string es solo con
    // literal entre paréntesis).
    let stdout = assert_success(&run_source(
        "convive",
        "let launch = 5\nwrite(launch)\n<end>\n",
    ));
    assert_eq!(stdout, "5\n");

    let stdout = assert_success(&run_source(
        "convivefn",
        "let launch() {\n    write(\"desde funcion\")\n}\nlaunch()\n<end>\n",
    ));
    assert_eq!(stdout, "desde funcion\n");
}

#[test]
fn check_estatico_acepta_launch() {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_launchchk_{}_{}_{}.tlang",
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, "launch {\n    write(\"x\")\n}\n<end>\n").expect("escribir");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tensorlang"));
    cmd.arg("check").arg(&path).stdin(Stdio::null());
    let output = cmd.output().expect("check");
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "check: {:?} {:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    // Y tocar stdin no molesta (el proceso no lo lee).
    let _ = std::io::stdout().flush();
}
