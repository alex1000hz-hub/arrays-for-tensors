//! Tests del comando `tensorlang test <archivo>`: bloques
//! `test "nombre" { ... }` que no corren en la corrida normal y
//! corren aislados (con setup compartido) bajo `test`.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_tlang(label: &str, source: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path: PathBuf = std::env::temp_dir().join(format!(
        "tensorlang_itest_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, source).expect("escribir programa temporal");
    path
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar el binario tensorlang")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn todos_pasan_y_setup_compartido() {
    // Lo de afuera de los tests es setup compartido (base).
    let path = temp_tlang(
        "pasan",
        concat!(
            "let base = 10\n",
            "test \"suma\" {\n",
            "    assert(base + 1 == 11)\n",
            "}\n",
            "test \"otra\" {\n",
            "    write(\"hola\")\n",
            "}\n",
            "<end>\n",
        ),
    );
    let output = run_bin(&["test", path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("PASS: suma"), "stdout: {:?}", stdout);
    assert!(stdout.contains("PASS: otra"), "stdout: {:?}", stdout);
    assert!(stdout.contains("hola"), "stdout: {:?}", stdout);
    assert!(stdout.contains("2/2 tests pasaron"), "stdout: {:?}", stdout);
}

#[test]
fn uno_falla_y_sigue_con_exit_1() {
    let path = temp_tlang(
        "falla",
        concat!(
            "test \"falla\" {\n",
            "    assert(1 == 2, \"boom\")\n",
            "}\n",
            "test \"pasa\" {\n",
            "    assert(true)\n",
            "}\n",
            "<end>\n",
        ),
    );
    let output = run_bin(&["test", path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    assert!(!output.status.success(), "se esperaba exit != 0");
    let stdout = stdout_of(&output);
    assert!(stdout.contains("FAIL: falla"), "stdout: {:?}", stdout);
    assert!(stdout.contains("boom"), "stdout: {:?}", stdout);
    assert!(stdout.contains("PASS: pasa"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1/2 tests pasaron"), "stdout: {:?}", stdout);
}

#[test]
fn el_bloque_test_no_corre_en_run_normal() {
    let path = temp_tlang(
        "normal",
        concat!(
            "write(\"principal\")\n",
            "test \"no corre\" {\n",
            "    write(\"no deberia verse\")\n",
            "}\n",
            "<end>\n",
        ),
    );
    let output = run_bin(&[path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "exit {:?} stdout={:?} stderr={:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "principal\n");
}

#[test]
fn check_acepta_bloques_test() {
    let path = temp_tlang(
        "check_test",
        concat!(
            "let doble(n) { return n * 2 }\n",
            "test \"doble\" {\n",
            "    assert(doble(21) == 42)\n",
            "}\n",
            "<end>\n",
        ),
    );
    let output = run_bin(&["check", path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "check falló: stdout={:?} stderr={:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
}

#[test]
fn test_sin_bloques_es_cero_de_cero() {
    let path = temp_tlang("sin_tests", "write(1)\n<end>\n");
    let output = run_bin(&["test", path.to_str().unwrap()]);
    let _ = fs::remove_file(&path);
    // Sin bloques no hay nada que correr: OK con 0/0 (el setup sí corrió).
    assert!(output.status.success(), "exit {:?}", output.status);
    assert!(
        stdout_of(&output).contains("0/0 tests pasaron"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}
