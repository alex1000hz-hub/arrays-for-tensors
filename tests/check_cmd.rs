//! Tests del comando `tensorlang check <archivo>`: chequeo estático
//! (sintaxis + etapa de compilación + funciones definidas) sin
//! ejecutar nada del programa.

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
        "tensorlang_check_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::write(&path, source).expect("escribir programa temporal");
    path
}

fn run_check(path: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg("check")
        .arg(path)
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
fn check_ok_y_no_ejecuta() {
    // Si el programa se ejecutara, crearía el archivo de pesos y
    // imprimiría por stdout además del OK del comando.
    let datos = std::env::temp_dir().join(format!(
        "tensorlang_check_datos_{}_{}.pesos",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    let ruta = datos.to_string_lossy().replace('\\', "/");
    let path = temp_tlang(
        "ok",
        &format!(
            "collect formats\nlet f = formats.formats(\"pesos\")\nf.guardar(\"{}\", [var([[1.0]])])\nwrite(\"no deberia verse\")\n<end>\n",
            ruta
        ),
    );
    let output = run_check(&path);
    assert!(
        output.status.success(),
        "check falló: stdout={:?} stderr={:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    assert!(
        stdout_of(&output).contains("OK"),
        "stdout: {:?}",
        stdout_of(&output)
    );
    assert!(
        !stdout_of(&output).contains("no deberia verse"),
        "el programa no debió ejecutarse: {:?}",
        stdout_of(&output)
    );
    assert!(
        !datos.exists(),
        "check no debe ejecutar el programa (creó {})",
        datos.display()
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn check_division_cero_es_error_de_compilacion() {
    let path = temp_tlang("div_cero", "let x = 1 / 0\n<end>\n");
    let output = run_check(&path);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("tiempo de compilación"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn check_funcion_indefinida_es_error() {
    let path = temp_tlang("indefinida", "foo(1)\n<end>\n");
    let output = run_check(&path);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("función no definida"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn check_builtins_e_imports_ok() {
    // semilla/write son builtins; formats entra por comodín y
    // `formato` por el binding de collect vía rango completo.
    let path = temp_tlang(
        "builtins",
        "of formats collect *\nsemilla(42)\nlet f = formato(\"pesos\")\nwrite(f.extension())\n<end>\n",
    );
    let output = run_check(&path);
    assert!(
        output.status.success(),
        "check falló: stdout={:?} stderr={:?}",
        stdout_of(&output),
        stderr_of(&output)
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn check_error_de_sintaxis() {
    let path = temp_tlang("sintaxis", "let x = \n<end>\n");
    let output = run_check(&path);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("Error"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_file(&path);
}
