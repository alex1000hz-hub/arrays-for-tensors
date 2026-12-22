//! Tests del CLI: modo archivo (siempre termina en `<end>`) y modo
//! interactivo (sin argumentos, se ejecuta al escribir `<end>`).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_temp_path(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tensorlang_cli_{}_{}_{}_{}.tlang",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

/// Corre el binario sobre un archivo temporal con el contenido crudo
/// (sin agregar `<end>` automáticamente: así se prueba el requisito).
fn run_file_source(label: &str, source: &str) -> Output {
    let path = unique_temp_path(label);
    fs::write(&path, source).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

/// Corre el binario sin argumentos (interactivo) con stdin por pipe.
fn run_interactive(stdin_data: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ejecutar el binario tensorlang en modo interactivo");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("escribir stdin interactivo");
    }
    child
        .wait_with_output()
        .expect("esperar al binario tensorlang en modo interactivo")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn archivo_con_end_ok() {
    let output = run_file_source("con_end", "write(1)\n<end>\n");
    assert!(output.status.success(), "stderr: {:?}", stderr_of(&output));
    assert_eq!(stdout_of(&output), "1\n");
}

#[test]
fn archivo_sin_end_falla() {
    let output = run_file_source("sin_end", "write(1)\n");
    assert!(!output.status.success());
    assert!(
        stderr_of(&output).contains("<end>"),
        "stderr debería mencionar <end>: {:?}",
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "");
}

#[test]
fn archivo_codigo_despues_de_end_falla() {
    let output = run_file_source("despues_end", "write(1)\n<end>\nwrite(2)\n");
    assert!(!output.status.success());
    assert!(
        stderr_of(&output).contains("<end>"),
        "stderr debería mencionar <end>: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn interactivo_ejecuta_al_escribir_end() {
    let output = run_interactive("write(1)\n<end>\n");
    assert!(output.status.success(), "stderr: {:?}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert!(stdout.contains("AFT"), "banner sin AFT: {:?}", stdout);
    assert!(
        stdout.contains("1\n"),
        "no se ejecutó el programa: {:?}",
        stdout
    );
}

#[test]
fn interactivo_dos_programas() {
    let output = run_interactive("write(1)\n<end>\nwrite(2)\n<end>\n");
    assert!(output.status.success(), "stderr: {:?}", stderr_of(&output));
    let stdout = stdout_of(&output);
    let pos1 = stdout.find("1\n").expect("salida del primer programa");
    let pos2 = stdout.find("2\n").expect("salida del segundo programa");
    assert!(pos1 < pos2, "orden incorrecto: {:?}", stdout);
}

#[test]
fn interactivo_input_despues_de_end() {
    let stdin_data = concat!(
        "let n = input(\"Nombre: \")\n",
        "write(\"Hola \" + n)\n",
        "<end>\n",
        "Atom\n",
    );
    let output = run_interactive(stdin_data);
    assert!(output.status.success(), "stderr: {:?}", stderr_of(&output));
    assert!(
        stdout_of(&output).contains("Hola Atom"),
        "stdout: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn interactivo_sin_end_no_ejecuta() {
    let output = run_interactive("write(1)\n");
    assert!(output.status.success(), "stderr: {:?}", stderr_of(&output));
    assert!(
        !stdout_of(&output).contains("1\n"),
        "no debería haber ejecutado: {:?}",
        stdout_of(&output)
    );
    assert!(
        stderr_of(&output).contains("<end>"),
        "stderr debería avisar la falta de <end>: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn help_ok() {
    let output = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg("--help")
        .output()
        .expect("ejecutar --help");
    assert!(output.status.success());
    assert!(
        stdout_of(&output).contains("<end>"),
        "la ayuda debería mencionar <end>: {:?}",
        stdout_of(&output)
    );
}

#[test]
fn version_ok() {
    let output = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg("--version")
        .output()
        .expect("ejecutar --version");
    assert!(output.status.success());
    let stdout = stdout_of(&output);
    assert!(
        stdout.starts_with("TensorLang "),
        "stdout debería empezar con TensorLang: {:?}",
        stdout
    );
    assert!(
        stdout.contains(env!("CARGO_PKG_VERSION")),
        "stdout debería traer la version del paquete: {:?}",
        stdout
    );
}

#[test]
fn run_subcomando_ok() {
    // `tensorlang run <archivo>` es alias de pasar el archivo directo
    // (y de `/run` en el modo interactivo).
    let path = unique_temp_path("run_alias");
    fs::write(&path, "write(42)\n<end>\n").expect("escribir programa temporal");
    let output = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg("run")
        .arg(&path)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar tensorlang run");
    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "exit={:?}\nstderr: {:?}",
        output.status,
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "42\n");
}

#[test]
fn archivo_con_bom_utf8_ejecuta() {
    // Un BOM inicial (típico de editores de Windows) se tolera una
    // sola vez; el resto del archivo sigue siendo UTF-8 estricto.
    let path = unique_temp_path("bom");
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(b"write(\"hola\")\n<end>\n");
    fs::write(&path, bytes).expect("escribir programa con BOM");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    let output = result.expect("ejecutar el binario tensorlang");
    assert!(
        output.status.success(),
        "exit={:?}\nstderr: {:?}",
        output.status,
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "hola\n");
}
