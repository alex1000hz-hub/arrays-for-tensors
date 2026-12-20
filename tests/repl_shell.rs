//! Tests de integración de los comandos shell del REPL interactivo:
//! `/run <archivo>`, `/list files`, `/cd <ruta>`, `/exit` y cadenas con `&&`.
//!
//! Alimentan el binario sin argumentos por stdin (pipe) y verifican la
//! salida del REPL como caja negra.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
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
    std::env::temp_dir().join(format!(
        "tensorlang_shell_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn run_repl(stdin_text: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .current_dir(std::env::temp_dir())
        .spawn()
        .expect("lanzar el REPL tensorlang");
    {
        let mut stdin = child.stdin.take().expect("stdin del REPL");
        stdin
            .write_all(stdin_text.as_bytes())
            .expect("escribir guion en stdin");
    }
    child.wait_with_output().expect("esperar al REPL")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn occurrences(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

#[test]
fn shell_cd_run_list_y_encadenado() {
    let proj = unique_dir("proj");
    fs::create_dir_all(&proj).expect("crear carpeta del proyecto");
    fs::write(
        proj.join("hola.tlang"),
        "write(\"desde proyecto\")\nlet f = open(\"datos.txt\", r)\nwrite(f.read().trim())\nf.close()\n<end>\n",
    )
    .expect("escribir hola.tlang");
    fs::write(proj.join("datos.txt"), "contenido relativo").expect("escribir datos.txt");

    let proj_text = proj.to_string_lossy().replace('\\', "/");
    let script = format!(
        "/cd {0} && /run hola.tlang\n/list files\n/run hola.tlang\n/exit\n",
        proj_text
    );
    let output = run_repl(&script);
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(stdout.contains("Carpeta actual:"), "stdout: {:?}", stdout);
    assert_eq!(
        occurrences(&stdout, "desde proyecto"),
        2,
        "stdout: {:?}",
        stdout
    );
    assert_eq!(
        occurrences(&stdout, "contenido relativo"),
        2,
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("hola.tlang"), "stdout: {:?}", stdout);
    assert!(stdout.contains("datos.txt"), "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&proj);
}

#[test]
fn shell_errores_no_cortan_el_repl() {
    let script = "/noexiste\n/run nofile_que_no_existe.tlang\nwrite(42)\n<end>\n/exit\n";
    let output = run_repl(script);
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("comando desconocido"),
        "stderr: {:?}",
        stderr
    );
    assert!(
        stderr.contains("no se pudo leer el archivo"),
        "stderr: {:?}",
        stderr
    );
    assert!(stdout.contains("42"), "stdout: {:?}", stdout);
}

#[test]
fn shell_run_por_argv() {
    let dir = unique_dir("argv");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    let path = dir.join("mini.tlang");
    fs::write(&path, "write(\"via argv\")\n<end>\n").expect("escribir mini.tlang");
    let output = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg("/run")
        .arg(&path)
        .stdin(Stdio::null())
        .output()
        .expect("ejecutar tensorlang /run");
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "via argv\n");
    let _ = fs::remove_dir_all(&dir);
}
