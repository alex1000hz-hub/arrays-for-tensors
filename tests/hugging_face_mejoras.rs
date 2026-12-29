//! Tests de las mejoras de `hugging_face` sin tocar la red:
//! `token_configurado`, `url_rev` y las guardas de `upload`.

use std::fs;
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
    std::env::temp_dir().join(format!(
        "tensorlang_hfmej_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn run_program(dir: &Path, source: &str) -> Output {
    fs::create_dir_all(dir).expect("crear carpeta temporal");
    let path = dir.join("prog.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .current_dir(dir)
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
fn token_configurado_anonimo_y_explicito() {
    let dir = unique_dir("token");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect hugging_face
write(hf.token_configurado(""))
write(hf.token_configurado("hf_prueba"))
write("token ok")
"#,
    ));
    assert!(stdout.contains("false"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("token ok"), "stdout: {:?}", stdout);
}

#[test]
fn url_rev_codifica_revision_y_archivo() {
    let dir = unique_dir("urlrev");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect hf
write(hf.url_rev("org/repo", "a b.txt", "rama/x"))
write("url ok")
"#,
    ));
    assert!(
        stdout.contains("/resolve/rama/x/a%20b.txt"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("url ok"), "stdout: {:?}", stdout);
}

#[test]
fn upload_guarda_local_y_token() {
    let dir = unique_dir("upload1");
    let output = run_program(
        &dir,
        "collect hf\nwrite(hf.upload(\"org/repo\", \"no_esta.txt\", \"x.txt\", \"hf_tok\"))\n",
    );
    assert_error_contains(&output, "no existe el archivo local");

    let output = run_program(
        &dir,
        "collect hf\ncollect paths\npaths.write(\"local.txt\", \"hola\")\nwrite(hf.upload(\"org/repo\", \"local.txt\", \"x.txt\", \"\"))\n",
    );
    assert_error_contains(&output, "requiere un token");
}
