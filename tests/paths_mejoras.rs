//! Tests de las mejoras de `paths`: append, copy/move, walk
//! recursivo, glob, canonical y tamano_total.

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
        "tensorlang_pathsmej_{}_{}_{}_{}",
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
fn append_crea_y_agrega() {
    let dir = unique_dir("append");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect paths
paths.write("log.txt", "uno\n")
paths.append("log.txt", "dos\n")
paths.append("x/y/z.txt", "hola")
write(paths.read("log.txt"))
write(paths.read("x/y/z.txt"))
"#,
    ));
    assert!(stdout.contains("uno\ndos"), "stdout: {:?}", stdout);
    assert!(stdout.contains("hola"), "stdout: {:?}", stdout);
}

#[test]
fn copy_y_move_archivo_y_carpeta() {
    let dir = unique_dir("copymove");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect paths
paths.write("orig/a.txt", "hola")
paths.write("orig/sub/b.txt", "chau")
let r = paths.copy("orig", "copia")
write(r.archivos, r.bytes, r.es_carpeta)
write(paths.read("copia/sub/b.txt"))
let rm = paths.move("orig/a.txt", "movido.txt")
write(rm.archivos, paths.exists("movido.txt"), paths.exists("orig/a.txt"))
let rd = paths.move("copia", "movida")
write(rd.es_carpeta, paths.exists("movida/sub/b.txt"))
"#,
    ));
    assert!(stdout.contains("2 8 true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("chau"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1 true false"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true true"), "stdout: {:?}", stdout);
}

#[test]
fn copy_destino_existente_y_origen_ausente_son_error() {
    let dir = unique_dir("copyerr");
    let output = run_program(
        &dir,
        "collect paths\npaths.write(\"a.txt\", \"x\")\npaths.copy(\"a.txt\", \"a.txt\")\n",
    );
    assert_error_contains(&output, "ya existe");
    let output = run_program(&dir, "collect paths\npaths.copy(\"nada.txt\", \"x.txt\")\n");
    assert_error_contains(&output, "no existe el origen");
}

#[test]
fn walk_y_glob_recorren_el_arbol() {
    let dir = unique_dir("walkglob");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect paths
paths.write("a/e.txt", "e")
paths.write("a/b/c.txt", "c")
paths.write("a/b/d.md", "d")
let w = paths.walk("a")
write(w.total_archivos, w.total_carpetas)
let w0 = paths.walk("a", 0)
write(w0.total_archivos)
let g1 = paths.glob("a/**/*.txt")
write(g1.total)
let g2 = paths.glob("a/*.txt")
write(g2.total)
let g3 = paths.glob("a/b/*.md")
write(g3.total, g3.coincidencias[0].contains("d.md"))
"#,
    ));
    assert!(stdout.contains("3 1"), "stdout: {:?}", stdout);
    assert!(
        stdout.contains("canal ok") || stdout.contains("1\n2\n1\n1 true"),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn glob_base_inexistente_es_error() {
    let dir = unique_dir("globerr");
    let output = run_program(
        &dir,
        "collect paths\nlet g = paths.glob(\"no_existe/**/*.txt\")\n",
    );
    assert_error_contains(&output, "carpeta base");
}

#[test]
fn canonical_y_tamano_total() {
    let dir = unique_dir("canontam");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect paths
paths.write("dir/f.txt", "hola")
paths.write("dir/g.txt", "chau!")
write("total", paths.tamano_total("dir"))
let c = paths.canonical("dir/f.txt")
write(paths.is_absolute(c), c.contains("f.txt"))
write(paths.tamano_total("dir/f.txt"))
"#,
    ));
    assert!(stdout.contains("total 9"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true true"), "stdout: {:?}", stdout);
}

#[test]
fn canonical_inexistente_es_error() {
    let dir = unique_dir("canonerr");
    let output = run_program(
        &dir,
        "collect paths\nwrite(paths.canonical(\"nada.txt\"))\n",
    );
    assert_error_contains(&output, "no se pudo resolver");
}
