//! Tests de integración de la librería `paths` (`collect paths`):
//! funciones puras de rutas y consultas al disco.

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
        "tensorlang_paths_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ))
}

fn run_program_file(dir: &Path, code: &str) -> Output {
    let program_path = dir.join("prog.tlang");
    fs::write(&program_path, code).expect("escribir programa");
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&program_path)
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
    assert!(
        !output.status.success(),
        "se esperaba exit != 0\nstdout: {:?}",
        stdout_of(output)
    );
    let stderr = stderr_of(output);
    assert!(
        stderr.contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr,
        needle
    );
}

#[test]
fn paths_funciones_puras() {
    let root = unique_dir("puras");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "write(paths.normalize(\"a\\\\b\\\\..\\\\c\"))\n",
        "write(paths.normalize(\"C:\\\\Users\\\\ana\\\\\"))\n",
        "write(paths.join(\"Carpeta\", \"sub\", \"texto.txt\"))\n",
        "write(paths.dirname(\"a/b/c.txt\"))\n",
        "write(paths.dirname(\"archivo.txt\"))\n",
        "write(paths.basename(\"a/b/c.txt\"))\n",
        "write(paths.stem(\"a/b/c.tar.gz\"))\n",
        "write(paths.extension(\"a/b/c.tar.gz\"))\n",
        "write(paths.extension(\"a/b/c\"))\n",
        "write(paths.is_absolute(\"/a/b\"))\n",
        "write(paths.is_absolute(\"C:\\\\a\"))\n",
        "write(paths.is_absolute(\"a/b\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "a/c",
            "C:/Users/ana/",
            "Carpeta/sub/texto.txt",
            "a/b/",
            "./",
            "c.txt",
            "c.tar",
            "gz",
            "",
            "true",
            "true",
            "false",
        ],
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_consulta_el_disco_con_here() {
    let root = unique_dir("disco");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    fs::write(root.join("datos.txt"), "hola").expect("escribir archivo");
    let code = concat!(
        "collect paths\n",
        "write(paths.exists(__here__))\n",
        "write(paths.is_dir(__here__))\n",
        "write(paths.exists(relative.path(__here__) + \"datos.txt\"))\n",
        "write(paths.is_file(relative.path(__here__) + \"datos.txt\"))\n",
        "write(paths.is_file(__here__))\n",
        "write(paths.exists(relative.path(__here__) + \"no_existe.txt\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "true\ntrue\ntrue\ntrue\nfalse\nfalse\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_valida_argumentos() {
    let root = unique_dir("errores");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "write(paths.normalize(123))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    assert_error_contains(&output, "espera un stringt");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_miembro_desconocido_falla() {
    let root = unique_dir("miembro");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "write(paths.noexiste(\"a\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    assert_error_contains(&output, "no tiene 'noexiste'");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_puras_nuevas() {
    let root = unique_dir("puras_nuevas");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "write(paths.is_relative(\"a/b\"))\n",
        "write(paths.is_relative(\"/abs\"))\n",
        "write(paths.is_relative(\"C:/x\"))\n",
        "write(paths.with_extension(\"a/b/c.txt\", \"md\"))\n",
        "write(paths.with_extension(\"a/b/c\", \".json\"))\n",
        "write(paths.with_extension(\"a/b/c.txt\", \"\"))\n",
        "write(paths.absolute(\"dir/b/c.txt\", \"/base\"))\n",
        "write(paths.absolute(\"c.txt\", \"/base\"))\n",
        "write(paths.absolute(\"/ya/abs\", \"/base\"))\n",
        "write(paths.absolute(\"C:/x\", \"/base\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "true",
            "false",
            "false",
            "a/b/c.md",
            "a/b/c.json",
            "a/b/c",
            "/base/dir/b/c.txt",
            "/base/c.txt",
            "/ya/abs",
            "C:/x",
        ],
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_escritura_lista_metadata_y_borrado() {
    let root = unique_dir("escritura");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "let base = relative.path(__here__) + \"trabajo/\"\n",
        "write(paths.write(base + \"nota.txt\", \"hola\"))\n",
        "write(paths.read(base + \"nota.txt\"))\n",
        "write(paths.write(base + \"sub/borrar.txt\", \"x\"))\n",
        "write(paths.mkdir(base + \"vacia\"))\n",
        "let meta = paths.metadata(base + \"nota.txt\")\n",
        "write(meta.existe)\n",
        "write(meta.tipo)\n",
        "write(meta.tamano)\n",
        "write(meta.es_archivo)\n",
        "write(meta.es_carpeta)\n",
        "let ausente = paths.metadata(base + \"no_existe.txt\")\n",
        "write(ausente.existe)\n",
        "write(ausente.tipo)\n",
        "let lista = paths.list(base)\n",
        "write(lista.total_archivos)\n",
        "write(lista.total_carpetas)\n",
        "write(lista.total)\n",
        "let nombres = lista.nombres\n",
        "write(nombres.len)\n",
        "write(nombres[0])\n",
        "let carpetas = lista.carpetas\n",
        "write(carpetas.len)\n",
        "let primera = carpetas[0]\n",
        "write(primera)\n",
        "write(paths.remove(base + \"nota.txt\"))\n",
        "write(paths.remove(base + \"nota.txt\"))\n",
        "write(paths.remove(base + \"vacia\"))\n",
        "write(paths.remove(base + \"sub\", true))\n",
        "write(paths.remove(base, true))\n",
        "write(paths.exists(base))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "true", "hola", "true", "true", "true", "archivo", "4", "true", "false", "false",
            "ninguno", "1", "2", "3", "3", "nota.txt", "2", "sub", "true", "false", "true", "true",
            "true", "false",
        ],
        "stdout: {:?}",
        stdout
    );
    assert!(
        !root.join("trabajo").exists(),
        "la base debería estar borrada"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_remove_no_recursivo_falla_en_carpeta_llena() {
    let root = unique_dir("no_recursivo");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "let base = relative.path(__here__) + \"llena/\"\n",
        "write(paths.write(base + \"a.txt\", \"x\"))\n",
        "write(paths.remove(base))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    assert_error_contains(&output, "no está vacía");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_bordes_de_unidad_y_carpetas() {
    let root = unique_dir("bordes");
    fs::create_dir_all(&root).expect("crear carpeta temporal");
    let code = concat!(
        "collect paths\n",
        "write(paths.is_absolute(\"C:foo\"))\n",
        "write(paths.is_absolute(\"C:/foo\"))\n",
        "write(paths.normalize(\"C:../a\"))\n",
        "write(paths.with_extension(\"dir/\", \"txt\"))\n",
        "write(paths.dirname(\"C:foo\"))\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "false\ntrue\nC:../a\ndir/\n./\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn paths_list_y_operaciones_de_lista() {
    let root = unique_dir("listas");
    fs::create_dir_all(root.join("vacia")).expect("crear carpeta vacia");
    fs::write(root.join("a.txt"), "a").expect("escribir a.txt");
    fs::write(root.join("b.txt"), "b").expect("escribir b.txt");
    let code = concat!(
        "collect paths\n",
        "let base = relative.path(__here__)\n",
        "let lista = paths.list(base)\n",
        "let archivos = lista.archivos\n",
        "write(archivos.len)\n",
        "write(archivos.length)\n",
        "write(archivos.size)\n",
        "write(archivos.vacia)\n",
        "write(archivos[0])\n",
        "write(archivos[1])\n",
        "write(archivos[-1])\n",
        "let par = archivos[0:2]\n",
        "write(par.len)\n",
        "write(par[0])\n",
        "write(par[1])\n",
        "let nombres = lista.nombres\n",
        "write(nombres.len)\n",
        "write(nombres[2])\n",
        "let sub = paths.list(base + \"vacia/\")\n",
        "let subarchivos = sub.archivos\n",
        "write(subarchivos.len)\n",
        "write(subarchivos.vacia)\n",
        "<end>\n",
    );
    let output = run_program_file(&root, code);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "3",
            "3",
            "3",
            "false",
            "a.txt",
            "b.txt",
            "prog.tlang",
            "2",
            "a.txt",
            "b.txt",
            "4",
            "prog.tlang",
            "0",
            "true",
        ],
        "stdout: {:?}",
        stdout
    );

    let bad = concat!(
        "collect paths\n",
        "let base = relative.path(__here__)\n",
        "let lista = paths.list(base)\n",
        "let archivos = lista.archivos\n",
        "write(archivos[99])\n",
        "<end>\n",
    );
    let output = run_program_file(&root, bad);
    assert_error_contains(&output, "fuera de rango");
    let _ = fs::remove_dir_all(&root);
}
