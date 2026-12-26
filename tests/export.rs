//! Tests de integración de `export "archivo.tlang"`: ejecuta un
//! archivo hermano (misma carpeta que el actual) compartiendo
//! estado, con guarda anti-ciclos.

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
    let dir = std::env::temp_dir().join(format!(
        "tensorlang_export_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    dir
}

fn write_tlang(dir: &Path, name: &str, source: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, source).expect("escribir .tlang");
    path
}

/// Corre `main` con cwd en otra carpeta: si el export resolviera
/// contra el cwd en vez de la carpeta del fuente, no encontraría
/// al hermano y estos tests fallarían.
fn run_main(main: &Path, cwd: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(main)
        .current_dir(cwd)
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

fn assert_success_with_stdout(output: &Output, expected: &str) {
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert_eq!(stdout_of(output), expected);
}

#[test]
fn export_ejecuta_hermano() {
    let dir = unique_dir("hermano");
    let other = unique_dir("otro_cwd");
    write_tlang(&dir, "hijo.tlang", "write(\"desde hijo\")\n<end>\n");
    let main = write_tlang(
        &dir,
        "main.tlang",
        "write(\"antes\")\nexport \"hijo.tlang\"\nwrite(\"despues\")\n<end>\n",
    );
    let output = run_main(&main, &other);
    assert_success_with_stdout(&output, "antes\ndesde hijo\ndespues\n");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other);
}

#[test]
fn export_comparte_estado() {
    // Lo que el hermano declara queda disponible después del export.
    let dir = unique_dir("estado");
    let other = unique_dir("otro_cwd2");
    write_tlang(&dir, "defs.tlang", "let doble(n) { return n * 2 }\n<end>\n");
    let main = write_tlang(
        &dir,
        "main.tlang",
        "export \"defs.tlang\"\nwrite(doble(21))\n<end>\n",
    );
    let output = run_main(&main, &other);
    assert_success_with_stdout(&output, "42\n");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other);
}

#[test]
fn export_no_existe_es_error() {
    let dir = unique_dir("noexiste");
    let main = write_tlang(
        &dir,
        "main.tlang",
        "write(\"antes\")\nexport \"nope.tlang\"\nwrite(\"despues\")\n<end>\n",
    );
    let output = run_main(&main, &dir);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert_eq!(stdout_of(&output), "antes\n");
    assert!(
        stderr_of(&output).contains("export: no se pudo leer"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_ciclo_se_corta_con_error() {
    let dir = unique_dir("ciclo");
    write_tlang(&dir, "a.tlang", "export \"b.tlang\"\n<end>\n");
    write_tlang(&dir, "b.tlang", "export \"a.tlang\"\n<end>\n");
    let main = write_tlang(&dir, "main.tlang", "export \"a.tlang\"\n<end>\n");
    let output = run_main(&main, &dir);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("anidados"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_ruta_absoluta() {
    let dir = unique_dir("abs");
    let other = unique_dir("otro_cwd3");
    let hijo = write_tlang(&other, "hijo_abs.tlang", "write(\"abs\")\n<end>\n");
    let ruta = hijo.to_string_lossy().replace('\\', "/");
    let main = write_tlang(&dir, "main.tlang", &format!("export \"{}\"\n<end>\n", ruta));
    let output = run_main(&main, &dir);
    assert_success_with_stdout(&output, "abs\n");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other);
}

#[test]
fn of_export_importa_solo_la_funcion() {
    // El archivo de origen tiene sentencias sueltas: el import NO las
    // ejecuta, solo trae la función pedida.
    let dir = unique_dir("importa");
    let other = unique_dir("otro_cwd_imp");
    write_tlang(
        &dir,
        "defs.tlang",
        "write(\"no deberia verse\")\nlet doble(n) { return n * 2 }\n<end>\n",
    );
    let main = write_tlang(
        &dir,
        "main.tlang",
        "of \"defs.tlang\" export doble\nwrite(doble(21))\n<end>\n",
    );
    let output = run_main(&main, &other);
    assert_success_with_stdout(&output, "42\n");
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&other);
}

#[test]
fn of_export_alias_y_varias() {
    let dir = unique_dir("importa_alias");
    write_tlang(
        &dir,
        "defs.tlang",
        "let doble(n) { return n * 2 }\nlet cuadrado(n) { return n * n }\n<end>\n",
    );
    let main = write_tlang(
        &dir,
        "main.tlang",
        "of \"defs.tlang\" export doble alias d, cuadrado\nwrite(d(10))\nwrite(cuadrado(9))\n<end>\n",
    );
    let output = run_main(&main, &dir);
    assert_success_with_stdout(&output, "20\n81\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn of_export_tree_con_contrato() {
    let dir = unique_dir("importa_tree");
    write_tlang(
        &dir,
        "defs.tlang",
        "tree area(ancho: number, alto: number) -> number { return ancho * alto }\n<end>\n",
    );
    let main = write_tlang(
        &dir,
        "main.tlang",
        "of \"defs.tlang\" export area\nwrite(area(3, 4))\n<end>\n",
    );
    let output = run_main(&main, &dir);
    assert_success_with_stdout(&output, "12\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn of_export_no_definida_es_error() {
    let dir = unique_dir("importa_falta");
    write_tlang(&dir, "defs.tlang", "let doble(n) { return n * 2 }\n<end>\n");
    let main = write_tlang(
        &dir,
        "main.tlang",
        "of \"defs.tlang\" export fantasma\nwrite(1)\n<end>\n",
    );
    let output = run_main(&main, &dir);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("no define la función 'fantasma'"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    assert!(
        stderr_of(&output).contains("doble"),
        "stderr debería listar las definidas: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn of_export_y_compiled_se_combinan() {
    // La función importada se fija como compilada al usarla adentro
    // de compiled(...); llamarla directo después es el error de modo.
    let dir = unique_dir("importa_compiled");
    write_tlang(&dir, "defs.tlang", "let doble(n) { return n * 2 }\n<end>\n");
    let main = write_tlang(
        &dir,
        "main.tlang",
        "of \"defs.tlang\" export doble\ncompiled(doble(21))\ndoble(1)\n<end>\n",
    );
    let output = run_main(&main, &dir);
    assert!(!output.status.success(), "se esperaba exit != 0");
    assert!(
        stderr_of(&output).contains("no se definió como una salida interpretada o compilada fija"),
        "stderr: {:?}",
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}
