//! Tests de integración de `compiled` y `assembly` nativos:
//! compilación de partes concretas (bloque o llamada), modo fijo
//! compilada-vs-interpretada por función, y ensamblado de
//! instrucciones a la mini-VM de registros.

use std::fs;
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
        "tensorlang_cmp_{}_{}_{}_{}.tlang",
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

fn assert_error_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}",
        output.status
    );
    assert!(
        stderr_of(output).contains(needle),
        "stderr {:?} debería contener {:?}",
        stderr_of(output),
        needle
    );
}

#[test]
fn compiled_main_y_main2_interpretado_conviven() {
    // El ejemplo de la idea: `main` va compilado vía compiled(main())
    // y `main2` queda interpretado, llamado directo.
    let output = run_source(
        "conviven",
        concat!(
            "let main {\n",
            "    write(\"hola mundo\")\n",
            "}\n",
            "let main2 {\n",
            "    write(\"hola mundo\")\n",
            "}\n",
            "compiled(main())\n",
            "main2()\n",
        ),
    );
    assert_success_with_stdout(&output, "hola mundo\nhola mundo\n");
}

#[test]
fn compiled_bloque_simple() {
    let output = run_source(
        "bloque",
        concat!(
            "compiled {\n",
            "    write(\"hola mundo\")\n",
            "}\n",
            "write(\"hola mundo\")\n",
        ),
    );
    assert_success_with_stdout(&output, "hola mundo\nhola mundo\n");
}

#[test]
fn mezclar_compilada_luego_interpretada_es_error() {
    let output = run_source(
        "mezcla1",
        concat!(
            "let main {\n",
            "    write(\"x\")\n",
            "}\n",
            "compiled(main())\n",
            "main()\n",
        ),
    );
    assert_error_contains(
        &output,
        "no se definió como una salida interpretada o compilada fija",
    );
    // La primera llamada compilada sí imprimió antes del error.
    assert_eq!(stdout_of(&output), "x\n");
}

#[test]
fn mezclar_interpretada_luego_compilada_es_error() {
    let output = run_source(
        "mezcla2",
        concat!(
            "let main {\n",
            "    write(\"x\")\n",
            "}\n",
            "main()\n",
            "compiled(main())\n",
        ),
    );
    assert_error_contains(
        &output,
        "no se definió como una salida interpretada o compilada fija",
    );
}

#[test]
fn compiled_division_cero_falla_en_compilacion() {
    // El chequeo es de la etapa de compilación: nada del bloque
    // llega a ejecutarse (ni el primer write).
    let output = run_source(
        "div_cero",
        concat!(
            "compiled {\n",
            "    write(\"no deberia salir\")\n",
            "    let x = 1 / 0\n",
            "}\n",
            "write(\"tampoco\")\n",
        ),
    );
    assert!(!output.status.success(), "se esperaba error de compilación");
    assert_eq!(stdout_of(&output), "");
    assert!(
        stderr_of(&output).contains("tiempo de compilación"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn compiled_con_builtin_no_marca_nada() {
    // Las builtins no son funciones del usuario: no hay modo que fijar.
    let output = run_source("builtin", "compiled(write(\"a\"))\nwrite(\"b\")\n");
    assert_success_with_stdout(&output, "a\nb\n");
}

#[test]
fn assembly_basico() {
    let output = run_source(
        "asm_basico",
        concat!(
            "assembly {\n",
            "    mov rax, 40\n",
            "    add rax, 2\n",
            "    print rax\n",
            "}\n",
        ),
    );
    assert_success_with_stdout(&output, "42\n");
}

#[test]
fn assembly_registros() {
    let output = run_source(
        "asm_regs",
        concat!(
            "assembly {\n",
            "    mov rbx, 10\n",
            "    mov rcx, rbx\n",
            "    sub rcx, 3\n",
            "    print rcx\n",
            "    print rdx\n",
            "}\n",
        ),
    );
    assert_success_with_stdout(&output, "7\n0\n");
}

#[test]
fn assembly_instruccion_desconocida_es_error() {
    let output = run_source("asm_error", "assembly {\n    foo rax\n}\n");
    assert_error_contains(&output, "instrucción de ensamblador desconocida");
}
