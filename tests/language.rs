//! Tests de integración de TensorLang.
//!
//! Ejecutan el binario `tensorlang` como caja negra: escriben el programa
//! en un archivo `.tlang` temporal único, lo invocan pasándole el path como
//! único argumento y verifican stdout / stderr / exit code.
//!
//! Solo se usa `std` (sin dependencias externas).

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
    let safe: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    std::env::temp_dir().join(format!(
        "tensorlang_{}_{}_{}_{}.tlang",
        safe,
        std::process::id(),
        nanos,
        n
    ))
}

/// Todo programa termina siempre en `<end>`: este helper lo agrega
/// si el caso de prueba no lo trae (los casos del CLI van en cli.rs).
fn ensure_end(source: &str) -> String {
    if source.trim_end().ends_with("<end>") {
        source.to_string()
    } else {
        format!("{}\n<end>\n", source.trim_end())
    }
}

fn write_temp(label: &str, source: &str) -> PathBuf {
    let source = ensure_end(source);
    let path = unique_temp_path(label);
    fs::write(&path, source)
        .unwrap_or_else(|e| panic!("no se pudo escribir el archivo temporal {:?}: {}", path, e));
    path
}

/// Corre un programa sin entrada por stdin (stdin cerrado/nulo para que un
/// `input` inesperado no deje el test colgado esperando).
fn run_source(label: &str, source: &str) -> Output {
    let path = write_temp(label, source);
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.unwrap_or_else(|e| {
        panic!(
            "no se pudo ejecutar el binario {:?}: {}",
            env!("CARGO_BIN_EXE_tensorlang"),
            e
        )
    })
}

/// Corre un programa pasándole `stdin_data` por stdin (pipe).
fn run_source_with_stdin(label: &str, source: &str, stdin_data: &str) -> Output {
    let path = write_temp(label, source);
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| {
            panic!(
                "no se pudo ejecutar el binario {:?}: {}",
                env!("CARGO_BIN_EXE_tensorlang"),
                e
            )
        });
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("escribir stdin del caso input");
        // Al salir del bloque se dropea `stdin` y el pipe se cierra.
    }
    let output = child
        .wait_with_output()
        .expect("esperar al binario tensorlang (caso input)");
    let _ = fs::remove_file(&path);
    output
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success_with_stdout(output: &Output, expected_stdout: &str) {
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert_eq!(
        stdout_of(output),
        expected_stdout,
        "stdout no coincide con lo esperado"
    );
}

fn assert_error(output: &Output) {
    assert!(
        !output.status.success(),
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    assert!(
        !stderr_of(output).trim().is_empty(),
        "se esperaba stderr no vacío en el error (status {:?})\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
}

// 1. model + write: `write(model)` imprime el campo `name` (BASE.md:70-82).
#[test]
fn model_write_imprime_name() {
    let output = run_source(
        "model_write_imprime_name",
        r#"model { name := "atom" }
write(model)
"#,
    );
    assert_success_with_stdout(&output, "atom\n");
}

// 2. Aritmética con precedencia: `*` antes que `+` => 2 + (3 * 4) = 14.
#[test]
fn let_aritmetica_respeta_precedencia() {
    let output = run_source(
        "let_aritmetica_respeta_precedencia",
        r#"let a = 2 + 3 * 4
write(a)
"#,
    );
    assert_success_with_stdout(&output, "14\n");
}

// 3. Decimal: 1.5 + 1.5 = 3.0 como f64.
//    DECISIÓN (ver VERIFICACION.md): se espera "3\n" porque el Display de
//    f64 en Rust imprime 3.0 como "3". Riesgo: si la implementación usa
//    `{:?}` u otro formato, imprimiría "3.0" y este test debería revisarse.
#[test]
fn let_decimal_suma_imprime_3() {
    let output = run_source(
        "let_decimal_suma_imprime_3",
        r#"let p: decimal = 1.5 + 1.5
write(p)
"#,
    );
    assert_success_with_stdout(&output, "3\n");
}

// 4. Tipo stringt explícito + concatenación con `+` dentro de write.
#[test]
fn stringt_write_concatenacion() {
    let output = run_source(
        "stringt_write_concatenacion",
        r#"let n: stringt = "atom"
write("Hola " + n)
"#,
    );
    assert_success_with_stdout(&output, "Hola atom\n");
}

// 5. `when` con la primera rama verdadera: gana la primera rama aunque la
//    condición de `these` también sea verdadera (semántica elif).
#[test]
fn when_primera_rama_verdadera() {
    let output = run_source(
        "when_primera_rama_verdadera",
        r#"let x = 1
when x == 1 {
    write("uno")
} these x == 1 {
    write("dos")
} didnt {
    write("otro")
}
"#,
    );
    assert_success_with_stdout(&output, "uno\n");
}

// 6. `these` cuando falla `when` y la condición de `these` es verdadera.
#[test]
fn these_cuando_falla_when() {
    let output = run_source(
        "these_cuando_falla_when",
        r#"let x = 2
when x == 1 {
    write("uno")
} these x == 2 {
    write("dos")
} didnt {
    write("otro")
}
"#,
    );
    assert_success_with_stdout(&output, "dos\n");
}

// 7. `didnt` cuando fallan `when` y `these`.
#[test]
fn didnt_cuando_fallan_todas() {
    let output = run_source(
        "didnt_cuando_fallan_todas",
        r#"let x = 3
when x == 1 {
    write("uno")
} these x == 2 {
    write("dos")
} didnt {
    write("otro")
}
"#,
    );
    assert_success_with_stdout(&output, "otro\n");
}

// 8. Función definida con `let`: declara una variable local con `let`,
//    escribe el resultado dentro de la función y se la llama como sentencia.
//    No se usa `return` (pendiente en BASE.md:130).
#[test]
fn funcion_con_let_escribe_resultado() {
    let output = run_source(
        "funcion_con_let_escribe_resultado",
        r#"let sumar(a, b) {
    let resultado = a + b
    write(resultado)
}
sumar(2, 3)
"#,
    );
    assert_success_with_stdout(&output, "5\n");
}

// 9. input: lee una línea desde stdin. El prompt va sin newline, así que solo
//    se verifica que stdout *termine* en "Hola Atom\n" (ver VERIFICACION.md).
#[test]
fn input_lee_linea_desde_stdin() {
    let output = run_source_with_stdin(
        "input_lee_linea_desde_stdin",
        r#"let n = input("Nombre: ")
write("Hola " + n)
"#,
        "Atom\n",
    );
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(
        stdout.ends_with("Hola Atom\n"),
        "se esperaba que stdout terminara en {:?}, se obtuvo {:?}",
        "Hola Atom\n",
        stdout
    );
}

// 10. Error: división por cero. Vale también si `/` entre enteros promueve a
//     decimal: igual debe dar error (no imprimir inf/NaN ni salir con 0).
#[test]
fn error_division_por_cero() {
    let output = run_source(
        "error_division_por_cero",
        r#"let x = 1 / 0
"#,
    );
    assert_error(&output);
}

// 12. `tree`: contrato de función (parámetros tipados + retorno prometido).
#[test]
fn tree_contrato_cumple() {
    let output = run_source(
        "tree_cumple",
        r#"tree area(ancho: number, alto: number) -> number {
    return ancho * alto
}
write(area(3, 4))
"#,
    );
    assert_success_with_stdout(&output, "12\n");
}

#[test]
fn tree_parametro_roto_falla() {
    let output = run_source(
        "tree_param_roto",
        r#"tree saluda(nombre: number) -> stringt {
    return "hola"
}
write(saluda("ana"))
"#,
    );
    assert_error(&output);
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("Contrato roto en 'saluda'"),
        "stderr: {:?}",
        stderr
    );
    assert!(stderr.contains("esperaba number"), "stderr: {:?}", stderr);
}

#[test]
fn tree_retorno_roto_falla() {
    let output = run_source(
        "tree_retorno_roto",
        r#"tree doble(n: number) -> number {
    return "no es numero"
}
write(doble(2))
"#,
    );
    assert_error(&output);
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("Contrato roto en 'doble'"),
        "stderr: {:?}",
        stderr
    );
    assert!(stderr.contains("al retornar"), "stderr: {:?}", stderr);
}

#[test]
fn tree_sin_return_prometido_falla() {
    let output = run_source(
        "tree_sin_return",
        r#"tree eco(x: number) -> number {
    let y = x + 1
}
write(eco(2))
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("prometió retornar"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn tree_coercion_number_a_decimal() {
    // La misma coerción que `let x: decimal`: number entra como decimal.
    let output = run_source(
        "tree_decimal",
        r#"tree mitad(n: decimal) -> decimal {
    return n / 2.0
}
write(mitad(5))
"#,
    );
    assert_success_with_stdout(&output, "2.5\n");
}

#[test]
fn tree_sin_retorno_declarado_no_chequea_salida() {
    let output = run_source(
        "tree_sin_retorno",
        r#"tree saluda(nombre: stringt) {
    write("hola " + nombre)
}
saluda("ana")
"#,
    );
    assert_success_with_stdout(&output, "hola ana\n");
}

#[test]
fn let_redefine_tree_borra_contrato() {
    // Redeclarar con `let` (sin tipos) pisa el contrato de `tree`.
    let output = run_source(
        "let_pisa_tree",
        r#"tree f(n: number) -> number {
    return n * 2
}
let f(n) {
    return "texto"
}
write(f("cualquiera"))
"#,
    );
    assert_success_with_stdout(&output, "texto\n");
}

#[test]
fn tree_errores_de_declaracion() {
    let output = run_source(
        "tree_tipo_invalido",
        r#"tree f(n: entero) -> number {
    return n
}
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("tipo inválido"),
        "stderr: {:?}",
        stderr_of(&output)
    );

    let output = run_source(
        "tree_retorno_invalido",
        r#"tree f(n: number) -> entero {
    return n
}
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("tipo inválido"),
        "stderr: {:?}",
        stderr_of(&output)
    );

    let output = run_source(
        "tree_param_repetido",
        r#"tree f(n: number, n: number) -> number {
    return n
}
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("parámetro repetido"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn tree_needs_gives_cumple() {
    let output = run_source(
        "tree_needs_gives",
        r#"tree capa(x, w)
    needs x.shape[1] == w.shape[0]
    gives out.shape == [x.shape[0], w.shape[1]]
{
    return x @ w
}
let x = [[1.0, 2.0], [3.0, 4.0]]
let w = [[5.0], [6.0]]
write(capa(x, w))
"#,
    );
    assert_success_with_stdout(&output, "[[17], [39]]\n");
}

#[test]
fn tree_needs_roto_falla() {
    let output = run_source(
        "tree_needs_roto",
        r#"tree capa(x, w)
    needs x.shape[1] == w.shape[0]
    gives out.shape == [x.shape[0], w.shape[1]]
{
    return x @ w
}
let x = [[1.0, 2.0]]
let w = [[5.0], [6.0], [7.0]]
write(capa(x, w))
"#,
    );
    assert_error(&output);
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("Contrato roto en 'capa' (needs)"),
        "stderr: {:?}",
        stderr
    );
}

#[test]
fn tree_gives_roto_falla() {
    let output = run_source(
        "tree_gives_roto",
        r#"tree doble(x)
    gives out.shape == [x.shape[0], x.shape[1]]
{
    return x + x + x
}
write(doble([[1.0, 2.0]]))
"#,
    );
    // El cuerpo cumple la forma; ahora uno que la rompe:
    assert_success_with_stdout(&output, "[[3, 6]]\n");

    let output = run_source(
        "tree_gives_roto2",
        r#"tree encoge(x)
    gives out.shape == [x.shape[0], x.shape[1] + 1]
{
    return x
}
write(encoge([[1.0, 2.0]]))
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("Contrato roto en 'encoge' (gives)"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn tree_varias_needs_y_mezcla_con_tipos() {
    let output = run_source(
        "tree_varias_needs",
        r#"tree suma_segura(a: number, b: number)
    needs a > 0
    needs b > 0
    gives out > 0
{
    return a + b
}
write(suma_segura(2, 3))
"#,
    );
    assert_success_with_stdout(&output, "5\n");

    let output = run_source(
        "tree_needs_negativo",
        r#"tree suma_segura(a: number, b: number)
    needs a > 0
    needs b > 0
{
    return a + b
}
write(suma_segura(-1, 3))
"#,
    );
    assert_error(&output);
    assert!(
        stderr_of(&output).contains("(needs)"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

// 11. Error de tipo: una anotación `number` no acepta un stringt.
#[test]
fn error_tipo_asignacion_a_number() {
    let output = run_source(
        "error_tipo_asignacion_a_number",
        r#"let x: number = "hola"
"#,
    );
    assert_error(&output);
}
