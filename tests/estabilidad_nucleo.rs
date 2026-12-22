//! Regresiones de estabilidad del núcleo de TensorLang.
//!
//! Cada caso ejecuta el binario real como caja negra y verifica que una
//! entrada gigante, profunda o con índices extremos produzca un error limpio
//! (exit != 0, mensaje en español, sin panic ni stack overflow), o el
//! resultado acotado esperado cuando corresponda.

use std::fs;
use std::path::{Path, PathBuf};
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

fn unique_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "tensorlang_estab_nucleo_{}_{}_{}_{}",
        label,
        std::process::id(),
        nanos,
        n
    ));
    fs::create_dir_all(&path).expect("crear carpeta temporal");
    path
}

fn run_in_dir(dir: &Path, source: &str) -> Output {
    let path = dir.join("programa.tlang");
    fs::write(&path, ensure_end(source)).expect("escribir programa temporal");
    let result = Command::new(env!("CARGO_BIN_EXE_tensorlang"))
        .arg(&path)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&path);
    result.expect("ejecutar el binario tensorlang")
}

fn run_source(label: &str, source: &str) -> Output {
    let dir = unique_dir(label);
    let output = run_in_dir(&dir, source);
    let _ = fs::remove_dir_all(&dir);
    output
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

fn assert_clean_error(output: &Output, needles: &[&str]) {
    let stdout = stdout_of(output);
    let stderr = stderr_of(output);
    assert!(
        !output.status.success(),
        "se esperaba error y el proceso salió con {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout,
        stderr
    );
    for needle in needles {
        assert!(
            stderr.contains(needle),
            "stderr {:?} debería contener {:?}",
            stderr,
            needle
        );
    }
    for marker in [
        "panicked at",
        "thread 'main' panicked",
        "stack overflow",
        "memory allocation of",
    ] {
        assert!(
            !stderr.contains(marker),
            "stderr contiene un fallo grave {:?}: {:?}",
            marker,
            stderr
        );
    }
}

#[test]
fn preprocesador_unicode_no_panica_ni_corta_caracteres() {
    for weird in [
        " \u{00A0}\u{00A0}",
        " \u{1F600}\u{1F600}",
        " \u{00E9}\u{00E9}",
    ] {
        let source = format!("python.exect = (\n    x = 1\n{}\n)\nlet = 1\n", weird);
        let output = run_source("preproc_unicode", &source);
        // El error de sintaxis posterior al bloque evita ejecutar Python:
        // lo que se verifica es que el preprocesador no paniquea ni pierde
        // caracteres Unicode al dedentear.
        assert_clean_error(
            &output,
            &["Error en línea", "se esperaba el nombre de la variable"],
        );
        assert!(
            stdout_of(&output).is_empty(),
            "no debía ejecutarse nada: {:?}",
            stdout_of(&output)
        );
    }
}

#[test]
fn indice_i64_min_en_lista_y_tensor_da_error_limpio() {
    let list_output = run_source(
        "indice_i64_min_lista",
        concat!(
            "let i = -9223372036854775807 - 1\n",
            "let xs = [\"a\", \"b\", \"c\"]\n",
            "write(xs[i])\n",
        ),
    );
    assert_clean_error(&list_output, &["fuera de rango", "lista"]);

    let tensor_output = run_source(
        "indice_i64_min_tensor",
        concat!(
            "let i = -9223372036854775807 - 1\n",
            "let t = zeros(3)\n",
            "write(t[i])\n",
        ),
    );
    assert_clean_error(
        &tensor_output,
        &["fuera de rango", "el índice debe ser 0 <= i < 3"],
    );
}

#[test]
fn slices_con_i64_min_se_acotan_sin_panica() {
    let output = run_source(
        "slices_i64_min",
        concat!(
            "let i = -9223372036854775807 - 1\n",
            "let xs = [\"a\", \"b\", \"c\"]\n",
            "write(xs[i:2])\n",
            "write(xs[1:i])\n",
            "let t = zeros(3)\n",
            "write(t[i:2].shape)\n",
            "write(t[1:i].shape)\n",
        ),
    );
    assert_success_with_stdout(&output, "[a, b]\n[]\n[2]\n[0]\n");
}

#[test]
fn constructores_y_reshape_gigantes_fallan_limpio() {
    for (label, source, needles) in [
        (
            "zeros_dim_gigante",
            "let a = zeros(1000000000000000000)\n",
            vec!["zeros:", "demasiado grandes"],
        ),
        (
            "reshape_dos_gigantes",
            "let a = zeros(1)\nlet b = a.reshape(1000000000000000000, 1000000000000000000)\n",
            vec!["reshape:", "demasiado grandes"],
        ),
        (
            "reshape_cero_y_gigante",
            "let a = zeros(0)\nlet b = a.reshape(0, 1000000000000000000)\n",
            vec!["reshape:", "demasiado grandes"],
        ),
        (
            "reshape_desborda_producto",
            "let a = zeros(1)\nlet b = a.reshape(9223372036854775807, 9223372036854775807, 9223372036854775807)\n",
            vec!["reshape:", "se desbordan"],
        ),
    ] {
        let output = run_source(label, source);
        assert_clean_error(&output, &needles);
    }
}

#[test]
fn broadcast_y_matmul_gigantes_fallan_antes_de_reservar() {
    let broadcast = run_source(
        "broadcast_gigante",
        "let a = zeros(4000, 1) + ones(1, 4000)\nwrite(a.shape)\n",
    );
    assert_clean_error(
        &broadcast,
        &["operación entre tensores", "demasiado grandes"],
    );

    let matmul = run_source(
        "matmul_gigante",
        "let c = zeros(4000, 1) @ ones(1, 4000)\nwrite(c.shape)\n",
    );
    assert_clean_error(&matmul, &["matmul:", "demasiado grandes"]);
}

#[test]
fn embed_y_gather_gigantes_fallan_limpio() {
    let embed = run_source(
        "embed_gigante",
        concat!(
            "collect transformer\n",
            "let tabla = zeros([1, 4000])\n",
            "let ids = zeros(4000)\n",
            "let e = transformer.embed(tabla, ids)\n",
            "write(e.shape)\n",
        ),
    );
    assert_clean_error(&embed, &["embed", "demasiado grandes"]);

    let gather = run_source(
        "gather_gigante",
        concat!(
            "let tabla = zeros([1, 4000])\n",
            "let ids = zeros(4000)\n",
            "let g = gather(tabla, ids)\n",
            "write(g.shape)\n",
        ),
    );
    assert_clean_error(&gather, &["gather:", "demasiado grandes"]);
}

#[test]
fn concatenacion_exponencial_de_texto_falla_limpia() {
    let output = run_source(
        "texto_exponencial",
        concat!(
            "let s = \"a\"\n",
            "for i in 0..40 {\n",
            "    s = s + s\n",
            "}\n",
            "write(s)\n",
        ),
    );
    assert_clean_error(
        &output,
        &[
            "texto resultante es demasiado grande",
            "máximo 1000000 caracteres",
        ],
    );
}

#[test]
fn bomba_de_listas_con_concat_y_push_falla_limpia() {
    let concat = run_source(
        "lista_concat_bomba",
        concat!(
            "let xs = [\"a\"]\n",
            "for i in 0..25 {\n",
            "    xs = xs.concat(xs)\n",
            "}\n",
            "write(xs.len)\n",
        ),
    );
    assert_clean_error(
        &concat,
        &[
            "concat:",
            "lista resultante es demasiado grande",
            "máximo 1000000",
        ],
    );

    let push = run_source(
        "lista_push_bomba",
        concat!(
            "let ys = [\"a\"]\n",
            "for i in 0..25 {\n",
            "    ys = ys.push(ys)\n",
            "}\n",
            "write(ys.len)\n",
        ),
    );
    assert_clean_error(
        &push,
        &[
            "push:",
            "lista resultante es demasiado grande",
            "máximo 1000000",
        ],
    );
}

#[test]
fn anidamiento_excesivo_de_listas_falla_limpio() {
    let output = run_source(
        "lista_profunda",
        concat!(
            "let xs = [\"a\"]\n",
            "for i in 0..105 {\n",
            "    xs = [xs]\n",
            "}\n",
            "write(xs.len)\n",
        ),
    );
    assert_clean_error(
        &output,
        &[
            "El literal de lista",
            "anidada demasiado profundo",
            "máximo 100",
        ],
    );
}

#[test]
fn tensor_con_muchas_dimensiones_falla_limpio() {
    // Literal anidado 105 veces: antes creaba un tensor de 105
    // dimensiones sin límite (la rama de tensores de eval_array no
    // pasaba por el límite de profundidad de lista).
    let source = "let x = [[1]]\nfor i in 0..105 { x = [x] }\nwrite(x.shape)\n";
    let output = run_source("tensor_dims", source);
    assert_clean_error(&output, &["demasiadas dimensiones", "máximo 100"]);

    // Constructor con forma de 101 dimensiones.
    let dims = vec!["1"; 101].join(", ");
    let source = format!("let x = zeros({})\nwrite(x.shape)\n", dims);
    let output = run_source("tensor_dims_ctor", &source);
    assert_clean_error(&output, &["demasiadas dimensiones", "máximo 100"]);
}

#[test]
fn parseo_profundo_y_cadenas_largas_fallan_limpio() {
    let casos: Vec<(&str, String, Vec<&str>)> = vec![
        (
            "parse_listas_profundas",
            format!("let x = {}0{}\n", "[".repeat(300), "]".repeat(300)),
            vec!["demasiado profundo", "128 niveles"],
        ),
        (
            "parse_parens_profundos",
            format!("let x = {}1{}\n", "(".repeat(300), ")".repeat(300)),
            vec!["demasiado profundo", "128 niveles"],
        ),
        (
            "parse_unarios_profundos",
            format!("let x = {}1\n", "-".repeat(300)),
            vec!["demasiado profundo", "128 niveles"],
        ),
        (
            "parse_cadena_suma",
            format!("let x = {}\n", vec!["1"; 400].join(" + ")),
            vec!["demasiadas operaciones encadenadas", "máximo 256"],
        ),
        (
            "parse_cadena_puntos",
            format!("let a = zeros(2, 2)\nlet b = a{}\n", ".T".repeat(300)),
            vec!["demasiadas operaciones encadenadas", "máximo 256"],
        ),
    ];
    for (label, source, needles) in casos {
        let output = run_source(label, &source);
        assert_clean_error(&output, &needles);
    }
}

#[test]
fn data_secuencias_solapadas_gigantes_falla_limpio() {
    let output = run_source(
        "secuencias_gigantes",
        concat!(
            "collect data\n",
            "let ids = zeros(10000)\n",
            "let sec = data.secuencias(ids, 5000, 1)\n",
            "write(sec.entradas)\n",
        ),
    );
    assert_clean_error(&output, &["datos.secuencias:", "demasiado grandes"]);
}

#[test]
fn nota_y_params_con_json_profundo_fallan_limpio() {
    let dir = unique_dir("json_profundo");
    let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));

    let note = format!(
        "{{\"format\":\"TENSORLANG-NOTE\",\"version\":1,\"title\":\"profunda\",\"cells\":[{{\"formula\":\"1\",\"strokes\":\"[]\",\"result\":\"\",\"procedure\":\"\",\"result_tensor\":{}}}]}}",
        deep
    );
    fs::write(dir.join("profunda.note"), note).expect("escribir nota profunda");

    let notebook = run_in_dir(
        &dir,
        concat!(
            "collect paths\n",
            "collect notebooks\n",
            "let archivo = relative.path(__here__) + \"profunda.note\"\n",
            "let nb = notebooks.file(archivo, \"read\")\n",
            "write(nb.title)\n",
        ),
    );
    assert_clean_error(&notebook, &["no es una nota .note válida", "JSON inválido"]);

    let params = format!("{{\"params\": [{}]}}\n", deep);
    fs::write(dir.join("params.json"), params).expect("escribir params profundo");
    let load = run_in_dir(
        &dir,
        concat!(
            "collect paths\n",
            "let w = var(0.0)\n",
            "let ruta = relative.path(__here__) + \"params.json\"\n",
            "load_params(ruta, [w])\n",
        ),
    );
    assert_clean_error(&load, &["JSON de parámetros inválido"]);

    let _ = fs::remove_dir_all(&dir);
}
