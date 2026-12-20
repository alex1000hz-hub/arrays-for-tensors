//! Tests de integración de la librería `metrics`: pérdidas, salud del
//! entrenamiento, rendimiento, calidad de generación, datos/clasificación.
//!
//! Ejecutan el binario como caja negra en una carpeta temporal única.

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
        "tensorlang_metrics_{}_{}_{}_{}",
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
    assert!(
        !output.status.success(),
        "se esperaba exit != 0\nstdout: {:?}\nstderr: {:?}",
        stdout_of(output),
        stderr_of(output)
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
fn perdidas_basicas() {
    let dir = unique_dir("perdidas");
    let code = r#"collect metrics
write(metrics.media([1, 2, 3, 4]))
write(metrics.promedio_ventana([1, 2, 3, 4], 2))
assert(metrics.perplejidad(0.6931471805599453) > 1.99 && metrics.perplejidad(0.6931471805599453) < 2.01)
assert(metrics.bits_por_caracter(0.6931471805599453) > 0.99 && metrics.bits_por_caracter(0.6931471805599453) < 1.01)
write(metrics.gap(1.5, 1.2) > 0.29 && metrics.gap(1.5, 1.2) < 0.31)
write(metrics.accuracy([1, 2, 3], [1, 9, 3]) > 0.66 && metrics.accuracy([1, 2, 3], [1, 9, 3]) < 0.67)
write(metrics.entropia([0.5, 0.5]) > 0.69 && metrics.entropia([0.5, 0.5]) < 0.70)
write(metrics.mejor_val([2, 1.5, 1.2, 1.8]).paso)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "2.5\n3.5\ntrue\ntrue\ntrue\n3\nok\n",
        "stdout: {:?}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn salud_y_rendimiento() {
    let dir = unique_dir("salud");
    let code = r#"collect metrics
write(metrics.varianza([2, 4, 6]) > 2.66 && metrics.varianza([2, 4, 6]) < 2.67)
write(metrics.pendiente([1, 3, 5, 7]))
let g = metrics.grad_norm([[3.0, 4.0], [0.0, 0.0]])
write(g)
write(metrics.norma_tras_clip(g, 1.0))
write(metrics.porcentaje_clip([0.5, 1.0, 2.0], 1.0))
write(metrics.lr_cosine(0.1, 0, 100))
write(metrics.lr_cosine(0.1, 100, 100))
write(metrics.eta(60.0, 3, 4))
write(metrics.flops(1000, 10))
write(metrics.epocas(100, 8, 200))
write(metrics.tokens_vistos(10, 8, 64))
write(metrics.tokens_por_segundo(1000, 2.5))
write(metrics.contar_explosiones([1.0, 2.0]))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "true\n",
        "2\n",
        "5\n",
        "1\n",
        "0.3333333333333333\n",
        "0.1\n",
        "0\n",
        "20\n",
        "60000\n",
        "4\n",
        "5120\n",
        "400\n",
        "0\n",
        "ok\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn generacion_calidad() {
    let dir = unique_dir("generacion");
    let code = r#"collect metrics
write(metrics.exact_match(["hola", "chau"], ["hola", "chau"]))
write(metrics.cer("caza", "casa"))
write(metrics.wer("el perro", "el gato"))
write(metrics.distinct1("a b a c"))
write(metrics.tasa_repeticion("la la la"))
write(metrics.palabras_validas("el gato vuela", ["el", "gato", "corre"]) > 0.66 && metrics.palabras_validas("el gato vuela", ["el", "gato", "corre"]) < 0.67)
let cats = metrics.accuracy_por_categoria(["mates", "mates", "habla"], [true, false, true])
write(cats.mates, cats.habla)
let acc_len = metrics.accuracy_por_longitud([5, 20, 40], [true, false, true])
write(acc_len.corta, acc_len.media, acc_len.larga)
write(metrics.formato_correcto(["Asistente: hola", "hola"], "Asistente:"))
write(metrics.bleu(["el gato come pescado"], ["el gato come pescado"]))
write(metrics.rouge_l(["a b c d"], ["a b c d"]))
write(metrics.longitud_promedio(["hola", "chau"]))
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "1\n", "0.25\n", "0.5\n", "0.75\n", "0.5\n", "true\n", "0.5 1\n", "1 0 1\n", "0.5\n",
        "1\n", "1\n", "4\n", "ok\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn clasificacion_y_datos() {
    let dir = unique_dir("clasificacion");
    let code = r#"collect metrics
let m = metrics.metricas_clasificacion([1, 1, 0, 1, 0], [1, 0, 1, 1, 0], 1)
write(m.tp, m.fp, m.fn, m.tn)
write(m.precision > 0.66 && m.precision < 0.67)
write(m.accuracy)
write(metrics.matriz_confusion([0, 1, 1, 0], [0, 1, 0, 0], [0, 1]))
write(metrics.error_absoluto_medio([1, 2, 4], [1, 1, 1]) > 1.33 && metrics.error_absoluto_medio([1, 2, 4], [1, 1, 1]) < 1.34)
write(metrics.f1_palabras("el gato duerme", "el gato corre") > 0.66 && metrics.f1_palabras("el gato duerme", "el gato corre") < 0.67)
write(metrics.accuracy_topk([[5, 1, 2], [7, 9, 8]], [1, 9], 2))
let dup = metrics.duplicados(["a", "b", "a", "a"])
write(dup.total, dup.unicos, dup.duplicados)
let fug = metrics.fuga(["a", "b"], ["a", "c", "b"])
write(fug.en_ambos)
write(metrics.porcentaje_desconocidos([0, 1, 5, 2], 3))
write(metrics.vocab_usado([0, 1, 1, 2]))
let tpe = metrics.tokens_por_ejemplo([10, 20, 30])
write(tpe.min, tpe.max, tpe.promedio)
write("ok")
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "2 1 1 1\n",
        "true\n",
        "0.6\n",
        "[[2, 1], [0, 1]]\n",
        "true\n",
        "true\n",
        "1\n",
        "4 2 2\n",
        "2\n",
        "0.25\n",
        "3\n",
        "10 30 20\n",
        "ok\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_metrics() {
    let dir = unique_dir("errores");
    let cases: &[(&str, &[&str])] = &[
        (
            "collect metrics\nwrite(metrics.media([]))",
            &["la lista esta vacia"],
        ),
        (
            "collect metrics\nwrite(metrics.accuracy([1, 2], [1]))",
            &["mismo largo (2 y 1)"],
        ),
        (
            "collect metrics\nwrite(metrics.entropia([1.5]))",
            &["debe estar entre 0 y 1"],
        ),
        (
            "collect metrics\nwrite(metrics.acosh(0.5))",
            &["mayor o igual que 1"],
        ),
        (
            "collect metrics\nwrite(metrics.eta(10.0, 0, 100))",
            &["el paso debe ser mayor que cero"],
        ),
        (
            "collect metrics\nwrite(metrics.error_relativo_medio([1, 2], [0, 1]))",
            &["divisio"],
        ),
        (
            "collect metrics\nwrite(metrics.distribucion_tokens([9], 3))",
            &["fuera del rango"],
        ),
        (
            "collect metrics\nlet x = metrics.noexiste()",
            &["no tiene 'noexiste'"],
        ),
    ];

    for (code, needles) in cases {
        let output = run_program(&dir, code);
        for needle in *needles {
            assert_error_contains(&output, needle);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}
