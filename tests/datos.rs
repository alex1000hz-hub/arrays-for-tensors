//! Tests de la librería `data`/`datos` (csv, shuffle, split, secuencias,
//! normalizar, dataloader con lote()).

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
        "tensorlang_datos_{}_{}_{}_{}.tlang",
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

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "se esperaba exit 0 y se obtuvo {:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(output),
        stderr_of(output)
    );
    stdout_of(output)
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

fn temp_csv(name: &str, content: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!("tensorlang_datos_{}_{}.csv", name, nanos));
    fs::write(&path, content).expect("escribir csv");
    path.to_str().expect("ruta del csv").replace('\\', "/")
}

#[test]
fn data_csv_carga() {
    let csv = temp_csv("csv", "a,b,y\n1,2,3\n4,5,6\n");
    let source = format!(
        "collect data\nlet ds = data.csv(\"{}\")\nwrite(ds.filas)\nwrite(ds.columnas)\nwrite(ds.encabezados)\n",
        csv
    );
    let output = run_source("data_csv_carga", &source);
    assert_eq!(assert_success(&output), "2\n3\na,b,y\n");
}

#[test]
fn data_csv_falta_falla() {
    let source = "collect data\nlet ds = data.csv(\"no_existe_xyz.csv\")\n".to_string();
    let output = run_source("data_csv_falta", &source);
    assert_error_contains(&output, "No se pudo leer");
}

#[test]
fn data_secuencias() {
    let source = "collect data\nlet ids = [0, 1, 2, 3]\nlet seq = data.secuencias(ids, 2)\nwrite(seq.entradas)\nwrite(seq.salidas)\n";
    let output = run_source("data_secuencias", source);
    assert_eq!(assert_success(&output), "[[0, 1], [1, 2]]\n[2, 3]\n");
}

#[test]
fn data_secuencias_demasiado_largo_falla() {
    let source = "collect data\nlet ids = [0, 1, 2]\nlet seq = data.secuencias(ids, 5)\n";
    let output = run_source("data_secuencias_bad", source);
    assert!(
        !output.status.success(),
        "secuencias con largo > ids debería fallar"
    );
}

#[test]
fn data_split() {
    let source = "collect data\nlet x = [[1, 2], [3, 4], [5, 6]]\nlet y = [1, 2, 3]\nlet sp = data.split(x, y, 0.5)\nwrite(sp.x_train)\nwrite(sp.x_val)\n";
    let output = run_source("data_split", source);
    assert_eq!(assert_success(&output), "[[1, 2]]\n[[3, 4], [5, 6]]\n");
}

#[test]
fn data_shuffle() {
    let source = "collect data\nlet x = [[1, 2], [3, 4], [5, 6]]\nlet y = [1, 2, 3]\nlet ds2 = data.shuffle(x, y, 42)\nwrite(ds2.filas)\n";
    let output = run_source("data_shuffle", source);
    assert_eq!(assert_success(&output), "3\n");
}

#[test]
fn data_normalizar() {
    let source = "collect data\nlet x = [[1, 2], [3, 4]]\nlet n = data.normalizar(x)\nwrite(n.x)\n";
    let output = run_source("data_normalizar", source);
    assert_eq!(assert_success(&output), "[[-1, -1], [1, 1]]\n");
}

#[test]
fn data_dataloader_lote() {
    let source = "collect data\nlet x = [[1, 2], [3, 4], [5, 6]]\nlet y = [1, 2, 3]\nlet loader = datos.dataloader(x, y, 2)\nlet lote = loader.lote()\nwrite(lote.x)\nlet lote2 = loader.lote()\nwrite(lote2.indice)\nwrite(loader.len())\n";
    let output = run_source("data_dataloader_lote", source);
    assert_eq!(assert_success(&output), "[[1, 2], [3, 4]]\n2\n2\n");
}

#[test]
fn data_dataloader_reiniciar() {
    let source = "collect data\nlet x = [[1, 2], [3, 4], [5, 6]]\nlet y = [1, 2, 3]\nlet loader = datos.dataloader(x, y, 2, false)\nlet lote = loader.lote()\nlet lote2 = loader.lote()\nloader.reiniciar()\nlet lote3 = loader.lote()\nwrite(lote3.indice)\n";
    let output = run_source("data_dataloader_reiniciar", source);
    assert_eq!(assert_success(&output), "0\n");
}

#[test]
fn data_alias_datos_funciona() {
    let csv = temp_csv("csv_alias", "a,b,y\n1,2,3\n4,5,6\n");
    let source = format!(
        "collect datos\nlet ds = datos.csv(\"{}\")\nwrite(ds.filas)\n",
        csv
    );
    let output = run_source("data_alias", &source);
    assert_eq!(assert_success(&output), "2\n");
}

#[test]
fn data_sin_collect_falla() {
    let source = "let ds = data.csv(\"x.csv\")\n";
    let output = run_source("data_sin_collect", source);
    assert!(
        !output.status.success(),
        "data.csv sin collect debería fallar"
    );
}

#[test]
fn data_csv_text_comillas_saltos_y_escape() {
    let source = r#"collect data
let ds = data.csv_text("\"x,1\",\"x\n2\",y\n\"1\",\"2\n\",3\n4,5,6")
write(ds.filas)
write(ds.columnas)
write(ds.x)
write(ds.y)
let h = ds.encabezados
write(h == "x,1,x\n2,y")
"#;
    let output = run_source("csv_text_comillas", source);
    assert_eq!(
        assert_success(&output),
        "2\n3\n[[1, 2], [4, 5]]\n[[3], [6]]\ntrue\n"
    );
}

#[test]
fn data_csv_text_escape_doble_comilla() {
    let source = r#"collect data
let ds = data.csv_text("\"a\"\"b\",x,y\n1,2,3")
write(ds.filas)
write(ds.columnas)
write(ds.x)
write(ds.y)
write(ds.encabezados == "a\"b,x,y")
"#;
    let output = run_source("csv_text_escape", source);
    assert_eq!(assert_success(&output), "1\n3\n[[1, 2]]\n[[3]]\ntrue\n");
}

#[test]
fn data_csv_archivo_bom_crlf_y_lineas_vacias() {
    let csv = temp_csv("bom", "\u{feff}x,y\r\n1,2\r\n\r\n3,4\r\n");
    let source = format!(
        "collect data\nlet ds = data.csv(\"{}\")\nwrite(ds.filas)\nwrite(ds.columnas)\nwrite(ds.encabezados)\nwrite(ds.x)\nwrite(ds.y)\n",
        csv
    );
    let output = run_source("csv_bom", &source);
    assert_eq!(
        assert_success(&output),
        "2\n2\nx,y\n[[1], [3]]\n[[2], [4]]\n"
    );
}

#[test]
fn data_csv_text_errores_de_formato() {
    let quote = run_source(
        "csv_quote",
        r#"collect data
let ds = data.csv_text("\"x,y\n1,2")
"#,
    );
    assert_error_contains(&quote, "comilla sin cerrar");

    let inf = run_source(
        "csv_inf",
        r#"collect data
let ds = data.csv_text("x,y\n1,inf")
"#,
    );
    assert_error_contains(&inf, "no es un número");

    let empty = run_source("csv_vacio", "collect data\nlet ds = data.csv_text(\"\")\n");
    assert_error_contains(&empty, "El CSV está vacío");
}

#[test]
fn data_aplicar_normaliza_y_revierte() {
    let source = r#"collect data
let x = [[1, 2], [3, 4]]
let n = data.normalizar(x)
write(n.x)
write(data.aplicar(x, n.media, n.desviacion))
write(data.aplicar([[3, 5]], n.media, n.desviacion))
write(data.aplicar([[5, 7]], 1, 0))
"#;
    let output = run_source("aplicar", source);
    assert_eq!(
        assert_success(&output),
        "[[-1, -1], [1, 1]]\n[[-1, -1], [1, 1]]\n[[1, 2]]\n[[4, 6]]\n"
    );
}

#[test]
fn data_normalizar_tensor_vacio_falla() {
    let sin_filas = run_source(
        "normalizar_sin_filas",
        "collect data\nlet n = data.normalizar(zeros([0, 2]))\n",
    );
    assert_error_contains(&sin_filas, "al menos una fila");

    let filas_vacias = run_source(
        "normalizar_filas_vacias",
        "collect data\nlet n = data.normalizar(zeros([2, 0]))\n",
    );
    assert_error_contains(&filas_vacias, "filas de x no pueden estar vacías");
}

#[test]
fn data_expect_int_rechaza_decimal_enorme() {
    let output = run_source(
        "int_enorme",
        "collect data\nlet ids = [0, 1, 2]\nlet seq = data.secuencias(ids, 100000000000000000000.0)\n",
    );
    assert_error_contains(&output, "entero de 64 bits");
}

#[test]
fn data_secuencias_con_paso() {
    let source = r#"collect data
let ids = [0, 1, 2, 3, 4, 5]
let seq = data.secuencias(ids, 2, 2)
write(seq.entradas)
write(seq.salidas)
"#;
    let output = run_source("secuencias_paso", source);
    assert_eq!(assert_success(&output), "[[0, 1], [2, 3]]\n[2, 4]\n");
}

#[test]
fn data_secuencias_paso_invalido_falla() {
    let source = r#"collect data
let ids = [0, 1, 2, 3]
let seq = data.secuencias(ids, 2, 0)
"#;
    let output = run_source("secuencias_paso_cero", source);
    assert_error_contains(&output, "paso debe ser >= 1");
}

#[test]
fn data_dataloader_estado_epoch_y_restantes() {
    let source = r#"collect data
let x = [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]
let y = [1, 2, 3, 4, 5]
let loader = datos.dataloader(x, y, 2, false)
let e0 = loader.estado()
write(e0.epoch)
write(e0.cursor)
write(e0.filas)
write(e0.tamano_lote)
write(e0.lotes)
write(e0.lotes_restantes)
write(e0.barajar)
let l0 = loader.lote()
write(l0.indice)
write(loader.lotes_restantes())
let l1 = loader.lote()
write(l1.indice)
let l2 = loader.lote()
write(l2.indice)
write(loader.lotes_restantes())
write(loader.epoch())
let l3 = loader.lote()
write(l3.indice)
write(loader.epoch())
let e1 = loader.estado()
write(e1.epoch)
write(e1.cursor)
write(e1.lotes_restantes)
write(loader.len())
"#;
    let output = run_source("dataloader_estado", source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "0", "0", "5", "2", "3", "3", "false", "0", "2", "2", "4", "0", "0", "0", "1", "1",
            "2", "2", "3",
        ],
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn data_one_hot_basico_y_shape() {
    let source = r#"collect data
let oh = datos.one_hot([0, 2, 1], 3)
write(oh)
write(oh.shape)
write(oh.ndim)
let uno = data.one_hot([0, 0], 1)
write(uno)
let vacio = data.one_hot("".chars(), 3)
write(vacio.shape)
"#;
    let output = run_source("one_hot_basico", source);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "[[1, 0, 0], [0, 0, 1], [0, 1, 0]]\n[3, 3]\n2\n[[1], [1]]\n[0, 3]\n",
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn data_one_hot_errores() {
    for (source, needle) in [
        (
            "collect data\nwrite(data.one_hot([0, 3], 3))\n",
            "id 3 fuera de rango para depth 3",
        ),
        (
            "collect data\nwrite(data.one_hot([-1], 2))\n",
            "id negativo -1",
        ),
        (
            "collect data\nwrite(data.one_hot([0], 0))\n",
            "depth debe ser >= 1",
        ),
        ("collect data\nwrite(data.one_hot([[0, 1]], 2))\n", "ids 1D"),
        (
            "collect data\nwrite(data.one_hot([0.5], 2))\n",
            "id inválido",
        ),
        (
            "collect data\nwrite(data.one_hot(zeros(1), 12000000))\n",
            "datos.one_hot: dimensiones demasiado grandes",
        ),
        (
            "collect data\nwrite(data.one_hot([0]))\n",
            "datos.one_hot espera (ids, depth)",
        ),
    ] {
        let output = run_source("one_hot_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn data_aumentar_ruido_flip_mixup() {
    let source = r#"collect data
let x = [[1.0, 2.0], [3.0, 4.0]]
let y = [0, 1]
let r = data.aumentar(x, y, "ruido", 0.0, 2, 42)
write(r.filas)
write(r.x.shape)
write(r.y)
let r2 = data.aumentar(x, y, "ruido", 0.1, 1, 42)
write(r2.filas)
let r3 = data.aumentar(x, y, "ruido", 0.1, 1, 42)
write((r2.x - r3.x).abs().sum() == 0.0)
let f = data.aumentar(x, y, "flip", 1.0, 42)
write(f.x)
write(f.y)
let m = data.aumentar(x, y, "mixup", 0.0, 2, 42)
write(m.filas)
write(m.x.shape)
write("ok")
"#;
    let output = run_source("aumentar", source);
    let stdout = assert_success(&output);
    // ruido escala 0: originales + 2 copias exactas (filas=6)
    assert!(stdout.starts_with("6\n"), "ruido filas: {:?}", stdout);
    assert!(
        stdout.contains("[0, 1, 0, 1, 0, 1]"),
        "y repetida: {:?}",
        stdout
    );
    // misma semilla => mismo ruido
    assert!(
        stdout.contains("true"),
        "determinismo con semilla: {:?}",
        stdout
    );
    // flip prob 1: cada fila espejada
    assert!(stdout.contains("[[2, 1], [4, 3]]"), "flip: {:?}", stdout);
    assert!(stdout.contains("\nok\n"), "mixup completo: {:?}", stdout);
}

#[test]
fn data_aumentar_errores() {
    for (source, needle) in [
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1]\nwrite(data.aumentar(x, y, \"zoom\", 1))\n",
            "modo desconocido",
        ),
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1]\nwrite(data.aumentar(x, y, \"ruido\", -1.0, 1))\n",
            "escala debe ser finita",
        ),
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1]\nwrite(data.aumentar(x, y, \"flip\", 2.0, 42))\n",
            "probabilidad debe estar entre 0 y 1",
        ),
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1]\nwrite(data.aumentar(x, y, \"mixup\", -1.0))\n",
            "alfa debe ser finito",
        ),
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1, 2]\nwrite(data.aumentar(x, y, \"flip\", 0.5))\n",
            "x tiene 2 filas pero y tiene 3",
        ),
        (
            "collect data\nlet x = [[1.0], [2.0]]\nlet y = [0, 1]\nwrite(data.aumentar(x, y, \"ruido\", 0.1, -1))\n",
            "debe ser mayor o igual que cero",
        ),
    ] {
        let output = run_source("aumentar_bad", source);
        assert_error_contains(&output, needle);
    }
}
