//! Golden de los ejemplos deterministas de `examples/`.
//!
//! Corre un subconjunto estable de los `.tlang` y compara el stdout exacto
//! contra archivos golden en `tests/golden/<nombre>.txt`. Atrapa regresiones
//! de salida que la suite unitaria no ve (cambios de formato, redondeo, orden).
//!
//! Solo entran ejemplos **deterministas** (misma salida corrida 2 veces) y
//! que **no bloquean** en `input()`; los que fallan esos criterios están
//! documentados en MDS/VERIFICACION.md.
//!
//! Regenerar los goldens tras un cambio de salida intencionado:
//!
//! ```text
//! TENSORLANG_GOLDEN_UPDATE=1 cargo test --test examples
//! ```
//!
//! Cada ejemplo corre en `target/golden_cwd` (se limpia antes y después):
//! los directorios de salida que crea un ejemplo no contaminan al siguiente
//! ni al repo. Las rutas absolutas de `examples/` se normalizan a `<RAIZ>`
//! para que el golden sea igual en cualquier máquina.

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// Ejemplos deterministas que terminan sin pedir entrada por stdin.
///
/// No entran:
/// - `habla_chat`: lee `salida_chat/chat_bpe.txt`, que genera
///   `entrena_chat.tlang` y ese se queda en `input()`; en un checkout
///   limpio no existe y el ejemplo falla.
/// - `notebooks`: necesita el engine de MathNote
///   (`MATHNOTE_ENGINE`, `engine/math_engine.py`), que no está en CI.
/// - `guardar_int8`: imprime el tamaño en bytes del JSON serializado y
///   el factor de compresión; la cantidad de dígitos de cada float
///   depende del último bit de libm (139 bytes en Windows, 142 en
///   Linux), así que esa salida es dependiente de plataforma. El
///   camino save/load int8 lo cubre la suite unitaria
///   (`save_load_params` en tests/autograd.rs).
/// - `hugging_face`: lee la API viva de HuggingFace
///   (`charge.dataset(...)`); los metadatos devueltos (tamaños,
///   conteos) cambian con el tiempo y el golden deriva solo —pasó en
///   diciembre de 2026 sin tocar código—. La librería la cubren sus
///   tests unitarios.
const EXAMPLES: &[&str] = &[
    "archivos",
    "aumentar",
    "base",
    "benchmark_cuda",
    "cuda",
    "datos_aft",
    "demo_total",
    "entrena_aft",
    "formats_demo",
    "geometry",
    "guardia",
    "hiperbolica",
    "metrics",
    "modelo_mini",
    "of_demo",
    "optimizadores",
    "processing",
    "python_embebido",
    "time",
    "transformer",
    "tree",
    "vision",
    "vision_live",
];

const TIMEOUT: Duration = Duration::from_secs(60);

/// Reemplaza `needle` en `haystack` por `replacement` sin distinguir
/// mayúsculas de minúsculas (ASCII: `to_ascii_lowercase` conserva la
/// longitud, así que los índices siguen valiendo para el texto original).
fn replace_ci(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let hay_low = haystack.to_ascii_lowercase();
    let needle_low = needle.to_ascii_lowercase();
    let mut out = String::with_capacity(haystack.len());
    let mut from = 0usize;
    while let Some(pos) = hay_low[from..].find(&needle_low) {
        let abs = from + pos;
        out.push_str(&haystack[from..abs]);
        out.push_str(replacement);
        from = abs + needle.len();
    }
    out.push_str(&haystack[from..]);
    out
}

/// Reformatea un número con9 decimales fijos y sin ceros colgantes,
/// para que `1` y `1.0000000000000002` (diferencia de libm entre
/// plataformas) queden iguales. Los enteros sin punto no se tocan.
fn normalize_number(token: &str) -> String {
    let v: f64 = match token.parse() {
        Ok(v) => v,
        Err(_) => return token.to_string(),
    };
    if !v.is_finite() {
        return token.to_string();
    }
    let mut s = format!("{v:.9}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// Normaliza la salida para compararla en cualquier máquina:
/// - la raíz del repo → `<RAIZ>` (con `/` y `\`),
/// - CRLF → LF y separadores de ruta `\` → `/` (el SO manda: Windows
///   imprime `E:\...\target\golden_cwd`, Linux `/.../target/golden_cwd`;
///   tras el reemplazo de raíz queda `<RAIZ>\target\...` vs
///   `<RAIZ>/target/...`),
/// - números →9 decimales fijos (libm de Linux y Windows difieren en
///   el último bit: `1.0000000000000002` vs `1`, `…692` vs `…695`),
/// - la línea `python: <ruta>` → `python: <ruta>` (cada máquina tiene
///   su Python en otro lado).
fn normalize(output: &str, root: &Path) -> String {
    let root_str = root.to_string_lossy();
    let mut out = output.replace("\r\n", "\n");
    out = replace_ci(&out, &root_str, "<RAIZ>");
    out = replace_ci(&out, &root_str.replace('\\', "/"), "<RAIZ>");
    out = replace_ci(&out, &root_str.replace('/', "\\"), "<RAIZ>");
    out = out.replace('\\', "/");

    let mut result = String::with_capacity(out.len());
    let bytes = out.as_bytes();
    let mut i = 0usize;
    while i < out.len() {
        let c = out[i..].chars().next().unwrap_or('\0');
        let next = i + c.len_utf8();
        let is_start =
            c.is_ascii_digit() || (c == '-' && bytes.get(next).is_some_and(|n| n.is_ascii_digit()));
        if !is_start {
            result.push(c);
            i = next;
            continue;
        }
        // Consume un número completo: [+-]? dígitos [. dígitos]
        // [eE [+-] dígitos], y salta hasta el final (si no, el bucle
        // re-procesaria los dígitos del medio y duplicaría cifras).
        let mut j = next;
        let mut has_dot_or_exp = false;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b'.' {
            has_dot_or_exp = true;
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
        }
        if j < bytes.len() && (bytes[j] == b'e' || bytes[j] == b'E') {
            let mut k = j + 1;
            if k < bytes.len() && (bytes[k] == b'+' || bytes[k] == b'-') {
                k += 1;
            }
            if k < bytes.len() && bytes[k].is_ascii_digit() {
                has_dot_or_exp = true;
                j = k;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
            }
        }
        let token = &out[i..j];
        if has_dot_or_exp && token.chars().any(|c| c.is_ascii_digit()) {
            result.push_str(&normalize_number(token));
        } else {
            result.push_str(token);
        }
        i = j;
    }
    let mut lines: Vec<String> = result
        .lines()
        .map(|l| {
            if l.starts_with("python: ") {
                "python: <ruta>".to_string()
            } else {
                l.to_string()
            }
        })
        .collect();
    if out.ends_with('\n') {
        lines.push(String::new());
    }
    lines.join("\n")
}

/// Corre un ejemplo con stdin cerrado y timeout; devuelve (salida, exit code).
fn run_example(bin: &Path, script: &Path, cwd: &Path) -> (String, i32) {
    let mut child = Command::new(bin)
        .arg(script)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("no se pudo lanzar {:?}: {e}", bin));

    let mut out_pipe = child.stdout.take().expect("stdout piped");
    let mut err_pipe = child.stderr.take().expect("stderr piped");
    let t_out = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let t_err = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "timeout de {} s ejecutando {} (queda colgado, \
                         probablemente en input())",
                        TIMEOUT.as_secs(),
                        script.file_name().unwrap_or_default().to_string_lossy()
                    );
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => panic!("esperando {:?}: {e}", script),
        }
    };

    let stdout = t_out.join().expect("hilo stdout");
    let stderr = t_err.join().expect("hilo stderr");
    let mut combined = String::from_utf8_lossy(&stdout).into_owned();
    let err_text = String::from_utf8_lossy(&stderr);
    if !err_text.is_empty() {
        combined.push_str(&err_text);
    }
    let code = status.code().unwrap_or(-1);
    (combined, code)
}

/// Resumen corto de la diferencia para el mensaje de fallo.
fn diff_summary(got: &str, want: &str) -> String {
    let got_lines: Vec<&str> = got.lines().collect();
    let want_lines: Vec<&str> = want.lines().collect();
    for (i, (g, w)) in got_lines.iter().zip(want_lines.iter()).enumerate() {
        if g != w {
            return format!(
                "linea {} distinta:\n    got : {g:?}\n    want: {w:?}",
                i + 1
            );
        }
    }
    format!(
        "distinta longitud: got {} lineas ({} bytes), want {} lineas ({} bytes)",
        got_lines.len(),
        got.len(),
        want_lines.len(),
        want.len()
    )
}

#[test]
fn examples_deterministas_coinciden_con_golden() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_tensorlang"));
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = root.join("examples");
    let golden_dir = root.join("tests").join("golden");
    // cwd limpio por ejemplo: todo lo que un ejemplo escriba relativo al
    // cwd cae en target/ y se borra; no toca el repo ni a otros ejemplos.
    let cwd = root.join("target").join("golden_cwd");
    let update = env::var_os("TENSORLANG_GOLDEN_UPDATE").is_some();

    let mut failures: Vec<String> = Vec::new();
    let mut regenerated = 0usize;

    for name in EXAMPLES {
        let script = examples_dir.join(format!("{name}.tlang"));
        if !script.is_file() {
            failures.push(format!("{name}: falta el ejemplo {}", script.display()));
            continue;
        }

        let _ = fs::remove_dir_all(&cwd);
        fs::create_dir_all(&cwd)
            .unwrap_or_else(|e| panic!("no se pudo crear {}: {e}", cwd.display()));

        let (raw, code) = run_example(&bin, &script, &cwd);
        let got = normalize(&raw, &root);

        if code != 0 {
            failures.push(format!(
                "{name}: exit code {code} (se esperaba 0)\n{}",
                got.lines().take(20).collect::<Vec<_>>().join("\n")
            ));
            continue;
        }

        let golden_path = golden_dir.join(format!("{name}.txt"));
        if update {
            fs::create_dir_all(&golden_dir)
                .unwrap_or_else(|e| panic!("no se pudo crear {}: {e}", golden_dir.display()));
            fs::write(&golden_path, &got)
                .unwrap_or_else(|e| panic!("no se pudo escribir {}: {e}", golden_path.display()));
            regenerated += 1;
            continue;
        }

        match fs::read_to_string(&golden_path) {
            Ok(want) => {
                // Normaliza también el golden: tolera CRLF (autocrlf) y
                // cualquier regeneración previa con otra variante.
                let want = normalize(&want, &root);
                if want != got {
                    failures.push(format!(
                        "{name}: la salida cambio\n  {}",
                        diff_summary(&got, &want)
                    ));
                }
            }
            Err(_) => failures.push(format!(
                "{name}: falta el golden {} (regeneralo con \
                 TENSORLANG_GOLDEN_UPDATE=1 cargo test --test examples)",
                golden_path.display()
            )),
        }
    }

    let _ = fs::remove_dir_all(&cwd);

    if update {
        println!("goldens regenerados: {regenerated}/{}", EXAMPLES.len());
        return;
    }

    assert!(
        failures.is_empty(),
        "\n{} de {} ejemplos no coinciden con tests/golden:\n\n{}\n",
        failures.len(),
        EXAMPLES.len(),
        failures.join("\n\n")
    );
}
