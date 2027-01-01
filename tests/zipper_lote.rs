//! Tests de integración de `zipper`: comprimir (archivo y carpeta),
//! listar, leer una entrada y descomprimir ida y vuelta; lectura de
//! un ZIP deflate real (generado acá mismo con el formato crudo y
//! también verificado sintácticamente como ZIP clásico); zip-slip
//! rechazado y errores claros.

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
        "tensorlang_zip_{}_{}_{}_{}",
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
fn zip_carpeta_ida_y_vuelta() {
    let dir = unique_dir("carpeta");
    fs::create_dir_all(dir.join("in/sub")).expect("crear in/sub");
    fs::write(dir.join("in/hola.txt"), "hola zipper").expect("hola");
    fs::write(dir.join("in/sub/dato.txt"), "segundo archivo").expect("dato");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect zipper
let c = zipper.comprimir("in", "salida.zip")
write(c.entradas, c.bytes_entrada, c.bytes_zip > 0)
let l = zipper.listar("salida.zip")
write(l.total, l.entradas[0].nombre, l.entradas[1].nombre)
write(zipper.leer("salida.zip", "hola.txt") == "hola zipper")
let e = zipper.descomprimir("salida.zip", "out")
write(e.entradas, e.bytes_salida == c.bytes_entrada)
"#,
    ));
    assert!(stdout.contains("2 26 true"), "stdout: {:?}", stdout);
    assert!(
        stdout.contains("2 hola.txt sub/dato.txt"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("2 true"), "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("out/sub/dato.txt")).unwrap(),
        "segundo archivo"
    );
    assert_eq!(
        fs::read_to_string(dir.join("out/hola.txt")).unwrap(),
        "hola zipper"
    );
}

#[test]
fn zip_un_solo_archivo_y_aliases() {
    let dir = unique_dir("uno");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("solo.txt"), "contenido único").expect("solo");
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect zipper
let c = zipper.compress("solo.txt", "uno.zip")
write(c.entradas)
write(zipper.read("uno.zip", "solo.txt") == "contenido único")
let l = zipper.list("uno.zip")
write(l.total, l.entradas[0].tamano)
let e = zipper.extract("uno.zip", "extraida")
write(e.entradas)
"#,
    ));
    assert!(stdout.contains("1\n"), "stdout: {:?}", stdout);
    assert!(stdout.contains("true"), "stdout: {:?}", stdout);
    assert!(stdout.contains("1 16"), "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("extraida/solo.txt")).unwrap(),
        "contenido único"
    );
}

#[test]
fn zip_errores_claros() {
    let dir = unique_dir("errores");
    fs::create_dir_all(&dir).expect("crear dir");
    fs::write(dir.join("nozip.txt"), "esto no es un zip").expect("nozip");

    let output = run_program(
        &dir,
        "collect zipper\nlet l = zipper.listar(\"nozip.txt\")\n",
    );
    assert_error_contains(&output, "no es un ZIP");

    let output = run_program(
        &dir,
        "collect zipper\nlet c = zipper.comprimir(\"noexiste_xyz\", \"x.zip\")\n",
    );
    assert_error_contains(&output, "no existe");

    let output = run_program(
        &dir,
        "collect zipper\nlet l = zipper.listar(\"noexiste.zip\")\n",
    );
    assert_error_contains(&output, "no se pudo leer");

    // Entrada inexistente dentro de un zip válido.
    assert_success(&run_program(
        &dir,
        "collect zipper\nzipper.comprimir(\"nozip.txt\", \"ok.zip\")\n",
    ));
    let output = run_program(
        &dir,
        "collect zipper\nwrite(zipper.leer(\"ok.zip\", \"otra.txt\"))\n",
    );
    assert_error_contains(&output, "no existe la entrada");

    let output = run_program(&dir, "collect zipper\nwrite(zipper.listar())\n");
    assert_error_contains(&output, "espera 1 argumento");
}

/// Escribe un ZIP clásico con una entrada *deflate* (huffman fijo)
/// para verificar que `zipper` lee lo que produce un ZIP real,
/// no solo su propio formato stored. El DEFLATE fijo se arma a
/// mano: un solo bloque BFINAL=1, BTYPE=01, literales con el código
/// fijo (8 bits para 0..143, 9 para 144..255) e fin de bloque 256.
fn deflate_fijo(data: &[u8]) -> Vec<u8> {
    struct BitWriter {
        bytes: Vec<u8>,
        bit_pos: usize,
    }
    impl BitWriter {
        fn bits(&mut self, value: u32, count: u32) {
            for i in 0..count {
                let byte_idx = self.bit_pos / 8;
                if byte_idx == self.bytes.len() {
                    self.bytes.push(0);
                }
                if (value >> i) & 1 == 1 {
                    self.bytes[byte_idx] |= 1 << (self.bit_pos % 8);
                }
                self.bit_pos += 1;
            }
        }
        fn code(&mut self, code: u32, len: u32) {
            // Los códigos Huffman se escriben MSB-first.
            for i in (0..len).rev() {
                self.bits((code >> i) & 1, 1);
            }
        }
    }
    fn fijo_code(symbol: u32) -> (u32, u32) {
        match symbol {
            0..=143 => (0x30 + symbol, 8),
            144..=255 => (0x190 + (symbol - 144), 9),
            256..=279 => (symbol - 256, 7),
            _ => (0xC0 + (symbol - 280), 8),
        }
    }
    let mut w = BitWriter {
        bytes: Vec::new(),
        bit_pos: 0,
    };
    w.bits(1, 1); // BFINAL
    w.bits(1, 2); // BTYPE = 01 (fijo), LSB primero => bits 1,0
    for &b in data {
        let (code, len) = fijo_code(b as u32);
        w.code(code, len);
    }
    let (code, len) = fijo_code(256);
    w.code(code, len);
    w.bytes
}

fn crc32_simple(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn zip_deflate_real(path: &std::path::Path, name: &str, text: &str) {
    let plain = text.as_bytes();
    let comp = deflate_fijo(plain);
    let crc = crc32_simple(plain);
    let mut out: Vec<u8> = Vec::new();
    let u16le = |v: u16| v.to_le_bytes();
    let u32le = |v: u32| v.to_le_bytes();
    // Header local
    out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    out.extend_from_slice(&u16le(20));
    out.extend_from_slice(&u16le(0x0800));
    out.extend_from_slice(&u16le(8)); // deflate
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0x0021));
    out.extend_from_slice(&u32le(crc));
    out.extend_from_slice(&u32le(comp.len() as u32));
    out.extend_from_slice(&u32le(plain.len() as u32));
    out.extend_from_slice(&u16le(name.len() as u16));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&comp);
    let cd_start = out.len() as u32;
    out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    out.extend_from_slice(&u16le(20));
    out.extend_from_slice(&u16le(20));
    out.extend_from_slice(&u16le(0x0800));
    out.extend_from_slice(&u16le(8));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0x0021));
    out.extend_from_slice(&u32le(crc));
    out.extend_from_slice(&u32le(comp.len() as u32));
    out.extend_from_slice(&u32le(plain.len() as u32));
    out.extend_from_slice(&u16le(name.len() as u16));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u32le(0));
    out.extend_from_slice(&u32le(0));
    out.extend_from_slice(name.as_bytes());
    let cd_size = out.len() as u32 - cd_start;
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(0));
    out.extend_from_slice(&u16le(1));
    out.extend_from_slice(&u16le(1));
    out.extend_from_slice(&u32le(cd_size));
    out.extend_from_slice(&u32le(cd_start));
    out.extend_from_slice(&u16le(0));
    fs::write(path, out).expect("escribir zip deflate de prueba");
}

#[test]
fn zip_lee_deflate_real() {
    let dir = unique_dir("deflate");
    fs::create_dir_all(&dir).expect("crear dir");
    zip_deflate_real(
        &dir.join("real.zip"),
        "mensaje.txt",
        "deflate de verdad, hola zipper",
    );
    let stdout = assert_success(&run_program(
        &dir,
        r#"collect zipper
write(zipper.leer("real.zip", "mensaje.txt"))
let l = zipper.listar("real.zip")
write(l.total, l.entradas[0].tamano, l.entradas[0].comprimido < l.entradas[0].tamano)
let e = zipper.descomprimir("real.zip", "out")
write(e.entradas)
"#,
    ));
    assert!(
        stdout.contains("deflate de verdad, hola zipper"),
        "stdout: {:?}",
        stdout
    );
    assert!(stdout.contains("1 30"), "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("out/mensaje.txt")).unwrap(),
        "deflate de verdad, hola zipper"
    );
}

/// ZIP con entrada `../evil.txt`: la extracción debe rechazarse
/// (guarda anti zip-slip) sin escribir fuera de la carpeta destino.
#[test]
fn zip_slip_rechazado() {
    let dir = unique_dir("slip");
    fs::create_dir_all(&dir).expect("crear dir");
    // Arma un zip stored con nombre peligroso reutilizando el
    // formato mínimo (una entrada, método 0).
    let plain = b"malo";
    let crc = crc32_simple(plain);
    let name = "../evil.txt";
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0x0800u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0x0021u16.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(plain);
    let cd_start = out.len() as u32;
    out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0x0800u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0x0021u16.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    let cd_size = out.len() as u32 - cd_start;
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_start.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    fs::write(dir.join("evil.zip"), out).expect("escribir evil.zip");

    let output = run_program(
        &dir,
        "collect zipper\nzipper.descomprimir(\"evil.zip\", \"out\")\n",
    );
    assert_error_contains(&output, "peligrosa");
    assert!(!dir.join("evil.txt").exists(), "no debio escribir fuera");
}
