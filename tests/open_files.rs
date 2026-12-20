//! Tests de integración de archivos: builtin global `open(ruta[, modo])`.
//!
//! Ejecutan el binario como caja negra en una carpeta temporal única que
//! también es el directorio de trabajo del programa, para que las rutas
//! relativas sean las mismas que en un uso real.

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
        "tensorlang_open_{}_{}_{}_{}",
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

fn assert_error_contains(output: &Output, needle: &str) -> String {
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
    stderr
}

#[test]
fn open_write_read_y_write_de_archivo() {
    let dir = unique_dir("basico");
    let code = r#"let a = open("notas.txt", w)
write(a)
write(a.name, a.mode, a.closed, a.readable(), a.writable())
write(a.write("hola\nmundo\n"))
write(a.nombre, a.modo, a.cerrado)
a.close()
write(a)
write(a.closed, a.cerrado)
let b = open("notas.txt")
write(b)
write(b.closed)
b.close()
write(b)
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "archivo(notas.txt, w)\n",
        "notas.txt w false false true\n",
        "11\n",
        "notas.txt w false\n",
        "archivo(notas.txt, w, cerrado)\n",
        "true true\n",
        "hola\n",
        "mundo\n",
        "\n",
        "false\n",
        "archivo(notas.txt, r, cerrado)\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("notas.txt")).expect("leer notas.txt"),
        "hola\nmundo\n"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn modos_sin_comillas_y_canonicos() {
    let dir = unique_dir("modos");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");

    // (archivo, modo escrito en el programa, modo canónico, legible, escribible)
    let cases: &[(&str, &str, &str, bool, bool)] = &[
        ("m_r.txt", "r", "r", true, false),
        ("m_rt.txt", "rt", "r", true, false),
        ("m_rb.txt", "rb", "rb", true, false),
        ("m_rplus.txt", "r+", "r+", true, true),
        ("m_rbplus.txt", "rb+", "rb+", true, true),
        ("m_rplus_t.txt", "r+t", "r+", true, true),
        ("m_w.txt", "w", "w", false, true),
        ("m_wt.txt", "wt", "w", false, true),
        ("m_wplus.txt", "w+", "w+", true, true),
        ("m_wb.txt", "wb", "wb", false, true),
        ("m_wbplus.txt", "wb+", "wb+", true, true),
        ("m_wplus_b.txt", "w+b", "wb+", true, true),
        ("m_a.txt", "a", "a", false, true),
        ("m_aplus.txt", "a+", "a+", true, true),
        ("m_ab.txt", "ab", "ab", false, true),
        ("m_abplus.txt", "ab+", "ab+", true, true),
        ("m_x.txt", "x", "x", false, true),
        ("m_xplus.txt", "x+", "x+", true, true),
        ("m_xb.txt", "xb", "xb", false, true),
        ("m_xbplus.txt", "xb+", "xb+", true, true),
    ];

    let mut code = String::new();
    let mut expected = String::new();
    for (index, (file, mode, canonical, readable, writable)) in cases.iter().enumerate() {
        if mode.starts_with('r') {
            fs::write(dir.join(file), "contenido\n").expect("crear archivo de lectura");
        }
        code.push_str(&format!(
            "let f{} = open(\"{}\", {})\nwrite(f{}.mode, f{}.readable(), f{}.writable())\nf{}.close()\n",
            index, file, mode, index, index, index, index
        ));
        expected.push_str(&format!(
            "{} {} {}\n",
            canonical,
            if *readable { "true" } else { "false" },
            if *writable { "true" } else { "false" }
        ));
    }

    // Formas con stringt y con variable de modo.
    fs::write(dir.join("cadena.txt"), "para lectura\n").expect("crear cadena.txt");
    code.push_str(
        r#"let s1 = open("cadena.txt", "br")
write(s1.mode, s1.readable(), s1.writable())
s1.close()
let s2 = open("m_w.txt", "w+b")
write(s2.mode, s2.readable(), s2.writable())
s2.close()
let modo = "a+"
let s3 = open("variable.txt", modo)
write(s3.mode, s3.tell())
s3.close()
"#,
    );
    expected.push_str("rb true false\nwb+ true true\na+ 0\n");

    let output = run_program(&dir, &code);
    let stdout = assert_success(&output);
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn errores_de_apertura_y_modos_invalidos() {
    let dir = unique_dir("errores_open");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("existe.txt"), "ya estoy").expect("crear existe.txt");

    let cases: &[(&str, &[&str])] = &[
        (
            r#"let f = open("x.txt", "z")"#,
            &["open: modo inválido 'z'"],
        ),
        (
            r#"let f = open("x.txt", "rw")"#,
            &["open: modo inválido 'rw'"],
        ),
        (r#"let f = open("x.txt", "")"#, &["open: modo inválido ''"]),
        (
            r#"let f = open("no_existe.txt", r)"#,
            &["open: el archivo 'no_existe.txt' no existe (modo 'r')"],
        ),
        (
            r#"let f = open("existe.txt", x)"#,
            &[
                "open: el archivo 'existe.txt' ya existe",
                "modo 'x' no permite sobrescribir",
            ],
        ),
        (
            r#"let f = open("existe.txt", x+)"#,
            &[
                "open: el archivo 'existe.txt' ya existe",
                "modo 'x+' no permite sobrescribir",
            ],
        ),
        (
            r#"let f = open()"#,
            &["open espera (ruta) o (ruta, modo), pero recibió 0 argumento(s)"],
        ),
        (
            r#"let f = open("x.txt", "r", 1)"#,
            &["open espera (ruta) o (ruta, modo), pero recibió 3 argumento(s)"],
        ),
        (
            r#"let f = open(123, r)"#,
            &["open espera la ruta como stringt, pero se obtuvo number"],
        ),
        (
            r#"let f = open("x.txt", 123)"#,
            &["open espera el modo como stringt"],
        ),
    ];

    for (code, needles) in cases {
        let output = run_program(&dir, code);
        for needle in *needles {
            assert_error_contains(&output, needle);
        }
    }
    // Los intentos fallidos no deben crear ni modificar archivos.
    assert!(!dir.join("x.txt").exists(), "no debería existir x.txt");
    assert_eq!(
        fs::read_to_string(dir.join("existe.txt")).expect("leer existe.txt"),
        "ya estoy"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn texto_read_readline_readlines_seek_y_tell() {
    let dir = unique_dir("texto");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("texto.txt"), "uno\ndos\ntres").expect("crear texto.txt");
    fs::write(dir.join("uni.txt"), "áé\nfin").expect("crear uni.txt");

    let code = r#"let f = open("texto.txt", r)
write("[" + f.read(2) + "]")
write(f.tell())
write("[" + f.readline() + "]")
write(f.tell())
let resto = f.readlines()
write(resto.len)
write("[" + resto[0] + "]")
write("[" + resto[1] + "]")
write("[" + f.read() + "]")
write(f.seek(0))
write("[" + f.readline(2) + "]")
write(f.tell())
write(f.seek(-4, 2))
write("[" + f.read() + "]")
write(f.seek(2, "cur"))
write(f.tell())
f.close()

let u = open("uni.txt", "r")
write("[" + u.read(2) + "]")
write(u.tell())
write(u.readline().len())
write("[" + u.read() + "]")
u.close()
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "[un]\n", "2\n", "[o\n", "]\n", "4\n", "2\n", "[dos\n", "]\n", "[tres]\n", "[]\n", "0\n",
        "[un]\n", "2\n", "8\n", "[tres]\n", "14\n", "14\n", "[áé]\n", "4\n", "1\n", "[fin]\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("texto.txt")).expect("leer texto.txt"),
        "uno\ndos\ntres"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn modos_plus_y_append() {
    let dir = unique_dir("plus");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("rplus.txt"), "abcdef").expect("crear rplus.txt");
    fs::write(dir.join("app.txt"), "abc").expect("crear app.txt");

    let code = r#"let w = open("wplus.txt", w+)
write(w.write("hola mundo"))
w.seek(5)
write(w.write("X"))
w.seek(0)
write("[" + w.read() + "]")
w.close()

let r = open("rplus.txt", r+)
write("[" + r.read(2) + "]")
r.write("XY")
r.seek(0)
write("[" + r.read() + "]")
r.close()

let a = open("app.txt", a+)
write(a.tell())
a.seek(0)
write("[" + a.read(1) + "]")
write(a.write("Z"))
a.seek(0)
write("[" + a.read() + "]")
a.close()
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "10\n",
        "1\n",
        "[hola Xundo]\n",
        "[ab]\n",
        "[abXYef]\n",
        "3\n",
        "[a]\n",
        "1\n",
        "[abcZ]\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    assert_eq!(
        fs::read_to_string(dir.join("wplus.txt")).expect("leer wplus.txt"),
        "hola Xundo"
    );
    assert_eq!(
        fs::read_to_string(dir.join("rplus.txt")).expect("leer rplus.txt"),
        "abXYef"
    );
    assert_eq!(
        fs::read_to_string(dir.join("app.txt")).expect("leer app.txt"),
        "abcZ"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binario_bytes_string_tensor_y_lista() {
    let dir = unique_dir("binario");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("bytes.bin"), [0xffu8, 0xfe]).expect("crear bytes.bin");

    let code = r#"let raw = open("bytes.bin", rb)
write(raw.read())
raw.close()

let b = open("bin.dat", wb+)
write(b.write("Aé"))
b.write([0, 1, 255])
b.seek(0)
let datos = b.read()
write(datos)
write(datos.len)
write(b.tell())
b.close()

let copia = open("copia.dat", wb)
copia.write(datos)
copia.close()

let t = open("tensor.dat", wb)
write(t.write([65, 66, 67]))
t.close()

let ab = open("copia.dat", ab)
ab.write([33])
ab.close()

let ap = open("bin.dat", ab+)
write(ap.tell())
ap.seek(0)
let todo = ap.read()
write(todo)
ap.close()
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    let expected = concat!(
        "[255, 254]\n",
        "3\n",
        "[65, 195, 169, 0, 1, 255]\n",
        "6\n",
        "6\n",
        "3\n",
        "6\n",
        "[65, 195, 169, 0, 1, 255]\n",
    );
    assert_eq!(stdout, expected, "stdout: {:?}", stdout);
    assert_eq!(
        fs::read(dir.join("bin.dat")).expect("leer bin.dat"),
        [65u8, 195, 169, 0, 1, 255]
    );
    assert_eq!(
        fs::read(dir.join("copia.dat")).expect("leer copia.dat"),
        [65u8, 195, 169, 0, 1, 255, 33]
    );
    assert_eq!(
        fs::read(dir.join("tensor.dat")).expect("leer tensor.dat"),
        [65u8, 66, 67]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binario_y_texto_errores_de_contenido() {
    let dir = unique_dir("contenido_errores");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("invalido.bin"), [0xffu8, 0xfe]).expect("crear invalido.bin");

    let cases: &[(&str, &[&str])] = &[
        (
            r#"let f = open("invalido.bin", r)
write(f.read())"#,
            &["no es UTF-8 válido en modo texto", "modo binario"],
        ),
        (
            r#"let f = open("x.bin", wb)
f.write([256])"#,
            &["cada byte debe ser un entero entre 0 y 255"],
        ),
        (
            r#"let f = open("x.bin", wb)
f.write([[1, 2], [3, 4]])"#,
            &["el tensor debe ser 1D de bytes"],
        ),
        (
            r#"let f = open("x.txt", w)
f.write([65])"#,
            &["en modo texto el contenido debe ser stringt"],
        ),
        (
            r#"let f = open("x.txt", w)
f.writelines(["a", 1])"#,
            &["writelines: en modo texto cada elemento debe ser stringt"],
        ),
        (
            r#"let f = open("x.txt", w)
f.writelines("no es lista")"#,
            &["writelines espera una lista"],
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

#[test]
fn writelines_flush_y_errores_de_archivo_cerrado_o_modo() {
    let dir = unique_dir("metodos");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    fs::write(dir.join("solo_lectura.txt"), "hola").expect("crear solo_lectura.txt");

    let code = r#"let f = open("ops.txt", w+)
f.writelines(["a\n", "b\n"])
f.flush()
write(f.tell())
f.seek(0)
let ls = f.readlines()
write(ls.len)
write(ls[0] + ls[1])
write(f.readable(), f.writable(), f.seekable())
f.close()
f.close()
write(f.closed)
"#;
    let output = run_program(&dir, code);
    let stdout = assert_success(&output);
    assert_eq!(
        stdout, "4\n2\na\nb\n\ntrue true true\ntrue\n",
        "stdout: {:?}",
        stdout
    );
    assert_eq!(
        fs::read_to_string(dir.join("ops.txt")).expect("leer ops.txt"),
        "a\nb\n"
    );

    let cases: &[(&str, &[&str])] = &[
        (
            r#"let f = open("cerrado.txt", w)
f.write("hola")
f.close()
f.read()"#,
            &["read: el archivo 'cerrado.txt' está cerrado"],
        ),
        (
            r#"let f = open("cerrado.txt", w)
f.close()
f.write("x")"#,
            &["write: el archivo 'cerrado.txt' está cerrado"],
        ),
        (
            r#"let f = open("cerrado.txt", w)
f.close()
f.flush()"#,
            &["flush: el archivo 'cerrado.txt' está cerrado"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.write("x")"#,
            &["write: el archivo 'solo_lectura.txt' no está abierto para escritura (modo 'r')"],
        ),
        (
            r#"let f = open("escritura.txt", w)
f.read()"#,
            &["read: el archivo 'escritura.txt' no está abierto para lectura (modo 'w')"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.writelines(["x"])"#,
            &["writelines: el archivo 'solo_lectura.txt' no está abierto para escritura (modo 'r')"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.foo()"#,
            &["El archivo no tiene el método 'foo'"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
write(f.foo)"#,
            &["'archivo' no tiene la propiedad 'foo'"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.read(-1)"#,
            &["read: el tamaño no puede ser negativo (se obtuvo -1)"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.seek(0, 5)"#,
            &["seek: 'desde' debe ser 0, 1, 2 o un stringt ('start', 'current', 'end')"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.seek(0, "atras")"#,
            &["seek: 'desde' inválido 'atras'"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.seek(f)"#,
            &["seek: el desplazamiento debe ser un número entero"],
        ),
        (
            r#"let f = open("solo_lectura.txt", r)
f.read(f)"#,
            &["read: el tamaño debe ser un número entero"],
        ),
    ];

    for (case_code, needles) in cases {
        let case_output = run_program(&dir, case_code);
        for needle in *needles {
            assert_error_contains(&case_output, needle);
        }
    }
    assert_eq!(
        fs::read_to_string(dir.join("solo_lectura.txt")).expect("leer solo_lectura.txt"),
        "hola"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn archivos_abiertos_se_cierran_al_terminar_incluso_con_error() {
    let dir = unique_dir("close_all");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");

    let ok_code = r#"let a = open("sin_cerrar_1.txt", w)
let b = open("sin_cerrar_2.txt", w)
a.write("primero")
b.write("segundo")
"#;
    let output = run_program(&dir, ok_code);
    assert_success(&output);
    assert_eq!(
        fs::read_to_string(dir.join("sin_cerrar_1.txt")).expect("leer sin_cerrar_1.txt"),
        "primero"
    );
    assert_eq!(
        fs::read_to_string(dir.join("sin_cerrar_2.txt")).expect("leer sin_cerrar_2.txt"),
        "segundo"
    );

    let error_code = r#"let f = open("con_error.txt", w)
f.write("antes del error")
assert(false, "falla a propósito")
"#;
    let error_output = run_program(&dir, error_code);
    assert_error_contains(&error_output, "assert: falla a propósito");
    assert_eq!(
        fs::read_to_string(dir.join("con_error.txt")).expect("leer con_error.txt"),
        "antes del error"
    );
    let _ = fs::remove_dir_all(&dir);
}
