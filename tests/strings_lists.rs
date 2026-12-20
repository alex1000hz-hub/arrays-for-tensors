//! Tests de los métodos integrados de `stringt` y `lista`, y del bucle
//! `for x in ...` (listas, tensores 1D y textos).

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
        "tensorlang_strlist_{}_{}_{}_{}.tlang",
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
        "se esperaba exit != 0 y se obtuvo {:?}\nstdout: {:?}",
        output.status,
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
fn string_methods_basicos() {
    let output = run_source(
        "string_methods",
        concat!(
            "let s = \"  Hola Mundo  \"\n",
            "write(s.trim())\n",
            "write(s.upper())\n",
            "write(s.lower())\n",
            "write(s.len)\n",
            "write(s.contains(\"Mundo\"))\n",
            "write(s.starts_with(\"  Hola\"))\n",
            "write(s.ends_with(\"  \"))\n",
            "write(\"a,b,c\".split(\",\"))\n",
            "write(\"a,b,c\".split(\",\").len)\n",
            "write(\"a,b,c\".split(\",\").join(\"-\"))\n",
            "write(\"hola\".replace(\"l\", \"L\"))\n",
            "write(\"ab\".repeat(3))\n",
            "write(\"123\".to_number() + 1)\n",
            "write(\"1.5\".to_number() + 1)\n",
            "write(\"abc\".chars())\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        concat!(
            "Hola Mundo\n",
            "  HOLA MUNDO  \n",
            "  hola mundo  \n",
            "14\n",
            "true\n",
            "true\n",
            "true\n",
            "[a, b, c]\n",
            "3\n",
            "a-b-c\n",
            "hoLa\n",
            "ababab\n",
            "124\n",
            "2.5\n",
            "[a, b, c]\n",
        ),
    );
}

#[test]
fn list_methods_basicos() {
    let output = run_source(
        "list_methods",
        concat!(
            "let xs = [\"pera\", \"manzana\", \"uva\"]\n",
            "write(xs.len)\n",
            "write(xs.empty)\n",
            "write(xs.push(\"kiwi\"))\n",
            "write(xs.concat([\"a\", \"b\"]))\n",
            "write(xs.reverse())\n",
            "write(xs.sort())\n",
            "write(xs.sort().join(\", \"))\n",
            "write(xs.contains(\"uva\"))\n",
            "write(xs.index_of(\"manzana\"))\n",
            "write(xs.index_of(\"noexiste\"))\n",
            "write(xs.take(2))\n",
            "write(xs.skip(1))\n",
            "write(xs.first())\n",
            "write(xs.last())\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        concat!(
            "3\n",
            "false\n",
            "[pera, manzana, uva, kiwi]\n",
            "[pera, manzana, uva, a, b]\n",
            "[uva, manzana, pera]\n",
            "[manzana, pera, uva]\n",
            "manzana, pera, uva\n",
            "true\n",
            "1\n",
            "-1\n",
            "[pera, manzana]\n",
            "[manzana, uva]\n",
            "pera\n",
            "uva\n",
        ),
    );
}

#[test]
fn for_each_lista_texto_y_tensor() {
    let output = run_source(
        "for_each",
        concat!(
            "let xs = [\"a\", \"b\"]\n",
            "for x in xs {\n",
            "    write(x)\n",
            "}\n",
            "for c in \"ab\" {\n",
            "    write(c)\n",
            "}\n",
            "for n in [10, 20, 30] {\n",
            "    write(n)\n",
            "}\n",
            "let total = 0\n",
            "for n in [1, 2, 3] {\n",
            "    total = total + n\n",
            "}\n",
            "write(total)\n",
            "for n in [1, 2, 3, 4] {\n",
            "    when n == 3 {\n",
            "        break\n",
            "    }\n",
            "    write(n)\n",
            "}\n",
        ),
    );
    assert_success_with_stdout(&output, "a\nb\na\nb\n10\n20\n30\n6\n1\n2\n");
}

#[test]
fn for_each_rechaza_tipos_y_tensores_multidimensionales() {
    let output = run_source("for_each_num", "for x in 42 {\n    write(x)\n}\n");
    assert_error_contains(&output, "lista, un tensor 1D o un stringt");

    let output = run_source(
        "for_each_2d",
        "for x in [[1, 2], [3, 4]] {\n    write(x)\n}\n",
    );
    assert_error_contains(&output, "tensor 1D");
}

#[test]
fn string_y_list_errores_claros() {
    let output = run_source("split_vacio", "write(\"a\".split(\"\"))\n");
    assert_error_contains(&output, "separador no puede ser vacío");

    let output = run_source("sort_mixto", "write([1, \"a\"].sort())\n");
    assert_error_contains(&output, "números, textos o bool");

    let output = run_source("string_metodo", "write(\"a\".noexiste())\n");
    assert_error_contains(&output, "no tiene el método 'noexiste'");
    assert_error_contains(&output, "upper");

    let output = run_source("lista_metodo", "write([\"a\"].noexiste())\n");
    assert_error_contains(&output, "no tiene el método 'noexiste'");
    assert_error_contains(&output, "push");
}

#[test]
fn for_con_paso_step_y_paso_contextual() {
    let output = run_source(
        "for_step",
        concat!(
            "for i in 0..10 step 2 {\n",
            "    write(i)\n",
            "}\n",
            "let paso = 3\n",
            "for i in 0..8 paso 3 {\n",
            "    write(i)\n",
            "}\n",
            "for step in 0..3 {\n",
            "    write(step)\n",
            "}\n",
            "let suma = 0\n",
            "for i in 0..10 step 2 {\n",
            "    suma = suma + i\n",
            "}\n",
            "write(suma)\n",
        ),
    );
    assert_success_with_stdout(&output, "0\n2\n4\n6\n8\n0\n3\n6\n0\n1\n2\n20\n");
}

#[test]
fn for_con_paso_invalido_falla() {
    for (source, needle) in [
        (
            "for i in 0..10 step 0 {\n    write(i)\n}\n",
            "paso del bucle 'for' debe ser un entero positivo",
        ),
        (
            "for i in 0..10 paso -2 {\n    write(i)\n}\n",
            "paso del bucle 'for' debe ser un entero positivo",
        ),
        (
            "for i in 0..10 step 1.5 {\n    write(i)\n}\n",
            "paso del bucle 'for'",
        ),
    ] {
        let output = run_source("for_step_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn assert_condicion_y_mensaje() {
    let output = run_source(
        "assert_ok",
        concat!(
            "assert(1 < 2)\n",
            "assert(true, \"no se muestra\")\n",
            "let x = 3\n",
            "assert(x == 3, \"x debe ser 3\")\n",
            "write(\"ok\")\n",
        ),
    );
    assert_success_with_stdout(&output, "ok\n");

    let output = run_source("assert_default", "assert(false)\n");
    assert_error_contains(&output, "assert: la condición es falsa");

    let output = run_source("assert_msg", "assert(1 == 2, \"debe fallar\")\n");
    assert_error_contains(&output, "assert: debe fallar");

    let output = run_source("assert_tipo", "assert(1)\n");
    assert_error_contains(&output, "assert espera una condición bool");

    let output = run_source("assert_arity", "assert()\n");
    assert_error_contains(&output, "assert espera (condición) o (condición, mensaje)");
}

#[test]
fn string_metodos_lineas_indice_y_recortes() {
    let output = run_source(
        "string_nuevos",
        concat!(
            "write(\"  hola  \".trim_start())\n",
            "write(\"  hola  \".trim_end())\n",
            "write(\"a\\nb\\nc\".lines())\n",
            "write(\"uno\\ndos\\n\".lines().len)\n",
            "write(\"uno\\n\\ndos\".lineas())\n",
            "write(\"\".lines().len)\n",
            "write(\"hola mundo\".index_of(\"mundo\"))\n",
            "write(\"hola mundo\".indice(\"x\"))\n",
            "write(\"ñandú\".index_of(\"dú\"))\n",
            "write(\"ñandú\".index_of(\"ndú\"))\n",
            "write(\"abc\".index_of(\"\"))\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        concat!(
            "hola  \n",
            "  hola\n",
            "[a, b, c]\n",
            "2\n",
            "[uno, , dos]\n",
            "0\n",
            "5\n",
            "-1\n",
            "3\n",
            "2\n",
            "0\n",
        ),
    );
}

#[test]
fn lista_insertar_quitar_y_aplanar() {
    let output = run_source(
        "lista_nuevos",
        concat!(
            "let xs = [\"a\", \"b\", \"c\"]\n",
            "write(xs.insert(1, \"x\"))\n",
            "write(xs.insert(3, \"z\"))\n",
            "write(xs.insert(0, \"q\"))\n",
            "write(xs)\n",
            "write(xs.remove(0))\n",
            "write(xs.remove(-1))\n",
            "write(xs.quitar(1))\n",
            "write(xs)\n",
            "write([[\"a\", \"b\"], [\"c\"], \"d\"].flatten())\n",
            "write(\"\".chars().flatten())\n",
        ),
    );
    assert_success_with_stdout(
        &output,
        concat!(
            "[a, x, b, c]\n",
            "[a, b, c, z]\n",
            "[q, a, b, c]\n",
            "[a, b, c]\n",
            "[b, c]\n",
            "[a, b]\n",
            "[a, c]\n",
            "[a, b, c]\n",
            "[a, b, c, d]\n",
            "[]\n",
        ),
    );

    for (source, needle) in [
        (
            "write([\"a\", \"b\"].insert(3, \"x\"))\n",
            "insert: índice 3 fuera de rango",
        ),
        (
            "write([\"a\", \"b\"].insert(-1, \"x\"))\n",
            "insert: índice -1 fuera de rango",
        ),
        (
            "write(\"\".chars().remove(0))\n",
            "remove: no se puede quitar de una lista vacía",
        ),
        (
            "write([\"a\", \"b\"].quitar(5))\n",
            "quitar: índice 5 fuera de rango",
        ),
    ] {
        let output = run_source("lista_nuevos_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn string_index_y_slice() {
    let output = run_source(
        "string_index",
        "write(\"hola\"[1])\nwrite(\"hola\"[-1])\nwrite(\"hola\"[1:3])\nwrite(\"hola\"[:2])\nwrite(\"hola\"[2:])\nwrite(\"ñandú\"[0])\nwrite(\"hola\"[0:99])\n",
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert_eq!(
        stdout, "o\na\nol\nho\nla\nñ\nhola\n",
        "stdout: {:?}",
        stdout
    );

    let cases: &[(&str, &str)] = &[
        (
            "write(\"hola\"[9])\n",
            "Índice 9 fuera de rango para un stringt de 4 carácter(es)",
        ),
        (
            "write(\"hola\"[1, 2])\n",
            "solo admite un índice o un slice",
        ),
        ("write(\"hola\"[1.5])\n", "debe ser un número entero"),
    ];
    for (source, needle) in cases {
        let output = run_source("string_index_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn slice_con_paso_en_lista_texto_y_tensor() {
    let output = run_source(
        "slice_paso",
        "let xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]\nwrite(xs[::2])\nwrite(xs[::-1])\nwrite(xs[8:2:-2])\nwrite(xs[1:5:2])\nwrite(xs[5::-1])\nwrite(xs[-2::-2])\nlet s = \"abcdefgh\"\nwrite(s[::2])\nwrite(s[::-1])\nwrite(s[5:1:-1])\nlet t = tensor([[1, 2, 3, 4], [5, 6, 7, 8]])\nwrite(t[:, ::2])\nwrite(t[::-1, :])\nlet v = var(tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))\nlet q = v[:, ::-1].sum()\nq.backward()\nwrite(v.grad)\n",
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert_eq!(
        stdout,
        "[0, 2, 4, 6, 8]\n[9, 8, 7, 6, 5, 4, 3, 2, 1, 0]\n[8, 6, 4]\n[1, 3]\n[5, 4, 3, 2, 1, 0]\n[8, 6, 4, 2, 0]\naceg\nhgfedcba\nfedc\n[[1, 3], [5, 7]]\n[[5, 6, 7, 8], [1, 2, 3, 4]]\n[[1, 1, 1], [1, 1, 1]]\n",
        "stdout: {:?}",
        stdout
    );

    let cases: &[(&str, &str)] = &[
        (
            "let xs = [1, 2, 3]\nwrite(xs[::0])\n",
            "paso del slice no puede ser 0",
        ),
        ("write(\"hola\"[::0])\n", "paso del slice no puede ser 0"),
        (
            "let t = tensor([[1, 2], [3, 4]])\nwrite(t[::0, :])\n",
            "paso del slice no puede ser 0",
        ),
        (
            "let xs = [1, 2, 3]\nwrite(xs[::1.5])\n",
            "debe ser un número entero",
        ),
    ];
    for (source, needle) in cases {
        let output = run_source("slice_paso_bad", source);
        assert_error_contains(&output, needle);
    }
}

#[test]
fn contar_en_texto_y_lista() {
    let output = run_source(
        "contar",
        "write(\"hola hola chau\".count(\"hola\"))\nwrite(\"aaa\".contar(\"aa\"))\nwrite(\"hola\".contar(\"z\"))\nwrite([1, 2, 2, 3, 2].count(2))\nlet xs = [1, 2, 2, 3, 2, \"x\"][0:5]\nwrite(xs.count(2))\nwrite([\"a\", \"b\", \"a\"].contar(\"a\"))\nwrite([].count(1))\n",
    );
    assert!(
        output.status.success(),
        "exit={:?}\nstdout: {:?}\nstderr: {:?}",
        output.status,
        stdout_of(&output),
        stderr_of(&output)
    );
    assert_eq!(stdout_of(&output), "2\n1\n0\n3\n3\n2\n0\n");

    let cases: &[(&str, &str)] = &[
        (
            "write(\"hola\".count(\"\"))\n",
            "el texto a contar no puede ser vacío",
        ),
        ("write(\"hola\".count(2))\n", "debe ser stringt"),
        ("write([1].count())\n", "espera 1 argumento"),
    ];
    for (source, needle) in cases {
        let output = run_source("contar_bad", source);
        assert_error_contains(&output, needle);
    }
}
