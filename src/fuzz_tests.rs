//! Fuzzing determinista sin dependencias externas.
//!
//! Cubre tres frentes:
//! - preprocesador + lexer + parser con texto aleatorio (nunca deben paniquear);
//! - ejecución de programas generados con una gramática segura (sin `collect`,
//!   `write`, `input` ni librerías) para ejercitar el intérprete;
//! - regresiones internas del preprocesador con espacios Unicode.

use crate::{lexer, parser, preprocess_python_blocks, run_source_with_path};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        debug_assert!(hi >= lo);
        lo + self.below((hi - lo + 1) as usize) as i64
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

#[test]
fn fuzz_preprocesador_lexer_parser_no_panican() {
    let fragments: &[&str] = &[
        "let",
        "when",
        "these",
        "didnt",
        "model",
        "collect",
        "return",
        "for",
        "in",
        "while",
        "break",
        "continue",
        "true",
        "false",
        "python.exect",
        "python.exect.save",
        "x",
        "y",
        "f",
        "0",
        "1",
        "9",
        "123",
        "1.5",
        " ",
        "  ",
        "\t",
        "\n",
        "\r\n",
        "\u{00A0}",
        "\u{1F600}",
        "á",
        "π",
        "\"",
        "\"abc\"",
        "\\",
        "\\n",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        ",",
        ";",
        ":",
        ":=",
        "=",
        "==",
        "!=",
        "<",
        ">",
        "<=",
        ">=",
        "+",
        "-",
        "*",
        "/",
        "%",
        "**",
        "@",
        "&&",
        "||",
        "!",
        ".",
        "..",
        "//comentario",
        "<end>",
        ")",
        "\n    ",
        "\n \u{00A0}\u{00A0}\n",
    ];
    let mut rng = Rng::new(0xF022_1234_ABCD_9876);

    for case in 0..500 {
        let mut src = String::new();
        if case % 5 == 0 {
            src.push_str("python.exect = (\n");
            let lines = rng.below(6);
            for _ in 0..lines {
                src.push_str(rng.pick(fragments));
                src.push('\n');
            }
            if case % 2 == 0 {
                src.push_str("    x = 1\n \u{00A0}\u{00A0}\n\u{1F600}\n)\n");
            }
        }
        let count = rng.below(90);
        for _ in 0..count {
            src.push_str(rng.pick(fragments));
        }

        let processed = preprocess_python_blocks(&src);
        if let Ok(tokens) = lexer::tokenize(&processed) {
            let mut parser = parser::Parser::new(tokens);
            let _ = parser.parse_program_with_lines();
        }
    }
}

fn build_numeric_segment(rng: &mut Rng, id: usize) -> String {
    let a = rng.range(-12, 12);
    let b = rng.range(0, 9);
    let c = rng.range(-4, 4);
    let op = rng.pick(&["+", "-", "*", "%", "**"]);
    let den = rng.range(0, 5);
    format!(
        "let a{id} = {a} {op} {b}\nlet b{id} = (a{id} + {c}) / {den}\nlet c{id} = a{id} < b{id} && b{id} != 0\n"
    )
}

fn build_string_segment(rng: &mut Rng, id: usize) -> String {
    let left = rng.pick(&["a", "bb", "ccc", "hola", "x,y", "  texto  "]);
    let right = rng.pick(&["z", "mundo", "!", "aa"]);
    let method = rng.pick(&[
        "upper()",
        "lower()",
        "trim()",
        "len",
        "replace(\"a\", \"xy\")",
        "split(\",\")",
        "chars()",
        "repeat(3)",
        "contains(\"a\")",
        "starts_with(\"a\")",
        "ends_with(\"a\")",
    ]);
    format!(
        "let s{id} = \"{left}\"\nlet t{id} = s{id} + \"{right}\"\nlet u{id} = s{id}.{method}\nlet v{id} = s{id}.split(\",\")\nlet w{id} = v{id}.join(\"-\")\n"
    )
}

fn build_list_segment(rng: &mut Rng, id: usize) -> String {
    let a = rng.pick(&["pera", "uva", "kiwi", "manzana"]);
    let b = rng.pick(&["pera", "uva", "kiwi", "manzana"]);
    let c = rng.pick(&["pera", "uva", "kiwi", "manzana"]);
    let k = rng.below(5);
    format!(
        "let xs{id} = [\"{a}\", \"{b}\", \"{c}\"]\nlet ys{id} = xs{id}.push(\"nuevo\")\nlet zs{id} = xs{id}.concat([\"a\", \"b\"])\nlet ord{id} = zs{id}.sort().reverse()\nlet sl{id} = ord{id}.take({k}).skip(1)\nlet jn{id} = ord{id}.join(\",\")\nlet idx{id} = xs{id}[0]\nlet cut{id} = xs{id}[0:2]\nlet n{id} = [[\"a\", \"b\"], [\"c\"]]\n"
    )
}

fn build_tensor_segment(rng: &mut Rng, id: usize) -> String {
    let rows = rng.range(1, 3) as usize;
    let cols = rng.range(1, 3) as usize;
    let total = rows * cols;
    let k = rng.range(-3, 3);
    format!(
        "let ta{id} = zeros({rows}, {cols})\nlet tb{id} = ones({rows}, {cols})\nlet tc{id} = ta{id} + tb{id} * {k}\nlet td{id} = ta{id} @ ta{id}.T\nlet te{id} = td{id}.reshape([{total}])\nlet tf{id} = ta{id}[0:1, 0:{cols}]\n"
    )
}

fn build_loop_segment(rng: &mut Rng, id: usize) -> String {
    let k = rng.below(9);
    format!(
        "let i{id} = 0\nwhile i{id} < {k} {{\n    i{id} = i{id} + 1\n}}\nlet acc{id} = 0\nfor j{id} in 0..{k} {{\n    acc{id} = acc{id} + j{id}\n}}\nfor item{id} in [1, 2, 3] {{\n    acc{id} = acc{id} + item{id}\n}}\n"
    )
}

fn build_when_segment(rng: &mut Rng, id: usize) -> String {
    let a = rng.range(-5, 5);
    let b = rng.range(-5, 5);
    format!(
        "when {a} < {b} {{\n    let w{id} = {a} + {b}\n}} didnt {{\n    let w{id} = {a} - {b}\n}}\nlet bb{id} = ({a} <= {b}) || ({a} == {b})\n"
    )
}

fn build_function_segment(rng: &mut Rng, id: usize) -> String {
    let mul = rng.range(-3, 3);
    let add = rng.range(-5, 5);
    let n = rng.below(7);
    format!(
        "let f{id}(x) {{\n    return x * {mul} + {add}\n}}\nlet r{id} = f{id}({n})\nlet rec{id}(n) {{\n    when n <= 0 {{\n        return 0\n    }} didnt {{\n        return n + rec{id}(n - 1)\n    }}\n}}\nlet rr{id} = rec{id}({n})\n"
    )
}

#[test]
fn fuzz_ejecucion_gramatica_segura_no_panica() {
    let mut rng = Rng::new(0x00C0_FFEE_1234_5678);
    for case in 0..300 {
        let mut source = String::new();
        let segments = 1 + rng.below(3);
        for i in 0..segments {
            let id = case * 4 + i;
            let segment = match rng.below(7) {
                0 => build_numeric_segment(&mut rng, id),
                1 => build_string_segment(&mut rng, id),
                2 => build_list_segment(&mut rng, id),
                3 => build_tensor_segment(&mut rng, id),
                4 => build_loop_segment(&mut rng, id),
                5 => build_when_segment(&mut rng, id),
                _ => build_function_segment(&mut rng, id),
            };
            source.push_str(&segment);
        }
        source.push_str("\n<end>\n");
        // Los errores de tipo/rango son esperados en algunos programas;
        // lo que se verifica es que nunca haya panic ni stack overflow.
        let _ = run_source_with_path(&source, None);
    }
}

#[test]
fn preprocesador_no_corta_caracteres_unicode() {
    for weird in [
        " \u{00A0}\u{00A0}",
        " \u{1F600}\u{1F600}",
        " \u{00E9}\u{00E9}",
    ] {
        let src = format!("python.exect = (\n    x = 1\n{weird}\n)\n<end>\n");
        let processed = preprocess_python_blocks(&src);
        assert!(processed.starts_with("__python_exect(\""));
        assert!(processed.contains("x = 1"));
        let unicode_part = weird.trim_start_matches(' ');
        assert!(
            processed.contains(unicode_part),
            "se perdieron caracteres Unicode de {:?}: {:?}",
            weird,
            processed
        );
        assert!(processed.ends_with(")\n<end>\n"));
    }
}
