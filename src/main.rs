mod ast;
mod bpe;
mod cuda;
mod files;
#[cfg(test)]
mod fuzz_tests;
mod interpreter;
mod lexer;
mod libraries;
mod parser;
mod tensor;
mod transformer;
mod value;

use std::io::{self, Write};

fn main() {
    // El intérprete recursa en nativo por cada llamada del lenguaje:
    // con la pila por defecto de Windows el desborde llegaba antes que
    // el límite de profundidad propio (MAX_CALL_DEPTH). Se corre en un
    // hilo con pila grande; si no se puede crear, se sigue inline.
    match std::thread::Builder::new()
        .name("tensorlang-main".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(run_cli)
    {
        Ok(handle) => {
            if handle.join().is_err() {
                eprintln!("Error interno: el hilo principal terminó en panic");
                std::process::exit(1);
            }
        }
        Err(_) => run_cli(),
    }
}

fn run_cli() {
    let args: Vec<String> = std::env::args().collect();

    match args.len() {
        1 => interactive(),
        2 if matches!(args[1].as_str(), "-h" | "--help" | "help") => {
            print!("{}", usage());
        }
        2 if matches!(args[1].as_str(), "--version" | "-V") => {
            println!("TensorLang {}", env!("CARGO_PKG_VERSION"));
        }
        2 if args[1] == "<<configs>>" => {
            println!("{}", interpreter::configs_report());
        }
        3 if args[1] == "<<configs>>" && args[2] == "/environment" => {
            println!("Environment:\n{}", interpreter::environment_report());
        }
        3 if args[1] == "<<configs>>" => {
            eprintln!("uso: tensorlang <<configs>> [/environment]");
            std::process::exit(2);
        }
        2 => {
            if let Err(e) = run_file(&args[1]) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        3 if matches!(args[1].as_str(), "test") => match run_test_file(&args[2]) {
            Ok((passed, total)) => {
                println!("{}/{} tests pasaron", passed, total);
                if passed != total {
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        },
        3 if matches!(args[1].as_str(), "check") => {
            if let Err(e) = run_check(&args[2]) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
            println!("OK: '{}' chequeado sin errores", args[2]);
        }
        3 if matches!(args[1].as_str(), "/run" | "run") => {
            if let Err(e) = run_file(&args[2]) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        _ => {
            eprint!("{}", usage());
            std::process::exit(2);
        }
    }
}

fn usage() -> &'static str {
    "TensorLang AFT\n\
\n\
Uso:\n\
  tensorlang                      Modo interactivo: escribi el programa\n\
                                  linea por linea y terminalo con <end>\n\
  tensorlang <archivo.tlang>      Ejecuta un archivo (debe terminar en <end>)\n\
  tensorlang run <archivo.tlang>   Igual que pasar el archivo directo\n\
                                   (en el REPL el comando es /run)\n\
  tensorlang check <archivo.tlang> Chequeo estatico sin ejecutar (sintaxis, compilacion y nombres)\n\
  tensorlang test <archivo.tlang>  Corre los bloques test del archivo y reporta PASS/FAIL\n\
  tensorlang <<configs>>          Muestra la configuracion y los entornos instalados\n\
  tensorlang <<configs>> /environment  Lista los entornos instalados\n\
  tensorlang --version            Muestra la version\n\
  tensorlang --help               Muestra esta ayuda\n"
}

fn run_file(path: &str) -> Result<(), String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("Error: no se pudo leer el archivo '{}': {}", path, e))?;
    // Tolerar un BOM UTF-8 inicial (muchos editores de Windows lo
    // agregan): se quita una sola vez; el resto sigue siendo estricto.
    let src = src.strip_prefix('\u{feff}').unwrap_or(&src);
    run_source_with_path(src, Some(path))
}

fn run_check(path: &str) -> Result<(), String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("Error: no se pudo leer el archivo '{}': {}", path, e))?;
    let src = src.strip_prefix('\u{feff}').unwrap_or(&src);
    let tokens = lexer::tokenize(src)?;
    let program = parser::Parser::new(tokens).parse_program()?;
    interpreter::check_program(&program)
}

fn run_test_file(path: &str) -> Result<(usize, usize), String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("Error: no se pudo leer el archivo '{}': {}", path, e))?;
    let src = src.strip_prefix('\u{feff}').unwrap_or(&src);
    let tokens = lexer::tokenize(src)?;
    let (program, lines) = parser::Parser::new(tokens).parse_program_with_lines()?;
    interpreter::run_tests_with_source_path(&program, &lines, Some(path))
}

fn escape_for_tensorlang_string(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Reescribe los bloques `python.exect = ( ... )` y
/// `python.exect.save = ( ... )` (código Python crudo hasta la línea
/// que solo tiene `)`) como llamadas internas `__python_exect("...")`
/// para que el lexer/parser de AFT no tenga que entender Python.
fn preprocess_python_blocks(src: &str) -> String {
    let mut out = String::new();
    let mut lines = src.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        let (save, rest) = if lower.starts_with("python.exect.save") {
            (true, &trimmed["python.exect.save".len()..])
        } else if lower.starts_with("python.exect") {
            (false, &trimmed["python.exect".len()..])
        } else {
            (false, "")
        };
        let after = rest.trim();
        let is_block =
            !rest.is_empty() && after.starts_with('=') && after[1..].trim_start().starts_with('(');
        if !is_block {
            out.push_str(line);
            out.push('\n');
            continue;
        }

        let after_eq = after[1..].trim_start();
        let first = after_eq[1..].trim(); // texto tras el '(' inicial
        let mut code_lines: Vec<String> = Vec::new();
        let mut closed = false;
        if first == ")" {
            closed = true;
        } else if !first.is_empty() {
            code_lines.push(first.to_string());
        }
        if !closed {
            for next in &mut lines {
                if next.trim() == ")" {
                    closed = true;
                    break;
                }
                code_lines.push(next.to_string());
            }
        }
        if !closed {
            // Sin cierre: dejar el bloque tal cual; el parser dará su error.
            out.push_str(line);
            out.push('\n');
            for code_line in &code_lines {
                out.push_str(code_line);
                out.push('\n');
            }
            continue;
        }
        let func = if save {
            "__python_exect_save"
        } else {
            "__python_exect"
        };
        // Dedent: quitar el prefijo comun para que Python no reciba
        // un bloque inesperadamente indentado.
        let mut min_indent: Option<usize> = None;
        for code_line in &code_lines {
            if code_line.trim().is_empty() {
                continue;
            }
            let indent = code_line.len() - code_line.trim_start_matches([' ', '\t']).len();
            min_indent = Some(min_indent.map_or(indent, |m| m.min(indent)));
        }
        let cut = min_indent.unwrap_or(0);
        let dedented: Vec<&str> = code_lines
            .iter()
            .map(|line| {
                // `cut` se mide en espacios/tabs (bytes ASCII), pero una
                // línea solo de espacios Unicode puede no tener un límite
                // de carácter en ese byte: nunca cortar a mitad de un char.
                if line.len() >= cut && line.is_char_boundary(cut) {
                    &line[cut..]
                } else {
                    line.as_str()
                }
            })
            .collect();
        out.push_str(&format!(
            "{}(\"{}\")\n",
            func,
            escape_for_tensorlang_string(&dedented.join("\n"))
        ));
    }
    out
}

fn run_source_with_path(src: &str, source_path: Option<&str>) -> Result<(), String> {
    let processed = preprocess_python_blocks(src);
    let tokens = lexer::tokenize(&processed)?;
    let mut parser = parser::Parser::new(tokens);
    let (program, lines) = parser.parse_program_with_lines()?;
    interpreter::run_with_source_path(&program, &lines, source_path)
}

fn print_banner() {
    println!(
        r#"
 ###   #####  #####
#   #  #       #
#####  ####    #
#   #  #       #
#   #  #       #
"#
    );
    println!("  TensorLang AFT");
    println!("  Escribi tu programa linea por linea y terminalo con <end> para ejecutarlo.");
    println!("  Salir: Ctrl+D (en Windows, Ctrl+Z y Enter)");
    println!(
        "  Comandos shell: /run <archivo>  /export <archivo>  /configs  /list files  /cd <ruta>  /help  /exit  (&& encadena)"
    );
    println!();
}

enum ShellOutcome {
    Continue,
    Exit,
}

fn split_shell_chain(line: &str) -> Vec<String> {
    line.split("&&")
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

fn parse_shell_segment(segment: &str) -> (&str, &str) {
    match segment.find(char::is_whitespace) {
        Some(idx) => (&segment[..idx], segment[idx..].trim()),
        None => (segment, ""),
    }
}

fn shell_exec(segment: &str) -> Result<ShellOutcome, String> {
    let (cmd, arg) = parse_shell_segment(segment);
    match cmd {
        "/run" | "/export" => {
            if arg.is_empty() {
                return Err("uso: /run <archivo>".to_string());
            }
            // Las comillas que envuelven la ruta se sacan (el ejemplo
            // típico trae espacios: /export "hola mundo.tlang").
            let arg = if arg.len() >= 2 && arg.starts_with('"') && arg.ends_with('"') {
                &arg[1..arg.len() - 1]
            } else {
                arg
            };
            run_file(arg)?;
            Ok(ShellOutcome::Continue)
        }
        "/cd" => {
            if arg.is_empty() {
                let cwd = std::env::current_dir()
                    .map_err(|e| format!("no se pudo obtener la carpeta actual: {}", e))?;
                println!("Carpeta actual: {}", cwd.display());
                return Ok(ShellOutcome::Continue);
            }
            std::env::set_current_dir(arg)
                .map_err(|e| format!("no se pudo ir a '{}': {}", arg, e))?;
            let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(arg));
            println!("Carpeta actual: {}", cwd.display());
            Ok(ShellOutcome::Continue)
        }
        "/list" => {
            let mut target = arg;
            if target == "files" {
                target = "";
            }
            if let Some(rest) = target.strip_prefix("files ") {
                target = rest.trim();
            }
            let dir = if target.is_empty() { "." } else { target };
            let entries = std::fs::read_dir(dir)
                .map_err(|e| format!("no se pudo listar '{}': {}", dir, e))?;
            let mut items: Vec<(String, bool)> = Vec::new();
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) => continue,
                };
                let name = entry.file_name().to_string_lossy().into_owned();
                let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
                items.push((name, is_dir));
            }
            items.sort_by(|a, b| a.0.cmp(&b.0));
            if items.is_empty() {
                println!("(carpeta vacia)");
            }
            for (name, is_dir) in items {
                if is_dir {
                    if cfg!(windows) {
                        println!("{}\\", name);
                    } else {
                        println!("{}/", name);
                    }
                } else {
                    println!("{}", name);
                }
            }
            Ok(ShellOutcome::Continue)
        }
        "/configs" => {
            println!("{}", interpreter::configs_report());
            Ok(ShellOutcome::Continue)
        }
        "/environment" => {
            println!("Environment:\n{}", interpreter::environment_report());
            Ok(ShellOutcome::Continue)
        }
        "/help" => {
            println!("Comandos shell:");
            println!("  /run <archivo>      Ejecuta un archivo .tlang");
            println!("  /export <archivo>   Igual que /run: abre y ejecuta el archivo (en la carpeta actual o con ruta)");
            println!("  /configs            Muestra configuración y entornos instalados");
            println!("  /environment        Lista los entornos instalados");
            println!("  /list files [ruta]  Lista los archivos de la carpeta actual (o de <ruta>)");
            println!("  /cd <ruta>          Cambia la carpeta actual");
            println!("  /help               Esta ayuda");
            println!("  /exit               Salir del modo interactivo");
            println!("  &&                  Encadena comandos: /cd <ruta> && /run <archivo>");
            Ok(ShellOutcome::Continue)
        }
        "/exit" | "/quit" | "/salir" => Ok(ShellOutcome::Exit),
        other => Err(format!("comando desconocido '{}' (proba /help)", other)),
    }
}

fn run_shell_line(line: &str) -> Result<ShellOutcome, String> {
    for segment in split_shell_chain(line) {
        match shell_exec(&segment)? {
            ShellOutcome::Exit => return Ok(ShellOutcome::Exit),
            ShellOutcome::Continue => {}
        }
    }
    Ok(ShellOutcome::Continue)
}

fn interactive() {
    print_banner();
    let stdin = io::stdin();
    let mut buffer = String::new();
    // Estado persistente entre bloques: lo declarado en un <end>
    // sigue vivo en el siguiente (variables, funciones, collects).
    let mut repl = interpreter::Repl::new();

    loop {
        if buffer.is_empty() {
            print!(">>> ");
        } else {
            print!("... ");
        }
        let _ = io::stdout().flush();

        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => {
                println!();
                if !buffer.trim().is_empty() {
                    eprintln!("Error: el programa terminó sin '<end>'; no se ejecutó nada.");
                }
                break;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("Error al leer la entrada: {}", e);
                break;
            }
        }

        if line.trim() == "<end>" {
            let source = std::mem::take(&mut buffer);
            let source = format!("{}\n<end>\n", source.trim_end());
            let source = preprocess_python_blocks(&source);
            if let Err(e) = repl.run_block(&source) {
                eprintln!("{}", e);
            }
            continue;
        }

        // Comandos shell (solo con el buffer vacio, fuera de un programa):
        // /run <archivo>, /list files, /cd <ruta>, /help, /exit, con &&.
        let trimmed = line.trim();
        if buffer.is_empty() && trimmed.starts_with('/') {
            match run_shell_line(trimmed) {
                Ok(ShellOutcome::Exit) => break,
                Ok(ShellOutcome::Continue) => {}
                Err(e) => eprintln!("Error: {}", e),
            }
            continue;
        }

        buffer.push_str(&line);
    }
}

#[cfg(test)]
mod shell_tests {
    use super::{parse_shell_segment, split_shell_chain};

    #[test]
    fn encadena_con_doble_ampersand() {
        let binding = split_shell_chain("/cd ruta && /run archivo.tlang");
        let got: Vec<&str> = binding.iter().map(|s| s.as_str()).collect();
        assert_eq!(got, vec!["/cd ruta", "/run archivo.tlang"]);
        let binding = split_shell_chain("  /list files  ");
        let got: Vec<&str> = binding.iter().map(|s| s.as_str()).collect();
        assert_eq!(got, vec!["/list files"]);
        assert!(split_shell_chain("   ").is_empty());
        assert!(split_shell_chain("").is_empty());
    }

    #[test]
    fn separa_comando_y_argumento() {
        assert_eq!(
            parse_shell_segment("/run mi archivo.tlang"),
            ("/run", "mi archivo.tlang")
        );
        assert_eq!(parse_shell_segment("/list files"), ("/list", "files"));
        assert_eq!(parse_shell_segment("/exit"), ("/exit", ""));
        assert_eq!(
            parse_shell_segment("/cd   E:\\mini ia"),
            ("/cd", "E:\\mini ia")
        );
    }
}
