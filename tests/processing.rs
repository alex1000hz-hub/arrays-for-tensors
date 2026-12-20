//! Tests de integración de la librería `processing` (procesos externos).
//!
//! Ejecutan el binario `tensorlang` como caja negra. Los comandos de los
//! tests se eligen por plataforma (shell de Windows o de Unix).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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
        "tensorlang_proc_{}_{}_{}_{}.tlang",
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

/// Ruta temporal única para un archivo o carpeta de prueba.
fn unique_temp(label: &str, extension: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = if extension.is_empty() {
        format!(
            "tensorlang_proc_{}_{}_{}_{}",
            label,
            std::process::id(),
            nanos,
            n
        )
    } else {
        format!(
            "tensorlang_proc_{}_{}_{}_{}.{}",
            label,
            std::process::id(),
            nanos,
            n,
            extension
        )
    };
    std::env::temp_dir().join(name)
}

/// Escapa una ruta para incrustarla en una cadena AFT entre comillas.
fn escape_path_for_tlang(path: &Path) -> String {
    let raw = path.to_string_lossy().into_owned();
    assert!(
        !raw.contains('"'),
        "la ruta temporal no debe contener comillas: {:?}",
        raw
    );
    raw.replace('\\', "\\\\")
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

/// Líneas no vacías de la salida (tolera CRLF y líneas en blanco).
fn nonempty_lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(|line| line.trim())
        .filter(|line| !line.is_empty())
        .collect()
}

#[cfg(windows)]
const CMD_STDOUT_STDERR_EXIT3: &str = "echo hola & echo oops 1>&2 & exit /b 3";
#[cfg(not(windows))]
const CMD_STDOUT_STDERR_EXIT3: &str = "echo hola; echo oops >&2; exit 3";

#[cfg(windows)]
const CMD_OUT_ERR: &str = "echo visible-out & echo visible-err 1>&2";
#[cfg(not(windows))]
const CMD_OUT_ERR: &str = "echo visible-out; echo visible-err >&2";

const CMD_ECHO_HEREDADO: &str = "echo heredado-call";

#[cfg(windows)]
const CMD_EXIT7: &str = "exit /b 7";
#[cfg(not(windows))]
const CMD_EXIT7: &str = "exit 7";

#[cfg(windows)]
const CMD_PRINT_CWD: &str = "cd";
#[cfg(not(windows))]
const CMD_PRINT_CWD: &str = "pwd";

#[cfg(windows)]
const SHELL_NAME: &str = "cmd.exe";
#[cfg(not(windows))]
const SHELL_NAME: &str = "sh";

#[test]
fn collect_solo_es_lazy_y_no_imprime() {
    let output = run_source("lazy", "collect processing\n");
    assert_eq!(assert_success(&output), "");
}

#[test]
fn run_por_shell_captura_stdout_stderr_codigo_y_cmd() {
    let source = format!(
        concat!(
            "collect processing\n",
            "let r = processing.run(\"{}\")\n",
            "write(r.stdout)\n",
            "write(r.stderr)\n",
            "write(r.returncode)\n",
            "write(r.success)\n",
            "write(r.timed_out)\n",
            "write(r.cmd == \"{}\")\n",
        ),
        CMD_STDOUT_STDERR_EXIT3, CMD_STDOUT_STDERR_EXIT3
    );
    let output = run_source("shell_run", &source);
    let stdout = assert_success(&output);
    let lines = nonempty_lines(&stdout);
    assert_eq!(
        lines,
        vec!["hola", "oops", "3", "false", "false", "true"],
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn run_por_argv_sin_shell() {
    let dir = unique_temp("argv", "");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    let script = dir.join("hijo.tlang");
    fs::write(
        &script,
        "write(\"desde-hijo\")\nlet s = input(\"\")\nwrite(\"eco:\" + s)\n<end>\n",
    )
    .expect("escribir script hijo");
    let cli = escape_path_for_tlang(&PathBuf::from(env!("CARGO_BIN_EXE_tensorlang")));
    let script_arg = escape_path_for_tlang(&script);
    let source = format!(
        concat!(
            "collect processing\n",
            "let r = processing.run(processing.argv(\"{}\", \"{}\"))\n",
            "write(r.stdout)\n",
            "write(r.stderr == \"\")\n",
            "write(r.returncode)\n",
            "write(r.success)\n",
            "write(r.timed_out)\n",
        ),
        cli, script_arg
    );
    let output = run_source("argv_run", &source);
    let stdout = assert_success(&output);
    let lines = nonempty_lines(&stdout);
    assert_eq!(
        lines,
        vec!["desde-hijo", "eco:", "true", "0", "true", "false"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opciones_input_cwd_y_env() {
    let dir = unique_temp("opts", "");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    let input_script = dir.join("eco.tlang");
    fs::write(
        &input_script,
        "let s = input(\"\")\nwrite(\"eco:\" + s)\n<end>\n",
    )
    .expect("escribir script de input");
    let env_script = dir.join("entorno.tlang");
    fs::write(
        &env_script,
        "collect computer\nwrite(computer.env(\"TL_PROC_VAR\", \"\"))\n<end>\n",
    )
    .expect("escribir script de env");
    let cli = escape_path_for_tlang(&PathBuf::from(env!("CARGO_BIN_EXE_tensorlang")));
    let input_script_arg = escape_path_for_tlang(&input_script);
    let env_script_arg = escape_path_for_tlang(&env_script);
    let dir_arg = escape_path_for_tlang(&dir);
    let folder_name = dir
        .file_name()
        .expect("nombre de carpeta temporal")
        .to_string_lossy()
        .into_owned();

    // input
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    input := \"hola-input\\n\"\n",
            "}}\n",
            "let r = processing.run(processing.argv(\"{}\", \"{}\"), model)\n",
            "write(r.stdout)\n",
            "write(r.returncode)\n",
        ),
        cli, input_script_arg
    );
    let output = run_source("opt_input", &source);
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["eco:hola-input", "0"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );

    // cwd
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    cwd := \"{}\"\n",
            "}}\n",
            "let r = processing.run(\"{}\", model)\n",
            "write(r.stdout)\n",
            "write(r.returncode)\n",
        ),
        dir_arg, CMD_PRINT_CWD
    );
    let output = run_source("opt_cwd", &source);
    let stdout = assert_success(&output);
    assert!(
        stdout.contains(&folder_name),
        "la salida {:?} debería mostrar la carpeta {:?}",
        stdout,
        folder_name
    );
    assert!(
        nonempty_lines(&stdout).last() == Some(&"0"),
        "la última línea debería ser 0: {:?}",
        stdout
    );

    // env desde processing.env(...)
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    env := processing.env(\"TL_PROC_VAR\", \"valor-123\")\n",
            "}}\n",
            "let r = processing.run(processing.argv(\"{}\", \"{}\"), model)\n",
            "write(r.stdout)\n",
            "write(r.returncode)\n",
        ),
        cli, env_script_arg
    );
    let output = run_source("opt_env_model", &source);
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["valor-123", "0"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );

    // env como stringt "CLAVE=VALOR"
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    env := \"TL_PROC_VAR=directo\"\n",
            "}}\n",
            "let r = processing.run(processing.argv(\"{}\", \"{}\"), model)\n",
            "write(r.stdout)\n",
            "write(r.returncode)\n",
        ),
        cli, env_script_arg
    );
    let output = run_source("opt_env_str", &source);
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["directo", "0"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn timeout_mata_el_proceso_y_marca_timed_out() {
    #[cfg(windows)]
    let source = concat!(
        "collect processing\n",
        "model {\n",
        "    timeout := 0.4\n",
        "}\n",
        "let r = processing.run(processing.argv(\"ping\", \"-n\", \"6\", \"127.0.0.1\"), model)\n",
        "write(r.timed_out)\n",
        "write(r.success)\n",
        "write(r.returncode != 0)\n",
    );
    #[cfg(not(windows))]
    let source = concat!(
        "collect processing\n",
        "model {\n",
        "    timeout := 0.4\n",
        "}\n",
        "let r = processing.run(processing.argv(\"sleep\", \"5\"), model)\n",
        "write(r.timed_out)\n",
        "write(r.success)\n",
        "write(r.returncode != 0)\n",
    );
    let started = Instant::now();
    let output = run_source("timeout", source);
    let elapsed = started.elapsed();
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["true", "false", "true"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );
    assert!(
        elapsed.as_secs() < 4,
        "el timeout de 0.4 s tardó demasiado: {:?}",
        elapsed
    );
}

#[test]
fn timeout_mata_arbol_de_procesos_y_no_cuelga_los_pipes() {
    #[cfg(windows)]
    let command = "ping -n 30 127.0.0.1";
    #[cfg(not(windows))]
    let command = "sleep 30; echo listo";
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{ timeout := 0.4 }}\n",
            "let r = processing.run(\"{}\", model)\n",
            "write(r.timed_out)\n",
            "write(r.success)\n",
            "write(r.returncode != 0)\n",
        ),
        command
    );
    let started = Instant::now();
    let output = run_source("timeout_tree", &source);
    let elapsed = started.elapsed();
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["true", "false", "true"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );
    assert!(
        elapsed.as_secs() < 8,
        "el timeout con árbol de procesos tardó demasiado: {:?}",
        elapsed
    );
}

#[test]
fn check_falla_si_el_codigo_no_es_cero() {
    let source = format!(
        "collect processing\nlet r = processing.check(\"{}\")\nwrite(r.returncode)\n",
        CMD_STDOUT_STDERR_EXIT3
    );
    let output = run_source("check_fail", &source);
    let stderr = assert_error_contains(&output, "processing.check");
    assert!(stderr.contains("código 3"), "stderr: {:?}", stderr);
    assert!(stderr.contains("oops"), "stderr: {:?}", stderr);

    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    check := true\n",
            "}}\n",
            "let r = processing.run(\"{}\", model)\n",
            "write(r.returncode)\n",
        ),
        CMD_STDOUT_STDERR_EXIT3
    );
    let output = run_source("run_check_fail", &source);
    let stderr = assert_error_contains(&output, "processing.run");
    assert!(stderr.contains("código 3"), "stderr: {:?}", stderr);
    assert!(stderr.contains("oops"), "stderr: {:?}", stderr);

    let output = run_source(
        "check_ok",
        "collect processing\nwrite(processing.check(\"echo bien\").returncode)\n",
    );
    let stdout = assert_success(&output);
    assert_eq!(nonempty_lines(&stdout), vec!["0"], "stdout: {:?}", stdout);
}

#[test]
fn output_imprime_stdout_y_stderr_y_devuelve_el_model() {
    let source = format!(
        "collect processing\nlet r = processing.output(\"{}\")\nwrite(r.returncode)\nwrite(r.success)\n",
        CMD_OUT_ERR
    );
    let output = run_source("output", &source);
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["visible-out", "0", "true"],
        "stdout: {:?}",
        stdout
    );
    assert!(
        stderr_of(&output).contains("visible-err"),
        "stderr: {:?}",
        stderr_of(&output)
    );
}

#[test]
fn call_hereda_salida_y_devuelve_el_codigo() {
    let source = format!(
        concat!(
            "collect processing\n",
            "let a = processing.call(\"{}\")\n",
            "write(a)\n",
            "let b = processing.call(\"{}\")\n",
            "write(b)\n",
        ),
        CMD_ECHO_HEREDADO, CMD_EXIT7
    );
    let output = run_source("call_basic", &source);
    let stdout = assert_success(&output);
    assert_eq!(
        nonempty_lines(&stdout),
        vec!["heredado-call", "0", "7"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );

    // call con input y argv: la salida del hijo se hereda y el código vuelve.
    let dir = unique_temp("call", "");
    fs::create_dir_all(&dir).expect("crear carpeta temporal");
    let script = dir.join("eco.tlang");
    fs::write(
        &script,
        "let s = input(\"\")\nwrite(\"call-eco:\" + s)\n<end>\n",
    )
    .expect("escribir script hijo");
    let cli = escape_path_for_tlang(&PathBuf::from(env!("CARGO_BIN_EXE_tensorlang")));
    let script_arg = escape_path_for_tlang(&script);
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{\n",
            "    input := \"entrada-call\\n\"\n",
            "}}\n",
            "let code = processing.call(processing.argv(\"{}\", \"{}\"), model)\n",
            "write(code)\n",
        ),
        cli, script_arg
    );
    let output = run_source("call_input", &source);
    let stdout = assert_success(&output);
    let lines = nonempty_lines(&stdout);
    assert_eq!(
        lines,
        vec!["call-eco:entrada-call", "0"],
        "stdout: {:?} stderr: {:?}",
        stdout,
        stderr_of(&output)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn which_encuentra_el_shell_y_devuelve_vacio_si_no_existe() {
    let source = format!(
        concat!(
            "collect processing\n",
            "write(processing.which(\"{}\"))\n",
            "write(processing.which(\"programa_que_no_existe_xyz_123\"))\n",
        ),
        SHELL_NAME
    );
    let output = run_source("which", &source);
    let stdout = assert_success(&output);
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        !lines[0].trim().is_empty(),
        "which({}) no debería ser vacío: {:?}",
        SHELL_NAME,
        stdout
    );
    assert!(
        !lines[0].contains('\\'),
        "la ruta debería usar '/': {:?}",
        lines[0]
    );
    assert_eq!(
        lines.get(1).map(|s| s.trim()),
        Some(""),
        "stdout: {:?}",
        stdout
    );
}

#[test]
fn errores_de_uso_y_validaciones() {
    let output = run_source(
        "miembro_bad",
        "collect processing\nwrite(processing.noexiste())\n",
    );
    let stderr = assert_error_contains(&output, "processing");
    assert!(stderr.contains("no tiene"), "stderr: {:?}", stderr);

    let output = run_source(
        "opcion_bad",
        concat!(
            "collect processing\n",
            "model { foo := 1 }\n",
            "write(processing.run(\"echo hola\", model))\n",
        ),
    );
    let stderr = assert_error_contains(&output, "la opción 'foo' no existe");
    assert!(
        stderr.contains("input, cwd, env, timeout, check, shell"),
        "stderr: {:?}",
        stderr
    );

    let output = run_source(
        "shell_false_texto",
        concat!(
            "collect processing\n",
            "model { shell := false }\n",
            "write(processing.run(\"echo hola\", model))\n",
        ),
    );
    assert_error_contains(
        &output,
        "'shell: false' no se puede usar con un comando de texto",
    );

    let output = run_source(
        "shell_true_lista",
        concat!(
            "collect processing\n",
            "model { shell := true }\n",
            "write(processing.run(processing.argv(\"echo\", \"hola\"), model))\n",
        ),
    );
    assert_error_contains(&output, "'shell: true' requiere un comando de texto");

    let output = run_source(
        "programa_inexistente",
        "collect processing\nwrite(processing.run(processing.argv(\"programa_que_no_existe_9f3a\")))\n",
    );
    let stderr = assert_error_contains(&output, "no se pudo ejecutar");
    assert!(
        stderr.contains("programa_que_no_existe_9f3a"),
        "stderr: {:?}",
        stderr
    );

    let output = run_source(
        "opciones_tipo",
        "collect processing\nwrite(processing.run(\"echo hola\", 5))\n",
    );
    assert_error_contains(&output, "opciones debe ser un model");

    let output = run_source("cmd_tipo", "collect processing\nwrite(processing.run(5))\n");
    assert_error_contains(&output, "espera un comando");

    let output = run_source("aridad", "collect processing\nwrite(processing.run())\n");
    assert_error_contains(&output, "espera (cmd[, opciones])");

    let missing_dir = unique_temp("noexiste", "");
    let missing_arg = escape_path_for_tlang(&missing_dir);
    let source = format!(
        concat!(
            "collect processing\n",
            "model {{ cwd := \"{}\" }}\n",
            "write(processing.run(\"echo hola\", model))\n",
        ),
        missing_arg
    );
    let output = run_source("cwd_inexistente", &source);
    assert_error_contains(&output, "la carpeta de trabajo (cwd) no existe");

    let output = run_source(
        "argv_numero",
        "collect processing\nwrite(processing.argv(\"python\", 1))\n",
    );
    assert_error_contains(&output, "debe ser stringt");

    let output = run_source(
        "env_sin_igual",
        concat!(
            "collect processing\n",
            "model { env := \"SIN_IGUAL\" }\n",
            "write(processing.run(\"echo hola\", model))\n",
        ),
    );
    assert_error_contains(&output, "CLAVE=VALOR");

    let output = run_source(
        "timeout_texto",
        concat!(
            "collect processing\n",
            "model { timeout := \"1\" }\n",
            "write(processing.run(\"echo hola\", model))\n",
        ),
    );
    assert_error_contains(&output, "la opción 'timeout'");
}
