//! Librería `processing`: ejecuta procesos externos al estilo de
//! `subprocess` de Python (sin dependencias externas).
//!
//! API pública (todo con `collect processing`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `processing.run(cmd[, opciones])` | `Model` | Ejecuta y captura `stdout`, `stderr`, `returncode`, `success`, `cmd`, `timed_out` |
//! | `processing.check(cmd[, opciones])` | `Model` | Como `run`, pero falla con error si el código de salida no es 0 (como `subprocess.check_output`/`check_call`) |
//! | `processing.output(cmd[, opciones])` | `Model` | Imprime `stdout`/`stderr` en la salida actual y devuelve el mismo `Model` que `run` |
//! | `processing.call(cmd[, opciones])` | `number` | Deja que `stdout`/`stderr` vayan directo a la salida actual y devuelve el código de salida |
//! | `processing.which(programa)` | `stringt` | Ruta del ejecutable encontrado en el `PATH` (`""` si no está) |
//! | `processing.argv(programa, arg1, ...)` | `Lista` | Arma una lista de argumentos para pasar como `cmd` |
//! | `processing.env(clave, valor, ...)` | `Model` | Arma un `Model` de variables de entorno para la opción `env` |
//!
//! `cmd` puede ser:
//! - un `stringt`: se ejecuta con el shell del sistema (`cmd.exe /C` en
//!   Windows, `sh -c` en Unix), como `subprocess.run(cmd, shell=True)`;
//! - una `Lista` de `stringt` (por ejemplo de `processing.argv(...)`):
//!   `[programa, arg1, ...]`, sin shell y sin interpretar comodines.
//!
//! `opciones` es un `Model` opcional (el bloque `model { campo := valor }`)
//! con estos campos, todos opcionales:
//!
//! | Campo | Tipo | Default | Qué hace |
//! |---|---|---|---|
//! | `input` | `stringt` | sin entrada | Texto que se envía a `stdin` (se cierra al terminar) |
//! | `cwd` | `stringt` | carpeta actual | Carpeta de trabajo del proceso |
//! | `env` | `stringt` `"K=V"`, `Lista` de `"K=V"` o `Model` | entorno actual | Variables que se agregan o sobrescriben sobre el entorno heredado |
//! | `timeout` | `number`/`decimal` (segundos) | sin límite | Si vence, se mata el proceso y `timed_out` queda `true` |
//! | `check` | `bool` | `false` (`true` en `processing.check`) | Si el código de salida no es 0, devuelve error |
//! | `shell` | `bool` | `true` para `stringt`, `false` para `Lista` | Fuerza shell (`true` solo con `stringt`; `false` solo con `Lista`) |
//!
//! El `Model` resultado de `run`/`check`/`output` tiene:
//!
//! | Campo | Tipo | Significado |
//! |---|---|---|
//! | `stdout` | `stringt` | Salida estándar capturada (UTF-8 con reemplazo) |
//! | `stderr` | `stringt` | Salida de error capturada (UTF-8 con reemplazo) |
//! | `returncode` | `number` | Código de salida (`0` = éxito; `-1` si no hay código) |
//! | `success` | `bool` | `returncode == 0` |
//! | `cmd` | `stringt` | El comando tal cual (texto, o lista unida con espacios) |
//! | `timed_out` | `bool` | `true` si se agotó el `timeout` y se mató el proceso |
//!
//! Notas:
//! - `input()`, `print()`, etc. dentro de un proceso lanzado no se
//!   conectan con el programa AFT: la entrada se pasa con la opción
//!   `input` y la salida se recibe en el `Model`.
//! - Los literales `[ ... ]` de AFT son tensores numéricos; para una
//!   lista de argumentos de texto usá `processing.argv(...)`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::value::Value;

const MEMBERS: &str = "run, check, output, call, which, argv, env";
const OPTION_FIELDS: &str = "input, cwd, env, timeout, check, shell";

pub fn bindings() -> Vec<(String, Value)> {
    vec![(
        "processing".to_string(),
        Value::Library("processing".to_string()),
    )]
}

/// Resuelve perezosamente un miembro del proxy `processing`.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("processing", "run") => Ok(Value::NativeFn("processing.run".to_string())),
        ("processing", "check") => Ok(Value::NativeFn("processing.check".to_string())),
        ("processing", "output") => Ok(Value::NativeFn("processing.output".to_string())),
        ("processing", "call") => Ok(Value::NativeFn("processing.call".to_string())),
        ("processing", "which") => Ok(Value::NativeFn("processing.which".to_string())),
        ("processing", "argv") => Ok(Value::NativeFn("processing.argv".to_string())),
        ("processing", "env") => Ok(Value::NativeFn("processing.env".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. En 'processing': {}",
            path, member, MEMBERS
        )),
    }
}

/// Ejecuta una función nativa de la librería `processing`.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "processing.run" => {
            let (cmd, opts) = parse_command_and_options("processing.run", args, false)?;
            run_captured("processing.run", &cmd, &opts)
        }
        "processing.check" => {
            let (cmd, opts) = parse_command_and_options("processing.check", args, true)?;
            run_captured("processing.check", &cmd, &opts)
        }
        "processing.output" => {
            let (cmd, opts) = parse_command_and_options("processing.output", args, false)?;
            let result = run_captured("processing.output", &cmd, &opts)?;
            if let Value::Model(fields) = &result {
                for (name, value) in fields {
                    if let Value::Str(text) = value {
                        if name == "stdout" {
                            let mut out = std::io::stdout();
                            let _ = out.write_all(text.as_bytes());
                            let _ = out.flush();
                        } else if name == "stderr" {
                            let mut err = std::io::stderr();
                            let _ = err.write_all(text.as_bytes());
                            let _ = err.flush();
                        }
                    }
                }
            }
            Ok(result)
        }
        "processing.call" => call_inherited(args),
        "processing.which" => {
            expect_arity("processing.which", args, 1)?;
            let program = expect_str(&args[0], "el programa de processing.which")?;
            Ok(Value::Str(which(&program)))
        }
        "processing.argv" => build_argv(args),
        "processing.env" => build_env_model(args),
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: {}",
            id, MEMBERS
        )),
    }
}

/* ------------------------- opciones y argumentos ------------------------- */

#[derive(Default)]
struct RunOptions {
    input: Option<String>,
    cwd: Option<String>,
    env: Vec<(String, String)>,
    timeout: Option<Duration>,
    check: bool,
    shell: Option<bool>,
}

fn parse_command_and_options(
    name: &str,
    args: &[Value],
    default_check: bool,
) -> Result<(Value, RunOptions), String> {
    if args.is_empty() || args.len() > 2 {
        return Err(format!(
            "{} espera (cmd[, opciones]), pero recibió {} argumento(s)",
            name,
            args.len()
        ));
    }
    let cmd = args[0].clone();
    validate_command(name, &cmd)?;
    let mut opts = RunOptions {
        check: default_check,
        ..Default::default()
    };
    if let Some(extra) = args.get(1) {
        parse_options(name, extra, &mut opts)?;
    }
    Ok((cmd, opts))
}

fn validate_command(name: &str, cmd: &Value) -> Result<(), String> {
    match cmd {
        Value::Str(text) => {
            if text.trim().is_empty() {
                return Err(format!("{}: el comando no puede estar vacío", name));
            }
            Ok(())
        }
        Value::List(items) => {
            if items.is_empty() {
                return Err(format!(
                    "{}: la lista del comando está vacía (se esperaba [programa, arg1, ...])",
                    name
                ));
            }
            let mut argv = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(text) => argv.push(text.clone()),
                    other => {
                        return Err(format!(
                            "{}: el elemento {} del comando debe ser stringt, pero se obtuvo {}",
                            name,
                            index + 1,
                            other.type_name()
                        ))
                    }
                }
            }
            if argv[0].trim().is_empty() {
                return Err(format!(
                    "{}: el programa (primer elemento de la lista) no puede estar vacío",
                    name
                ));
            }
            Ok(())
        }
        other => Err(format!(
            "{} espera un comando stringt o una lista [programa, arg1, ...], pero se obtuvo {}",
            name,
            other.type_name()
        )),
    }
}

fn parse_options(name: &str, value: &Value, opts: &mut RunOptions) -> Result<(), String> {
    let fields = match value {
        Value::Model(fields) => fields,
        other => {
            return Err(format!(
                "{}: opciones debe ser un model (bloque `model {{ ... }}`), pero se obtuvo {}",
                name,
                other.type_name()
            ))
        }
    };
    for (key, field_value) in fields {
        match key.as_str() {
            "input" => match field_value {
                Value::Str(text) => opts.input = Some(text.clone()),
                other => {
                    return Err(format!(
                        "{}: la opción 'input' debe ser stringt, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            },
            "cwd" => match field_value {
                Value::Str(text) if !text.trim().is_empty() => opts.cwd = Some(text.clone()),
                Value::Str(_) => {
                    return Err(format!("{}: la opción 'cwd' no puede estar vacía", name))
                }
                other => {
                    return Err(format!(
                        "{}: la opción 'cwd' debe ser stringt, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            },
            "env" => opts.env.extend(parse_env_value(name, field_value)?),
            "timeout" => opts.timeout = parse_timeout(name, field_value)?,
            "check" => match field_value {
                Value::Bool(flag) => opts.check = *flag,
                other => {
                    return Err(format!(
                        "{}: la opción 'check' debe ser bool, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            },
            "shell" => match field_value {
                Value::Bool(flag) => opts.shell = Some(*flag),
                other => {
                    return Err(format!(
                        "{}: la opción 'shell' debe ser bool, pero se obtuvo {}",
                        name,
                        other.type_name()
                    ))
                }
            },
            other => {
                return Err(format!(
                    "{}: la opción '{}' no existe. Opciones: {}",
                    name, other, OPTION_FIELDS
                ))
            }
        }
    }
    Ok(())
}

fn parse_timeout(name: &str, value: &Value) -> Result<Option<Duration>, String> {
    let seconds = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(number) => *number,
        other => {
            return Err(format!(
                "{}: la opción 'timeout' debe ser un número de segundos, pero se obtuvo {}",
                name,
                other.type_name()
            ))
        }
    };
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(format!(
            "{}: la opción 'timeout' debe ser un número >= 0 (segundos)",
            name
        ));
    }
    if seconds == 0.0 {
        return Ok(None);
    }
    if seconds > 1.0e12 {
        return Err(format!(
            "{}: la opción 'timeout' es demasiado grande (segundos: {})",
            name, seconds
        ));
    }
    Ok(Some(Duration::from_secs_f64(seconds)))
}

fn value_env_text(value: &Value, context: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        Value::Number(number) => Ok(number.to_string()),
        Value::Decimal(number) => Ok(format!("{}", number)),
        Value::Bool(flag) => Ok(flag.to_string()),
        other => Err(format!(
            "{} debe ser stringt, number o bool, pero se obtuvo {}",
            context,
            other.type_name()
        )),
    }
}

fn parse_env_pair(text: &str, context: &str) -> Result<(String, String), String> {
    let Some((key, value)) = text.split_once('=') else {
        return Err(format!(
            "{}: '{}' debe tener la forma \"CLAVE=VALOR\"",
            context, text
        ));
    };
    if key.trim().is_empty() {
        return Err(format!(
            "{}: la variable de entorno no puede tener la clave vacía ('{}')",
            context, text
        ));
    }
    Ok((key.to_string(), value.to_string()))
}

fn parse_env_value(name: &str, value: &Value) -> Result<Vec<(String, String)>, String> {
    let context = format!("{}: la opción 'env'", name);
    match value {
        Value::Str(text) => Ok(vec![parse_env_pair(text, &context)?]),
        Value::List(items) => {
            let mut pairs = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(text) => {
                        pairs.push(parse_env_pair(
                            text,
                            &format!("{} (elemento {})", context, index + 1),
                        )?)
                    }
                    other => {
                        return Err(format!(
                            "{} (elemento {}) debe ser stringt \"CLAVE=VALOR\", pero se obtuvo {}",
                            context,
                            index + 1,
                            other.type_name()
                        ))
                    }
                }
            }
            Ok(pairs)
        }
        Value::Model(fields) => {
            let mut pairs = Vec::with_capacity(fields.len());
            for (key, field_value) in fields {
                if key.trim().is_empty() {
                    return Err(format!("{}: la clave de entorno no puede estar vacía", context));
                }
                let text = value_env_text(
                    field_value,
                    &format!("{}: el valor de '{}'", context, key),
                )?;
                pairs.push((key.clone(), text));
            }
            Ok(pairs)
        }
        other => Err(format!(
            "{} debe ser stringt \"CLAVE=VALOR\", una lista de \"CLAVE=VALOR\" o un model, pero se obtuvo {}",
            context,
            other.type_name()
        )),
    }
}

/* ------------------------------ comandos ------------------------------ */

/// Arma `processing.argv(programa, arg1, ...)` como `Value::List`.
fn build_argv(args: &[Value]) -> Result<Value, String> {
    if args.is_empty() {
        return Err(
            "processing.argv espera al menos 1 argumento (programa[, arg1, ...])".to_string(),
        );
    }
    let mut items = Vec::with_capacity(args.len());
    for (index, arg) in args.iter().enumerate() {
        match arg {
            Value::Str(text) => {
                if index == 0 && text.trim().is_empty() {
                    return Err("processing.argv: el programa no puede estar vacío".to_string());
                }
                items.push(Value::Str(text.clone()));
            }
            other => {
                return Err(format!(
                    "processing.argv: el argumento {} debe ser stringt, pero se obtuvo {}",
                    index + 1,
                    other.type_name()
                ))
            }
        }
    }
    Ok(Value::List(items))
}

/// Arma `processing.env(clave, valor, ...)` como `Value::Model` de stringt.
fn build_env_model(args: &[Value]) -> Result<Value, String> {
    if args.is_empty() || !args.len().is_multiple_of(2) {
        return Err(format!(
            "processing.env espera pares (clave, valor), pero recibió {} argumento(s)",
            args.len()
        ));
    }
    let mut fields = Vec::with_capacity(args.len() / 2);
    for pair in args.chunks(2) {
        let key = expect_str(&pair[0], "la clave de processing.env")?;
        if key.trim().is_empty() {
            return Err("processing.env: la clave no puede estar vacía".to_string());
        }
        let value = value_env_text(&pair[1], &format!("processing.env: el valor de '{}'", key))?;
        fields.push((key, Value::Str(value)));
    }
    Ok(Value::Model(fields))
}

/// Crea el `Command` según el tipo de `cmd` y la opción `shell`.
fn prepare_command(
    name: &str,
    cmd: &Value,
    shell: Option<bool>,
) -> Result<(Command, String), String> {
    validate_command(name, cmd)?;
    match cmd {
        Value::Str(text) => match shell {
            Some(false) => Err(format!(
                "{}: 'shell: false' no se puede usar con un comando de texto; pasá una lista con processing.argv(programa, ...)",
                name
            )),
            _ => {
                let command = build_shell_command(text);
                Ok((command, text.clone()))
            }
        },
        Value::List(items) => {
            let argv: Vec<String> = items
                .iter()
                .filter_map(|item| match item {
                    Value::Str(text) => Some(text.clone()),
                    _ => None,
                })
                .collect();
            if shell == Some(true) {
                return Err(format!(
                    "{}: 'shell: true' requiere un comando de texto (stringt); con una lista de argumentos no se usa shell",
                    name
                ));
            }
            let mut command = Command::new(&argv[0]);
            command.args(&argv[1..]);
            Ok((command, argv.join(" ")))
        }
        other => Err(format!(
            "{}: tipo de comando no soportado: {}",
            name,
            other.type_name()
        )),
    }
}

#[cfg(windows)]
fn build_shell_command(text: &str) -> Command {
    let shell = std::env::var_os("COMSPEC").unwrap_or_else(|| "cmd.exe".into());
    let mut command = Command::new(shell);
    command.arg("/C").arg(text);
    command
}

#[cfg(not(windows))]
fn build_shell_command(text: &str) -> Command {
    let mut command = Command::new("sh");
    command.arg("-c").arg(text);
    command
}

/// En Unix cada proceso lanzado encabeza su propio grupo (pgid == pid)
/// para poder matar también a sus descendientes en un timeout.
#[cfg(unix)]
fn configure_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn configure_process_group(_command: &mut Command) {}

/// Mata al proceso y a todos sus descendientes vivos.
#[cfg(windows)]
fn kill_process_tree(child: &mut Child) {
    let pid = child.id();
    let _ = Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
}

#[cfg(unix)]
fn kill_process_tree(child: &mut Child) {
    let pid = child.id();
    // El grupo se creó con process_group(0), así que pgid == pid.
    let killed_group = Command::new("kill")
        .args(["-KILL", &format!("-{}", pid)])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !killed_group {
        let _ = child.kill();
    }
    // Por si el grupo ya no existía pero el hijo directo seguía vivo.
    let _ = child.kill();
}

#[cfg(not(any(windows, unix)))]
fn kill_process_tree(child: &mut Child) {
    let _ = child.kill();
}

fn spawn_process(
    name: &str,
    command: &mut Command,
    cmd_text: &str,
    opts: &RunOptions,
) -> Result<Child, String> {
    if let Some(cwd) = &opts.cwd {
        if !Path::new(cwd).is_dir() {
            return Err(format!(
                "{}: la carpeta de trabajo (cwd) no existe o no es una carpeta: '{}'",
                name, cwd
            ));
        }
        command.current_dir(cwd);
    }
    for (key, value) in &opts.env {
        command.env(key, value);
    }
    command
        .stdin(if opts.input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_process_group(command);
    command.spawn().map_err(|error| {
        format!(
            "{}: no se pudo ejecutar '{}': {}. Verificá que el programa exista y esté en el PATH (o usá processing.which)",
            name, cmd_text, error
        )
    })
}

/// Escribe `input` en `stdin` desde un hilo (evita deadlock con hijos que
/// escriben mucho antes de leer su entrada). Un pipe roto se ignora.
fn spawn_stdin_writer(child: &mut Child, input: Option<&str>) -> Option<thread::JoinHandle<()>> {
    let text = input?.to_string();
    let mut pipe = child.stdin.take()?;
    Some(thread::spawn(move || {
        let _ = pipe.write_all(text.as_bytes());
        let _ = pipe.flush();
    }))
}

fn wait_with_timeout(
    name: &str,
    child: &mut Child,
    timeout: Option<Duration>,
) -> Result<(ExitStatus, bool), String> {
    let wait_error =
        |error: std::io::Error| format!("{}: error esperando al proceso: {}", name, error);
    match timeout {
        None => child
            .wait()
            .map(|status| (status, false))
            .map_err(wait_error),
        Some(limit) => {
            let start = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => return Ok((status, false)),
                    Ok(None) => {
                        if start.elapsed() >= limit {
                            kill_process_tree(child);
                            let status = child.wait().map_err(wait_error)?;
                            return Ok((status, true));
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => return Err(wait_error(error)),
                }
            }
        }
    }
}

/// Lector de un pipe a hilo con buffer compartido: si un proceso nieto
/// deja el pipe abierto tras el timeout, se puede devolver lo leído sin
/// bloquear el join del hilo.
struct PipeCapture {
    data: Arc<Mutex<Vec<u8>>>,
    done: Receiver<()>,
    handle: thread::JoinHandle<()>,
}

fn spawn_pipe_capture<R: Read + Send + 'static>(mut pipe: R) -> PipeCapture {
    let data = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = mpsc::channel();
    let shared = Arc::clone(&data);
    let handle = thread::spawn(move || {
        let mut chunk = [0u8; 8192];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if let Ok(mut buffer) = shared.lock() {
                        buffer.extend_from_slice(&chunk[..n]);
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx.send(());
    });
    PipeCapture {
        data,
        done: rx,
        handle,
    }
}

impl PipeCapture {
    fn into_bytes(self) -> Vec<u8> {
        let finished = self.done.recv_timeout(Duration::from_secs(2)).is_ok();
        if finished {
            let _ = self.handle.join();
        }
        // Si no terminó (pipe heredado por un proceso huérfano), se deja
        // el hilo desacoplado y se devuelve lo capturado hasta ahora.
        self.data
            .lock()
            .map(|buffer| buffer.clone())
            .unwrap_or_default()
    }
}

/// Salida capturada de un proceso hijo.
pub(crate) struct CapturedChild {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub status: ExitStatus,
    pub timed_out: bool,
}

/// Lee los pipes del hijo mientras espera con timeout; si vence, mata el
/// árbol de procesos. Nunca espera indefinidamente a los lectores.
pub(crate) fn capture_child(
    child: &mut Child,
    timeout: Option<Duration>,
    name: &str,
) -> Result<CapturedChild, String> {
    let stdout = child.stdout.take().map(spawn_pipe_capture);
    let stderr = child.stderr.take().map(spawn_pipe_capture);
    let (status, timed_out) = match wait_with_timeout(name, child, timeout) {
        Ok(result) => result,
        Err(error) => {
            kill_process_tree(child);
            let _ = child.wait();
            return Err(error);
        }
    };
    let stdout = stdout.map(PipeCapture::into_bytes).unwrap_or_default();
    let stderr = stderr.map(PipeCapture::into_bytes).unwrap_or_default();
    Ok(CapturedChild {
        stdout,
        stderr,
        status,
        timed_out,
    })
}

/// Lee un timeout en segundos desde una variable de entorno. `0` lo
/// desactiva; valores inválidos usan el valor por defecto.
pub(crate) fn timeout_from_env(key: &str, default_secs: f64) -> Option<Duration> {
    let raw = match std::env::var(key) {
        Ok(value) => value.trim().to_string(),
        Err(_) => return Some(Duration::from_secs_f64(default_secs)),
    };
    if raw.is_empty() {
        return Some(Duration::from_secs_f64(default_secs));
    }
    if raw == "0" {
        return None;
    }
    match raw.parse::<f64>() {
        Ok(secs) if secs.is_finite() && secs > 0.0 && secs <= 86_400.0 => {
            Some(Duration::from_secs_f64(secs))
        }
        _ => Some(Duration::from_secs_f64(default_secs)),
    }
}

fn join_writer(handle: Option<thread::JoinHandle<()>>) {
    if let Some(handle) = handle {
        let _ = handle.join();
    }
}

fn result_model(
    cmd_text: &str,
    stdout: String,
    stderr: String,
    status: std::process::ExitStatus,
    timed_out: bool,
) -> Value {
    let returncode = status.code().unwrap_or(-1) as i64;
    Value::Model(vec![
        ("stdout".to_string(), Value::Str(stdout)),
        ("stderr".to_string(), Value::Str(stderr)),
        ("returncode".to_string(), Value::Number(returncode)),
        (
            "success".to_string(),
            Value::Bool(returncode == 0 && !timed_out),
        ),
        ("cmd".to_string(), Value::Str(cmd_text.to_string())),
        ("timed_out".to_string(), Value::Bool(timed_out)),
    ])
}

fn check_failure(
    prefix: &str,
    cmd_text: &str,
    returncode: i64,
    timed_out: bool,
    stderr: &str,
    stdout: &str,
) -> String {
    let reason = if timed_out {
        format!(
            "se agotó el timeout y se mató el proceso (código {})",
            returncode
        )
    } else {
        format!("terminó con código {}", returncode)
    };
    let detail = if !stderr.trim().is_empty() {
        stderr.trim()
    } else if !stdout.trim().is_empty() {
        stdout.trim()
    } else {
        ""
    };
    let detail: String = detail.chars().take(1000).collect();
    if detail.is_empty() {
        format!("{}: '{}' {}", prefix, cmd_text, reason)
    } else {
        format!("{}: '{}' {}: {}", prefix, cmd_text, reason, detail)
    }
}

fn run_captured(name: &str, cmd: &Value, opts: &RunOptions) -> Result<Value, String> {
    let (mut command, cmd_text) = prepare_command(name, cmd, opts.shell)?;
    let mut child = spawn_process(name, &mut command, &cmd_text, opts)?;
    let writer = spawn_stdin_writer(&mut child, opts.input.as_deref());
    let captured = capture_child(&mut child, opts.timeout, name)?;
    join_writer(writer);
    let stdout = String::from_utf8_lossy(&captured.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&captured.stderr).into_owned();
    let status = captured.status;
    let timed_out = captured.timed_out;

    let returncode = status.code().unwrap_or(-1) as i64;
    if opts.check && (returncode != 0 || timed_out) {
        return Err(check_failure(
            name, &cmd_text, returncode, timed_out, &stderr, &stdout,
        ));
    }
    Ok(result_model(&cmd_text, stdout, stderr, status, timed_out))
}

fn call_inherited(args: &[Value]) -> Result<Value, String> {
    let (cmd, opts) = parse_command_and_options("processing.call", args, false)?;
    let (mut command, cmd_text) = prepare_command("processing.call", &cmd, opts.shell)?;
    if let Some(cwd) = &opts.cwd {
        if !Path::new(cwd).is_dir() {
            return Err(format!(
                "processing.call: la carpeta de trabajo (cwd) no existe o no es una carpeta: '{}'",
                cwd
            ));
        }
        command.current_dir(cwd);
    }
    for (key, value) in &opts.env {
        command.env(key, value);
    }
    command
        .stdin(if opts.input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    configure_process_group(&mut command);
    let mut child = command.spawn().map_err(|error| {
        format!(
            "processing.call: no se pudo ejecutar '{}': {}. Verificá que el programa exista y esté en el PATH (o usá processing.which)",
            cmd_text, error
        )
    })?;
    let writer = spawn_stdin_writer(&mut child, opts.input.as_deref());
    let (status, timed_out) = wait_with_timeout("processing.call", &mut child, opts.timeout)?;
    join_writer(writer);
    let returncode = status.code().unwrap_or(-1) as i64;
    if opts.check && (returncode != 0 || timed_out) {
        return Err(check_failure(
            "processing.call",
            &cmd_text,
            returncode,
            timed_out,
            "",
            "",
        ));
    }
    Ok(Value::Number(returncode))
}

/* -------------------------------- which -------------------------------- */

fn path_has_separator(program: &str) -> bool {
    program.contains('/') || program.contains('\\')
}

fn candidate_paths(dir: &Path, program: &str) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    #[cfg(windows)]
    {
        let base = dir.join(program);
        let has_extension = Path::new(program).extension().is_some();
        let raw_exts =
            std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string());
        let mut exts: Vec<String> = raw_exts
            .split(';')
            .map(|ext| ext.trim().to_string())
            .filter(|ext| !ext.is_empty())
            .collect();
        if exts.is_empty() {
            exts = vec![
                ".COM".to_string(),
                ".EXE".to_string(),
                ".BAT".to_string(),
                ".CMD".to_string(),
            ];
        }
        if has_extension {
            candidates.push(base.clone());
        }
        for ext in &exts {
            let ext = if ext.starts_with('.') {
                ext.clone()
            } else {
                format!(".{}", ext)
            };
            candidates.push(PathBuf::from(format!("{}{}", base.to_string_lossy(), ext)));
        }
        candidates.push(base);
    }
    #[cfg(not(windows))]
    {
        candidates.push(dir.join(program));
    }
    candidates
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    metadata.is_file()
}

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn which(program: &str) -> String {
    if program.trim().is_empty() || program.contains('\0') {
        return String::new();
    }
    if path_has_separator(program) || Path::new(program).is_absolute() {
        let path = Path::new(program);
        let Some(file_name) = path.file_name() else {
            return String::new();
        };
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let file_name = file_name.to_string_lossy().into_owned();
        for candidate in candidate_paths(dir, &file_name) {
            if is_executable(&candidate) {
                return slash_path(&candidate);
            }
        }
        return String::new();
    }
    let Some(path_var) = std::env::var_os("PATH") else {
        return String::new();
    };
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for candidate in candidate_paths(&dir, program) {
            if is_executable(&candidate) {
                return slash_path(&candidate);
            }
        }
    }
    String::new()
}

/* ------------------------------ validaciones ------------------------------ */

fn expect_arity(name: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() != expected {
        return Err(format!(
            "{} espera {} argumento(s), pero recibió {}",
            name,
            expected,
            args.len()
        ));
    }
    Ok(())
}

fn expect_str(value: &Value, context: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser stringt, pero se obtuvo {}",
            context,
            other.type_name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argv_valida_argumentos() {
        let list = call(
            "processing.argv",
            &[
                Value::Str("python".to_string()),
                Value::Str("-c".to_string()),
                Value::Str("print(1)".to_string()),
            ],
        )
        .expect("argv válido");
        match list {
            Value::List(items) => {
                assert_eq!(items.len(), 3);
                assert_eq!(items[0], Value::Str("python".to_string()));
            }
            other => panic!("se esperaba List, se obtuvo {:?}", other),
        }
        assert!(call("processing.argv", &[]).is_err());
        assert!(call("processing.argv", &[Value::Number(1)]).is_err());
        assert!(call("processing.argv", &[Value::Str("".to_string())]).is_err());
    }

    #[test]
    fn env_model_y_parseo_de_env() {
        let model = call(
            "processing.env",
            &[
                Value::Str("A".to_string()),
                Value::Str("1".to_string()),
                Value::Str("B".to_string()),
                Value::Number(2),
                Value::Str("C".to_string()),
                Value::Bool(true),
            ],
        )
        .expect("env válido");
        match &model {
            Value::Model(fields) => {
                assert_eq!(
                    fields,
                    &vec![
                        ("A".to_string(), Value::Str("1".to_string())),
                        ("B".to_string(), Value::Str("2".to_string())),
                        ("C".to_string(), Value::Str("true".to_string())),
                    ]
                );
            }
            other => panic!("se esperaba Model, se obtuvo {:?}", other),
        }
        assert!(call("processing.env", &[Value::Str("A".to_string())]).is_err());
        assert!(call(
            "processing.env",
            &[Value::Str("".to_string()), Value::Str("x".to_string())]
        )
        .is_err());
        let pairs = parse_env_value("processing.run", &model).expect("model como env");
        assert_eq!(
            pairs,
            vec![
                ("A".to_string(), "1".to_string()),
                ("B".to_string(), "2".to_string()),
                ("C".to_string(), "true".to_string()),
            ]
        );
        assert!(parse_env_value("processing.run", &Value::Str("SIN_IGUAL".to_string())).is_err());
        assert!(parse_env_value("processing.run", &Value::Str("=x".to_string())).is_err());
    }

    #[test]
    fn timeout_valida_rangos() {
        assert!(parse_timeout("t", &Value::Number(0)).unwrap().is_none());
        assert_eq!(
            parse_timeout("t", &Value::Decimal(0.5)).unwrap(),
            Some(Duration::from_millis(500))
        );
        assert!(parse_timeout("t", &Value::Number(-1)).is_err());
        assert!(parse_timeout("t", &Value::Decimal(f64::NAN)).is_err());
        assert!(parse_timeout("t", &Value::Str("1".to_string())).is_err());
    }

    #[test]
    fn which_encuentra_el_shell_del_sistema() {
        #[cfg(windows)]
        let program = "cmd.exe";
        #[cfg(not(windows))]
        let program = "sh";
        let found = which(program);
        assert!(
            !found.is_empty(),
            "which({}) debería encontrar el shell",
            program
        );
        assert!(!found.contains('\\'), "la ruta debería usar '/': {}", found);
        assert_eq!(which("programa_que_no_existe_xyz_123"), "");
    }
}
