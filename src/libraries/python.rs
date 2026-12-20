use std::io::Write;
use std::process::{Command, Stdio};

use crate::libraries::notebooks::{
    format_json_number, json_escape, parse_json_string_chars, resolve_python, tensor_to_json,
};
use crate::tensor::Tensor;
use crate::value::Value;

/// Librería `python`: Python embebido desde AFT.
///
/// Forma principal (bloque, ver el preprocesado en main.rs):
///   python.exect = (
///       a = 5
///       Print("hola mundo")
///   )
/// Imprime lo que el snippet imprime en stdout. Las variables de AFT
/// visibles pasan al namespace de Python.
///
/// Con `.save` las variables escalares/tensor que queden definidas en
/// Python vuelven a AFT:
///   python.exect.save = (
///       a = 5
///   )
///   write(a)   // 5
///
/// También vale tras `collect python` la forma llamada:
///   python.exect("print(1)")
///
/// Otras funciones:
///   python.version()   -> versión real de Python (stringt)
///   python.path()      -> ejecutable real de Python (con `/`)
///   python.file(ruta)  -> ejecuta un script .py e imprime su stdout
///
/// `python.exect` acepta `AFT_PYTHON_TIMEOUT` (segundos; por defecto 600,
/// `0` lo desactiva) y `AFT_PYTHON` para elegir el ejecutable.
///
/// Sin entrada interactiva: un input() en el snippet lee EOF/error.
const MARKER: &str = "\n__AFT_PYTHON_VARS__";

const WRAPPER: &str = r##"
import sys, json, io, contextlib

def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_jsonable(item) for item in value)
    return False

def _main():
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    req = json.loads(raw) if raw.strip() else {}
    code = req.get("code", "")
    namespace = dict(req.get("vars") or {})
    namespace.setdefault("Print", print)
    namespace.setdefault("Write", print)
    namespace["__name__"] = "__main__"
    out = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<aft-python>", "exec"), namespace, namespace)
    except Exception as exc:
        error = "{}: {}".format(type(exc).__name__, exc)
    sys.stdout.buffer.write(out.getvalue().encode("utf-8"))
    exported = {}
    if req.get("save"):
        for key, value in namespace.items():
            if key.startswith("__") or key in ("Print", "Write"):
                continue
            if _jsonable(value):
                exported[key] = value
    payload = {"vars": exported, "error": error}
    sys.stdout.buffer.write(("\n__AFT_PYTHON_VARS__" + json.dumps(payload, ensure_ascii=True) + "\n").encode("utf-8"))

_main()
"##;

pub fn bindings() -> Vec<(String, Value)> {
    vec![("python".to_string(), Value::Library("python".to_string()))]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("python", "exect") => Ok(Value::NativeFn("python.exect".to_string())),
        ("python", "version") => Ok(Value::NativeFn("python.version".to_string())),
        ("python", "path") => Ok(Value::NativeFn("python.path".to_string())),
        ("python", "file") => Ok(Value::NativeFn("python.file".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. En 'python': exect, version, path, file",
            path, member
        )),
    }
}

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "python.exect" => {
            if args.len() != 1 {
                return Err(format!(
                    "python.exect espera 1 argumento (el código), pero recibió {}",
                    args.len()
                ));
            }
            let code = match &args[0] {
                Value::Str(text) => text.clone(),
                other => {
                    return Err(format!(
                        "python.exect espera un stringt con el código, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            execute_python(&code, false, &[])?;
            Ok(Value::Nil)
        }
        "python.version" => {
            if !args.is_empty() {
                return Err(format!(
                    "python.version espera 0 argumentos, pero recibió {}",
                    args.len()
                ));
            }
            python_version().map(Value::Str)
        }
        "python.path" => {
            if !args.is_empty() {
                return Err(format!(
                    "python.path espera 0 argumentos, pero recibió {}",
                    args.len()
                ));
            }
            python_executable().map(Value::Str)
        }
        "python.file" => {
            if args.len() != 1 {
                return Err(format!(
                    "python.file espera 1 argumento (la ruta del script), pero recibió {}",
                    args.len()
                ));
            }
            let path = match &args[0] {
                Value::Str(text) => text.clone(),
                other => {
                    return Err(format!(
                        "python.file espera un stringt con la ruta, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            run_python_file(&path)?;
            Ok(Value::Nil)
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: python.exect, python.version, python.path, python.file",
            id
        )),
    }
}

fn python_version() -> Result<String, String> {
    let python = resolve_python();
    let output = Command::new(&python)
        .args(["-c", "import platform; print(platform.python_version())"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            format!(
                "No se pudo ejecutar Python ('{}') para obtener la versión: {}",
                python, e
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "Python ('{}') falló al consultar la versión (código {}): {}",
            python,
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "?".to_string()),
            stderr.chars().take(500).collect::<String>()
        ));
    }
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if version.is_empty() {
        return Err(format!("Python ('{}') no devolvió su versión", python));
    }
    Ok(version)
}

fn python_executable() -> Result<String, String> {
    let python = resolve_python();
    let output = Command::new(&python)
        .args(["-c", "import sys; print(sys.executable)"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            format!(
                "No se pudo ejecutar Python ('{}') para obtener su ruta: {}",
                python, e
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "Python ('{}') falló al consultar su ruta (código {}): {}",
            python,
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "?".to_string()),
            stderr.chars().take(500).collect::<String>()
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        Ok(python.replace('\\', "/"))
    } else {
        Ok(text.replace('\\', "/"))
    }
}

fn run_python_file(path: &str) -> Result<(), String> {
    let python = resolve_python();
    let output = Command::new(&python)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| {
            format!(
                "No se pudo ejecutar Python ('{}') con el script '{}': {}",
                python, path, e
            )
        })?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !stdout.is_empty() {
        print!("{}", stdout);
        let _ = std::io::stdout().flush();
    }
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "El script Python '{}' falló (código {}): {}",
            path,
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "?".to_string()),
            stderr.chars().take(1000).collect::<String>()
        ));
    }
    Ok(())
}

fn value_to_json_text(value: &Value) -> Option<String> {
    match value {
        Value::Number(number) => Some(number.to_string()),
        Value::Decimal(number) => Some(format_json_number(*number)),
        Value::Str(text) => Some(format!("\"{}\"", json_escape(text))),
        Value::Bool(flag) => Some(flag.to_string()),
        Value::Tensor(tensor) => Some(tensor_to_json(tensor)),
        _ => None,
    }
}

/// Ejecuta `code` en un subprocess Python, imprime su stdout en el
/// stdout de AFT y devuelve las variables exportables (solo con save).
pub fn execute_python(
    code: &str,
    save: bool,
    initial_vars: &[(String, Value)],
) -> Result<Vec<(String, Value)>, String> {
    let python = resolve_python();
    let mut vars_json = String::from("{");
    let mut first = true;
    for (name, value) in initial_vars {
        if let Some(json) = value_to_json_text(value) {
            if !first {
                vars_json.push_str(", ");
            }
            first = false;
            vars_json.push_str(&format!("\"{}\": {}", json_escape(name), json));
        }
    }
    vars_json.push('}');
    let request = format!(
        "{{\"code\": \"{}\", \"vars\": {}, \"save\": {}}}",
        json_escape(code),
        vars_json,
        save
    );

    let mut child = Command::new(&python)
        .arg("-c")
        .arg(WRAPPER)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "No se pudo ejecutar Python ('{}'): {}. Definí AFT_PYTHON o instalá Python 3",
                python, e
            )
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(request.as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("No se pudo enviar el código a Python: {}", e));
        }
    }
    let timeout = crate::libraries::processing::timeout_from_env("AFT_PYTHON_TIMEOUT", 600.0);
    let captured =
        crate::libraries::processing::capture_child(&mut child, timeout, "python.exect")?;
    if captured.timed_out {
        return Err(
            "python.exect superó el tiempo límite y se detuvo el proceso (ajustá AFT_PYTHON_TIMEOUT en segundos; 0 lo desactiva)"
                .to_string(),
        );
    }
    let stdout = String::from_utf8_lossy(&captured.stdout).to_string();
    let stderr = String::from_utf8_lossy(&captured.stderr).trim().to_string();

    let Some(marker_at) = stdout.rfind(MARKER) else {
        print!("{}", stdout);
        let _ = std::io::stdout().flush();
        return Err(format!(
            "Python no respondió como se esperaba{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(" (stderr: {})", &stderr[..stderr.len().min(300)])
            }
        ));
    };
    let prints = &stdout[..marker_at];
    print!("{}", prints);
    let _ = std::io::stdout().flush();

    let payload_text = stdout[marker_at + MARKER.len()..].trim();
    let chars: Vec<char> = payload_text.chars().collect();
    let mut pos = 0usize;
    let payload = parse_py_json(&chars, &mut pos)
        .ok_or_else(|| "Respuesta no válida de Python (JSON)".to_string())?;
    let (error_text, vars) =
        match &payload {
            PyJson::Obj(fields) => {
                let error_value = fields.iter().find(|(key, _)| key == "error").and_then(
                    |(_, value)| match value {
                        PyJson::Str(text) => Some(text.clone()),
                        _ => None,
                    },
                );
                let vars = fields
                    .iter()
                    .find(|(key, _)| key == "vars")
                    .and_then(|(_, value)| match value {
                        PyJson::Obj(vars) => Some(vars.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                (error_value, vars)
            }
            _ => (None, Vec::new()),
        };
    if let Some(error_text) = error_text {
        if !error_text.is_empty() {
            return Err(format!("Error en python.exect: {}", error_text));
        }
    }

    let mut exported = Vec::new();
    for (name, json_value) in vars {
        if let Some(value) = py_json_to_value(&json_value) {
            exported.push((name, value));
        }
    }
    Ok(exported)
}

#[derive(Clone)]
enum PyJson {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<PyJson>),
    Obj(Vec<(String, PyJson)>),
}

fn skip_ws(chars: &[char], pos: &mut usize) {
    while *pos < chars.len() && chars[*pos].is_whitespace() {
        *pos += 1;
    }
}

const MAX_JSON_DEPTH: usize = 128;

fn parse_py_json(chars: &[char], pos: &mut usize) -> Option<PyJson> {
    parse_py_json_depth(chars, pos, 0)
}

fn parse_py_json_depth(chars: &[char], pos: &mut usize, depth: usize) -> Option<PyJson> {
    skip_ws(chars, pos);
    if *pos >= chars.len() {
        return None;
    }
    if matches!(chars[*pos], '{' | '[') && depth >= MAX_JSON_DEPTH {
        return None;
    }
    match chars[*pos] {
        '{' => {
            *pos += 1;
            let mut fields = Vec::new();
            loop {
                skip_ws(chars, pos);
                if *pos < chars.len() && chars[*pos] == '}' {
                    *pos += 1;
                    return Some(PyJson::Obj(fields));
                }
                let (key, used) = parse_json_string_chars(&chars[*pos..])?;
                *pos += used;
                skip_ws(chars, pos);
                if *pos >= chars.len() || chars[*pos] != ':' {
                    return None;
                }
                *pos += 1;
                let value = parse_py_json_depth(chars, pos, depth + 1)?;
                fields.push((key, value));
                skip_ws(chars, pos);
                if *pos < chars.len() && chars[*pos] == ',' {
                    *pos += 1;
                } else if *pos < chars.len() && chars[*pos] == '}' {
                    *pos += 1;
                    return Some(PyJson::Obj(fields));
                } else {
                    return None;
                }
            }
        }
        '[' => {
            *pos += 1;
            let mut items = Vec::new();
            loop {
                skip_ws(chars, pos);
                if *pos < chars.len() && chars[*pos] == ']' {
                    *pos += 1;
                    return Some(PyJson::Arr(items));
                }
                let item = parse_py_json_depth(chars, pos, depth + 1)?;
                items.push(item);
                skip_ws(chars, pos);
                if *pos < chars.len() && chars[*pos] == ',' {
                    *pos += 1;
                } else if *pos < chars.len() && chars[*pos] == ']' {
                    *pos += 1;
                    return Some(PyJson::Arr(items));
                } else {
                    return None;
                }
            }
        }
        '"' => {
            let (text, used) = parse_json_string_chars(&chars[*pos..])?;
            *pos += used;
            Some(PyJson::Str(text))
        }
        't' => {
            if chars[*pos..].starts_with(&['t', 'r', 'u', 'e']) {
                *pos += 4;
                Some(PyJson::Bool(true))
            } else {
                None
            }
        }
        'f' => {
            if chars[*pos..].starts_with(&['f', 'a', 'l', 's', 'e']) {
                *pos += 5;
                Some(PyJson::Bool(false))
            } else {
                None
            }
        }
        'n' => {
            if chars[*pos..].starts_with(&['n', 'u', 'l', 'l']) {
                *pos += 4;
                Some(PyJson::Null)
            } else {
                None
            }
        }
        _ => {
            let start = *pos;
            while *pos < chars.len()
                && (chars[*pos].is_ascii_digit()
                    || matches!(chars[*pos], '-' | '+' | '.' | 'e' | 'E'))
            {
                *pos += 1;
            }
            if *pos == start {
                return None;
            }
            let text: String = chars[start..*pos].iter().collect();
            text.parse::<f64>().ok().map(PyJson::Num)
        }
    }
}

fn py_array_to_tensor(items: &[PyJson]) -> Option<Tensor> {
    if items.is_empty() {
        return Tensor::new(Vec::new(), vec![0]).ok();
    }
    if items.iter().all(|item| matches!(item, PyJson::Num(_))) {
        let data = items
            .iter()
            .map(|item| match item {
                PyJson::Num(number) => *number,
                _ => 0.0,
            })
            .collect();
        return Tensor::new(data, vec![items.len()]).ok();
    }
    if items.iter().all(|item| matches!(item, PyJson::Arr(_))) {
        let mut sub_shape: Option<Vec<usize>> = None;
        let mut data = Vec::new();
        for item in items {
            if let PyJson::Arr(sub_items) = item {
                let tensor = py_array_to_tensor(sub_items)?;
                match &sub_shape {
                    None => sub_shape = Some(tensor.shape().to_vec()),
                    Some(prev) if prev.as_slice() != tensor.shape() => return None,
                    _ => {}
                }
                data.extend(tensor.data().iter().copied());
            }
        }
        let mut shape = vec![items.len()];
        shape.extend(sub_shape.unwrap_or_default());
        return Tensor::new(data, shape).ok();
    }
    None
}

fn py_json_to_value(value: &PyJson) -> Option<Value> {
    match value {
        PyJson::Null => Some(Value::Nil),
        PyJson::Bool(flag) => Some(Value::Bool(*flag)),
        PyJson::Num(number) => {
            if number.fract() == 0.0 && *number >= i64::MIN as f64 && *number <= i64::MAX as f64 {
                Some(Value::Number(*number as i64))
            } else {
                Some(Value::Decimal(*number))
            }
        }
        PyJson::Str(text) => Some(Value::Str(text.clone())),
        PyJson::Arr(items) => py_array_to_tensor(items).map(Value::Tensor),
        PyJson::Obj(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_py_json_rechaza_anidamiento_excesivo() {
        let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));
        let chars: Vec<char> = deep.chars().collect();
        let mut pos = 0usize;
        assert!(parse_py_json(&chars, &mut pos).is_none());
    }

    #[test]
    fn parse_py_json_acepta_anidamiento_hasta_el_limite() {
        let ok = format!(
            "{}0{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        let chars: Vec<char> = ok.chars().collect();
        let mut pos = 0usize;
        assert!(parse_py_json(&chars, &mut pos).is_some());
        let normal = "{\"vars\": {\"x\": [1, 2.5, true, null, \"a\"]}}";
        let chars: Vec<char> = normal.chars().collect();
        let mut pos = 0usize;
        assert!(parse_py_json(&chars, &mut pos).is_some());
    }
}
