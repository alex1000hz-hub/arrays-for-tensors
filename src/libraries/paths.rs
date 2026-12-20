//! Librería `paths`: rutas y nombres de archivo, independiente del SO.
//!
//! API pública (todo con `collect paths`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `relative.path(ruta)` | `stringt` | Normaliza una carpeta y asegura `/` final |
//! | `paths.path(ruta)` | `stringt` | Alias de `relative.path` |
//! | `paths.normalize(ruta)` | `stringt` | Normaliza separadores, `.` y `..` |
//! | `paths.join(a, b, ...)` | `stringt` | Une partes con `/` y normaliza |
//! | `paths.dirname(ruta)` | `stringt` | Carpeta que contiene a `ruta` (con `/` final) |
//! | `paths.basename(ruta)` | `stringt` | Último componente de `ruta` |
//! | `paths.stem(ruta)` | `stringt` | `basename` sin la última extensión |
//! | `paths.extension(ruta)` | `stringt` | Última extensión sin el punto (`""` si no hay) |
//! | `paths.is_absolute(ruta)` | `bool` | `true` si es absoluta (`/...`, `C:/...`, `//servidor/...`) |
//! | `paths.is_relative(ruta)` | `bool` | `true` si no es absoluta |
//! | `paths.with_extension(ruta, ext)` | `stringt` | Cambia (o agrega) la extensión final |
//! | `paths.absolute(ruta[, base])` | `stringt` | Absolutiza `ruta` contra `base` (o la carpeta actual) |
//! | `paths.exists(ruta)` | `bool` | `true` si la ruta existe en disco |
//! | `paths.is_file(ruta)` | `bool` | `true` si es un archivo |
//! | `paths.is_dir(ruta)` | `bool` | `true` si es una carpeta |
//! | `paths.list(ruta)` | `Model` | Lista una carpeta (`archivos`, `carpetas`, totales, `nombres`) |
//! | `paths.read(ruta)` | `stringt` | Lee un archivo de texto |
//! | `paths.write(ruta, texto)` | `bool` | Escribe un archivo de texto (crea carpetas padre) |
//! | `paths.mkdir(ruta)` | `bool` | Crea una carpeta y sus padres |
//! | `paths.remove(ruta[, recursivo])` | `bool` | Borra archivo o carpeta (`true` si existía) |
//! | `paths.metadata(ruta)` | `Model` | Metadata del disco (`existe`, `tipo`, `tamano`, ...) |
//!
//! `__here__` y `__out__` son variables predefinidas del intérprete
//! (stringt con separadores `/` y barra final). En el REPL valen la
//! carpeta actual y su padre.
//!
//! Las funciones puras (`normalize`, `join`, `dirname`, `basename`,
//! `stem`, `extension`, `is_absolute`, `is_relative`, `with_extension`)
//! trabajan solo con texto y no tocan el disco; `absolute` solo consulta
//! la carpeta actual si se omite `base`; el resto consulta el sistema de
//! archivos.

use crate::value::Value;

const PATH_MEMBERS: &str = "relative, path, normalize, join, dirname, basename, stem, extension, is_absolute, is_relative, with_extension, absolute, exists, is_file, is_dir, list, read, write, mkdir, remove, metadata";
const RELATIVE_MEMBERS: &str = "path";

/// Bindings que registra `collect paths`.
///
/// Es solo proxies livianos: ningún cálculo se hace al importar.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        ("paths".to_string(), Value::Library("paths".to_string())),
        (
            "relative".to_string(),
            Value::Library("paths.relative".to_string()),
        ),
    ]
}

/// Resuelve perezosamente un miembro de un proxy de esta librería.
/// Solo valida contra la tabla de miembros conocidos; no ejecuta nada.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("paths", "relative") => return Ok(Value::Library("paths.relative".to_string())),
        ("paths", "path") | ("paths.relative", "path") => "paths.relative.path",
        ("paths", "normalize") => "paths.normalize",
        ("paths", "join") => "paths.join",
        ("paths", "dirname") => "paths.dirname",
        ("paths", "basename") => "paths.basename",
        ("paths", "stem") => "paths.stem",
        ("paths", "extension") => "paths.extension",
        ("paths", "is_absolute") => "paths.is_absolute",
        ("paths", "is_relative") => "paths.is_relative",
        ("paths", "with_extension") => "paths.with_extension",
        ("paths", "absolute") => "paths.absolute",
        ("paths", "exists") => "paths.exists",
        ("paths", "is_file") => "paths.is_file",
        ("paths", "is_dir") => "paths.is_dir",
        ("paths", "list") => "paths.list",
        ("paths", "read") => "paths.read",
        ("paths", "write") => "paths.write",
        ("paths", "mkdir") => "paths.mkdir",
        ("paths", "remove") => "paths.remove",
        ("paths", "metadata") => "paths.metadata",
        _ => {
            let disponibles = match path {
                "paths.relative" => RELATIVE_MEMBERS,
                _ => PATH_MEMBERS,
            };
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
                path, member, path, disponibles
            ));
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

/// Ejecuta una función nativa de esta librería. Es el único momento en
/// que se valida y se corre código de `paths`.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "paths.relative.path" => {
            expect_arity("relative.path", args, 1)?;
            let text = expect_str(&args[0], "relative.path")?;
            Ok(Value::Str(relative_path(&text)))
        }
        "paths.normalize" => {
            expect_arity("paths.normalize", args, 1)?;
            let text = expect_str(&args[0], "paths.normalize")?;
            Ok(Value::Str(normalize(&text)))
        }
        "paths.join" => {
            if args.is_empty() {
                return Err("'paths.join' espera al menos 1 argumento, pero recibió 0".to_string());
            }
            let mut parts: Vec<String> = Vec::with_capacity(args.len());
            for (index, arg) in args.iter().enumerate() {
                parts.push(expect_str(
                    arg,
                    &format!("paths.join: el argumento {}", index + 1),
                )?);
            }
            let refs: Vec<&str> = parts.iter().map(|part| part.as_str()).collect();
            Ok(Value::Str(join(&refs)))
        }
        "paths.dirname" => {
            expect_arity("paths.dirname", args, 1)?;
            let text = expect_str(&args[0], "paths.dirname")?;
            Ok(Value::Str(dirname(&text)))
        }
        "paths.basename" => {
            expect_arity("paths.basename", args, 1)?;
            let text = expect_str(&args[0], "paths.basename")?;
            Ok(Value::Str(basename(&text)))
        }
        "paths.stem" => {
            expect_arity("paths.stem", args, 1)?;
            let text = expect_str(&args[0], "paths.stem")?;
            Ok(Value::Str(stem(&text)))
        }
        "paths.extension" => {
            expect_arity("paths.extension", args, 1)?;
            let text = expect_str(&args[0], "paths.extension")?;
            Ok(Value::Str(extension(&text)))
        }
        "paths.is_absolute" => {
            expect_arity("paths.is_absolute", args, 1)?;
            let text = expect_str(&args[0], "paths.is_absolute")?;
            Ok(Value::Bool(is_absolute(&text)))
        }
        "paths.is_relative" => {
            expect_arity("paths.is_relative", args, 1)?;
            let text = expect_str(&args[0], "paths.is_relative")?;
            Ok(Value::Bool(is_relative(&text)))
        }
        "paths.with_extension" => {
            expect_arity("paths.with_extension", args, 2)?;
            let text = expect_str(&args[0], "paths.with_extension: la ruta")?;
            let ext = expect_str(&args[1], "paths.with_extension: la extensión")?;
            Ok(Value::Str(with_extension(&text, &ext)))
        }
        "paths.absolute" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'paths.absolute' espera 1 o 2 argumentos (ruta[, base]), pero recibió {}",
                    args.len()
                ));
            }
            let text = expect_str(&args[0], "paths.absolute: la ruta")?;
            let base = match args.get(1) {
                Some(value) => Some(expect_str(value, "paths.absolute: la base")?),
                None => None,
            };
            let base_text = match base {
                Some(base) => base,
                None => std::env::current_dir()
                    .map(|path| path.to_string_lossy().replace('\\', "/"))
                    .map_err(|e| {
                        format!(
                            "No se pudo obtener la carpeta actual para paths.absolute: {}",
                            e
                        )
                    })?,
            };
            Ok(Value::Str(absolute(&text, &base_text)))
        }
        "paths.exists" | "paths.is_file" | "paths.is_dir" => {
            let name = id.trim_start_matches("paths.");
            expect_arity(name, args, 1)?;
            let text = expect_str(&args[0], name)?;
            let metadata = std::fs::metadata(&text);
            let value = match id {
                "paths.exists" => metadata.is_ok(),
                "paths.is_file" => metadata.map(|m| m.is_file()).unwrap_or(false),
                _ => metadata.map(|m| m.is_dir()).unwrap_or(false),
            };
            Ok(Value::Bool(value))
        }
        "paths.list" => {
            expect_arity("paths.list", args, 1)?;
            let text = expect_str(&args[0], "paths.list")?;
            list_dir(&text)
        }
        "paths.read" => {
            expect_arity("paths.read", args, 1)?;
            let text = expect_str(&args[0], "paths.read")?;
            let content = std::fs::read_to_string(&text)
                .map_err(|e| format!("No se pudo leer el archivo '{}': {}", text, e))?;
            Ok(Value::Str(content))
        }
        "paths.write" => {
            expect_arity("paths.write", args, 2)?;
            let text = expect_str(&args[0], "paths.write: la ruta")?;
            let content = expect_str(&args[1], "paths.write: el contenido")?;
            if let Some(parent) = std::path::Path::new(&text).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        format!("No se pudo crear la carpeta padre de '{}': {}", text, e)
                    })?;
                }
            }
            std::fs::write(&text, content)
                .map_err(|e| format!("No se pudo escribir el archivo '{}': {}", text, e))?;
            Ok(Value::Bool(true))
        }
        "paths.mkdir" => {
            expect_arity("paths.mkdir", args, 1)?;
            let text = expect_str(&args[0], "paths.mkdir")?;
            std::fs::create_dir_all(&text)
                .map_err(|e| format!("No se pudo crear la carpeta '{}': {}", text, e))?;
            Ok(Value::Bool(true))
        }
        "paths.remove" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "'paths.remove' espera 1 o 2 argumentos (ruta[, recursivo]), pero recibió {}",
                    args.len()
                ));
            }
            let text = expect_str(&args[0], "paths.remove: la ruta")?;
            let recursive = match args.get(1) {
                Some(Value::Bool(flag)) => *flag,
                Some(other) => {
                    return Err(format!(
                        "paths.remove: 'recursivo' debe ser bool, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
                None => false,
            };
            remove_path(&text, recursive)
        }
        "paths.metadata" => {
            expect_arity("paths.metadata", args, 1)?;
            let text = expect_str(&args[0], "paths.metadata")?;
            Ok(path_metadata(&text))
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: {}",
            id, PATH_MEMBERS
        )),
    }
}

/// Normaliza una **carpeta**: igual que `normalize`, pero siempre deja
/// la barra final (`"a\\b"` -> `"a/b/"`). Es la semántica histórica de
/// `relative.path`.
pub fn relative_path(text: &str) -> String {
    normalize_with(text, true)
}

/// Normaliza una ruta sin forzar barra final: separadores a `/`,
/// colapsa barras repetidas y resuelve `.` y `..` de forma textual
/// (no toca el disco). Conserva la barra final si el texto la tenía.
pub fn normalize(text: &str) -> String {
    normalize_with(text, false)
}

/// Une partes con `/` y normaliza el resultado. Las partes vacías se
/// ignoran: `join(["a", "", "b"])` -> `"a/b"`.
pub fn join(parts: &[&str]) -> String {
    let joined = parts.join("/");
    normalize(&joined)
}

/// Carpeta que contiene a `text`, con `/` final. Si no tiene carpeta,
/// devuelve `"./"`; en la raíz devuelve `"/"`.
pub fn dirname(text: &str) -> String {
    let normalized = normalize(text);
    let trimmed = normalized.trim_end_matches('/');
    if trimmed.is_empty() {
        return if normalized.starts_with('/') {
            "/".to_string()
        } else {
            "./".to_string()
        };
    }
    match trimmed.rfind('/') {
        Some(index) => {
            let parent = &trimmed[..index];
            if parent.is_empty() {
                "/".to_string()
            } else {
                format!("{}/", parent)
            }
        }
        None => {
            if normalized.starts_with('/') {
                "/".to_string()
            } else if has_drive_prefix(&normalized)
                && (normalized.len() == 2 || normalized.as_bytes().get(2) == Some(&b'/'))
            {
                // "C:" -> "C:/", "C:/" -> "C:/" (raíz de la unidad).
                format!("{}/", normalized.trim_end_matches('/'))
            } else {
                "./".to_string()
            }
        }
    }
}

/// Último componente de la ruta (`"a/b/c.txt"` -> `"c.txt"`).
pub fn basename(text: &str) -> String {
    let normalized = normalize(text);
    let trimmed = normalized.trim_end_matches('/');
    match trimmed.rfind('/') {
        Some(index) => trimmed[index + 1..].to_string(),
        None => trimmed.to_string(),
    }
}

/// `basename` sin la última extensión (`"a.tar.gz"` -> `"a.tar"`).
pub fn stem(text: &str) -> String {
    let name = basename(text);
    match extension_index(&name) {
        Some(index) => name[..index].to_string(),
        None => name,
    }
}

/// Última extensión sin el punto (`"a.tar.gz"` -> `"gz"`); `""` si no
/// tiene extensión. Un punto inicial no cuenta (`.gitignore` -> `""`).
pub fn extension(text: &str) -> String {
    let name = basename(text);
    match extension_index(&name) {
        Some(index) => name[index + 1..].to_string(),
        None => String::new(),
    }
}

/// `true` si la ruta es absoluta: `/...`, `\\...`, `C:/...` (o `C:\...`)
/// o `//servidor/...`. `C:foo` (relativa a la unidad) no es absoluta.
pub fn is_absolute(text: &str) -> bool {
    let replaced = text.replace('\\', "/");
    replaced.starts_with('/')
        || (has_drive_prefix(&replaced) && replaced.as_bytes().get(2) == Some(&b'/'))
}

/// `true` si la ruta es relativa (no absoluta). Texto puro.
pub fn is_relative(text: &str) -> bool {
    !is_absolute(text)
}

/// Cambia (o agrega) la extensión del último componente de la ruta.
/// `ext` puede venir con o sin punto; vacío quita la extensión:
/// `with_extension("a/b/c.txt", "md")` -> `"a/b/c.md"`,
/// `with_extension("a/b/c.txt", "")` -> `"a/b/c"`,
/// `with_extension("a/b/c", ".json")` -> `"a/b/c.json"`.
pub fn with_extension(text: &str, ext: &str) -> String {
    let normalized = normalize(text);
    let core = normalized.trim_end_matches('/');
    if core.is_empty()
        || core == "."
        || core == ".."
        || normalized.ends_with('/')
        || is_root_text(&normalized)
    {
        return normalized;
    }
    let (parent, name) = match core.rfind('/') {
        Some(index) => (&core[..=index], &core[index + 1..]),
        None => ("", core),
    };
    if name.is_empty() {
        return normalized;
    }
    let new_stem = match extension_index(name) {
        Some(index) => &name[..index],
        None => name,
    };
    let clean_ext = ext.trim().trim_start_matches('.');
    let new_name = if clean_ext.is_empty() {
        new_stem.to_string()
    } else {
        format!("{}.{}", new_stem, clean_ext)
    };
    format!("{}{}", parent, new_name)
}

fn is_root_text(normalized: &str) -> bool {
    normalized == "/"
        || normalized == "//"
        || (has_drive_prefix(normalized) && normalized.len() <= 3)
}

/// Absolutiza `text` contra `base` (si ya es absoluta, la normaliza).
/// Si `text` es relativa y `base` también, el resultado queda relativo
/// pero normalizado.
pub fn absolute(text: &str, base: &str) -> String {
    if is_absolute(text) {
        return normalize(text);
    }
    let base_norm = normalize(base);
    let base = base_norm.trim_end_matches('/');
    if base.is_empty() || base == "." {
        normalize(text)
    } else {
        normalize(&format!("{}/{}", base, text))
    }
}

fn list_dir(path: &str) -> Result<Value, String> {
    let metadata = std::fs::metadata(path)
        .map_err(|e| format!("No se pudo acceder a la carpeta '{}': {}", path, e))?;
    if !metadata.is_dir() {
        return Err(format!("'{}' no es una carpeta", path));
    }
    let entries = std::fs::read_dir(path)
        .map_err(|e| format!("No se pudo listar la carpeta '{}': {}", path, e))?;
    let mut archivos: Vec<String> = Vec::new();
    let mut carpetas: Vec<String> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("Error leyendo una entrada de '{}': {}", path, e))?;
        let name = entry.file_name().to_string_lossy().to_string();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("Error consultando el tipo de '{}': {}", name, e))?;
        if file_type.is_dir() {
            carpetas.push(name);
        } else {
            archivos.push(name);
        }
    }
    archivos.sort();
    carpetas.sort();
    let total_archivos = archivos.len();
    let total_carpetas = carpetas.len();
    let mut nombres: Vec<String> = archivos.iter().chain(carpetas.iter()).cloned().collect();
    nombres.sort();
    Ok(Value::Model(vec![
        ("ruta".to_string(), Value::Str(normalize(path))),
        (
            "archivos".to_string(),
            Value::List(archivos.into_iter().map(Value::Str).collect()),
        ),
        (
            "carpetas".to_string(),
            Value::List(carpetas.into_iter().map(Value::Str).collect()),
        ),
        (
            "total_archivos".to_string(),
            Value::Number(total_archivos as i64),
        ),
        (
            "total_carpetas".to_string(),
            Value::Number(total_carpetas as i64),
        ),
        (
            "total".to_string(),
            Value::Number((total_archivos + total_carpetas) as i64),
        ),
        (
            "nombres".to_string(),
            Value::List(nombres.into_iter().map(Value::Str).collect()),
        ),
    ]))
}

fn remove_path(path: &str, recursive: bool) -> Result<Value, String> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Value::Bool(false))
        }
        Err(error) => {
            return Err(format!(
                "No se pudo consultar '{}' para borrarlo: {}",
                path, error
            ))
        }
    };
    let result = if metadata.is_dir() {
        if recursive {
            std::fs::remove_dir_all(path)
        } else {
            std::fs::remove_dir(path)
        }
    } else {
        std::fs::remove_file(path)
    };
    result.map_err(|e| {
        format!(
            "No se pudo borrar '{}'{}: {}",
            path,
            if metadata.is_dir() && !recursive {
                " (la carpeta no está vacía; usá paths.remove(ruta, true))"
            } else {
                ""
            },
            e
        )
    })?;
    Ok(Value::Bool(true))
}

fn path_metadata(path: &str) -> Value {
    let normalized = normalize(path);
    let result = std::fs::metadata(path);
    let (existe, tipo, tamano, es_archivo, es_carpeta, modificado, solo_lectura) = match result {
        Ok(metadata) => {
            let es_archivo = metadata.is_file();
            let es_carpeta = metadata.is_dir();
            let tipo = if es_archivo {
                "archivo"
            } else if es_carpeta {
                "carpeta"
            } else {
                "otro"
            };
            let modificado = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_secs() as i64)
                .unwrap_or(0);
            (
                true,
                tipo,
                metadata.len() as i64,
                es_archivo,
                es_carpeta,
                modificado,
                metadata.permissions().readonly(),
            )
        }
        Err(_) => (false, "ninguno", 0, false, false, 0, false),
    };
    Value::Model(vec![
        ("existe".to_string(), Value::Bool(existe)),
        ("tipo".to_string(), Value::Str(tipo.to_string())),
        ("tamano".to_string(), Value::Number(tamano)),
        ("es_archivo".to_string(), Value::Bool(es_archivo)),
        ("es_carpeta".to_string(), Value::Bool(es_carpeta)),
        ("modificado".to_string(), Value::Number(modificado)),
        ("solo_lectura".to_string(), Value::Bool(solo_lectura)),
        ("ruta".to_string(), Value::Str(normalized)),
    ])
}

/// Posición del punto que separa la extensión, si existe.
fn extension_index(name: &str) -> Option<usize> {
    match name.rfind('.') {
        Some(0) | None => None,
        Some(index) => Some(index),
    }
}

/// `true` si el texto empieza con `X:` (letra de unidad de Windows).
fn has_drive_prefix(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Separa el prefijo absoluto (`/`, `//`, `C:/`) del resto de la ruta.
/// Un `C:` sin barra es relativo a la unidad y se conserva como parte.
fn split_prefix(text: &str) -> (&str, &str) {
    if let Some(rest) = text.strip_prefix("//") {
        ("//", rest)
    } else if let Some(rest) = text.strip_prefix('/') {
        ("/", rest)
    } else if has_drive_prefix(text) && text.as_bytes().get(2) == Some(&b'/') {
        (&text[..2], &text[2..])
    } else {
        ("", text)
    }
}

fn normalize_with(text: &str, ensure_trailing: bool) -> String {
    if text.is_empty() {
        return if ensure_trailing {
            "/".to_string()
        } else {
            String::new()
        };
    }

    let replaced = text.replace('\\', "/");
    let had_trailing = replaced.ends_with('/');
    let (prefix, rest) = split_prefix(&replaced);

    let mut parts: Vec<&str> = Vec::new();
    for part in rest.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            if matches!(parts.last(), Some(last) if *last != "..") {
                parts.pop();
            } else if prefix.is_empty() {
                // En una ruta relativa los `..` iniciales se conservan.
                parts.push("..");
            }
            // En una ruta absoluta `..` en la raíz no sube más.
            continue;
        }
        parts.push(part);
    }

    let body = parts.join("/");
    let mut out = String::from(prefix);
    if !body.is_empty() {
        if !out.is_empty() && !out.ends_with('/') {
            out.push('/');
        }
        out.push_str(&body);
    }
    if out.is_empty() {
        out.push('.');
    }
    if (ensure_trailing || had_trailing) && !out.ends_with('/') {
        out.push('/');
    }
    out
}

fn expect_arity(name: &str, args: &[Value], expected: usize) -> Result<(), String> {
    if args.len() != expected {
        return Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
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
            "{} espera un stringt, pero recibió {}",
            context,
            other.type_name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn native_fn(value: &Value) -> &str {
        match value {
            Value::NativeFn(id) => id,
            other => panic!("se esperaba una función nativa, se obtuvo {:?}", other),
        }
    }

    #[test]
    fn bindings_registran_los_proxies() {
        let bindings = bindings();
        let names: Vec<&str> = bindings.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, vec!["paths", "relative"]);
        assert_eq!(bindings[0].1, Value::Library("paths".to_string()));
        assert_eq!(bindings[1].1, Value::Library("paths.relative".to_string()));
    }

    #[test]
    fn resolve_member_conoce_todos_los_miembros() {
        assert_eq!(
            resolve_member("paths", "relative").unwrap(),
            Value::Library("paths.relative".to_string())
        );
        assert_eq!(
            native_fn(&resolve_member("paths", "path").unwrap()),
            "paths.relative.path"
        );
        assert_eq!(
            native_fn(&resolve_member("paths.relative", "path").unwrap()),
            "paths.relative.path"
        );
        for member in [
            "normalize",
            "join",
            "dirname",
            "basename",
            "stem",
            "extension",
            "is_absolute",
            "is_relative",
            "with_extension",
            "absolute",
            "exists",
            "is_file",
            "is_dir",
            "list",
            "read",
            "write",
            "mkdir",
            "remove",
            "metadata",
        ] {
            let value = resolve_member("paths", member).unwrap();
            assert_eq!(native_fn(&value), format!("paths.{}", member).as_str());
        }
    }

    #[test]
    fn resolve_member_desconocido_es_error_con_disponibles() {
        let error = resolve_member("paths", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "error: {}", error);
        assert!(error.contains("normalize"), "error: {}", error);
    }

    #[test]
    fn normalize_separadores_y_puntos() {
        assert_eq!(normalize(r"a\b"), "a/b");
        assert_eq!(normalize("a//b///c"), "a/b/c");
        assert_eq!(normalize("./a/./b"), "a/b");
        assert_eq!(normalize("a/b/../c"), "a/c");
        assert_eq!(normalize("a/../../b"), "../b");
        assert_eq!(normalize(""), "");
        assert_eq!(normalize("."), ".");
        assert_eq!(normalize(".."), "..");
    }

    #[test]
    fn normalize_conserva_absolutas_y_barra_final() {
        assert_eq!(normalize("C:\\Users\\ana"), "C:/Users/ana");
        assert_eq!(normalize("C:/"), "C:/");
        assert_eq!(normalize("/a/b/"), "/a/b/");
        assert_eq!(normalize("//servidor/recurso"), "//servidor/recurso");
        assert_eq!(normalize("/../../a"), "/a");
    }

    #[test]
    fn relative_path_siempre_deja_barra_final() {
        assert_eq!(relative_path(r"a\b"), "a/b/");
        assert_eq!(relative_path("a/b"), "a/b/");
        assert_eq!(relative_path("a/b/"), "a/b/");
        assert_eq!(relative_path(""), "/");
    }

    #[test]
    fn join_une_y_normaliza() {
        assert_eq!(join(&["a", "b"]), "a/b");
        assert_eq!(join(&["a/", "/b"]), "a/b");
        assert_eq!(join(&["a", "", "b", "..", "c"]), "a/c");
        assert_eq!(join(&["C:", "Users", "ana"]), "C:/Users/ana");
    }

    #[test]
    fn dirname_basename_stem_extension() {
        assert_eq!(dirname("a/b/c.txt"), "a/b/");
        assert_eq!(dirname("archivo.txt"), "./");
        assert_eq!(dirname("/a"), "/");
        assert_eq!(dirname("C:/a"), "C:/");
        assert_eq!(dirname("C:/"), "C:/");
        assert_eq!(dirname("C:"), "C:/");
        assert_eq!(dirname("C:foo"), "./");
        assert_eq!(basename("a/b/c.txt"), "c.txt");
        assert_eq!(basename("a/b/"), "b");
        assert_eq!(basename("/"), "");
        assert_eq!(stem("a/b/c.tar.gz"), "c.tar");
        assert_eq!(stem(".gitignore"), ".gitignore");
        assert_eq!(extension("a/b/c.tar.gz"), "gz");
        assert_eq!(extension("a/b/c"), "");
        assert_eq!(extension(".gitignore"), "");
    }

    #[test]
    fn is_absolute_detecta_los_formatos() {
        assert!(is_absolute("/a/b"));
        assert!(is_absolute(r"\a\b"));
        assert!(is_absolute("C:/a"));
        assert!(is_absolute(r"C:\a"));
        assert!(is_absolute("//servidor/recurso"));
        assert!(!is_absolute("a/b"));
        assert!(!is_absolute("./a"));
        assert!(!is_absolute("C:foo"));
        assert!(!is_absolute("C:../a"));
        assert!(!is_absolute(""));
    }

    #[test]
    fn normalize_relativa_a_unidad_conserva_puntos() {
        assert_eq!(normalize("C:../a"), "C:../a");
        assert_eq!(normalize("C:foo"), "C:foo");
        assert_eq!(normalize("C:/../a"), "C:/a");
    }

    #[test]
    fn with_extension_no_toca_carpetas() {
        assert_eq!(with_extension("dir/", "txt"), "dir/");
        assert_eq!(with_extension("a/b/", "md"), "a/b/");
    }

    #[test]
    fn is_relative_es_lo_contrario() {
        assert!(is_relative("a/b"));
        assert!(is_relative("./a"));
        assert!(is_relative(""));
        assert!(!is_relative("/a"));
        assert!(!is_relative("C:/a"));
    }

    #[test]
    fn with_extension_reemplaza_agrega_y_quita() {
        assert_eq!(with_extension("a/b/c.txt", "md"), "a/b/c.md");
        assert_eq!(with_extension("a/b/c.txt", ".md"), "a/b/c.md");
        assert_eq!(with_extension("a/b/c.tar.gz", "xz"), "a/b/c.tar.xz");
        assert_eq!(with_extension("a/b/c.txt", ""), "a/b/c");
        assert_eq!(with_extension("a/b/c", "json"), "a/b/c.json");
        assert_eq!(with_extension("c.txt", "md"), "c.md");
        assert_eq!(with_extension(r"a\b\c.txt", "md"), "a/b/c.md");
        assert_eq!(with_extension(".gitignore", "md"), ".gitignore.md");
        assert_eq!(with_extension("/", "md"), "/");
    }

    #[test]
    fn absolute_resuelve_contra_base() {
        assert_eq!(absolute("/a/b", "/base"), "/a/b");
        assert_eq!(absolute("C:/x/y", "D:/base"), "C:/x/y");
        assert_eq!(absolute("b/c.txt", "/base/dir"), "/base/dir/b/c.txt");
        assert_eq!(absolute("b/c.txt", "/base/dir/"), "/base/dir/b/c.txt");
        assert_eq!(absolute("../c.txt", "/base/dir"), "/base/c.txt");
        assert_eq!(absolute("x", "./rel"), "rel/x");
        assert_eq!(absolute("x", ""), "x");
        assert_eq!(absolute("x", "."), "x");
    }

    #[test]
    fn disk_list_read_write_mkdir_remove_metadata() {
        let dir = std::env::temp_dir().join(format!(
            "tensorlang_paths_new_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let dir_text = dir.to_string_lossy().replace('\\', "/");
        let meta = path_metadata(&dir_text);
        let get = |model: &Value, key: &str| -> Value {
            if let Value::Model(fields) = model {
                fields
                    .iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v.clone())
                    .unwrap()
            } else {
                panic!("no es Model");
            }
        };
        assert_eq!(get(&meta, "existe"), Value::Bool(false));
        assert_eq!(get(&meta, "tipo"), Value::Str("ninguno".to_string()));

        let nested = format!("{}/sub/archivo.txt", dir_text);
        assert_eq!(
            call(
                "paths.write",
                &[Value::Str(nested.clone()), Value::Str("hola".to_string())]
            )
            .unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call("paths.read", &[Value::Str(nested.clone())]).unwrap(),
            Value::Str("hola".to_string())
        );
        let meta = call("paths.metadata", &[Value::Str(nested.clone())]).unwrap();
        assert_eq!(get(&meta, "existe"), Value::Bool(true));
        assert_eq!(get(&meta, "tipo"), Value::Str("archivo".to_string()));
        assert_eq!(get(&meta, "tamano"), Value::Number(4));
        assert_eq!(get(&meta, "es_archivo"), Value::Bool(true));
        assert_eq!(get(&meta, "es_carpeta"), Value::Bool(false));

        // mkdir idempotente
        let extra = format!("{}/otra/carpeta", dir_text);
        assert_eq!(
            call("paths.mkdir", &[Value::Str(extra.clone())]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call("paths.mkdir", &[Value::Str(extra.clone())]).unwrap(),
            Value::Bool(true)
        );

        // list de la raíz del temp: 1 archivo, 2 carpetas
        let listed = call("paths.list", &[Value::Str(dir_text.clone())]).unwrap();
        let ruta = Value::Str(normalize(&dir_text));
        assert_eq!(get(&listed, "ruta"), ruta);
        assert_eq!(get(&listed, "total_archivos"), Value::Number(0));
        assert_eq!(get(&listed, "total_carpetas"), Value::Number(2));
        assert_eq!(get(&listed, "total"), Value::Number(2));
        // list de sub: archivo.txt
        let sub_list = call("paths.list", &[Value::Str(format!("{}/sub", dir_text))]).unwrap();
        assert_eq!(get(&sub_list, "total_archivos"), Value::Number(1));
        assert_eq!(
            get(&sub_list, "nombres"),
            Value::List(vec![Value::Str("archivo.txt".to_string())])
        );
        assert_eq!(
            get(&sub_list, "archivos"),
            Value::List(vec![Value::Str("archivo.txt".to_string())])
        );

        // remove no recursivo de carpeta con contenido falla
        let error = call("paths.remove", &[Value::Str(dir_text.clone())]).unwrap_err();
        assert!(error.contains("no está vacía"), "error: {}", error);
        // remove recursivo
        assert_eq!(
            call(
                "paths.remove",
                &[Value::Str(dir_text.clone()), Value::Bool(true)]
            )
            .unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call("paths.exists", &[Value::Str(dir_text.clone())]).unwrap(),
            Value::Bool(false)
        );
        // borrar algo inexistente devuelve false
        assert_eq!(
            call("paths.remove", &[Value::Str(dir_text.clone())]).unwrap(),
            Value::Bool(false)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn call_valida_aridad_y_tipos() {
        let error = call("paths.normalize", &[]).unwrap_err();
        assert!(error.contains("espera 1 argumento"), "error: {}", error);
        let error = call("paths.normalize", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("espera un stringt"), "error: {}", error);
        let error = call("paths.join", &[]).unwrap_err();
        assert!(error.contains("al menos 1 argumento"), "error: {}", error);
        let error = call("paths.noexiste", &[]).unwrap_err();
        assert!(error.contains("no encontrada"), "error: {}", error);
    }

    #[test]
    fn call_calcula_las_funciones_puras() {
        let value = call("paths.normalize", &[Value::Str(r"a\b".to_string())]).unwrap();
        assert_eq!(value, Value::Str("a/b".to_string()));
        let value = call(
            "paths.join",
            &[Value::Str("a".to_string()), Value::Str("b".to_string())],
        )
        .unwrap();
        assert_eq!(value, Value::Str("a/b".to_string()));
        let value = call("paths.extension", &[Value::Str("x/y.txt".to_string())]).unwrap();
        assert_eq!(value, Value::Str("txt".to_string()));
        let value = call("paths.is_absolute", &[Value::Str("/x".to_string())]).unwrap();
        assert_eq!(value, Value::Bool(true));
    }

    #[test]
    fn call_consulta_el_disco() {
        let dir = std::env::temp_dir().join(format!(
            "tensorlang_paths_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("crear carpeta temporal");
        let file = dir.join("demo.txt");
        std::fs::write(&file, "hola").expect("escribir archivo temporal");

        let dir_text = dir.to_string_lossy().into_owned();
        let file_text = file.to_string_lossy().into_owned();
        assert_eq!(
            call("paths.exists", &[Value::Str(dir_text.clone())]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call("paths.is_dir", &[Value::Str(dir_text.clone())]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call("paths.is_file", &[Value::Str(file_text.clone())]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            call(
                "paths.exists",
                &[Value::Str(format!("{}/no_existe", dir_text))]
            )
            .unwrap(),
            Value::Bool(false)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
