//! Librería `hugging_face`: cliente de Hugging Face Hub para AFT.
//!
//! Sin dependencias HTTP externas: usa `curl` del sistema como
//! transporte (inyectable en tests). Todo es perezoso: `collect` solo
//! registra proxies y la red se toca recién al llamar una función.
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `hugging_face.whoami([token])` | Model | Usuario dueño del token (`name`, `fullname`, `email`, `type`, `is_pro`, `orgs`) |
//! | `hugging_face.user(usuario[, token])` | Model | Perfil público de un usuario |
//! | `hugging_face.datasets([consulta[, token[, limite]]])` | Model | Busca/listas datasets (`count`, `names`) |
//! | `hugging_face.dataset(repo[, token])` | Model | Metadata de un dataset (`name`, `author`, `downloads`, `likes`, `tags`, `sha`, `files`, ...) |
//! | `hugging_face.models([consulta[, token[, limite]]])` | Model | Busca/listas modelos (`count`, `names`) |
//! | `hugging_face.model(repo[, token])` | Model | Metadata de un modelo (`name`, ..., `pipeline_tag`, `library_name`, `files`, ...) |
//! | `hugging_face.spaces([consulta[, token[, limite]]])` | Model | Busca/listas Spaces (`count`, `names`) |
//! | `hugging_face.space(repo[, token])` | Model | Metadata de un Space (`name`, `author`, `downloads`, `likes`, `tags`, `sha`, `files`, ...) |
//! | `hugging_face.file(repo, archivo[, token])` | `stringt` | Descarga un archivo de texto de un dataset, modelo o Space |
//! | `hugging_face.download(repo, archivo, destino[, token])` | Model | Descarga cualquier archivo (binario incluido) a disco (`path`, `bytes`) |
//! | `hugging_face.url(repo, archivo)` | `stringt` | URL de descarga directa sin tocar la red |
//!
//! `token`: si se pasa un stringt no vacío se usa ese token; `""`
//! fuerza acceso anónimo; si se omite se buscan las variables de
//! entorno `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` y
//! `HUGGINGFACEHUB_API_TOKEN` (en ese orden).
//!
//! Alias de namespace: `hf`, `HuggingFace` y `charge`/`Charge`
//! (equivalente a `hugging_face`).

use std::process::{Command, Stdio};

use crate::libraries::notebooks::{
    extract_json_int, extract_json_string, extract_json_string_array, parse_json_string_chars,
};
use crate::value::Value;

const BASE_URL: &str = "https://huggingface.co";
const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 1000;
const TOKEN_ENV_VARS: [&str; 3] = [
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
];

const MEMBERS: &str =
    "whoami, user, datasets, dataset, models, model, spaces, space, file, download, url, charge";

type Transport<'a> = &'a dyn Fn(&str, &[(String, String)]) -> Result<String, String>;
type Downloader<'a> = &'a dyn Fn(&str, &[(String, String)], &str) -> Result<(), String>;

pub fn bindings() -> Vec<(String, Value)> {
    vec![
        (
            "hugging_face".to_string(),
            Value::Library("hugging_face".to_string()),
        ),
        ("hf".to_string(), Value::Library("hugging_face".to_string())),
        (
            "HuggingFace".to_string(),
            Value::Library("hugging_face".to_string()),
        ),
        (
            "charge".to_string(),
            Value::Library("hugging_face.charge".to_string()),
        ),
        (
            "Charge".to_string(),
            Value::Library("hugging_face.charge".to_string()),
        ),
    ]
}

fn canonical_path(path: &str) -> String {
    match path {
        "hf" | "HuggingFace" | "huggingface" => "hugging_face".to_string(),
        "charge" | "Charge" => "hugging_face.charge".to_string(),
        other => other.to_string(),
    }
}

fn member_fn(member: &str) -> Option<&'static str> {
    match member {
        "whoami" => Some("hugging_face.whoami"),
        "user" => Some("hugging_face.user"),
        "datasets" => Some("hugging_face.datasets"),
        "dataset" => Some("hugging_face.dataset"),
        "models" => Some("hugging_face.models"),
        "model" => Some("hugging_face.model"),
        "spaces" => Some("hugging_face.spaces"),
        "space" => Some("hugging_face.space"),
        "file" => Some("hugging_face.file"),
        "download" => Some("hugging_face.download"),
        "url" => Some("hugging_face.url"),
        _ => None,
    }
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let canonical = canonical_path(path);
    match canonical.as_str() {
        "hugging_face" => {
            if member == "charge" {
                return Ok(Value::Library("hugging_face.charge".to_string()));
            }
            match member_fn(member) {
                Some(id) => Ok(Value::NativeFn(id.to_string())),
                None => Err(format!(
                    "La librería '{}' no tiene '{}'. En 'hugging_face': {}",
                    path, member, MEMBERS
                )),
            }
        }
        "hugging_face.charge" => match member_fn(member) {
            Some(id) => Ok(Value::NativeFn(id.to_string())),
            None => Err(format!(
                "La librería '{}' no tiene '{}'. En '{}': {}",
                path, member, path, MEMBERS
            )),
        },
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. En 'hugging_face': {}",
            path, member, MEMBERS
        )),
    }
}

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "hugging_face.whoami" => {
            expect_arity_range("hugging_face.whoami", args, 0, 1)?;
            let token = optional_string(args, 0, "El token de hugging_face.whoami")?;
            fetch_whoami(token.as_deref(), &curl_transport)
        }
        "hugging_face.user" => {
            if args.is_empty() || args.len() > 2 {
                return Err(
                    "hugging_face.user espera (usuario[, token])".to_string()
                );
            }
            let username =
                expect_string(&args[0], "El usuario de hugging_face.user")?;
            let token = optional_string(args, 1, "El token de hugging_face.user")?;
            fetch_user(&username, token.as_deref(), &curl_transport)
        }
        "hugging_face.dataset" => {
            if args.is_empty() || args.len() > 2 {
                return Err(
                    "hugging_face.dataset espera (repo[, token])".to_string(),
                );
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.dataset")?;
            let token =
                optional_string(args, 1, "El token de hugging_face.dataset")?;
            fetch_dataset_meta(&repo, token.as_deref(), &curl_transport)
        }
        "hugging_face.model" => {
            if args.is_empty() || args.len() > 2 {
                return Err("hugging_face.model espera (repo[, token])".to_string());
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.model")?;
            let token = optional_string(args, 1, "El token de hugging_face.model")?;
            fetch_model_meta(&repo, token.as_deref(), &curl_transport)
        }
        "hugging_face.datasets" | "hugging_face.models" | "hugging_face.spaces" => {
            let (kind, name) = match id {
                "hugging_face.datasets" => ("datasets", "hugging_face.datasets"),
                "hugging_face.models" => ("models", "hugging_face.models"),
                _ => ("spaces", "hugging_face.spaces"),
            };
            if args.len() > 3 {
                return Err(format!(
                    "{} espera ([consulta[, token[, limite]]])",
                    name
                ));
            }
            let query = match args.first() {
                Some(value) => expect_string(
                    value,
                    &format!("La consulta de {}", name),
                )?,
                None => String::new(),
            };
            let token = optional_string(args, 1, &format!("El token de {}", name))?;
            let limit = match args.get(2) {
                Some(value) => expect_limit(value, name)?,
                None => DEFAULT_LIMIT,
            };
            fetch_listing(kind, &query, token.as_deref(), limit, &curl_transport)
        }
        "hugging_face.space" => {
            if args.is_empty() || args.len() > 2 {
                return Err("hugging_face.space espera (repo[, token])".to_string());
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.space")?;
            let token = optional_string(args, 1, "El token de hugging_face.space")?;
            fetch_repo_meta("spaces", &repo, token.as_deref(), &curl_transport)
        }
        "hugging_face.file" => {
            if args.len() < 2 || args.len() > 3 {
                return Err(
                    "hugging_face.file espera (repo, archivo[, token])".to_string(),
                );
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.file")?;
            let filename =
                expect_string(&args[1], "El archivo de hugging_face.file")?;
            let token = optional_string(args, 2, "El token de hugging_face.file")?;
            fetch_file(&repo, &filename, token.as_deref(), &curl_transport)
        }
        "hugging_face.download" => {
            if args.len() < 3 || args.len() > 4 {
                return Err(
                    "hugging_face.download espera (repo, archivo, destino[, token])"
                        .to_string(),
                );
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.download")?;
            let filename =
                expect_string(&args[1], "El archivo de hugging_face.download")?;
            let destination =
                expect_string(&args[2], "El destino de hugging_face.download")?;
            let token =
                optional_string(args, 3, "El token de hugging_face.download")?;
            download_file(
                &repo,
                &filename,
                &destination,
                token.as_deref(),
                &curl_download,
            )
        }
        "hugging_face.url" => {
            if args.len() != 2 {
                return Err(format!(
                    "hugging_face.url espera (repo, archivo), pero recibió {} argumento(s)",
                    args.len()
                ));
            }
            let repo = expect_string(&args[0], "El repo de hugging_face.url")?;
            let filename = expect_string(&args[1], "El archivo de hugging_face.url")?;
            direct_url(&repo, &filename).map(Value::Str)
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: hugging_face.whoami, hugging_face.user, hugging_face.datasets, hugging_face.dataset, hugging_face.models, hugging_face.model, hugging_face.spaces, hugging_face.space, hugging_face.file, hugging_face.download, hugging_face.url",
            id
        )),
    }
}

/// URL directa de un archivo sin tocar la red: normaliza el repo (acepta
/// URL o `@usuario/repo`) y codifica el nombre del archivo.
fn direct_url(repo: &str, filename: &str) -> Result<String, String> {
    let repo = normalize_repo(repo);
    let filename = filename.trim().trim_start_matches('/');
    if repo.is_empty() || filename.is_empty() {
        return Err("hugging_face.url: repo y archivo no pueden estar vacíos".to_string());
    }
    Ok(resolve_url(&repo, filename))
}

fn expect_string(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser un stringt, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn optional_string(args: &[Value], index: usize, what: &str) -> Result<Option<String>, String> {
    match args.get(index) {
        Some(value) => Ok(Some(expect_string(value, what)?)),
        None => Ok(None),
    }
}

fn expect_arity_range(name: &str, args: &[Value], min: usize, max: usize) -> Result<(), String> {
    if args.len() < min || args.len() > max {
        let expected = if min == max {
            format!("{}", min)
        } else {
            format!("entre {} y {}", min, max)
        };
        return Err(format!(
            "{} espera {} argumento(s), pero recibió {}",
            name,
            expected,
            args.len()
        ));
    }
    Ok(())
}

fn expect_int(value: &Value, what: &str) -> Result<i64, String> {
    match value {
        Value::Number(number) => Ok(*number),
        Value::Decimal(number)
            if number.is_finite()
                && number.fract() == 0.0
                && *number >= i64::MIN as f64
                && *number <= i64::MAX as f64 =>
        {
            Ok(*number as i64)
        }
        other => Err(format!(
            "{} debe ser un número entero (number), pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn expect_limit(value: &Value, name: &str) -> Result<usize, String> {
    let limit = expect_int(value, &format!("El límite de {}", name))?;
    if limit < 1 || limit > MAX_LIMIT as i64 {
        return Err(format!(
            "{} espera un límite entre 1 y {}, pero recibió {}",
            name, MAX_LIMIT, limit
        ));
    }
    Ok(limit as usize)
}

/// Normaliza un repo o URL de Hugging Face a `usuario/nombre`.
fn normalize_repo(repo: &str) -> String {
    let mut text = repo.trim().to_string();
    if let Some(rest) = text.strip_prefix('@') {
        text = rest.to_string();
    }
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
    ] {
        if let Some(rest) = text.strip_prefix(prefix) {
            text = rest.to_string();
            break;
        }
    }
    if let Some(idx) = text.find(['?', '#']) {
        text.truncate(idx);
    }
    if let Some(idx) = text.find("/tree/") {
        text.truncate(idx);
    }
    if let Some(idx) = text.find("/blob/") {
        text.truncate(idx);
    }
    if let Some(idx) = text.find("/resolve/") {
        text.truncate(idx);
    }
    if let Some(rest) = text.strip_prefix("datasets/") {
        text = rest.to_string();
    }
    text.trim_matches('/').to_string()
}

/// Normaliza un nombre o URL de usuario de Hugging Face.
fn normalize_username(username: &str) -> String {
    let mut text = username.trim().to_string();
    if let Some(rest) = text.strip_prefix('@') {
        text = rest.to_string();
    }
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
    ] {
        if let Some(rest) = text.strip_prefix(prefix) {
            text = rest.to_string();
            break;
        }
    }
    if let Some(idx) = text.find(['?', '#']) {
        text.truncate(idx);
    }
    if let Some(rest) = text.strip_prefix("users/") {
        text = rest.to_string();
    }
    if let Some(idx) = text.find('/') {
        text.truncate(idx);
    }
    text.trim_matches('/').trim_start_matches('@').to_string()
}

/// Token efectivo: si se pasó un valor explícito manda ese (`""` =
/// anónimo); si se omitió (`None`), se busca en las variables de
/// entorno de Hugging Face.
fn resolve_token(explicit: Option<&str>) -> Option<String> {
    resolve_token_with(explicit, |key| std::env::var(key).ok())
}

fn resolve_token_with(
    explicit: Option<&str>,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    if let Some(token) = explicit {
        let token = token.trim();
        return if token.is_empty() {
            None
        } else {
            Some(token.to_string())
        };
    }
    for key in TOKEN_ENV_VARS {
        if let Some(value) = env_lookup(key) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn auth_headers(token: Option<&str>) -> Vec<(String, String)> {
    match token {
        Some(token) if !token.trim().is_empty() => vec![(
            "Authorization".to_string(),
            format!("Bearer {}", token.trim()),
        )],
        _ => Vec::new(),
    }
}

fn curl_transport(url: &str, headers: &[(String, String)]) -> Result<String, String> {
    let mut command = Command::new("curl");
    command.arg("-sS").arg("-L");
    for (name, value) in headers {
        command.arg("-H").arg(format!("{}: {}", name, value));
    }
    command
        .arg("--")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = command.output().map_err(|e| {
        format!(
            "No se pudo ejecutar curl para hablar con Hugging Face: {}",
            e
        )
    })?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "Error de red con Hugging Face (curl {}): {}",
            output.status,
            detail.chars().take(300).collect::<String>()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn curl_download(url: &str, headers: &[(String, String)], destination: &str) -> Result<(), String> {
    let mut command = Command::new("curl");
    command.arg("-sS").arg("-L").arg("-f");
    for (name, value) in headers {
        command.arg("-H").arg(format!("{}: {}", name, value));
    }
    command
        .arg("-o")
        .arg(destination)
        .arg("--")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = command.output().map_err(|e| {
        format!(
            "No se pudo ejecutar curl para descargar de Hugging Face: {}",
            e
        )
    })?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!(
            "Error de red al descargar de Hugging Face (curl {}): {}",
            output.status,
            detail.chars().take(300).collect::<String>()
        ));
    }
    Ok(())
}

fn check_api_error(body: &str) -> Result<(), String> {
    if let Some(message) = extract_json_string(body, "error") {
        if !message.is_empty() {
            return Err(format!("Hugging Face devolvió un error: {}", message));
        }
    }
    Ok(())
}

/// `true` si el cuerpo es exactamente un objeto JSON `{"error": "..."}`
/// (el formato de error de la API de Hugging Face), sin otras claves.
fn is_pure_error_object(body: &str) -> bool {
    let chars: Vec<char> = body.trim().chars().collect();
    if chars.first() != Some(&'{') {
        return false;
    }
    let skip_ws = |pos: &mut usize| {
        while *pos < chars.len() && chars[*pos].is_whitespace() {
            *pos += 1;
        }
    };
    let mut pos = 1usize;
    skip_ws(&mut pos);
    let Some((key, used)) = parse_json_string_chars(&chars[pos..]) else {
        return false;
    };
    if key != "error" {
        return false;
    }
    pos += used;
    skip_ws(&mut pos);
    if chars.get(pos) != Some(&':') {
        return false;
    }
    pos += 1;
    skip_ws(&mut pos);
    let Some((_, used)) = parse_json_string_chars(&chars[pos..]) else {
        return false;
    };
    pos += used;
    skip_ws(&mut pos);
    chars.get(pos) == Some(&'}') && pos + 1 == chars.len()
}

fn find_value_start<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let pattern = format!("\"{}\"", key);
    let mut search = text;
    while let Some(idx) = search.find(&pattern) {
        let rest = search[idx + pattern.len()..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search = &search[idx + pattern.len()..];
    }
    None
}

fn extract_json_bool(text: &str, key: &str) -> Option<bool> {
    let rest = find_value_start(text, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_all_string_values(text: &str, key: &str) -> Vec<String> {
    let pattern = format!("\"{}\"", key);
    let mut values = Vec::new();
    let mut search = text;
    while let Some(idx) = search.find(&pattern) {
        let rest = search[idx + pattern.len()..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let after_colon = after_colon.trim_start();
            let chars: Vec<char> = after_colon.chars().collect();
            if let Some((value, _)) = parse_json_string_chars(&chars) {
                values.push(value);
            }
        }
        search = &search[idx + pattern.len()..];
    }
    values
}

/// Toma el arreglo JSON que empieza en `text` (si lo hay), respetando
/// strings y escapes para los corchetes internos.
fn take_json_array(text: &str) -> Option<&str> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with('[') {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in bytes.iter().enumerate() {
        let byte = *byte;
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&trimmed[..=index]);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_org_names(body: &str) -> Vec<String> {
    let Some(rest) = find_value_start(body, "orgs") else {
        return Vec::new();
    };
    let Some(region) = take_json_array(rest) else {
        return Vec::new();
    };
    extract_all_string_values(region, "name")
}

fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        let ch = byte as char;
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~') {
            out.push(ch);
        } else {
            out.push_str(&format!("%{:02X}", byte));
        }
    }
    out
}

fn encode_repo(repo: &str) -> String {
    repo.split('/')
        .map(percent_encode)
        .collect::<Vec<_>>()
        .join("/")
}

fn resolve_url(repo: &str, filename: &str) -> String {
    let filename = filename.trim().trim_start_matches('/');
    let encoded_file = filename
        .split('/')
        .filter(|segment| !segment.is_empty())
        .map(percent_encode)
        .collect::<Vec<_>>()
        .join("/");
    format!(
        "{}/{}/resolve/main/{}",
        BASE_URL,
        encode_repo(repo),
        encoded_file
    )
}

fn user_model(body: &str, name: &str) -> Value {
    let fullname = extract_json_string(body, "fullname").unwrap_or_default();
    let email = extract_json_string(body, "email").unwrap_or_default();
    let kind = extract_json_string(body, "type").unwrap_or_default();
    let is_pro = extract_json_bool(body, "isPro")
        .or_else(|| extract_json_bool(body, "is_pro"))
        .unwrap_or(false);
    let orgs = extract_org_names(body).join(",");
    Value::Model(vec![
        ("name".to_string(), Value::Str(name.to_string())),
        ("fullname".to_string(), Value::Str(fullname)),
        ("email".to_string(), Value::Str(email)),
        ("type".to_string(), Value::Str(kind)),
        ("is_pro".to_string(), Value::Bool(is_pro)),
        ("orgs".to_string(), Value::Str(orgs)),
    ])
}

fn fetch_whoami(token: Option<&str>, transport: Transport) -> Result<Value, String> {
    let token = resolve_token(token).ok_or_else(|| {
        "hugging_face.whoami requiere un token: pasalo como argumento o definí HF_TOKEN".to_string()
    })?;
    let url = format!("{}/api/whoami-v2", BASE_URL);
    let body = transport(&url, &auth_headers(Some(&token)))?;
    check_api_error(&body)?;
    let name = extract_json_string(&body, "name").unwrap_or_default();
    if name.is_empty() {
        return Err(
            "Hugging Face no devolvió el usuario (respuesta inesperada de whoami)".to_string(),
        );
    }
    Ok(user_model(&body, &name))
}

fn fetch_user(username: &str, token: Option<&str>, transport: Transport) -> Result<Value, String> {
    let username = normalize_username(username);
    if username.is_empty() {
        return Err("hugging_face.user: el usuario no puede estar vacío".to_string());
    }
    let url = format!(
        "{}/api/users/{}/overview",
        BASE_URL,
        percent_encode(&username)
    );
    let token = resolve_token(token);
    let body = transport(&url, &auth_headers(token.as_deref()))?;
    check_api_error(&body)?;
    Ok(user_model(&body, &username))
}

fn fetch_repo_meta(
    kind: &str,
    repo: &str,
    token: Option<&str>,
    transport: Transport,
) -> Result<Value, String> {
    let repo = normalize_repo(repo);
    if repo.is_empty() {
        return Err(format!(
            "hugging_face.{}: el repo está vacío",
            kind_singular(kind)
        ));
    }
    let url = format!("{}/api/{}/{}", BASE_URL, kind, encode_repo(&repo));
    let token = resolve_token(token);
    let body = transport(&url, &auth_headers(token.as_deref()))?;
    check_api_error(&body)?;

    let id = extract_json_string(&body, "id").unwrap_or_else(|| repo.clone());
    let author = extract_json_string(&body, "author").unwrap_or_default();
    let sha = extract_json_string(&body, "sha").unwrap_or_default();
    let downloads = extract_json_int(&body, "downloads").unwrap_or(0);
    let likes = extract_json_int(&body, "likes").unwrap_or(0);
    let tags = extract_json_string_array(&body, "tags")
        .unwrap_or_default()
        .join(", ");
    let files = extract_all_string_values(&body, "rfilename").join("\n");
    let pipeline_tag = extract_json_string(&body, "pipeline_tag").unwrap_or_default();
    let library_name = extract_json_string(&body, "library_name").unwrap_or_default();

    Ok(Value::Model(vec![
        ("name".to_string(), Value::Str(id)),
        ("author".to_string(), Value::Str(author)),
        ("downloads".to_string(), Value::Number(downloads)),
        ("likes".to_string(), Value::Number(likes)),
        ("tags".to_string(), Value::Str(tags)),
        ("sha".to_string(), Value::Str(sha)),
        ("pipeline_tag".to_string(), Value::Str(pipeline_tag)),
        ("library_name".to_string(), Value::Str(library_name)),
        ("files".to_string(), Value::Str(files)),
    ]))
}

fn kind_singular(kind: &str) -> &'static str {
    if kind == "datasets" {
        "dataset"
    } else if kind == "spaces" {
        "space"
    } else {
        "model"
    }
}

fn fetch_dataset_meta(
    repo: &str,
    token: Option<&str>,
    transport: Transport,
) -> Result<Value, String> {
    fetch_repo_meta("datasets", repo, token, transport)
}

fn fetch_model_meta(
    repo: &str,
    token: Option<&str>,
    transport: Transport,
) -> Result<Value, String> {
    fetch_repo_meta("models", repo, token, transport)
}

fn fetch_listing(
    kind: &str,
    query: &str,
    token: Option<&str>,
    limit: usize,
    transport: Transport,
) -> Result<Value, String> {
    let mut url = format!("{}/api/{}?limit={}", BASE_URL, kind, limit);
    let query = query.trim();
    if !query.is_empty() {
        url.push_str("&search=");
        url.push_str(&percent_encode(query));
    }
    let token = resolve_token(token);
    let body = transport(&url, &auth_headers(token.as_deref()))?;
    check_api_error(&body)?;

    let mut names: Vec<String> = Vec::new();
    for name in extract_all_string_values(&body, "id") {
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    let count = names.len() as i64;
    Ok(Value::Model(vec![
        ("count".to_string(), Value::Number(count)),
        ("names".to_string(), Value::Str(names.join("\n"))),
    ]))
}

fn fetch_file(
    repo: &str,
    filename: &str,
    token: Option<&str>,
    transport: Transport,
) -> Result<Value, String> {
    let repo = normalize_repo(repo);
    let filename = filename.trim().trim_start_matches('/');
    if repo.is_empty() || filename.is_empty() {
        return Err("hugging_face.file: repo y archivo no pueden estar vacíos".to_string());
    }
    let url = resolve_url(&repo, filename);
    let token = resolve_token(token);
    let body = transport(&url, &auth_headers(token.as_deref()))?;
    // Un error de la API viene como `{"error": "..."}` chico. Un archivo
    // JSON con campo "error" y otras claves se trata como contenido.
    let trimmed = body.trim();
    if trimmed.starts_with('{') && is_pure_error_object(trimmed) {
        check_api_error(&body)?;
    }
    Ok(Value::Str(body))
}

fn download_file(
    repo: &str,
    filename: &str,
    destination: &str,
    token: Option<&str>,
    downloader: Downloader,
) -> Result<Value, String> {
    let repo = normalize_repo(repo);
    let filename = filename.trim().trim_start_matches('/');
    let destination = destination.trim();
    if repo.is_empty() || filename.is_empty() || destination.is_empty() {
        return Err(
            "hugging_face.download: repo, archivo y destino no pueden estar vacíos".to_string(),
        );
    }
    let url = resolve_url(&repo, filename);
    let token = resolve_token(token);
    downloader(&url, &auth_headers(token.as_deref()), destination)?;
    let bytes = std::fs::metadata(destination)
        .map(|metadata| metadata.len() as i64)
        .unwrap_or(0);
    Ok(Value::Model(vec![
        ("path".to_string(), Value::Str(destination.to_string())),
        ("bytes".to_string(), Value::Number(bytes)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_meta(_url: &str, _headers: &[(String, String)]) -> Result<String, String> {
        Ok(r#"{"id":"imdb","author":"stanfordnlp","downloads":123,"likes":45,"tags":["a","b"],"sha":"abc","siblings":[{"rfilename":"data/train.csv"},{"rfilename":"README.md"}]}"#.to_string())
    }

    fn model_get<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
        if let Value::Model(fields) = value {
            fields.iter().find(|(k, _)| k == name).map(|(_, v)| v)
        } else {
            None
        }
    }

    #[test]
    fn dataset_meta_con_transporte_falso() {
        let value = fetch_dataset_meta("imdb", Some(""), &fake_meta).expect("metadata");
        assert_eq!(
            model_get(&value, "name"),
            Some(&Value::Str("imdb".to_string()))
        );
        assert_eq!(
            model_get(&value, "author"),
            Some(&Value::Str("stanfordnlp".to_string()))
        );
        assert_eq!(model_get(&value, "downloads"), Some(&Value::Number(123)));
        assert_eq!(model_get(&value, "likes"), Some(&Value::Number(45)));
        assert_eq!(
            model_get(&value, "files"),
            Some(&Value::Str("data/train.csv\nREADME.md".to_string()))
        );
    }

    #[test]
    fn dataset_meta_error_de_api() {
        fn fake_error(_url: &str, _h: &[(String, String)]) -> Result<String, String> {
            Ok(r#"{"error":"not found"}"#.to_string())
        }
        let err =
            fetch_dataset_meta("no-existe-xyz", Some(""), &fake_error).expect_err("debe fallar");
        assert!(err.contains("not found"), "err: {}", err);
    }

    #[test]
    fn file_descarga_texto_con_transporte_falso() {
        fn fake_file(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert!(url.contains("/resolve/main/"), "url: {}", url);
            assert!(headers.is_empty());
            Ok("a,b\n1,2\n".to_string())
        }
        let value = fetch_file("imdb", "data/train.csv", Some(""), &fake_file).expect("archivo");
        assert_eq!(value, Value::Str("a,b\n1,2\n".to_string()));
    }

    #[test]
    fn file_json_con_error_como_contenido_no_se_confunde() {
        fn fake_content(_url: &str, _h: &[(String, String)]) -> Result<String, String> {
            Ok(r#"{"error": "campo de datos", "id": 7}"#.to_string())
        }
        let value = fetch_file("org/repo", "config.json", Some(""), &fake_content)
            .expect("el JSON con más claves es contenido");
        assert_eq!(
            value,
            Value::Str(r#"{"error": "campo de datos", "id": 7}"#.to_string())
        );

        fn fake_error(_url: &str, _h: &[(String, String)]) -> Result<String, String> {
            Ok(r#"{"error":"Repository not found"}"#.to_string())
        }
        let error = fetch_file("no/existe", "config.json", Some(""), &fake_error)
            .expect_err("error puro de la API debe fallar");
        assert!(error.contains("Repository not found"), "error: {}", error);
    }

    #[test]
    fn file_envia_bearer_y_codifica_archivo() {
        fn fake_file(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert!(
                url.ends_with("/resolve/main/carpeta/mi%20archivo%20%231.txt"),
                "url: {}",
                url
            );
            assert_eq!(
                headers,
                &[("Authorization".to_string(), "Bearer hf_abc".to_string())]
            );
            Ok("contenido".to_string())
        }
        let value = fetch_file(
            "org/repo",
            "carpeta/mi archivo #1.txt",
            Some(" hf_abc "),
            &fake_file,
        )
        .expect("archivo");
        assert_eq!(value, Value::Str("contenido".to_string()));
    }

    #[test]
    fn normalize_repo_acepta_url() {
        assert_eq!(
            normalize_repo("https://huggingface.co/imdb/tree/main"),
            "imdb"
        );
        assert_eq!(normalize_repo("  stanfordnlp/imdb/ "), "stanfordnlp/imdb");
        assert_eq!(
            normalize_repo("https://huggingface.co/datasets/stanfordnlp/imdb"),
            "stanfordnlp/imdb"
        );
        assert_eq!(
            normalize_repo("https://hf.co/gpt2/blob/main/config.json"),
            "gpt2"
        );
    }

    #[test]
    fn token_explicito_y_por_entorno() {
        // Explícito manda sobre el entorno; "" explícito = anónimo.
        assert_eq!(
            resolve_token_with(Some(" hf_1 "), |_| Some("hf_env".to_string())),
            Some("hf_1".to_string())
        );
        assert_eq!(
            resolve_token_with(Some(""), |_| Some("hf_env".to_string())),
            None
        );
        assert_eq!(
            resolve_token_with(None, |key| {
                if key == "HF_TOKEN" {
                    Some(" hf_env ".to_string())
                } else {
                    None
                }
            }),
            Some("hf_env".to_string())
        );
        assert_eq!(
            resolve_token_with(None, |key| {
                if key == "HUGGING_FACE_HUB_TOKEN" {
                    Some("hf_backup".to_string())
                } else {
                    None
                }
            }),
            Some("hf_backup".to_string())
        );
        assert_eq!(
            resolve_token_with(None, |key| {
                if key == "HF_TOKEN" {
                    Some("   ".to_string())
                } else {
                    None
                }
            }),
            None
        );
    }

    #[test]
    fn whoami_con_transporte_falso() {
        fn fake_whoami(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert_eq!(url, "https://huggingface.co/api/whoami-v2");
            assert_eq!(
                headers,
                &[("Authorization".to_string(), "Bearer hf_secreto".to_string())]
            );
            Ok(r#"{"type":"user","name":"ana","fullname":"Ana Perez","email":"ana@example.com","isPro":true,"orgs":[{"name":"org1","type":"org"},{"name":"org2"}]}"#.to_string())
        }
        let value = fetch_whoami(Some("hf_secreto"), &fake_whoami).expect("whoami");
        assert_eq!(
            model_get(&value, "name"),
            Some(&Value::Str("ana".to_string()))
        );
        assert_eq!(
            model_get(&value, "fullname"),
            Some(&Value::Str("Ana Perez".to_string()))
        );
        assert_eq!(
            model_get(&value, "email"),
            Some(&Value::Str("ana@example.com".to_string()))
        );
        assert_eq!(
            model_get(&value, "type"),
            Some(&Value::Str("user".to_string()))
        );
        assert_eq!(model_get(&value, "is_pro"), Some(&Value::Bool(true)));
        assert_eq!(
            model_get(&value, "orgs"),
            Some(&Value::Str("org1,org2".to_string()))
        );
    }

    #[test]
    fn whoami_sin_token_es_error() {
        fn no_llamar(_url: &str, _h: &[(String, String)]) -> Result<String, String> {
            panic!("no debería llamar al transporte sin token");
        }
        let error = fetch_whoami(Some(""), &no_llamar).expect_err("sin token");
        assert!(error.contains("requiere un token"), "error: {}", error);
    }

    #[test]
    fn datasets_listado_con_transporte_falso() {
        fn fake_list(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert_eq!(
                url,
                "https://huggingface.co/api/datasets?limit=2&search=imdb"
            );
            assert!(headers.is_empty());
            Ok(r#"[{"id":"imdb","downloads":10},{"id":"stanfordnlp/imdb","downloads":5},{"id":"imdb"}]"#.to_string())
        }
        let value = fetch_listing("datasets", "imdb", Some(""), 2, &fake_list).expect("listado");
        assert_eq!(model_get(&value, "count"), Some(&Value::Number(2)));
        assert_eq!(
            model_get(&value, "names"),
            Some(&Value::Str("imdb\nstanfordnlp/imdb".to_string()))
        );
    }

    #[test]
    fn models_listado_con_transporte_falso() {
        fn fake_list(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert_eq!(url, "https://huggingface.co/api/models?limit=5&search=gpt2");
            assert_eq!(
                headers,
                &[("Authorization".to_string(), "Bearer hf_tok".to_string())]
            );
            Ok(r#"[{"id":"gpt2"},{"id":"org/gpt2-large"}]"#.to_string())
        }
        let value =
            fetch_listing("models", "gpt2", Some("hf_tok"), 5, &fake_list).expect("listado");
        assert_eq!(model_get(&value, "count"), Some(&Value::Number(2)));
        assert_eq!(
            model_get(&value, "names"),
            Some(&Value::Str("gpt2\norg/gpt2-large".to_string()))
        );
    }

    #[test]
    fn error_de_listado_se_propaga() {
        fn fake_error(_url: &str, _h: &[(String, String)]) -> Result<String, String> {
            Ok(r#"{"error":"invalid token"}"#.to_string())
        }
        let error =
            fetch_listing("models", "", Some("malo"), 5, &fake_error).expect_err("debe fallar");
        assert!(error.contains("invalid token"), "error: {}", error);
    }

    #[test]
    fn model_meta_con_transporte_falso() {
        fn fake_model(url: &str, _h: &[(String, String)]) -> Result<String, String> {
            assert_eq!(url, "https://huggingface.co/api/models/gpt2");
            Ok(r#"{"id":"gpt2","author":"openai-community","downloads":1000,"likes":50,"tags":["nlp"],"sha":"def","pipeline_tag":"text-generation","library_name":"transformers","siblings":[{"rfilename":"config.json"},{"rfilename":"pytorch_model.bin"}]}"#.to_string())
        }
        let value = fetch_model_meta("gpt2", Some(""), &fake_model).expect("modelo");
        assert_eq!(
            model_get(&value, "name"),
            Some(&Value::Str("gpt2".to_string()))
        );
        assert_eq!(
            model_get(&value, "pipeline_tag"),
            Some(&Value::Str("text-generation".to_string()))
        );
        assert_eq!(
            model_get(&value, "library_name"),
            Some(&Value::Str("transformers".to_string()))
        );
        assert_eq!(
            model_get(&value, "files"),
            Some(&Value::Str("config.json\npytorch_model.bin".to_string()))
        );
    }

    #[test]
    fn user_con_transporte_falso() {
        fn fake_user(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            assert_eq!(url, "https://huggingface.co/api/users/ana/overview");
            assert!(headers.is_empty());
            Ok(
                r#"{"fullname":"Ana Perez","type":"user","isPro":false,"orgs":[{"name":"org1"}]}"#
                    .to_string(),
            )
        }
        let value =
            fetch_user("https://huggingface.co/ana/models", Some(""), &fake_user).expect("usuario");
        assert_eq!(
            model_get(&value, "name"),
            Some(&Value::Str("ana".to_string()))
        );
        assert_eq!(
            model_get(&value, "fullname"),
            Some(&Value::Str("Ana Perez".to_string()))
        );
        assert_eq!(model_get(&value, "is_pro"), Some(&Value::Bool(false)));
        assert_eq!(
            model_get(&value, "orgs"),
            Some(&Value::Str("org1".to_string()))
        );
        let error = fetch_user("", Some(""), &fake_user).expect_err("usuario vacío");
        assert!(error.contains("no puede estar vacío"), "error: {}", error);
    }

    #[test]
    fn download_con_transporte_falso() {
        fn fake_download(
            url: &str,
            headers: &[(String, String)],
            destination: &str,
        ) -> Result<(), String> {
            assert_eq!(url, "https://huggingface.co/gpt2/resolve/main/config.json");
            assert_eq!(
                headers,
                &[("Authorization".to_string(), "Bearer hf_tok".to_string())]
            );
            assert_eq!(destination, "salida/config.json");
            Ok(())
        }
        let value = download_file(
            "https://huggingface.co/gpt2",
            "config.json",
            "salida/config.json",
            Some("hf_tok"),
            &fake_download,
        )
        .expect("descarga");
        assert_eq!(
            model_get(&value, "path"),
            Some(&Value::Str("salida/config.json".to_string()))
        );
        let error = download_file("gpt2", "config.json", "", Some(""), &fake_download)
            .expect_err("destino vacío");
        assert!(error.contains("no pueden estar vacíos"), "error: {}", error);
    }

    #[test]
    fn resolve_member_nuevos_y_aliases() {
        let cases = [
            ("hugging_face", "whoami", "hugging_face.whoami"),
            ("hf", "user", "hugging_face.user"),
            ("HuggingFace", "datasets", "hugging_face.datasets"),
            ("hugging_face", "dataset", "hugging_face.dataset"),
            ("charge", "models", "hugging_face.models"),
            ("Charge", "model", "hugging_face.model"),
            ("hugging_face", "file", "hugging_face.file"),
            ("hf", "download", "hugging_face.download"),
            ("hugging_face", "spaces", "hugging_face.spaces"),
            ("hf", "space", "hugging_face.space"),
            ("hugging_face", "url", "hugging_face.url"),
        ];
        for (path, member, expected) in cases {
            match resolve_member(path, member).unwrap() {
                Value::NativeFn(id) => assert_eq!(id, expected),
                other => panic!("se esperaba NativeFn, se obtuvo {:?}", other),
            }
        }
        assert_eq!(
            resolve_member("hf", "charge").unwrap(),
            Value::Library("hugging_face.charge".to_string())
        );
        let error = resolve_member("hugging_face", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "error: {}", error);
    }

    #[test]
    fn spaces_listado_y_metadata_con_transporte_falso() {
        fn fake_spaces(url: &str, headers: &[(String, String)]) -> Result<String, String> {
            if url.contains("?") {
                assert_eq!(url, "https://huggingface.co/api/spaces?limit=3&search=demo");
                assert!(headers.is_empty());
                Ok(r#"[{"id":"org/demo-space"},{"id":"otro/demo"}]"#.to_string())
            } else {
                assert_eq!(url, "https://huggingface.co/api/spaces/org/demo-space");
                assert_eq!(
                    headers,
                    &[("Authorization".to_string(), "Bearer hf_sp".to_string())]
                );
                Ok(r#"{"id":"org/demo-space","author":"org","downloads":7,"likes":3,"tags":["gradio"],"sha":"s1","pipeline_tag":"other","library_name":"gradio","siblings":[{"rfilename":"app.py"},{"rfilename":"README.md"}]}"#.to_string())
            }
        }
        let listed =
            fetch_listing("spaces", "demo", Some(""), 3, &fake_spaces).expect("listado de spaces");
        assert_eq!(model_get(&listed, "count"), Some(&Value::Number(2)));
        assert_eq!(
            model_get(&listed, "names"),
            Some(&Value::Str("org/demo-space\notro/demo".to_string()))
        );
        let space = fetch_repo_meta("spaces", "org/demo-space", Some("hf_sp"), &fake_spaces)
            .expect("metadata de space");
        assert_eq!(
            model_get(&space, "name"),
            Some(&Value::Str("org/demo-space".to_string()))
        );
        assert_eq!(
            model_get(&space, "pipeline_tag"),
            Some(&Value::Str("other".to_string()))
        );
        assert_eq!(
            model_get(&space, "files"),
            Some(&Value::Str("app.py\nREADME.md".to_string()))
        );
    }

    #[test]
    fn url_pura_normaliza_repo_y_archivo() {
        assert_eq!(
            direct_url("gpt2", "config.json").unwrap(),
            "https://huggingface.co/gpt2/resolve/main/config.json"
        );
        assert_eq!(
            direct_url(
                "https://huggingface.co/org/repo/tree/main",
                "/carpeta/mi archivo.txt"
            )
            .unwrap(),
            "https://huggingface.co/org/repo/resolve/main/carpeta/mi%20archivo.txt"
        );
        let error = direct_url("", "x").unwrap_err();
        assert!(error.contains("no pueden estar vacíos"), "error: {}", error);
        let error = direct_url("gpt2", "").unwrap_err();
        assert!(error.contains("no pueden estar vacíos"), "error: {}", error);
        let value = call(
            "hugging_face.url",
            &[
                Value::Str("https://hf.co/gpt2".to_string()),
                Value::Str("README.md".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(
            value,
            Value::Str("https://huggingface.co/gpt2/resolve/main/README.md".to_string())
        );
        let error = call("hugging_face.url", &[Value::Str("gpt2".to_string())]).unwrap_err();
        assert!(error.contains("espera (repo, archivo)"), "error: {}", error);
    }

    #[test]
    fn call_valida_argumentos_sin_red() {
        let error = call("hugging_face.whoami", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("debe ser un stringt"), "error: {}", error);
        let error = call("hugging_face.model", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("debe ser un stringt"), "error: {}", error);
        let error = call(
            "hugging_face.datasets",
            &[
                Value::Str("".to_string()),
                Value::Str("".to_string()),
                Value::Number(0),
            ],
        )
        .unwrap_err();
        assert!(error.contains("límite entre 1 y 1000"), "error: {}", error);
        let error = call(
            "hugging_face.models",
            &[
                Value::Str("".to_string()),
                Value::Str("".to_string()),
                Value::Number(1001),
            ],
        )
        .unwrap_err();
        assert!(error.contains("límite entre 1 y 1000"), "error: {}", error);
        let error = call("hugging_face.download", &[Value::Str("gpt2".to_string())]).unwrap_err();
        assert!(error.contains("download espera"), "error: {}", error);
        let error = call("hugging_face.noexiste", &[]).unwrap_err();
        assert!(error.contains("no encontrada"), "error: {}", error);
    }

    #[test]
    fn percent_encode_escapa_reservados() {
        assert_eq!(percent_encode("hola mundo"), "hola%20mundo");
        assert_eq!(percent_encode("a/b?c#d&e=f"), "a%2Fb%3Fc%23d%26e%3Df");
        assert_eq!(percent_encode("a_b-c.d~"), "a_b-c.d~");
        assert_eq!(percent_encode("ñ"), "%C3%B1");
    }
}
