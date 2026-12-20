//! Librería `tokenizer`: alias de compatibilidad de la librería `bpe`.
//!
//! Toda la implementación (registro global, entrenamiento y métodos)
//! vive en [`crate::libraries::bpe`]. Este módulo conserva la API
//! histórica para que `collect tokenizer`, `tokenizer.bpe()`,
//! `tokenizer.load(...)` y la forma corta `bpe()` sigan funcionando
//! exactamente igual que antes.

use super::bpe;
use crate::value::Value;

const MEMBERS: &str = "bpe, load, train, train_file";

/// Bindings que registra `collect tokenizer`.
/// Importar es solo proxies: no se crea ningún tokenizer acá.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        (
            "tokenizer".to_string(),
            Value::Library("tokenizer".to_string()),
        ),
        (
            "bpe".to_string(),
            Value::NativeFn("tokenizer.bpe".to_string()),
        ),
    ]
}

/// Resuelve un miembro de la librería `tokenizer` (perezoso: no crea
/// ni carga nada, solo valida contra los miembros conocidos).
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("tokenizer", "bpe") | ("tokenizer", "new") => {
            Ok(Value::NativeFn("tokenizer.bpe".to_string()))
        }
        ("tokenizer", "load") => Ok(Value::NativeFn("tokenizer.load".to_string())),
        ("tokenizer", "train") => Ok(Value::NativeFn("tokenizer.train".to_string())),
        ("tokenizer", "train_file") => Ok(Value::NativeFn("tokenizer.train_file".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
            path, member, path, MEMBERS
        )),
    }
}

/// Ejecuta una función nativa de esta librería delegando en `bpe`.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "tokenizer.bpe" | "tokenizer.load" | "tokenizer.train" | "tokenizer.train_file" => {
            bpe::call(id, args)
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: tokenizer.bpe, tokenizer.load, tokenizer.train, tokenizer.train_file",
            id
        )),
    }
}

/// Ejecuta un método sobre un tokenizer ya registrado. Es el mismo
/// registro y los mismos métodos que la librería `bpe`.
pub fn tokenizer_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    bpe::method(id, name, args)
}
