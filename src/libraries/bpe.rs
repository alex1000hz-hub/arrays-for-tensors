//! Librería `bpe`: tokenizer byte-pair encoding (BPE) de AFT.
//!
//! `collect bpe` registra proxies livianos; ningún tokenizer se crea
//! hasta llamar a `bpe.new()`, `bpe.load(ruta)` o `bpe.train(texto, n)`.
//! Los tokenizers creados viven en un registro global y el lenguaje los
//! referencia con `Value::Tokenizer(id)`.
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `bpe.new()` | tokenizer | Crea un tokenizer BPE vacío |
//! | `bpe.load(ruta)` | tokenizer | Carga un tokenizer guardado |
//! | `bpe.train(texto, n)` | tokenizer | Crea y entrena en un solo paso |
//! | `tok.train(texto, n)` | — | Entrena (reemplaza el estado anterior) |
//! | `tok.encode(texto)` | tensor 1D | Ids del texto (omite símbolos desconocidos) |
//! | `tok.encode_strict(texto)` | tensor 1D | Ids del texto; falla si hay símbolos desconocidos |
//! | `tok.decode(ids)` | `stringt` | Texto de los ids (omite ids fuera de rango) |
//! | `tok.decode_strict(ids)` | `stringt` | Texto de los ids; falla si un id no existe |
//! | `tok.vocab_size()` | `number` | Cantidad de tokens |
//! | `tok.tokens()` (alias `vocab`) | `Lista` | Lista de tokens en orden de id |
//! | `tok.token(id)` | `stringt` | Texto del token `id` |
//! | `tok.id(token)` | `number` | Id del token (`error` si no existe) |
//! | `tok.contains(token)` | `bool` | `true` si el token está en el vocabulario |
//! | `tok.token_count(texto)` | `number` | Cantidad de tokens que produce `encode(texto)` |
//! | `tok.merges()` | `number` | Cantidad de merges aprendidos |
//! | `tok.merge_rules()` | `Lista` | Pares `[izq, der]` aprendidos en orden |
//! | `tok.train_file(ruta, n)` | — | Entrena leyendo el texto de `ruta` |
//! | `tok.save(ruta)` | — | Guarda el tokenizer en `ruta` |
//!
//! `collect tokenizer` sigue funcionando como alias de compatibilidad:
//! `tokenizer.bpe()`, `tokenizer.load(...)`, `tokenizer.train(...)` y la
//! forma corta `bpe()` crean el mismo tipo de tokenizer.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::bpe::BpeTokenizer;
use crate::tensor::Tensor;
use crate::value::Value;

static REGISTRY: OnceLock<Mutex<HashMap<usize, BpeTokenizer>>> = OnceLock::new();
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

const MEMBERS: &str = "new, load, train, train_file";
const METHOD_NAMES: &str = "train, train_file, encode, encode_strict, decode, decode_strict, vocab_size, tokens, token_count, token, id, contains, merges, merge_rules, save";

/// Bindings que registra `collect bpe`.
pub fn bindings() -> Vec<(String, Value)> {
    vec![("bpe".to_string(), Value::Library("bpe".to_string()))]
}

/// Resuelve un miembro de la librería `bpe` (perezoso: no crea ni carga
/// nada, solo valida contra los miembros conocidos).
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("bpe", "new") => Ok(Value::NativeFn("bpe.new".to_string())),
        ("bpe", "load") => Ok(Value::NativeFn("bpe.load".to_string())),
        ("bpe", "train") => Ok(Value::NativeFn("bpe.train".to_string())),
        ("bpe", "train_file") => Ok(Value::NativeFn("bpe.train_file".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
            path, member, path, MEMBERS
        )),
    }
}

/// Ejecuta una función nativa de esta librería. Recién acá se crea (o
/// se carga desde disco) un tokenizer y se lo registra.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "bpe.new" | "tokenizer.bpe" => {
            expect_arity(id, args, 0)?;
            register(BpeTokenizer::new())
        }
        "bpe.load" | "tokenizer.load" => {
            expect_arity(id, args, 1)?;
            let path = expect_str(&args[0], &format!("{}: el argumento", id))?;
            let tokenizer = BpeTokenizer::load(&path)?;
            register(tokenizer)
        }
        "bpe.train" | "tokenizer.train" => {
            expect_arity(id, args, 2)?;
            let text = expect_str(&args[0], &format!("{}: el texto", id))?;
            let vocab_size = expect_usize(&args[1], &format!("{}: el vocab_size", id))?;
            let mut tokenizer = BpeTokenizer::new();
            tokenizer.train(&text, vocab_size)?;
            register(tokenizer)
        }
        "bpe.train_file" | "tokenizer.train_file" => {
            expect_arity(id, args, 2)?;
            let path = expect_str(&args[0], &format!("{}: la ruta", id))?;
            let vocab_size = expect_usize(&args[1], &format!("{}: el vocab_size", id))?;
            let tokenizer = train_from_file(&path, vocab_size)?;
            register(tokenizer)
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: bpe.new, bpe.load, bpe.train, bpe.train_file",
            id
        )),
    }
}

/// Ejecuta un método sobre un tokenizer ya registrado (lo invoca el
/// intérprete cuando el receptor es `Value::Tokenizer(id)`).
pub fn method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    match name {
        "train" => {
            expect_arity(name, args, 2)?;
            let text = expect_str(&args[0], "train: el texto")?;
            let vocab_size = expect_usize(&args[1], "train: el vocab_size")?;
            with_tokenizer_mut(id, |tokenizer| {
                tokenizer.train(&text, vocab_size)?;
                Ok(Value::Nil)
            })
        }
        "train_file" => {
            expect_arity(name, args, 2)?;
            let path = expect_str(&args[0], "train_file: la ruta")?;
            let vocab_size = expect_usize(&args[1], "train_file: el vocab_size")?;
            let text = read_training_file(&path)?;
            with_tokenizer_mut(id, |tokenizer| {
                tokenizer.train(&text, vocab_size)?;
                Ok(Value::Nil)
            })
        }
        "encode" => {
            expect_arity(name, args, 1)?;
            let text = expect_str(&args[0], "encode: el texto")?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::Tensor(ids_to_tensor(tokenizer.encode(&text))?))
            })
        }
        "encode_strict" => {
            expect_arity(name, args, 1)?;
            let text = expect_str(&args[0], "encode_strict: el texto")?;
            with_tokenizer(id, |tokenizer| {
                let ids = tokenizer.encode_strict(&text)?;
                Ok(Value::Tensor(ids_to_tensor(ids)?))
            })
        }
        "decode" => {
            expect_arity(name, args, 1)?;
            let tensor = expect_tensor_1d(&args[0], "decode: el argumento")?;
            let ids = tensor_ids(tensor, false, "decode")?;
            with_tokenizer(id, |tokenizer| Ok(Value::Str(tokenizer.decode(&ids))))
        }
        "decode_strict" => {
            expect_arity(name, args, 1)?;
            let tensor = expect_tensor_1d(&args[0], "decode_strict: el argumento")?;
            let ids = tensor_ids(tensor, true, "decode_strict")?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::Str(tokenizer.decode_strict(&ids)?))
            })
        }
        "vocab_size" => {
            expect_arity(name, args, 0)?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::Number(tokenizer.vocab_size() as i64))
            })
        }
        "token" => {
            expect_arity(name, args, 1)?;
            let token_id = expect_int(&args[0], "token: el argumento")?;
            with_tokenizer(id, |tokenizer| {
                match usize::try_from(token_id)
                    .ok()
                    .and_then(|index| tokenizer.token(index))
                {
                    Some(token) => Ok(Value::Str(token.to_string())),
                    None => Err(format!(
                        "El tokenizer no tiene un token con id {} (vocab_size = {})",
                        token_id,
                        tokenizer.vocab_size()
                    )),
                }
            })
        }
        "id" => {
            expect_arity(name, args, 1)?;
            let token = expect_str(&args[0], "id: el token")?;
            with_tokenizer(id, |tokenizer| match tokenizer.id_of(&token) {
                Some(token_id) => Ok(Value::Number(token_id as i64)),
                None => Err(format!(
                    "El tokenizer no tiene el token {:?} (vocab_size = {})",
                    token,
                    tokenizer.vocab_size()
                )),
            })
        }
        "contains" => {
            expect_arity(name, args, 1)?;
            let token = expect_str(&args[0], "contains: el token")?;
            with_tokenizer(id, |tokenizer| Ok(Value::Bool(tokenizer.contains(&token))))
        }
        "merges" => {
            expect_arity(name, args, 0)?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::Number(tokenizer.merges().len() as i64))
            })
        }
        "tokens" => {
            expect_arity(name, args, 0)?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::List(
                    tokenizer
                        .tokens()
                        .iter()
                        .map(|token| Value::Str(token.clone()))
                        .collect(),
                ))
            })
        }
        "token_count" => {
            expect_arity(name, args, 1)?;
            let text = expect_str(&args[0], "token_count: el texto")?;
            with_tokenizer(id, |tokenizer| {
                Ok(Value::Number(tokenizer.token_count(&text) as i64))
            })
        }
        "merge_rules" => {
            expect_arity(name, args, 0)?;
            with_tokenizer(id, |tokenizer| {
                let rules = tokenizer
                    .merges()
                    .iter()
                    .enumerate()
                    .map(|(index, (left, right))| {
                        Value::Model(vec![
                            ("orden".to_string(), Value::Number(index as i64)),
                            ("izquierda".to_string(), Value::Str(left.clone())),
                            ("derecha".to_string(), Value::Str(right.clone())),
                            (
                                "resultado".to_string(),
                                Value::Str(format!("{}{}", left, right)),
                            ),
                        ])
                    })
                    .collect();
                Ok(Value::List(rules))
            })
        }
        "save" => {
            expect_arity(name, args, 1)?;
            let path = expect_str(&args[0], "save: la ruta")?;
            with_tokenizer(id, |tokenizer| {
                tokenizer.save(&path)?;
                Ok(Value::Nil)
            })
        }
        _ => Err(format!(
            "El tokenizer no tiene el método '{}'. Métodos disponibles: {}",
            name, METHOD_NAMES
        )),
    }
}

fn ids_to_tensor(ids: Vec<usize>) -> Result<Tensor, String> {
    let data: Vec<f64> = ids.iter().map(|id| *id as f64).collect();
    let len = data.len();
    Tensor::new(data, vec![len])
}

fn tensor_ids(tensor: &Tensor, strict: bool, context: &str) -> Result<Vec<usize>, String> {
    let mut ids: Vec<usize> = Vec::with_capacity(tensor.data().len());
    for value in tensor.data() {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err(format!(
                "{} espera un tensor 1D con ids enteros, pero recibió el valor no entero {}",
                context, value
            ));
        }
        if *value < 0.0 {
            if strict {
                return Err(format!(
                    "{} espera ids >= 0, pero recibió {}",
                    context, value
                ));
            }
            // En modo tolerante un id negativo se omite, igual que uno
            // fuera de rango.
            continue;
        }
        ids.push(*value as usize);
    }
    Ok(ids)
}

fn read_training_file(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("No se pudo leer el corpus BPE '{}': {}", path, e))
}

fn train_from_file(path: &str, vocab_size: usize) -> Result<BpeTokenizer, String> {
    let text = read_training_file(path)?;
    let mut tokenizer = BpeTokenizer::new();
    tokenizer.train(&text, vocab_size)?;
    Ok(tokenizer)
}

fn lock_registry() -> Result<MutexGuard<'static, HashMap<usize, BpeTokenizer>>, String> {
    REGISTRY
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de tokenizers está bloqueado por un error previo".to_string())
}

fn register(tokenizer: BpeTokenizer) -> Result<Value, String> {
    let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    let mut guard = lock_registry()?;
    guard.insert(id, tokenizer);
    Ok(Value::Tokenizer(id))
}

fn with_tokenizer<R>(
    id: usize,
    f: impl FnOnce(&BpeTokenizer) -> Result<R, String>,
) -> Result<R, String> {
    let guard = lock_registry()?;
    let tokenizer = guard
        .get(&id)
        .ok_or_else(|| format!("No existe un tokenizer con id {}", id))?;
    f(tokenizer)
}

fn with_tokenizer_mut<R>(
    id: usize,
    f: impl FnOnce(&mut BpeTokenizer) -> Result<R, String>,
) -> Result<R, String> {
    let mut guard = lock_registry()?;
    let tokenizer = guard
        .get_mut(&id)
        .ok_or_else(|| format!("No existe un tokenizer con id {}", id))?;
    f(tokenizer)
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

/// Entero desde `Number` o desde un `Decimal` integral y finito.
fn expect_int(value: &Value, context: &str) -> Result<i64, String> {
    match value {
        Value::Number(n) => Ok(*n),
        Value::Decimal(d)
            if d.is_finite()
                && d.fract() == 0.0
                && *d >= i64::MIN as f64
                && *d < 9_223_372_036_854_775_808.0 =>
        {
            Ok(*d as i64)
        }
        Value::Decimal(d) => Err(format!(
            "{} espera un número entero (number), pero recibió el decimal {}",
            context, d
        )),
        _ => Err(format!(
            "{} espera un número entero (number), pero recibió {}",
            context,
            value.type_name()
        )),
    }
}

fn expect_usize(value: &Value, context: &str) -> Result<usize, String> {
    let number = expect_int(value, context)?;
    if number < 0 {
        return Err(format!(
            "{} espera un entero >= 0, pero recibió {}",
            context, number
        ));
    }
    Ok(number as usize)
}

fn expect_tensor_1d<'a>(value: &'a Value, context: &str) -> Result<&'a Tensor, String> {
    match value {
        Value::Tensor(tensor) if tensor.ndim() == 1 => Ok(tensor),
        Value::Tensor(tensor) => Err(format!(
            "{} espera un tensor 1D, pero recibió un tensor de forma {}",
            context,
            crate::tensor::format_shape(tensor.shape())
        )),
        _ => Err(format!(
            "{} espera un tensor 1D, pero recibió {}",
            context,
            value.type_name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn as_tokenizer(value: Value) -> usize {
        match value {
            Value::Tokenizer(id) => id,
            other => panic!("se esperaba un tokenizer, se obtuvo {:?}", other),
        }
    }

    #[test]
    fn bindings_y_miembros() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].0, "bpe");
        assert_eq!(bindings[0].1, Value::Library("bpe".to_string()));

        for member in ["new", "load", "train"] {
            let value = resolve_member("bpe", member).unwrap();
            match value {
                Value::NativeFn(id) => assert_eq!(id, format!("bpe.{}", member)),
                other => panic!("se esperaba NativeFn, se obtuvo {:?}", other),
            }
        }
        let error = resolve_member("bpe", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "error: {}", error);
    }

    #[test]
    fn nuevo_entrenar_y_metodos() {
        let id = as_tokenizer(call("bpe.new", &[]).unwrap());
        let text = "hola hola mundo".to_string();
        assert_eq!(
            method(id, "train", &[Value::Str(text.clone()), Value::Number(20)]).unwrap(),
            Value::Nil
        );
        let encoded = method(id, "encode", &[Value::Str(text.clone())]).unwrap();
        match encoded {
            Value::Tensor(tensor) => {
                let ids = tensor_ids(&tensor, false, "test").unwrap();
                let decoded = method(id, "decode", &[Value::Tensor(tensor.clone())]).unwrap();
                assert_eq!(decoded, Value::Str(text.clone()));
                assert_eq!(
                    method(id, "decode_strict", &[Value::Tensor(tensor)]).unwrap(),
                    Value::Str(text)
                );
                assert!(!ids.is_empty());
            }
            other => panic!("encode debería devolver un tensor, se obtuvo {:?}", other),
        }
        match method(id, "vocab_size", &[]).unwrap() {
            Value::Number(size) => assert!(size >= 1),
            other => panic!("vocab_size debería ser number, se obtuvo {:?}", other),
        }
        match method(id, "merges", &[]).unwrap() {
            Value::Number(merges) => assert!(merges >= 1),
            other => panic!("merges debería ser number, se obtuvo {:?}", other),
        }
        assert_eq!(
            method(id, "contains", &[Value::Str("a".to_string())]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            method(id, "contains", &[Value::Str("zzz".to_string())]).unwrap(),
            Value::Bool(false)
        );
        match method(id, "id", &[Value::Str("a".to_string())]).unwrap() {
            Value::Number(token_id) => assert!(token_id >= 0),
            other => panic!("id debería ser number, se obtuvo {:?}", other),
        }
        assert!(method(id, "id", &[Value::Str("zzz".to_string())]).is_err());
    }

    #[test]
    fn encode_strict_falla_con_simbolos_desconocidos() {
        let id = as_tokenizer(
            call(
                "bpe.train",
                &[Value::Str("ab ab".to_string()), Value::Number(10)],
            )
            .unwrap(),
        );
        assert!(method(id, "encode_strict", &[Value::Str("abz".to_string())]).is_err());
        assert!(method(id, "encode", &[Value::Str("abz".to_string())]).is_ok());
        let ids = method(id, "encode", &[Value::Str("ab".to_string())]).unwrap();
        match ids {
            Value::Tensor(tensor) => {
                assert!(method(id, "decode_strict", &[Value::Tensor(tensor)]).is_ok());
            }
            other => panic!("encode debería devolver un tensor, se obtuvo {:?}", other),
        }
        let negative = Tensor::new(vec![-1.0], vec![1]).unwrap();
        assert!(method(id, "decode", &[Value::Tensor(negative.clone())]).is_ok());
        assert!(method(id, "decode_strict", &[Value::Tensor(negative)]).is_err());
    }

    #[test]
    fn aridad_y_tipos_validados() {
        let error = call("bpe.new", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("espera 0 argumento"), "error: {}", error);
        let error = call("bpe.load", &[]).unwrap_err();
        assert!(error.contains("espera 1 argumento"), "error: {}", error);
        let error = call(
            "bpe.train",
            &[Value::Str("abc".to_string()), Value::Number(0)],
        )
        .unwrap_err();
        assert!(error.contains("vocab_size >= 1"), "error: {}", error);
        let error = call("bpe.noexiste", &[]).unwrap_err();
        assert!(error.contains("no encontrada"), "error: {}", error);

        let id = as_tokenizer(call("bpe.new", &[]).unwrap());
        let error = method(id, "token", &[]).unwrap_err();
        assert!(error.contains("espera 1 argumento"), "error: {}", error);
        let error = method(id, "encode", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("espera un stringt"), "error: {}", error);
        let error = method(id, "noexiste", &[]).unwrap_err();
        assert!(error.contains("no tiene el método"), "error: {}", error);
    }

    #[test]
    fn ids_de_tokenizer_inexistente_es_error() {
        assert!(method(999_999, "vocab_size", &[]).is_err());
    }
}
