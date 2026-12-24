//! Librería constructors (alias constructores): constructores de
//! configuraciones con valores por defecto, sobrescritura y validación.
//!
//! Cada constructor devuelve un model con los campos de su tabla:
//!
//!   collect constructors
//!
//!   let base = constructors.training()             // todo por defecto
//!   model {
//!       steps := 500
//!       batch_size := 16
//!       lr := 0.0005
//!   }
//!   let cfg = constructors.training(model)         // defaults + sobrescrituras
//!   let cfg2 = constructors.training(cfg, model)   // base + sobrescrituras
//!   write(constructors.describe(cfg2))
//!
//! Reglas:
//! - sin argumentos: configuración con valores por defecto;
//! - un model: defaults + campos de ese modelo;
//! - dos argumentos (base, sobrescrituras): parte de base y aplica
//!   las sobrescrituras;
//! - data además acepta una ruta de texto como primer argumento:
//!   constructors.data("corpus.txt").
//!
//! Cualquier campo desconocido, con tipo inválido o fuera de rango es un
//! error que nombra el campo. Los campos quedan accesibles con punto
//! (cfg.lr, cfg.batch_size, ...) y constructors.describe(cfg) devuelve el
//! volcado legible de la configuración completa.

use crate::value::Value;

const FUNCTIONS: &[&str] = &[
    "training",
    "model",
    "data",
    "optimizer",
    "tokenizer",
    "chat",
    "describe",
];

const TRAINING_FIELDS: &[&str] = &[
    "steps",
    "epochs",
    "batch_size",
    "gradient_accumulation_steps",
    "block_size",
    "max_seq_len",
    "lr",
    "weight_decay",
    "warmup_steps",
    "lr_scheduler",
    "grad_clip",
    "seed",
    "device",
    "precision",
    "log_every",
    "save_every",
    "output_dir",
];

const MODEL_FIELDS: &[&str] = &[
    "name",
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "dropout",
    "init_std",
];

const DATA_FIELDS: &[&str] = &[
    "path",
    "format",
    "shuffle",
    "split",
    "max_length",
    "num_workers",
];

const OPTIMIZER_FIELDS: &[&str] = &[
    "name",
    "lr",
    "beta1",
    "beta2",
    "epsilon",
    "alpha",
    "momentum",
    "weight_decay",
];

const TOKENIZER_FIELDS: &[&str] = &["type", "vocab_size", "special_tokens"];

const CHAT_FIELDS: &[&str] = &["system_prompt", "role_format", "max_prompt_len"];

/// Bindings que registra collect constructors: solo proxies lazy.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        (
            "constructors".to_string(),
            Value::Library("constructors".to_string()),
        ),
        (
            "constructores".to_string(),
            Value::Library("constructors".to_string()),
        ),
    ]
}

/// Resuelve un miembro de la librería (no ejecuta nada).
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let canonical = match path {
        "constructores" => "constructors",
        other => other,
    };
    if canonical == "constructors" && FUNCTIONS.contains(&member) {
        Ok(Value::NativeFn(format!("constructors.{}", member)))
    } else {
        Err(format!(
            "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
            path,
            member,
            path,
            FUNCTIONS.join(", ")
        ))
    }
}

/// Ejecuta una función nativa de la librería.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    let name = match id.strip_prefix("constructors.") {
        Some(rest) => rest,
        None => {
            return Err(format!(
                "Función de librería no encontrada: '{}'. Disponibles: {}",
                id,
                FUNCTIONS
                    .iter()
                    .map(|f| format!("constructors.{}", f))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
    };
    match name {
        "training" => construct(Kind::Training, args),
        "model" => construct(Kind::Model, args),
        "data" => construct(Kind::Data, args),
        "optimizer" => construct(Kind::Optimizer, args),
        "tokenizer" => construct(Kind::Tokenizer, args),
        "chat" => construct(Kind::Chat, args),
        "describe" => describe(args),
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: {}",
            id,
            FUNCTIONS
                .iter()
                .map(|f| format!("constructors.{}", f))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Training,
    Model,
    Data,
    Optimizer,
    Tokenizer,
    Chat,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Training => "training",
            Kind::Model => "model",
            Kind::Data => "data",
            Kind::Optimizer => "optimizer",
            Kind::Tokenizer => "tokenizer",
            Kind::Chat => "chat",
        }
    }

    fn field_names(self) -> &'static [&'static str] {
        match self {
            Kind::Training => TRAINING_FIELDS,
            Kind::Model => MODEL_FIELDS,
            Kind::Data => DATA_FIELDS,
            Kind::Optimizer => OPTIMIZER_FIELDS,
            Kind::Tokenizer => TOKENIZER_FIELDS,
            Kind::Chat => CHAT_FIELDS,
        }
    }

    fn defaults(self) -> Vec<(String, Value)> {
        match self {
            Kind::Training => vec![
                field("steps", num(1000)),
                field("epochs", Value::Nil),
                field("batch_size", num(32)),
                field("gradient_accumulation_steps", num(1)),
                field("block_size", num(128)),
                field("max_seq_len", num(128)),
                field("lr", dec(0.001)),
                field("weight_decay", dec(0.01)),
                field("warmup_steps", num(50)),
                field("lr_scheduler", text("cosine")),
                field("grad_clip", dec(1.0)),
                field("seed", num(42)),
                field("device", text("auto")),
                field("precision", text("f32")),
                field("log_every", num(100)),
                field("save_every", num(500)),
                field("output_dir", text("./outputs")),
            ],
            Kind::Model => vec![
                field("name", text("mini-llm")),
                field("vocab_size", num(2048)),
                field("d_model", num(64)),
                field("n_layers", num(2)),
                field("n_heads", num(4)),
                field("dropout", dec(0.0)),
                field("init_std", dec(0.02)),
            ],
            Kind::Data => vec![
                field("path", text("")),
                field("format", text("txt")),
                field("shuffle", Value::Bool(true)),
                field("split", dec(0.9)),
                field("max_length", num(128)),
                field("num_workers", num(0)),
            ],
            Kind::Optimizer => vec![
                field("name", text("adam")),
                field("lr", dec(0.001)),
                field("beta1", dec(0.9)),
                field("beta2", dec(0.999)),
                field("epsilon", dec(0.00000001)),
                field("alpha", dec(0.99)),
                field("momentum", dec(0.9)),
                field("weight_decay", dec(0.01)),
            ],
            Kind::Tokenizer => vec![
                field("type", text("bpe")),
                field("vocab_size", num(2048)),
                field("special_tokens", Value::List(Vec::new())),
            ],
            Kind::Chat => vec![
                field("system_prompt", text("Eres un asistente útil.")),
                field(
                    "role_format",
                    text("usuario: {user}\nasistente: {assistant}"),
                ),
                field("max_prompt_len", num(256)),
            ],
        }
    }

    /// Reglas que dependen de más de un campo (se validan al final).
    fn validate(self, fields: &[(String, Value)]) -> Result<(), String> {
        if self == Kind::Model {
            let d_model = field_int(fields, "d_model");
            let n_heads = field_int(fields, "n_heads");
            if n_heads > 0 && d_model % n_heads != 0 {
                return Err(format!(
                    "constructors.model: d_model ({}) debe ser divisible por n_heads ({}); ajustá d_model o n_heads",
                    d_model, n_heads
                ));
            }
        }
        if self == Kind::Training {
            // El warmup lo normaliza `normalize_training_warmup` en
            // `construct` (depende de steps); acá solo se valida el
            // rango ya resuelto.
            let steps = field_int(fields, "steps");
            let warmup = field_int(fields, "warmup_steps");
            if warmup < 0 || (steps > 0 && warmup > steps) {
                return Err(format!(
                    "constructors.training: warmup_steps ({}) debe estar entre 0 y steps ({})",
                    warmup, steps
                ));
            }
        }
        Ok(())
    }
}

fn field(name: &str, value: Value) -> (String, Value) {
    (name.to_string(), value)
}

fn num(value: i64) -> Value {
    Value::Number(value)
}

fn dec(value: f64) -> Value {
    Value::Decimal(value)
}

fn text(value: &str) -> Value {
    Value::Str(value.to_string())
}

fn field_int(fields: &[(String, Value)], name: &str) -> i64 {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| match value {
            Value::Number(number) => *number,
            _ => 0,
        })
        .unwrap_or(0)
}

fn put(fields: &mut Vec<(String, Value)>, name: &str, value: Value) {
    if let Some(slot) = fields.iter_mut().find(|(key, _)| key == name) {
        slot.1 = value;
    } else {
        fields.push((name.to_string(), value));
    }
}

fn err(kind: Kind, name: &str, message: &str) -> String {
    format!(
        "constructors.{}: el campo '{}' {}",
        kind.name(),
        name,
        message
    )
}

fn int_value(kind: Kind, name: &str, value: &Value) -> Result<i64, String> {
    match value {
        Value::Number(n) => Ok(*n),
        Value::Decimal(d) if d.is_finite() && d.fract() == 0.0 => {
            if *d < i64::MIN as f64 || *d > i64::MAX as f64 {
                Err(err(kind, name, "está fuera de rango"))
            } else {
                Ok(*d as i64)
            }
        }
        Value::Decimal(_) => Err(err(kind, name, "debe ser un número entero")),
        other => Err(err(
            kind,
            name,
            &format!(
                "debe ser un número entero, pero se obtuvo {}",
                other.type_name()
            ),
        )),
    }
}

fn uint_field(
    kind: Kind,
    name: &str,
    value: &Value,
    min: i64,
    expectation: &str,
) -> Result<Value, String> {
    let n = int_value(kind, name, value)?;
    if n < min {
        return Err(err(
            kind,
            name,
            &format!("debe ser {}, pero se obtuvo {}", expectation, n),
        ));
    }
    Ok(Value::Number(n))
}

fn dec_value(kind: Kind, name: &str, value: &Value) -> Result<f64, String> {
    let d = match value {
        Value::Number(n) => *n as f64,
        Value::Decimal(d) => *d,
        other => {
            return Err(err(
                kind,
                name,
                &format!("debe ser un número, pero se obtuvo {}", other.type_name()),
            ))
        }
    };
    if !d.is_finite() {
        return Err(err(kind, name, "debe ser un número finito"));
    }
    Ok(d)
}

fn dec_field<F>(
    kind: Kind,
    name: &str,
    value: &Value,
    check: F,
    expectation: &str,
) -> Result<Value, String>
where
    F: Fn(f64) -> bool,
{
    let d = dec_value(kind, name, value)?;
    if check(d) {
        Ok(Value::Decimal(d))
    } else {
        Err(err(
            kind,
            name,
            &format!("debe ser {}, pero se obtuvo {}", expectation, d),
        ))
    }
}

fn bool_field(kind: Kind, name: &str, value: &Value) -> Result<Value, String> {
    match value {
        Value::Bool(b) => Ok(Value::Bool(*b)),
        other => Err(err(
            kind,
            name,
            &format!("debe ser bool, pero se obtuvo {}", other.type_name()),
        )),
    }
}

fn text_field(kind: Kind, name: &str, value: &Value) -> Result<Value, String> {
    match value {
        Value::Str(s) => Ok(Value::Str(s.clone())),
        other => Err(err(
            kind,
            name,
            &format!("debe ser un texto, pero se obtuvo {}", other.type_name()),
        )),
    }
}

fn enum_field(kind: Kind, name: &str, value: &Value, allowed: &[&str]) -> Result<Value, String> {
    match value {
        Value::Str(s) => {
            if allowed.contains(&s.as_str()) {
                Ok(Value::Str(s.clone()))
            } else {
                Err(err(
                    kind,
                    name,
                    &format!(
                        "debe ser uno de [{}], pero se obtuvo \"{}\"",
                        allowed.join(", "),
                        s
                    ),
                ))
            }
        }
        other => Err(err(
            kind,
            name,
            &format!(
                "debe ser un texto con uno de [{}], pero se obtuvo {}",
                allowed.join(", "),
                other.type_name()
            ),
        )),
    }
}

fn string_list_field(kind: Kind, name: &str, value: &Value) -> Result<Value, String> {
    match value {
        Value::Str(s) => {
            let parts: Vec<&str> = if s.contains(',') {
                s.split(',').map(str::trim).collect()
            } else {
                s.split_whitespace().collect()
            };
            let items = parts
                .into_iter()
                .filter(|part| !part.is_empty())
                .map(|part| Value::Str(part.to_string()))
                .collect();
            Ok(Value::List(items))
        }
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Str(s) => out.push(Value::Str(s.clone())),
                    other => {
                        return Err(err(
                            kind,
                            name,
                            &format!(
                                "debe ser una lista de textos, pero contiene {}",
                                other.type_name()
                            ),
                        ))
                    }
                }
            }
            Ok(Value::List(out))
        }
        other => Err(err(
            kind,
            name,
            &format!(
                "debe ser una lista de textos o un texto con tokens separados por comas/espacios, pero se obtuvo {}",
                other.type_name()
            ),
        )),
    }
}

fn apply_field(
    kind: Kind,
    fields: &mut Vec<(String, Value)>,
    name: &str,
    value: &Value,
) -> Result<(), String> {
    match kind {
        Kind::Training => match name {
            "steps" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "steps", v);
            }
            "epochs" => {
                let v = match value {
                    Value::Nil => Value::Nil,
                    _ => {
                        let n = int_value(kind, name, value)?;
                        if n < 0 {
                            return Err(err(
                                kind,
                                name,
                                &format!(
                                    "debe ser un entero positivo (0 o none lo desactiva; se ignora steps), pero se obtuvo {}",
                                    n
                                ),
                            ));
                        }
                        if n == 0 {
                            Value::Nil
                        } else {
                            Value::Number(n)
                        }
                    }
                };
                put(fields, "epochs", v);
            }
            "batch_size" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "batch_size", v);
            }
            "gradient_accumulation_steps" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "gradient_accumulation_steps", v);
            }
            "block_size" | "max_seq_len" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "block_size", v.clone());
                put(fields, "max_seq_len", v);
            }
            "lr" => {
                let v = dec_field(kind, name, value, |d| d > 0.0, "mayor que 0")?;
                put(fields, "lr", v);
            }
            "weight_decay" => {
                let v = dec_field(kind, name, value, |d| d >= 0.0, "mayor o igual que 0")?;
                put(fields, "weight_decay", v);
            }
            "warmup_steps" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "warmup_steps", v);
            }
            "lr_scheduler" => {
                let v = enum_field(kind, name, value, &["linear", "cosine", "constant"])?;
                put(fields, "lr_scheduler", v);
            }
            "grad_clip" => {
                let v = dec_field(kind, name, value, |d| d >= 0.0, "mayor o igual que 0")?;
                put(fields, "grad_clip", v);
            }
            "seed" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "seed", v);
            }
            "device" => {
                let v = enum_field(kind, name, value, &["auto", "cpu", "gpu"])?;
                put(fields, "device", v);
            }
            "precision" => {
                let v = enum_field(kind, name, value, &["f32", "f16", "bf16"])?;
                put(fields, "precision", v);
            }
            "log_every" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "log_every", v);
            }
            "save_every" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "save_every", v);
            }
            "output_dir" => {
                let v = text_field(kind, name, value)?;
                put(fields, "output_dir", v);
            }
            other => return unknown_field(kind, other),
        },
        Kind::Model => match name {
            "name" => {
                let v = text_field(kind, name, value)?;
                put(fields, "name", v);
            }
            "vocab_size" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "vocab_size", v);
            }
            "d_model" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "d_model", v);
            }
            "n_layers" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "n_layers", v);
            }
            "n_heads" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "n_heads", v);
            }
            "dropout" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| (0.0..1.0).contains(&d),
                    "un valor en [0, 1)",
                )?;
                put(fields, "dropout", v);
            }
            "init_std" => {
                let v = dec_field(kind, name, value, |d| d > 0.0, "mayor que 0")?;
                put(fields, "init_std", v);
            }
            other => return unknown_field(kind, other),
        },
        Kind::Data => match name {
            "path" => {
                let v = text_field(kind, name, value)?;
                put(fields, "path", v);
            }
            "format" => {
                let v = enum_field(kind, name, value, &["txt", "jsonl"])?;
                put(fields, "format", v);
            }
            "shuffle" => {
                let v = bool_field(kind, name, value)?;
                put(fields, "shuffle", v);
            }
            "split" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| d > 0.0 && d <= 1.0,
                    "un valor en (0, 1]",
                )?;
                put(fields, "split", v);
            }
            "max_length" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "max_length", v);
            }
            "num_workers" => {
                let v = uint_field(kind, name, value, 0, "un entero mayor o igual que 0")?;
                put(fields, "num_workers", v);
            }
            other => return unknown_field(kind, other),
        },
        Kind::Optimizer => match name {
            "name" => {
                let v = enum_field(kind, name, value, &["adam", "adamw", "sgd", "rmsprop"])?;
                put(fields, "name", v);
            }
            "lr" => {
                let v = dec_field(kind, name, value, |d| d > 0.0, "mayor que 0")?;
                put(fields, "lr", v);
            }
            "beta1" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| (0.0..1.0).contains(&d),
                    "un valor en [0, 1)",
                )?;
                put(fields, "beta1", v);
            }
            "beta2" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| (0.0..1.0).contains(&d),
                    "un valor en [0, 1)",
                )?;
                put(fields, "beta2", v);
            }
            "epsilon" => {
                let v = dec_field(kind, name, value, |d| d > 0.0, "mayor que 0")?;
                put(fields, "epsilon", v);
            }
            "alpha" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| (0.0..1.0).contains(&d),
                    "un valor en [0, 1)",
                )?;
                put(fields, "alpha", v);
            }
            "momentum" => {
                let v = dec_field(
                    kind,
                    name,
                    value,
                    |d| (0.0..1.0).contains(&d),
                    "un valor en [0, 1)",
                )?;
                put(fields, "momentum", v);
            }
            "weight_decay" => {
                let v = dec_field(kind, name, value, |d| d >= 0.0, "mayor o igual que 0")?;
                put(fields, "weight_decay", v);
            }
            other => return unknown_field(kind, other),
        },
        Kind::Tokenizer => match name {
            "type" => {
                let v = enum_field(kind, name, value, &["bpe", "char", "huggingface"])?;
                put(fields, "type", v);
            }
            "vocab_size" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "vocab_size", v);
            }
            "special_tokens" => {
                let v = string_list_field(kind, name, value)?;
                put(fields, "special_tokens", v);
            }
            other => return unknown_field(kind, other),
        },
        Kind::Chat => match name {
            "system_prompt" => {
                let v = text_field(kind, name, value)?;
                put(fields, "system_prompt", v);
            }
            "role_format" => {
                let v = text_field(kind, name, value)?;
                if let Value::Str(format) = &v {
                    if !format.contains("{user}") || !format.contains("{assistant}") {
                        return Err(err(
                            kind,
                            name,
                            "debe contener los marcadores {user} y {assistant}",
                        ));
                    }
                }
                put(fields, "role_format", v);
            }
            "max_prompt_len" => {
                let v = uint_field(kind, name, value, 1, "un entero mayor o igual que 1")?;
                put(fields, "max_prompt_len", v);
            }
            other => return unknown_field(kind, other),
        },
    }
    Ok(())
}

fn unknown_field(kind: Kind, name: &str) -> Result<(), String> {
    Err(format!(
        "constructors.{}: campo desconocido '{}'. Campos válidos: {}",
        kind.name(),
        name,
        kind.field_names().join(", ")
    ))
}

fn apply_model(
    kind: Kind,
    fields: &mut Vec<(String, Value)>,
    overrides: &Value,
) -> Result<(), String> {
    match overrides {
        Value::Model(entries) => {
            // Secciones de model: `model.configs` es la base de
            // parámetros, `model.general` manda sobre configs (ya
            // fusionadas al declararse) y los campos planos de model
            // mandan sobre todo. Una sección solo cuenta si su valor
            // es un Model; cualquier otro valor es campo plano más.
            for section in ["configs", "general"] {
                for (name, value) in entries {
                    if name == section && matches!(value, Value::Model(_)) {
                        apply_model(kind, fields, value)?;
                    }
                }
            }
            for (name, value) in entries {
                let is_section = matches!(name.as_str(), "configs" | "general")
                    && matches!(value, Value::Model(_));
                if !is_section {
                    apply_field(kind, fields, name, value)?;
                }
            }
            Ok(())
        }
        other => Err(format!(
            "constructors.{}: las sobrescrituras deben ser un modelo (model {{ ... }}), pero se obtuvo {}",
            kind.name(),
            other.type_name()
        )),
    }
}

fn construct(kind: Kind, args: &[Value]) -> Result<Value, String> {
    if args.len() > 2 {
        return Err(format!(
            "constructors.{} espera 0, 1 o 2 argumentos ([sobrescrituras] o [base, sobrescrituras]), pero recibió {}",
            kind.name(),
            args.len()
        ));
    }
    let mut fields = kind.defaults();
    let mut index = 0usize;
    if args.len() == 2 {
        match &args[0] {
            Value::Model(_) => apply_model(kind, &mut fields, &args[0])?,
            Value::Str(_) if kind == Kind::Data => {
                apply_field(kind, &mut fields, "path", &args[0])?
            }
            other => {
                return Err(format!(
                    "constructors.{}: el primer argumento (base) debe ser una configuración{}, pero se obtuvo {}",
                    kind.name(),
                    if kind == Kind::Data {
                        " o una ruta de texto"
                    } else {
                        ""
                    },
                    other.type_name()
                ))
            }
        }
        index = 1;
    }
    if let Some(overrides) = args.get(index) {
        match overrides {
            Value::Model(_) => apply_model(kind, &mut fields, overrides)?,
            Value::Str(_) if kind == Kind::Data && index == 0 && args.len() == 1 => {
                apply_field(kind, &mut fields, "path", overrides)?
            }
            other => {
                // Con dos argumentos el segundo son solo sobrescrituras
                // (model); la ruta de texto solo vale como único argumento.
                let allow_path = kind == Kind::Data && index == 0 && args.len() == 1;
                let subject = if index == 0 {
                    "el argumento debe ser un modelo (model { ... })"
                } else {
                    "las sobrescrituras deben ser un modelo (model { ... })"
                };
                return Err(format!(
                    "constructors.{}: {}{}, pero se obtuvo {}",
                    kind.name(),
                    subject,
                    if allow_path {
                        " o una ruta de texto"
                    } else {
                        ""
                    },
                    other.type_name()
                ));
            }
        }
    }
    if kind == Kind::Training {
        normalize_training_warmup(&mut fields);
    }
    kind.validate(&fields)?;
    Ok(Value::Model(fields))
}

/// Warmup por defecto de `training`: 5% de los steps (redondeo hacia
/// arriba, con mínimo 1 si hay steps). Si el usuario fijó
/// `warmup_steps` a mano en las sobrescrituras, eso manda; solo se
/// recalcula cuando quedó el default de la tabla (50 con steps=1000,
/// que es justo el 5% de 1000).
fn normalize_training_warmup(fields: &mut Vec<(String, Value)>) {
    let steps = field_int(fields, "steps");
    let warmup = field_int(fields, "warmup_steps");
    if warmup != 50 {
        return; // lo fijó el usuario (o vino de una base): no tocar
    }
    let default_warmup = if steps <= 0 {
        0
    } else {
        ((steps as f64) * 0.05).ceil() as i64
    };
    let cap = steps.max(0);
    put(fields, "warmup_steps", num(default_warmup.min(cap)));
}

fn describe(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!(
            "constructors.describe espera 1 argumento (configuración), pero recibió {}",
            args.len()
        ));
    }
    match &args[0] {
        Value::Model(fields) => {
            let body = fields
                .iter()
                .map(|(name, value)| format!("{}={}", name, format_value(value)))
                .collect::<Vec<_>>()
                .join(", ");
            Ok(Value::Str(format!("{}({})", kind_label(fields), body)))
        }
        other => Err(format!(
            "constructors.describe espera una configuración creada con constructors.*, pero se obtuvo {}",
            other.type_name()
        )),
    }
}

fn kind_label(fields: &[(String, Value)]) -> &'static str {
    let has = |name: &str| fields.iter().any(|(key, _)| key == name);
    if has("steps") && has("gradient_accumulation_steps") {
        "training"
    } else if has("d_model") && has("n_heads") {
        "model"
    } else if has("split") && has("num_workers") {
        "data"
    } else if has("beta1") && has("epsilon") {
        "optimizer"
    } else if has("special_tokens") {
        "tokenizer"
    } else if has("role_format") && has("system_prompt") {
        "chat"
    } else {
        "config"
    }
}

fn format_value(value: &Value) -> String {
    match value {
        Value::Nil => "none".to_string(),
        Value::Str(s) => quote(s),
        Value::List(items) => format!(
            "[{}]",
            items
                .iter()
                .map(format_value)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_of(pairs: &[(&str, Value)]) -> Value {
        Value::Model(
            pairs
                .iter()
                .map(|(name, value)| (name.to_string(), value.clone()))
                .collect(),
        )
    }

    fn get<'a>(fields: &'a [(String, Value)], name: &str) -> &'a Value {
        fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
            .unwrap_or_else(|| panic!("falta el campo {}", name))
    }

    #[test]
    fn defaults_de_las_seis_configuraciones() {
        let cases = [
            ("training", Kind::Training, "steps", Value::Number(1000)),
            ("model", Kind::Model, "d_model", Value::Number(64)),
            ("data", Kind::Data, "split", Value::Decimal(0.9)),
            ("optimizer", Kind::Optimizer, "name", text("adam")),
            (
                "tokenizer",
                Kind::Tokenizer,
                "vocab_size",
                Value::Number(2048),
            ),
            ("chat", Kind::Chat, "max_prompt_len", Value::Number(256)),
        ];
        for (name, kind, key, expected) in cases {
            let Ok(Value::Model(fields)) = call(&format!("constructors.{}", name), &[]) else {
                panic!("{} debería devolver un modelo", name);
            };
            assert_eq!(fields.len(), kind.field_names().len(), "campos de {}", name);
            for field in kind.field_names() {
                assert!(
                    fields.iter().any(|(k, _)| k == field),
                    "{}: falta el campo {}",
                    name,
                    field
                );
            }
            assert_eq!(get(&fields, key), &expected, "{}.{}", name, key);
        }
    }

    #[test]
    fn training_defaults_completos() {
        let Ok(Value::Model(fields)) = call("constructors.training", &[]) else {
            panic!("training debería devolver un modelo");
        };
        assert_eq!(get(&fields, "epochs"), &Value::Nil);
        assert_eq!(get(&fields, "batch_size"), &Value::Number(32));
        assert_eq!(
            get(&fields, "gradient_accumulation_steps"),
            &Value::Number(1)
        );
        assert_eq!(get(&fields, "block_size"), &Value::Number(128));
        assert_eq!(get(&fields, "max_seq_len"), &Value::Number(128));
        assert_eq!(get(&fields, "lr"), &Value::Decimal(0.001));
        assert_eq!(get(&fields, "weight_decay"), &Value::Decimal(0.01));
        assert_eq!(get(&fields, "warmup_steps"), &Value::Number(50));
        assert_eq!(get(&fields, "lr_scheduler"), &text("cosine"));
        assert_eq!(get(&fields, "grad_clip"), &Value::Decimal(1.0));
        assert_eq!(get(&fields, "seed"), &Value::Number(42));
        assert_eq!(get(&fields, "device"), &text("auto"));
        assert_eq!(get(&fields, "precision"), &text("f32"));
        assert_eq!(get(&fields, "log_every"), &Value::Number(100));
        assert_eq!(get(&fields, "save_every"), &Value::Number(500));
        assert_eq!(get(&fields, "output_dir"), &text("./outputs"));
    }

    #[test]
    fn sobrescritura_parcial_conserva_el_resto() {
        let overrides = model_of(&[
            ("steps", Value::Number(250)),
            ("batch_size", Value::Number(8)),
            ("lr", Value::Decimal(0.0005)),
        ]);
        let Ok(Value::Model(fields)) = call("constructors.training", &[overrides]) else {
            panic!("training con sobrescrituras debería funcionar");
        };
        assert_eq!(get(&fields, "steps"), &Value::Number(250));
        assert_eq!(get(&fields, "batch_size"), &Value::Number(8));
        assert_eq!(get(&fields, "lr"), &Value::Decimal(0.0005));
        assert_eq!(get(&fields, "weight_decay"), &Value::Decimal(0.01));
        assert_eq!(get(&fields, "seed"), &Value::Number(42));
    }

    #[test]
    fn base_mas_sobrescritura() {
        let Ok(base) = call(
            "constructors.optimizer",
            &[model_of(&[
                ("name", text("adamw")),
                ("lr", Value::Decimal(0.01)),
            ])],
        ) else {
            panic!("optimizer base");
        };
        let Ok(Value::Model(fields)) = call(
            "constructors.optimizer",
            &[base, model_of(&[("lr", Value::Decimal(0.002))])],
        ) else {
            panic!("optimizer derivado");
        };
        assert_eq!(get(&fields, "name"), &text("adamw"));
        assert_eq!(get(&fields, "lr"), &Value::Decimal(0.002));
        assert_eq!(get(&fields, "beta1"), &Value::Decimal(0.9));
    }

    #[test]
    fn max_seq_len_y_block_size_quedan_sincronizados() {
        let Ok(Value::Model(fields)) = call(
            "constructors.training",
            &[model_of(&[("max_seq_len", Value::Number(64))])],
        ) else {
            panic!("training con max_seq_len");
        };
        assert_eq!(get(&fields, "block_size"), &Value::Number(64));
        assert_eq!(get(&fields, "max_seq_len"), &Value::Number(64));

        let base = Value::Model(fields);
        let Ok(Value::Model(fields)) = call(
            "constructors.training",
            &[base, model_of(&[("block_size", Value::Number(32))])],
        ) else {
            panic!("training derivado");
        };
        assert_eq!(get(&fields, "block_size"), &Value::Number(32));
        assert_eq!(get(&fields, "max_seq_len"), &Value::Number(32));
    }

    #[test]
    fn campos_desconocidos_y_tipos_invalidos_fallan() {
        let error = call(
            "constructors.training",
            &[model_of(&[("lrr", Value::Decimal(0.1))])],
        )
        .unwrap_err();
        assert!(
            error.contains("campo desconocido 'lrr'"),
            "error: {}",
            error
        );
        assert!(error.contains("Campos válidos"), "error: {}", error);

        let error = call(
            "constructors.training",
            &[model_of(&[("batch_size", Value::Number(0))])],
        )
        .unwrap_err();
        assert!(error.contains("'batch_size'"), "error: {}", error);
        assert!(error.contains("mayor o igual que 1"), "error: {}", error);

        let error = call(
            "constructors.training",
            &[model_of(&[("lr_scheduler", text("exponencial"))])],
        )
        .unwrap_err();
        assert!(
            error.contains("linear, cosine, constant"),
            "error: {}",
            error
        );

        let error = call(
            "constructors.model",
            &[model_of(&[("dropout", Value::Decimal(1.0))])],
        )
        .unwrap_err();
        assert!(error.contains("[0, 1)"), "error: {}", error);
    }

    #[test]
    fn model_valida_d_model_divisible_por_n_heads() {
        let error = call(
            "constructors.model",
            &[model_of(&[
                ("d_model", Value::Number(33)),
                ("n_heads", Value::Number(4)),
            ])],
        )
        .unwrap_err();
        assert!(error.contains("divisible por n_heads"), "error: {}", error);

        let Ok(Value::Model(fields)) = call(
            "constructors.model",
            &[model_of(&[
                ("d_model", Value::Number(96)),
                ("n_heads", Value::Number(4)),
            ])],
        ) else {
            panic!("d_model 96 con 4 heads debería ser válido");
        };
        assert_eq!(get(&fields, "d_model"), &Value::Number(96));
    }

    #[test]
    fn optimizer_tokenizer_chat_y_data_validan() {
        let error = call(
            "constructors.optimizer",
            &[model_of(&[("name", text("nadam"))])],
        )
        .unwrap_err();
        assert!(
            error.contains("adam, adamw, sgd, rmsprop"),
            "error: {}",
            error
        );

        // rmsprop es un nombre válido desde 1.5.7.
        let Ok(Value::Model(fields)) = call(
            "constructors.optimizer",
            &[model_of(&[("name", text("rmsprop"))])],
        ) else {
            panic!("rmsprop debería ser válido");
        };
        assert_eq!(get(&fields, "name"), &text("rmsprop"));

        let error = call(
            "constructors.optimizer",
            &[model_of(&[("beta1", Value::Decimal(1.0))])],
        )
        .unwrap_err();
        assert!(error.contains("[0, 1)"), "error: {}", error);

        let Ok(Value::Model(fields)) = call(
            "constructors.tokenizer",
            &[model_of(&[("special_tokens", text("<pad>, <eos>"))])],
        ) else {
            panic!("tokenizer con special_tokens");
        };
        assert_eq!(
            get(&fields, "special_tokens"),
            &Value::List(vec![text("<pad>"), text("<eos>")])
        );

        let error = call(
            "constructors.chat",
            &[model_of(&[(
                "role_format",
                text("usuario: {user}\nasistente:"),
            )])],
        )
        .unwrap_err();
        assert!(error.contains("{assistant}"), "error: {}", error);

        let error = call("constructors.data", &[model_of(&[("format", text("csv"))])]).unwrap_err();
        assert!(error.contains("txt, jsonl"), "error: {}", error);

        let error = call(
            "constructors.data",
            &[model_of(&[("split", Value::Decimal(0.0))])],
        )
        .unwrap_err();
        assert!(error.contains("(0, 1]"), "error: {}", error);
    }

    #[test]
    fn data_acepta_ruta_y_epochs_cero_es_none() {
        let Ok(Value::Model(fields)) = call("constructors.data", &[text("corpus.txt")]) else {
            panic!("data con ruta");
        };
        assert_eq!(get(&fields, "path"), &text("corpus.txt"));
        assert_eq!(get(&fields, "format"), &text("txt"));
        assert_eq!(get(&fields, "shuffle"), &Value::Bool(true));

        let Ok(Value::Model(base)) = call(
            "constructors.training",
            &[model_of(&[("epochs", Value::Number(3))])],
        ) else {
            panic!("training con epochs");
        };
        assert_eq!(get(&base, "epochs"), &Value::Number(3));

        let Ok(Value::Model(fields)) = call(
            "constructors.training",
            &[
                Value::Model(base),
                model_of(&[("epochs", Value::Number(0))]),
            ],
        ) else {
            panic!("training con epochs 0");
        };
        assert_eq!(get(&fields, "epochs"), &Value::Nil);
    }

    #[test]
    fn describe_volcado_legible() {
        let Ok(cfg) = call("constructors.chat", &[]) else {
            panic!("chat por defecto");
        };
        let Ok(Value::Str(described)) = call("constructors.describe", &[cfg]) else {
            panic!("describe");
        };
        assert_eq!(
            described,
            "chat(system_prompt=\"Eres un asistente útil.\", role_format=\"usuario: {user}\\nasistente: {assistant}\", max_prompt_len=256)"
        );

        let Ok(cfg) = call(
            "constructors.training",
            &[model_of(&[("steps", Value::Number(7))])],
        ) else {
            panic!("training");
        };
        let Ok(Value::Str(described)) = call("constructors.describe", &[cfg]) else {
            panic!("describe training");
        };
        assert!(
            described.starts_with("training(steps=7, epochs=none, "),
            "{}",
            described
        );
    }

    #[test]
    fn aridad_y_argumentos_invalidos() {
        let error = call(
            "constructors.training",
            &[
                Value::Model(Vec::new()),
                Value::Model(Vec::new()),
                Value::Model(Vec::new()),
            ],
        )
        .unwrap_err();
        assert!(error.contains("recibió 3"), "error: {}", error);

        let error = call("constructors.training", &[Value::Number(42)]).unwrap_err();
        assert!(error.contains("debe ser un modelo"), "error: {}", error);

        let error = call("constructors.training", &[text("x")]).unwrap_err();
        assert!(error.contains("debe ser un modelo"), "error: {}", error);

        let error = call("constructors.describe", &[]).unwrap_err();
        assert!(error.contains("espera 1 argumento"), "error: {}", error);

        let error = call("constructors.describe", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("configuración"), "error: {}", error);

        let error = call("constructors.noexiste", &[]).unwrap_err();
        assert!(error.contains("no encontrada"), "error: {}", error);
    }

    #[test]
    fn resolve_member_expone_todo_y_rechaza_desconocidos() {
        for name in FUNCTIONS {
            let value = resolve_member("constructors", name).expect("miembro conocido");
            assert_eq!(value, Value::NativeFn(format!("constructors.{}", name)));
        }
        let value = resolve_member("constructores", "training").expect("alias");
        assert_eq!(value, Value::NativeFn("constructors.training".to_string()));
        let error = resolve_member("constructors", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "error: {}", error);
        assert!(error.contains("training"), "error: {}", error);
    }
}
