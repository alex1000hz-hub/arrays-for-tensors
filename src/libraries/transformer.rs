use crate::tensor::{Tensor, MAX_TENSOR_ELEMENTS};
use crate::value::Value;

const FUNCTIONS: &[&str] = &[
    "embedding",
    "positional",
    "embed",
    "linear_layer",
    "linear",
    "softmax",
    "layernorm",
    "layernorm_var",
    "layernorm_params",
    "batchnorm_var",
    "batchnorm_params",
    "gelu",
    "sigmoid",
    "relu",
    "dropout", // dropout(x, p): apaga con prob. p y reescala 1/(1-p); respeta semilla()
    "attention",
    "attention_causal",
    "multihead_attention",
    "causal_mask",
    "block",
    "block_causal",
    "block_multihead",
];

/// Bindings que registra `collect transformer`.
pub fn bindings() -> Vec<(String, Value)> {
    vec![(
        "transformer".to_string(),
        Value::Library("transformer".to_string()),
    )]
}

/// Resuelve un miembro del proxy `transformer` (no ejecuta nada).
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    if path == "transformer" && FUNCTIONS.contains(&member) {
        Ok(Value::NativeFn(format!("transformer.{}", member)))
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

fn check_arity(id: &str, args: &[Value], expected: &[usize]) -> Result<(), String> {
    if expected.contains(&args.len()) {
        Ok(())
    } else {
        let expected_text = expected
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" o ");
        Err(format!(
            "'{}' espera {} argumento(s), pero recibió {}",
            id,
            expected_text,
            args.len()
        ))
    }
}

fn tensor_arg(value: &Value, func: &str, what: &str) -> Result<Tensor, String> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.clone()),
        other => Err(format!(
            "{}: el argumento '{}' debe ser un tensor, pero se obtuvo {}",
            func,
            what,
            other.type_name()
        )),
    }
}

fn usize_arg(value: &Value, func: &str, what: &str) -> Result<usize, String> {
    let raw = match value {
        Value::Number(n) => *n,
        Value::Decimal(d) => {
            if d.is_finite() && d.fract() == 0.0 && *d >= i64::MIN as f64 && *d <= i64::MAX as f64 {
                *d as i64
            } else {
                return Err(format!(
                    "{}: el argumento '{}' debe ser un entero no negativo, pero se obtuvo {}",
                    func, what, value
                ));
            }
        }
        other => {
            return Err(format!(
                "{}: el argumento '{}' debe ser un entero no negativo, pero se obtuvo {}",
                func,
                what,
                other.type_name()
            ))
        }
    };
    if raw < 0 {
        return Err(format!(
            "{}: el argumento '{}' debe ser un entero no negativo, pero se obtuvo {}",
            func, what, raw
        ));
    }
    Ok(raw as usize)
}

/// Máximo de elementos f64 (80 MB aprox.) que las funciones de la
/// librería pueden alocar de una vez.
/// Valida que el producto de las dimensiones pedidas no desborde ni
/// exceda el límite de memoria razonable.
fn check_dims(func: &str, dims: &[(&str, usize)]) -> Result<(), String> {
    let description = dims
        .iter()
        .map(|(name, value)| format!("{}={}", name, value))
        .collect::<Vec<_>>()
        .join(" * ");
    let mut total: usize = 1;
    for (_, dim) in dims {
        total = match total.checked_mul(*dim) {
            Some(value) => value,
            None => {
                return Err(format!(
                    "{}: las dimensiones se desbordan ({}); usá tamaños más chicos",
                    func, description
                ))
            }
        };
    }
    if total > MAX_TENSOR_ELEMENTS {
        return Err(format!(
            "{}: dimensiones demasiado grandes ({} = {} elementos, máximo {})",
            func, description, total, MAX_TENSOR_ELEMENTS
        ));
    }
    Ok(())
}

fn float_arg(value: &Value, func: &str, what: &str) -> Result<f64, String> {
    match value {
        Value::Number(n) => Ok(*n as f64),
        Value::Decimal(d) => Ok(*d),
        other => Err(format!(
            "{}: el argumento '{}' debe ser un número, pero se obtuvo {}",
            func,
            what,
            other.type_name()
        )),
    }
}

fn bool_arg(value: &Value, func: &str, what: &str) -> Result<bool, String> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        other => Err(format!(
            "{}: el argumento '{}' debe ser bool, pero se obtuvo {}",
            func,
            what,
            other.type_name()
        )),
    }
}

/// Ejecuta una función nativa de esta librería validando aridad y tipos.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    let name = match id.strip_prefix("transformer.") {
        Some(rest) => rest,
        None => {
            return Err(format!(
                "Función de librería no encontrada: '{}'. Disponibles: {}",
                id,
                FUNCTIONS
                    .iter()
                    .map(|f| format!("transformer.{}", f))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
    };
    match name {
        "embedding" => {
            check_arity(id, args, &[2])?;
            let vocab = usize_arg(&args[0], "embedding", "vocab")?;
            let d = usize_arg(&args[1], "embedding", "d")?;
            check_dims("transformer.embedding", &[("vocab", vocab), ("d", d)])?;
            Ok(Value::Tensor(crate::transformer::embedding_table(vocab, d)))
        }
        "positional" => {
            check_arity(id, args, &[2])?;
            let max_len = usize_arg(&args[0], "positional", "max_len")?;
            let d = usize_arg(&args[1], "positional", "d")?;
            check_dims("transformer.positional", &[("max_len", max_len), ("d", d)])?;
            Ok(Value::Tensor(crate::transformer::positional_table(
                max_len, d,
            )))
        }
        "embed" => {
            check_arity(id, args, &[2])?;
            let table = tensor_arg(&args[0], "embed", "tabla")?;
            let ids = tensor_arg(&args[1], "embed", "ids")?;
            Ok(Value::Tensor(crate::transformer::embed(&table, &ids)?))
        }
        "linear_layer" => {
            check_arity(id, args, &[2])?;
            let in_features = usize_arg(&args[0], "linear_layer", "in")?;
            let out_features = usize_arg(&args[1], "linear_layer", "out")?;
            check_dims(
                "transformer.linear_layer",
                &[("in", in_features), ("out", out_features)],
            )?;
            Ok(Value::Tensor(crate::transformer::linear_layer(
                in_features,
                out_features,
            )))
        }
        "linear" => {
            check_arity(id, args, &[2, 3])?;
            let x = tensor_arg(&args[0], "linear", "x")?;
            let w = tensor_arg(&args[1], "linear", "w")?;
            let bias = if args.len() == 3 {
                Some(tensor_arg(&args[2], "linear", "b")?)
            } else {
                None
            };
            Ok(Value::Tensor(crate::transformer::linear(
                &x,
                &w,
                bias.as_ref(),
            )?))
        }
        "softmax" => {
            check_arity(id, args, &[1])?;
            let x = tensor_arg(&args[0], "softmax", "x")?;
            Ok(Value::Tensor(crate::transformer::softmax_last(&x)))
        }
        "layernorm" => {
            check_arity(id, args, &[1, 2])?;
            let x = tensor_arg(&args[0], "layernorm", "x")?;
            let eps = if args.len() == 2 {
                float_arg(&args[1], "layernorm", "eps")?
            } else {
                crate::transformer::DEFAULT_LAYERNORM_EPS
            };
            Ok(Value::Tensor(crate::transformer::layernorm_last_eps(
                &x, eps,
            )?))
        }
        "layernorm_var" => {
            check_arity(id, args, &[3, 4])?;
            let x = tensor_arg(&args[0], "layernorm_var", "x")?;
            let gamma = tensor_arg(&args[1], "layernorm_var", "gamma")?;
            let beta = tensor_arg(&args[2], "layernorm_var", "beta")?;
            let eps = if args.len() == 4 {
                float_arg(&args[3], "layernorm_var", "eps")?
            } else {
                crate::transformer::DEFAULT_LAYERNORM_EPS
            };
            Ok(Value::Tensor(crate::transformer::layernorm_affine(
                &x, &gamma, &beta, eps,
            )?))
        }
        "batchnorm_var" => {
            check_arity(id, args, &[6, 7, 8])?;
            let x = tensor_arg(&args[0], "batchnorm_var", "x")?;
            let gamma = tensor_arg(&args[1], "batchnorm_var", "gamma")?;
            let beta = tensor_arg(&args[2], "batchnorm_var", "beta")?;
            let mean = tensor_arg(&args[3], "batchnorm_var", "media_run")?;
            let var = tensor_arg(&args[4], "batchnorm_var", "var_run")?;
            let training = bool_arg(&args[5], "batchnorm_var", "entrenamiento")?;
            let eps = if args.len() == 8 {
                float_arg(&args[7], "batchnorm_var", "eps")?
            } else {
                crate::transformer::DEFAULT_LAYERNORM_EPS
            };
            Ok(Value::Tensor(crate::transformer::batchnorm_forward(
                &x, &gamma, &beta, &mean, &var, training, eps,
            )?))
        }
        "layernorm_params" | "batchnorm_params" => Err(format!(
            "{} debe llamarse desde un programa TensorLang (crea variables var(...))",
            id
        )),
        "gelu" => {
            check_arity(id, args, &[1])?;
            let x = tensor_arg(&args[0], "gelu", "x")?;
            Ok(Value::Tensor(crate::transformer::gelu(&x)))
        }
        "sigmoid" => {
            check_arity(id, args, &[1])?;
            let x = tensor_arg(&args[0], "sigmoid", "x")?;
            Ok(Value::Tensor(crate::transformer::sigmoid(&x)))
        }
        "relu" => {
            check_arity(id, args, &[1])?;
            let x = tensor_arg(&args[0], "relu", "x")?;
            Ok(Value::Tensor(crate::transformer::relu(&x)))
        }
        "dropout" => {
            check_arity(id, args, &[2])?;
            let x = tensor_arg(&args[0], "dropout", "x")?;
            let p = float_arg(&args[1], "dropout", "p")?;
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(format!(
                    "dropout: p debe estar en [0, 1), pero se obtuvo {}",
                    p
                ));
            }
            Ok(Value::Tensor(crate::transformer::dropout(&x, p)))
        }
        "attention" => {
            check_arity(id, args, &[3])?;
            let q = tensor_arg(&args[0], "attention", "q")?;
            let k = tensor_arg(&args[1], "attention", "k")?;
            let v = tensor_arg(&args[2], "attention", "v")?;
            Ok(Value::Tensor(crate::transformer::attention(&q, &k, &v)?))
        }
        "attention_causal" => {
            check_arity(id, args, &[3])?;
            let q = tensor_arg(&args[0], "attention_causal", "q")?;
            let k = tensor_arg(&args[1], "attention_causal", "k")?;
            let v = tensor_arg(&args[2], "attention_causal", "v")?;
            Ok(Value::Tensor(crate::transformer::attention_causal(
                &q, &k, &v,
            )?))
        }
        "multihead_attention" => {
            check_arity(id, args, &[4, 5])?;
            let q = tensor_arg(&args[0], "multihead_attention", "q")?;
            let k = tensor_arg(&args[1], "multihead_attention", "k")?;
            let v = tensor_arg(&args[2], "multihead_attention", "v")?;
            let heads = usize_arg(&args[3], "multihead_attention", "heads")?;
            let causal = if args.len() == 5 {
                bool_arg(&args[4], "multihead_attention", "causal")?
            } else {
                false
            };
            Ok(Value::Tensor(crate::transformer::multihead_attention(
                &q, &k, &v, heads, causal,
            )?))
        }
        "causal_mask" => {
            check_arity(id, args, &[1])?;
            let n = usize_arg(&args[0], "causal_mask", "n")?;
            check_dims("transformer.causal_mask", &[("n", n), ("n", n)])?;
            Ok(Value::Tensor(crate::transformer::causal_mask(n)))
        }
        "block" => {
            check_arity(id, args, &[7])?;
            let x = tensor_arg(&args[0], "block", "x")?;
            let wq = tensor_arg(&args[1], "block", "wq")?;
            let wk = tensor_arg(&args[2], "block", "wk")?;
            let wv = tensor_arg(&args[3], "block", "wv")?;
            let wo = tensor_arg(&args[4], "block", "wo")?;
            let w1 = tensor_arg(&args[5], "block", "w1")?;
            let w2 = tensor_arg(&args[6], "block", "w2")?;
            Ok(Value::Tensor(crate::transformer::block(
                &x, &wq, &wk, &wv, &wo, &w1, &w2,
            )?))
        }
        "block_causal" => {
            check_arity(id, args, &[7])?;
            let x = tensor_arg(&args[0], "block_causal", "x")?;
            let wq = tensor_arg(&args[1], "block_causal", "wq")?;
            let wk = tensor_arg(&args[2], "block_causal", "wk")?;
            let wv = tensor_arg(&args[3], "block_causal", "wv")?;
            let wo = tensor_arg(&args[4], "block_causal", "wo")?;
            let w1 = tensor_arg(&args[5], "block_causal", "w1")?;
            let w2 = tensor_arg(&args[6], "block_causal", "w2")?;
            Ok(Value::Tensor(crate::transformer::block_causal(
                &x, &wq, &wk, &wv, &wo, &w1, &w2,
            )?))
        }
        "block_multihead" => {
            check_arity(id, args, &[8, 9])?;
            let x = tensor_arg(&args[0], "block_multihead", "x")?;
            let wq = tensor_arg(&args[1], "block_multihead", "wq")?;
            let wk = tensor_arg(&args[2], "block_multihead", "wk")?;
            let wv = tensor_arg(&args[3], "block_multihead", "wv")?;
            let wo = tensor_arg(&args[4], "block_multihead", "wo")?;
            let w1 = tensor_arg(&args[5], "block_multihead", "w1")?;
            let w2 = tensor_arg(&args[6], "block_multihead", "w2")?;
            let heads = usize_arg(&args[7], "block_multihead", "heads")?;
            let causal = if args.len() == 9 {
                bool_arg(&args[8], "block_multihead", "causal")?
            } else {
                false
            };
            Ok(Value::Tensor(crate::transformer::block_multihead(
                &x, &wq, &wk, &wv, &wo, &w1, &w2, heads, causal,
            )?))
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: {}",
            id,
            FUNCTIONS
                .iter()
                .map(|f| format!("transformer.{}", f))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}
