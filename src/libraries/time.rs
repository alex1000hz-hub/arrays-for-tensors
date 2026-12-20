//! Librería `time`: reloj y esperas, al estilo de `time` de Python.
//!
//! API pública (con `collect time`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `time.time()` | `decimal` | Segundos Unix desde 1970-01-01 (como `time.time()` de Python) |
//! | `time.sleep(segundos)` | `nil` | Duerme ese tiempo; acepta enteros y decimales (p. ej. `0.5`) |
//!
//! `time.sleep` acepta `number` o `decimal` y exige un valor finito y no
//! negativo (máximo 1 000 000 s). Devuelve `nil`, igual que `write`.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::value::Value;

const TIME_MEMBERS: &str = "time, sleep";

/// Bindings que registra `collect time`.
///
/// Es solo un proxy liviano: no se ejecuta nada al importar.
pub fn bindings() -> Vec<(String, Value)> {
    vec![("time".to_string(), Value::Library("time".to_string()))]
}

/// Resuelve perezosamente un miembro del proxy `time`.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    match (path, member) {
        ("time", "time") => Ok(Value::NativeFn("time.time".to_string())),
        ("time", "sleep") => Ok(Value::NativeFn("time.sleep".to_string())),
        _ => Err(format!(
            "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
            path, member, path, TIME_MEMBERS
        )),
    }
}

/// Ejecuta una función nativa de esta librería.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "time.time" => {
            if !args.is_empty() {
                return Err(format!(
                    "time.time espera 0 argumentos, pero recibió {}",
                    args.len()
                ));
            }
            Ok(Value::Decimal(unix_now()))
        }
        "time.sleep" => {
            if args.len() != 1 {
                return Err(format!(
                    "time.sleep espera 1 argumento (segundos), pero recibió {}",
                    args.len()
                ));
            }
            let seconds = expect_seconds(&args[0])?;
            std::thread::sleep(Duration::from_secs_f64(seconds));
            Ok(Value::Nil)
        }
        _ => Err(format!(
            "Función de la librería 'time' no encontrada: '{}'",
            id
        )),
    }
}

/// Segundos Unix actuales, con fracción (equivalente a `time.time()`).
pub fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| {
            duration.as_secs() as f64 + duration.subsec_nanos() as f64 / 1_000_000_000.0
        })
        .unwrap_or(0.0)
}

fn expect_seconds(value: &Value) -> Result<f64, String> {
    let seconds = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(dec) => *dec,
        other => {
            return Err(format!(
                "time.sleep espera un número de segundos, pero recibió {}",
                other.type_name()
            ))
        }
    };
    if !seconds.is_finite() {
        return Err("time.sleep espera un número finito de segundos".to_string());
    }
    if seconds < 0.0 {
        return Err(format!(
            "time.sleep espera segundos >= 0, pero recibió {}",
            seconds
        ));
    }
    if seconds > 1_000_000.0 {
        return Err(format!(
            "time.sleep espera como máximo 1000000 segundos, pero recibió {}",
            seconds
        ));
    }
    Ok(seconds)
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
    fn bindings_registran_el_proxy() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].0, "time");
        assert_eq!(bindings[0].1, Value::Library("time".to_string()));
    }

    #[test]
    fn resolve_member_conoce_los_miembros() {
        assert_eq!(
            native_fn(&resolve_member("time", "time").unwrap()),
            "time.time"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "sleep").unwrap()),
            "time.sleep"
        );
        let error = resolve_member("time", "noexiste").unwrap_err();
        assert!(error.contains("time, sleep"), "error: {}", error);
    }

    #[test]
    fn time_devuelve_decimal_positivo() {
        let value = call("time.time", &[]).unwrap();
        match value {
            Value::Decimal(seconds) => assert!(seconds > 0.0, "segundos: {}", seconds),
            other => panic!("se esperaba decimal, se obtuvo {:?}", other),
        }
    }

    #[test]
    fn sleep_cero_y_argumentos_invalidos() {
        assert_eq!(call("time.sleep", &[Value::Number(0)]).unwrap(), Value::Nil);
        assert!(call("time.sleep", &[Value::Number(-1)]).is_err());
        assert!(call("time.sleep", &[Value::Str("1".to_string())]).is_err());
        assert!(call("time.sleep", &[]).is_err());
        assert!(call("time.time", &[Value::Number(1)]).is_err());
    }
}
