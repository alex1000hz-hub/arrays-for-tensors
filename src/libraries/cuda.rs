//! Librería `cuda`: estado del backend CUDA opcional, al estilo de `time`.
//!
//! API pública (con `collect cuda`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `cuda.available()` / `cuda.disponible()` | `bool` | Hay una GPU NVIDIA usable (con `--features cuda`) |
//! | `cuda.enabled()` / `cuda.activo()` | `bool` | La GPU se está usando ahora (env + runtime) |
//! | `cuda.enable()` / `cuda.activar()` | `bool` | Activa la GPU en runtime; devuelve el nuevo estado |
//! | `cuda.disable()` / `cuda.desactivar()` | `bool` | Desactiva la GPU en runtime; devuelve el nuevo estado |
//! | `cuda.compiled()` / `cuda.compilado()` | `bool` | El binario se compiló con `--features cuda` |
//! | `cuda.name()` / `cuda.nombre()` | `stringt` | Nombre del dispositivo (`"Tesla T4"`) o `""` |
//! | `cuda.count()` / `cuda.dispositivos()` | `number` | Cantidad de dispositivos CUDA detectados |
//! | `cuda.memory()` / `cuda.memoria()` | `Model` | Memoria GPU en bytes: `usada`, `libre`, `total` (error claro sin GPU) |
//! | `cuda.precision()` / `cuda.precision()` | `stringt` | `"f64"` por defecto, `"f32"` con `TENSORLANG_CUDA_F32=1` |
//! | `cuda.info()` / `cuda.informacion()` | `stringt` | Resumen multilínea (incluye el último error, si hay) |
//!
//! Las operaciones grandes (`@`, `+`, `-`, `*`, `/`, `**` y reducciones)
//! usan la GPU automáticamente cuando supera los umbrales, y cualquier
//! fallo cae a CPU: ningún programa necesita saber de CUDA para correr.
//! `enable()`/`disable()` sirven, por ejemplo, para medir CPU vs GPU en
//! el mismo programa. Detalles y variables de entorno en `src/cuda.rs`.

use crate::value::Value;

const CUDA_MEMBERS: &str =
    "available/disponible, enabled/activo, enable/activar, disable/desactivar, compiled/compilado, name/nombre, count/dispositivos, memory/memoria, precision, info/informacion";

/// Bindings que registra `collect cuda`.
///
/// Es solo un proxy liviano: no se inicializa ningún contexto CUDA
/// hasta que el código accede a un miembro y lo llama.
pub fn bindings() -> Vec<(String, Value)> {
    vec![("cuda".to_string(), Value::Library("cuda".to_string()))]
}

/// Resuelve perezosamente un miembro del proxy `cuda`.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("cuda", "available") | ("cuda", "disponible") => "cuda.available",
        ("cuda", "enabled") | ("cuda", "activo") => "cuda.enabled",
        ("cuda", "enable") | ("cuda", "activar") => "cuda.enable",
        ("cuda", "disable") | ("cuda", "desactivar") => "cuda.disable",
        ("cuda", "compiled") | ("cuda", "compilado") => "cuda.compiled",
        ("cuda", "name") | ("cuda", "nombre") => "cuda.name",
        ("cuda", "count") | ("cuda", "dispositivos") => "cuda.count",
        ("cuda", "memory") | ("cuda", "memoria") => "cuda.memory",
        ("cuda", "precision") | ("cuda", "precisión") => "cuda.precision",
        ("cuda", "info") | ("cuda", "informacion") | ("cuda", "información") => "cuda.info",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
                path, member, path, CUDA_MEMBERS
            ));
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

fn expect_no_args(id: &str, args: &[Value]) -> Result<(), String> {
    if !args.is_empty() {
        return Err(format!(
            "'{}' espera 0 argumentos, pero recibió {}",
            id,
            args.len()
        ));
    }
    Ok(())
}

/// Ejecuta una función nativa de esta librería.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    expect_no_args(id, args)?;
    match id {
        "cuda.available" => Ok(Value::Bool(crate::cuda::available())),
        "cuda.enabled" => Ok(Value::Bool(crate::cuda::enabled())),
        "cuda.enable" => {
            crate::cuda::set_enabled(true);
            Ok(Value::Bool(crate::cuda::enabled()))
        }
        "cuda.disable" => {
            crate::cuda::set_enabled(false);
            Ok(Value::Bool(crate::cuda::enabled()))
        }
        "cuda.compiled" => Ok(Value::Bool(crate::cuda::is_compiled())),
        "cuda.name" => Ok(Value::Str(crate::cuda::device_name())),
        "cuda.count" => Ok(Value::Number(crate::cuda::device_count())),
        "cuda.memory" => match crate::cuda::memory() {
            Some(mem) => Ok(Value::Model(vec![
                ("usada".to_string(), Value::Number(mem.used as i64)),
                ("libre".to_string(), Value::Number(mem.free as i64)),
                ("total".to_string(), Value::Number(mem.total as i64)),
                ("used".to_string(), Value::Number(mem.used as i64)),
                ("free".to_string(), Value::Number(mem.free as i64)),
                ("dispositivo".to_string(), Value::Str(crate::cuda::device_name())),
            ])),
            None => Err(
                "cuda.memory: sin GPU usable (compilá con --features cuda y un driver NVIDIA presente)"
                    .to_string(),
            ),
        },
        "cuda.precision" => Ok(Value::Str(
            if crate::cuda::f32_mode() {
                "f32"
            } else {
                "f64"
            }
            .to_string(),
        )),
        "cuda.info" => Ok(Value::Str(crate::cuda::summary())),
        _ => Err(format!(
            "Función de la librería 'cuda' no encontrada: '{}'",
            id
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
    fn bindings_registran_el_proxy() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].0, "cuda");
        assert_eq!(bindings[0].1, Value::Library("cuda".to_string()));
    }

    #[test]
    fn resolve_member_conoce_los_miembros() {
        assert_eq!(
            native_fn(&resolve_member("cuda", "available").unwrap()),
            "cuda.available"
        );
        assert_eq!(
            native_fn(&resolve_member("cuda", "disponible").unwrap()),
            "cuda.available"
        );
        assert_eq!(
            native_fn(&resolve_member("cuda", "nombre").unwrap()),
            "cuda.name"
        );
        assert_eq!(
            native_fn(&resolve_member("cuda", "dispositivos").unwrap()),
            "cuda.count"
        );
        let error = resolve_member("cuda", "noexiste").unwrap_err();
        assert!(error.contains("available/disponible"), "error: {}", error);
    }

    #[test]
    fn llamadas_sin_gpu_devuelven_defaults() {
        // En CI / máquinas sin GPU: available=false, name="", y
        // enable/disable no explotan (solo cambian el estado runtime).
        if crate::cuda::available() {
            return;
        }
        assert_eq!(call("cuda.available", &[]).unwrap(), Value::Bool(false));
        assert!(
            call("cuda.memory", &[]).is_err(),
            "sin GPU, memory debe fallar"
        );
        assert_eq!(call("cuda.name", &[]).unwrap(), Value::Str(String::new()));
        // disable devuelve un bool (el estado global lo comparten otros
        // tests en paralelo, así que no se afirma el valor exacto acá).
        assert!(matches!(call("cuda.disable", &[]).unwrap(), Value::Bool(_)));
        assert!(call("cuda.info", &[]).unwrap() != Value::Nil);
        assert!(call("cuda.available", &[Value::Number(1)]).is_err());
    }
}
