pub mod bpe;
pub mod computer;
pub mod constructors;
pub mod cuda;
pub mod datos;
pub mod formats;
pub mod geometry;
pub mod hiperbolic;
pub mod hugging_face;
pub mod metrics;
pub mod notebooks;
pub mod optimizers;
pub mod paths;
pub mod processing;
pub mod python;
pub mod time;
pub mod tokenizer;
pub mod transformer;
pub mod vision;

use crate::value::Value;

/// Registro de librerías importables con `collect`.
///
/// Importar es liviano y perezoso: `import` solo devuelve proxies
/// (nombres sin resolver). Nada de la librería se carga/e ejecuta
/// hasta que el código accede a un miembro y lo llama.
pub fn import(name: &str) -> Result<Vec<(String, Value)>, String> {
    match name {
        "computer" => Ok(computer::bindings()),
        "cuda" => Ok(cuda::bindings()),
        "bpe" => Ok(bpe::bindings()),
        "tokenizer" => Ok(tokenizer::bindings()),
        "transformer" => Ok(transformer::bindings()),
        "paths" => Ok(paths::bindings()),
        "processing" => Ok(processing::bindings()),
        "notebooks" => Ok(notebooks::bindings()),
        "python" => Ok(python::bindings()),
        "time" => Ok(time::bindings()),
        "hugging_face" | "huggingface" | "hf" | "HuggingFace" | "charge" | "Charge" => {
            Ok(hugging_face::bindings())
        }
        "data" | "datos" => Ok(datos::bindings()),
        "formats" | "formatos" => Ok(formats::bindings()),
        "constructors" | "constructores" => Ok(constructors::bindings()),
        "vision" => Ok(vision::bindings()),
        "geometry" => Ok(geometry::bindings()),
        "hiperbolic" | "hiperbolica" => Ok(hiperbolic::bindings()),
        "metrics" | "metricas" => Ok(metrics::bindings()),
        "optimizers" | "optimizadores" | "optimizar" => Ok(optimizers::bindings()),
        _ => Err(format!(
            "Librería no encontrada: '{}'. Librerías disponibles: computer, cuda, bpe, tokenizer, transformer, paths, processing, notebooks, python, time, hugging_face, data/datos, formats/formatos, constructors/constructores, vision, geometry, hiperbolic, metrics, optimizers/optimizadores",
            name
        )),
    }
}

/// Resuelve un acceso a miembro sobre un proxy (`computer.gpu`, etc.).
/// Marcar la resolución como "carga" queda en el intérprete.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    if path == "computer" || path.starts_with("computer.") {
        computer::resolve_member(path, member)
    } else if path == "cuda" || path.starts_with("cuda.") {
        cuda::resolve_member(path, member)
    } else if path == "bpe" || path.starts_with("bpe.") {
        bpe::resolve_member(path, member)
    } else if path == "tokenizer" || path.starts_with("tokenizer.") {
        tokenizer::resolve_member(path, member)
    } else if path == "transformer" || path.starts_with("transformer.") {
        transformer::resolve_member(path, member)
    } else if path == "paths" || path.starts_with("paths.") {
        paths::resolve_member(path, member)
    } else if path == "processing" || path.starts_with("processing.") {
        processing::resolve_member(path, member)
    } else if path == "notebooks" || path.starts_with("notebooks.") {
        notebooks::resolve_member(path, member)
    } else if path == "python" {
        python::resolve_member(path, member)
    } else if path == "time" {
        time::resolve_member(path, member)
    } else if path == "hugging_face"
        || path.starts_with("hugging_face.")
        || matches!(
            path,
            "hf" | "HuggingFace" | "huggingface" | "charge" | "Charge"
        )
    {
        hugging_face::resolve_member(path, member)
    } else if path == "data" || path == "datos" || path.starts_with("data.") {
        datos::resolve_member(path, member)
    } else if path == "formats" || path == "formatos" || path.starts_with("formats.") {
        formats::resolve_member(path, member)
    } else if path == "constructors"
        || path == "constructores"
        || path.starts_with("constructors.")
        || path.starts_with("constructores.")
    {
        constructors::resolve_member(path, member)
    } else if path == "vision" || path.starts_with("vision.") {
        vision::resolve_member(path, member)
    } else if path == "geometry" || path.starts_with("geometry.") {
        geometry::resolve_member(path, member)
    } else if path == "hiperbolic" || path.starts_with("hiperbolic.") {
        hiperbolic::resolve_member(path, member)
    } else if path == "metrics" || path.starts_with("metrics.") {
        metrics::resolve_member(path, member)
    } else if path == "optimizers"
        || path == "optimizadores"
        || path == "optimizar"
        || path.starts_with("optimizers.")
    {
        optimizers::resolve_member(path, member)
    } else {
        Err(format!("La librería '{}' no tiene '{}'", path, member))
    }
}

/// Llama una función nativa por su id completo (ej. "computer.os").
/// Recién acá se ejecuta código de la librería.
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    if id.starts_with("computer.") {
        computer::call(id, args)
    } else if id.starts_with("cuda.") {
        cuda::call(id, args)
    } else if id.starts_with("bpe.") {
        bpe::call(id, args)
    } else if id.starts_with("tokenizer.") {
        tokenizer::call(id, args)
    } else if id.starts_with("transformer.") {
        transformer::call(id, args)
    } else if id.starts_with("paths.") {
        paths::call(id, args)
    } else if id.starts_with("processing.") {
        processing::call(id, args)
    } else if id.starts_with("notebooks.") {
        notebooks::call(id, args)
    } else if id.starts_with("python.") {
        python::call(id, args)
    } else if id.starts_with("time.") {
        time::call(id, args)
    } else if id.starts_with("hugging_face.") {
        hugging_face::call(id, args)
    } else if id.starts_with("data.") {
        datos::call(id, args)
    } else if id.starts_with("formats.") {
        formats::call(id, args)
    } else if id.starts_with("constructors.") {
        constructors::call(id, args)
    } else if id.starts_with("vision.") {
        vision::call(id, args)
    } else if id.starts_with("geometry.") {
        geometry::call(id, args)
    } else if id.starts_with("hiperbolic.") {
        hiperbolic::call(id, args)
    } else if id.starts_with("metrics.") {
        metrics::call(id, args)
    } else if id.starts_with("optimizers.") {
        optimizers::call(id, args)
    } else {
        Err(format!("Función de librería no encontrada: '{}'", id))
    }
}

/// Despacha un método sobre un `Value::Tokenizer(id)` a la librería BPE.
pub fn tokenizer_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    tokenizer::tokenizer_method(id, name, args)
}

/// Despacha un método sobre un `Value::Format(id)` a la librería formats.
pub fn format_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    formats::method(id, name, args)
}
