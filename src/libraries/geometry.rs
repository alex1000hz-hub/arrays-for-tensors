//! Librería `geometry`: geometría simple en 1D, 2D y 3D, y cuaterniones.
//!
//! `collect geometry` registra proxies livianos; nada se ejecuta hasta
//! llamar una función. No hay tipos nuevos: los puntos y vectores son
//! listas de números (`[x]`, `[x, y]`, `[x, y, z]`; también se acepta un
//! tensor 1D), las figuras son `Model` con campo `tipo`, y un cuaternión
//! es una lista `[w, x, y, z]`.
//!
//! API pública (1D, 2D y 3D):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `punto(x[, y])` / `punto3(x, y, z)` | lista | Arma un punto/vector de 1, 2 o 3 componentes |
//! | `suma(a, b)` / `resta(a, b)` | lista | Suma/resta componente a componente |
//! | `escala(v, factor)` | lista o figura | Multiplica un vector, o escala una figura |
//! | `norma(v)` | `decimal` | Largo del vector |
//! | `normalizar(v)` | lista | Vector unitario en la misma dirección |
//! | `producto_punto(a, b)` | `decimal` | Producto punto |
//! | `distancia(a, b)` | `decimal` | Distancia entre dos puntos |
//! | `punto_medio(a, b)` | lista | Punto medio |
//! | `angulo_entre(a, b)` | `decimal` | Ángulo en grados (0..180) |
//! | `grados_a_radianes(g)` / `radianes_a_grados(r)` | `decimal` | Conversión de ángulos |
//! | `intervalo(a, b)` | `Model` | Intervalo 1D (`desde`, `hasta`, `longitud`) |
//! | `dentro_intervalo(x, intervalo)` | `bool` | Si `x` está entre los extremos (inclusive) |
//! | `interseccion(i1, i2)` | `Model` | Solape de dos intervalos (`vacio` si no se tocan) |
//! | `circulo(x, y, radio)` | `Model` | `centro`, `radio`, `diametro`, `area`, `perimetro` |
//! | `rectangulo(x, y, ancho, alto)` | `Model` | `esquina`, `ancho`, `alto`, `centro`, `area`, `perimetro` |
//! | `triangulo(p1, p2, p3)` | `Model` | `p1`, `p2`, `p3`, `centro`, `area`, `perimetro` |
//! | `segmento(p1, p2)` | `Model` | `desde`, `hasta`, `longitud` |
//! | `dentro_circulo(p, c)` / `dentro_rectangulo(p, r)` / `dentro_triangulo(p, t)` | `bool` | Punto dentro de la figura (el borde cuenta) |
//! | `se_cruzan(a, b)` | `bool` | Si dos rectángulos (o dos cajas 3D) se solapan |
//! | `rotar(p, grados[, centro])` | lista | Rota un punto 2D (sobre el origen o sobre `centro`) |
//! | `esfera(x, y, z, radio)` | `Model` | `centro`, `radio`, `diametro`, `area`, `volumen` |
//! | `caja(x, y, z, ancho, alto, profundidad)` | `Model` | `esquina`, tamaños, `centro`, `area`, `volumen` |
//! | `dentro_esfera(p, e)` / `dentro_caja(p, c)` | `bool` | Punto 3D dentro de la figura |
//! | `trasladar(figura, desplazamiento)` | `Model` | Mueve una figura (vectores de 1, 2 o 3 según la figura) |
//!
//! Cuaterniones (lista `[w, x, y, z]`, multiplicación de Hamilton):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `cuaternion(w, x, y, z)` | lista | Arma (no normaliza) y valida un cuaternión |
//! | `q_multiplicar(a, b)` | lista | Producto de cuaterniones a·b |
//! | `q_conjugado(q)` / `q_inverso(q)` | lista | Conjugado / inverso |
//! | `q_norma(q)` | `decimal` | Norma (1 si es de rotación) |
//! | `q_normalizar(q)` | lista | Cuaternión unitario |
//! | `desde_eje_angulo(eje, grados)` | lista | Rotación alrededor de un eje 3D |
//! | `a_eje_angulo(q)` | `Model` | `eje` (lista) y `angulo` en grados (0..180) |
//! | `girar(punto, q)` | lista | Rota un punto 3D con un cuaternión |
//! | `girar_eje(punto, eje, grados)` | lista | Rota un punto 3D alrededor de un eje |
//! | `desde_euler(rx, ry, rz)` | lista | Euler en grados, orden Z·Y·X (yaw, pitch, roll) |
//! | `a_euler(q)` | `Model` | `x`, `y`, `z` en grados (orden Z·Y·X) |
//! | `slerp(a, b, t)` | lista | Interpola entre dos rotaciones (t entre 0 y 1) |

use crate::tensor::Tensor;
use crate::value::Value;

const PI: f64 = std::f64::consts::PI;
const EPS: f64 = 1e-9;
const MEMBERS: &str = "punto, punto3, suma, resta, escala, norma, normalizar, producto_punto, distancia, punto_medio, angulo_entre, grados_a_radianes, radianes_a_grados, intervalo, dentro_intervalo, interseccion, circulo, rectangulo, triangulo, segmento, dentro_circulo, dentro_rectangulo, dentro_triangulo, se_cruzan, rotar, esfera, caja, dentro_esfera, dentro_caja, trasladar, cuaternion, q_multiplicar, q_conjugado, q_inverso, q_norma, q_normalizar, desde_eje_angulo, a_eje_angulo, girar, girar_eje, desde_euler, a_euler, slerp";

// ---------------------------------------------------------------------------
// Bindings y resolución (proxy lazy, como el resto de librerías)
// ---------------------------------------------------------------------------

pub fn bindings() -> Vec<(String, Value)> {
    vec![(
        "geometry".to_string(),
        Value::Library("geometry".to_string()),
    )]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("geometry", "punto") | ("geometry", "point") => "geometry.punto",
        ("geometry", "punto3") | ("geometry", "point3") => "geometry.punto3",
        ("geometry", "suma") | ("geometry", "add") => "geometry.suma",
        ("geometry", "resta") | ("geometry", "sub") => "geometry.resta",
        ("geometry", "escala") | ("geometry", "scale") | ("geometry", "escalar") => {
            "geometry.escala"
        }
        ("geometry", "norma") | ("geometry", "length") | ("geometry", "magnitude") => {
            "geometry.norma"
        }
        ("geometry", "normalizar") | ("geometry", "normalize") => "geometry.normalizar",
        ("geometry", "producto_punto") | ("geometry", "dot") => "geometry.producto_punto",
        ("geometry", "distancia") | ("geometry", "distance") => "geometry.distancia",
        ("geometry", "punto_medio") | ("geometry", "midpoint") => "geometry.punto_medio",
        ("geometry", "angulo_entre") | ("geometry", "angle_between") => "geometry.angulo_entre",
        ("geometry", "grados_a_radianes") | ("geometry", "to_radians") => {
            "geometry.grados_a_radianes"
        }
        ("geometry", "radianes_a_grados") | ("geometry", "to_degrees") => {
            "geometry.radianes_a_grados"
        }
        ("geometry", "intervalo") | ("geometry", "interval") => "geometry.intervalo",
        ("geometry", "dentro_intervalo") => "geometry.dentro_intervalo",
        ("geometry", "interseccion") | ("geometry", "intersection") => "geometry.interseccion",
        ("geometry", "circulo") | ("geometry", "circle") => "geometry.circulo",
        ("geometry", "rectangulo") | ("geometry", "rectangle") => "geometry.rectangulo",
        ("geometry", "triangulo") | ("geometry", "triangle") => "geometry.triangulo",
        ("geometry", "segmento") | ("geometry", "segment") => "geometry.segmento",
        ("geometry", "dentro_circulo") => "geometry.dentro_circulo",
        ("geometry", "dentro_rectangulo") => "geometry.dentro_rectangulo",
        ("geometry", "dentro_triangulo") => "geometry.dentro_triangulo",
        ("geometry", "se_cruzan") | ("geometry", "intersects") => "geometry.se_cruzan",
        ("geometry", "rotar") | ("geometry", "rotate") => "geometry.rotar",
        ("geometry", "esfera") | ("geometry", "sphere") => "geometry.esfera",
        ("geometry", "caja") | ("geometry", "box") => "geometry.caja",
        ("geometry", "dentro_esfera") => "geometry.dentro_esfera",
        ("geometry", "dentro_caja") => "geometry.dentro_caja",
        ("geometry", "trasladar") | ("geometry", "translate") => "geometry.trasladar",
        ("geometry", "cuaternion") | ("geometry", "quaternion") => "geometry.cuaternion",
        ("geometry", "q_multiply")
        | ("geometry", "q_multiplicar")
        | ("geometry", "multiplicar") => "geometry.q_multiplicar",
        ("geometry", "q_conjugate") | ("geometry", "q_conjugado") | ("geometry", "conjugado") => {
            "geometry.q_conjugado"
        }
        ("geometry", "q_inverse") | ("geometry", "q_inverso") | ("geometry", "inverso") => {
            "geometry.q_inverso"
        }
        ("geometry", "q_norm") | ("geometry", "q_norma") | ("geometry", "norma_q") => {
            "geometry.q_norma"
        }
        ("geometry", "q_normalize") | ("geometry", "q_normalizar") => "geometry.q_normalizar",
        ("geometry", "desde_eje_angulo") | ("geometry", "from_axis_angle") => {
            "geometry.desde_eje_angulo"
        }
        ("geometry", "a_eje_angulo") | ("geometry", "to_axis_angle") => "geometry.a_eje_angulo",
        ("geometry", "girar") | ("geometry", "rotate_vector") => "geometry.girar",
        ("geometry", "girar_eje") | ("geometry", "rotate_axis") => "geometry.girar_eje",
        ("geometry", "desde_euler") | ("geometry", "from_euler") => "geometry.desde_euler",
        ("geometry", "a_euler") | ("geometry", "to_euler") => "geometry.a_euler",
        ("geometry", "slerp") | ("geometry", "interpolar") => "geometry.slerp",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en 'geometry': {}",
                path, member, MEMBERS
            ))
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

// ---------------------------------------------------------------------------
// Helpers de argumentos y conversión a vectores
// ---------------------------------------------------------------------------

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

fn expect_arity_range(name: &str, args: &[Value], min: usize, max: usize) -> Result<(), String> {
    if args.len() < min || args.len() > max {
        return Err(format!(
            "'{}' espera entre {} y {} argumentos, pero recibió {}",
            name,
            min,
            max,
            args.len()
        ));
    }
    Ok(())
}

fn value_to_f64(value: &Value, what: &str) -> Result<f64, String> {
    let number = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(decimal) => *decimal,
        other => {
            return Err(format!(
                "{} debe ser un número, pero se obtuvo {}",
                what,
                other.type_name()
            ))
        }
    };
    if !number.is_finite() {
        return Err(format!(
            "{} debe ser un número finito, pero se obtuvo {}",
            what, number
        ));
    }
    Ok(number)
}

fn expect_vec(value: &Value, what: &str) -> Result<Vec<f64>, String> {
    let numbers: Vec<f64> = match value {
        Value::List(items) => items
            .iter()
            .map(|item| value_to_f64(item, what))
            .collect::<Result<Vec<f64>, String>>()?,
        Value::Tensor(tensor) => collect_tensor(tensor, what)?,
        Value::Var(handle) => collect_tensor(&handle.borrow().data, what)?,
        other => {
            return Err(format!(
                "{} debe ser una lista de números (un punto), pero se obtuvo {}",
                what,
                other.type_name()
            ))
        }
    };
    if numbers.is_empty() {
        return Err(format!("{} no puede ser una lista vacía", what));
    }
    Ok(numbers)
}

fn collect_tensor(tensor: &Tensor, what: &str) -> Result<Vec<f64>, String> {
    if tensor.ndim() != 1 {
        return Err(format!(
            "{} debe ser 1D (una lista de números), pero su forma es {}",
            what,
            crate::tensor::format_shape(tensor.shape())
        ));
    }
    let mut out = Vec::with_capacity(tensor.numel());
    for &item in tensor.data() {
        if !item.is_finite() {
            return Err(format!("{} tiene un valor no finito", what));
        }
        out.push(item);
    }
    Ok(out)
}

fn expect_vec_dim(value: &Value, what: &str, dim: usize) -> Result<Vec<f64>, String> {
    let vec = expect_vec(value, what)?;
    if vec.len() != dim {
        return Err(format!(
            "{} debe tener {} componente(s), pero tiene {}",
            what,
            dim,
            vec.len()
        ));
    }
    Ok(vec)
}

fn expect_vec_1_to_3(value: &Value, what: &str) -> Result<Vec<f64>, String> {
    let vec = expect_vec(value, what)?;
    if vec.len() > 3 {
        return Err(format!(
            "{} tiene {} componentes; geometry trabaja en 1D, 2D y 3D (máximo 3)",
            what,
            vec.len()
        ));
    }
    Ok(vec)
}

fn to_list(vec: &[f64]) -> Value {
    Value::List(vec.iter().map(|&n| Value::Decimal(n)).collect())
}

fn num(number: f64) -> Value {
    Value::Decimal(number)
}

fn vec_norm(vec: &[f64]) -> f64 {
    vec.iter().map(|n| n * n).sum::<f64>().sqrt()
}

fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn check_same_dim(a: &[f64], b: &[f64], what: &str) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!(
            "{}: los vectores deben tener la misma dimensión ({} y {})",
            what,
            a.len(),
            b.len()
        ));
    }
    Ok(())
}

fn positive(value: f64, what: &str) -> Result<f64, String> {
    if value <= 0.0 {
        return Err(format!(
            "{} debe ser mayor que cero (se obtuvo {})",
            what, value
        ));
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// Figuras como Model (constructoras y acceso a campos)
// ---------------------------------------------------------------------------

fn model(fields: Vec<(&str, Value)>) -> Value {
    Value::Model(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

fn make_circulo(cx: f64, cy: f64, radio: f64) -> Value {
    model(vec![
        ("tipo", Value::Str("circulo".to_string())),
        ("centro", to_list(&[cx, cy])),
        ("radio", num(radio)),
        ("diametro", num(2.0 * radio)),
        ("area", num(PI * radio * radio)),
        ("perimetro", num(2.0 * PI * radio)),
    ])
}

fn make_rectangulo(x: f64, y: f64, ancho: f64, alto: f64) -> Value {
    model(vec![
        ("tipo", Value::Str("rectangulo".to_string())),
        ("esquina", to_list(&[x, y])),
        ("ancho", num(ancho)),
        ("alto", num(alto)),
        ("centro", to_list(&[x + ancho / 2.0, y + alto / 2.0])),
        ("area", num(ancho * alto)),
        ("perimetro", num(2.0 * (ancho + alto))),
    ])
}

fn dist2(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn make_triangulo(p1: &[f64], p2: &[f64], p3: &[f64]) -> Value {
    let area = ((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1])).abs() / 2.0;
    let perimetro = dist2(p1, p2) + dist2(p2, p3) + dist2(p3, p1);
    let centro = [(p1[0] + p2[0] + p3[0]) / 3.0, (p1[1] + p2[1] + p3[1]) / 3.0];
    model(vec![
        ("tipo", Value::Str("triangulo".to_string())),
        ("p1", to_list(p1)),
        ("p2", to_list(p2)),
        ("p3", to_list(p3)),
        ("centro", to_list(&centro)),
        ("area", num(area)),
        ("perimetro", num(perimetro)),
    ])
}

fn make_segmento(p1: &[f64], p2: &[f64]) -> Value {
    model(vec![
        ("tipo", Value::Str("segmento".to_string())),
        ("desde", to_list(p1)),
        ("hasta", to_list(p2)),
        ("longitud", num(dist2(p1, p2))),
    ])
}

fn make_esfera(cx: f64, cy: f64, cz: f64, radio: f64) -> Value {
    model(vec![
        ("tipo", Value::Str("esfera".to_string())),
        ("centro", to_list(&[cx, cy, cz])),
        ("radio", num(radio)),
        ("diametro", num(2.0 * radio)),
        ("area", num(4.0 * PI * radio * radio)),
        ("volumen", num(4.0 * PI * radio * radio * radio / 3.0)),
    ])
}

fn make_caja(x: f64, y: f64, z: f64, ancho: f64, alto: f64, profundidad: f64) -> Value {
    model(vec![
        ("tipo", Value::Str("caja".to_string())),
        ("esquina", to_list(&[x, y, z])),
        ("ancho", num(ancho)),
        ("alto", num(alto)),
        ("profundidad", num(profundidad)),
        (
            "centro",
            to_list(&[x + ancho / 2.0, y + alto / 2.0, z + profundidad / 2.0]),
        ),
        (
            "area",
            num(2.0 * (ancho * alto + ancho * profundidad + alto * profundidad)),
        ),
        ("volumen", num(ancho * alto * profundidad)),
    ])
}

fn make_intervalo(a: f64, b: f64) -> Value {
    let (desde, hasta) = if a <= b { (a, b) } else { (b, a) };
    model(vec![
        ("tipo", Value::Str("intervalo".to_string())),
        ("desde", num(desde)),
        ("hasta", num(hasta)),
        ("longitud", num(hasta - desde)),
    ])
}

fn figure_fields<'a>(value: &'a Value, what: &str) -> Result<&'a Vec<(String, Value)>, String> {
    match value {
        Value::Model(fields) => Ok(fields),
        other => Err(format!(
            "{} espera una figura (Model), pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

fn field_value<'a>(fields: &'a [(String, Value)], key: &str) -> Result<&'a Value, String> {
    fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
        .ok_or_else(|| format!("la figura no tiene el campo '{}'", key))
}

fn figure_tipo(fields: &[(String, Value)], what: &str) -> Result<String, String> {
    match field_value(fields, "tipo")? {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{}: el campo 'tipo' debe ser stringt, pero es {}",
            what,
            other.type_name()
        )),
    }
}

fn figure_num(fields: &[(String, Value)], key: &str, what: &str) -> Result<f64, String> {
    value_to_f64(field_value(fields, key)?, what)
}

fn figure_vec_dim(
    fields: &[(String, Value)],
    key: &str,
    dim: usize,
    what: &str,
) -> Result<Vec<f64>, String> {
    expect_vec_dim(field_value(fields, key)?, what, dim)
}

fn expect_tipo(fields: &[(String, Value)], expected: &str, what: &str) -> Result<(), String> {
    let tipo = figure_tipo(fields, what)?;
    if tipo != expected {
        return Err(format!(
            "{} espera una figura de tipo '{}', pero se obtuvo '{}'",
            what, expected, tipo
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Cuaterniones: [w, x, y, z], multiplicación de Hamilton
// ---------------------------------------------------------------------------

type Quat = [f64; 4];

fn expect_quat(value: &Value, what: &str) -> Result<Quat, String> {
    let vec = expect_vec_dim(value, what, 4)?;
    Ok([vec[0], vec[1], vec[2], vec[3]])
}

fn quat_to_value(q: &Quat) -> Value {
    to_list(q)
}

fn quat_mul(a: &Quat, b: &Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_norm(q: &Quat) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

fn quat_normalized(q: &Quat, what: &str) -> Result<Quat, String> {
    let norm = quat_norm(q);
    if norm <= EPS {
        return Err(format!(
            "{}: el cuaternión es cero y no se puede normalizar",
            what
        ));
    }
    Ok([q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm])
}

fn quat_from_axis_angle(axis: &[f64], grados: f64, what: &str) -> Result<Quat, String> {
    let norm = vec_norm(axis);
    if norm <= EPS {
        return Err(format!("{}: el eje es el vector cero", what));
    }
    let half = grados.to_radians() / 2.0;
    let s = half.sin() / norm;
    Ok([half.cos(), axis[0] * s, axis[1] * s, axis[2] * s])
}

fn cross3(a: &[f64], b: &[f64]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn quat_rotate_vec(q: &Quat, v: &[f64]) -> [f64; 3] {
    // v' = v + 2·w·(qv × v) + 2·qv × (qv × v), con q unitario.
    let qv = [q[1], q[2], q[3]];
    let t = cross3(&qv, v);
    let c = cross3(&qv, &t);
    [
        v[0] + 2.0 * (q[0] * t[0] + c[0]),
        v[1] + 2.0 * (q[0] * t[1] + c[1]),
        v[2] + 2.0 * (q[0] * t[2] + c[2]),
    ]
}

fn quat_from_euler(rx: f64, ry: f64, rz: f64) -> Quat {
    // Orden Z·Y·X: primero roll (X), después pitch (Y), al final yaw (Z).
    let qx = quat_from_axis_angle(&[1.0, 0.0, 0.0], rx, "geometry.desde_euler")
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let qy = quat_from_axis_angle(&[0.0, 1.0, 0.0], ry, "geometry.desde_euler")
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let qz = quat_from_axis_angle(&[0.0, 0.0, 1.0], rz, "geometry.desde_euler")
        .unwrap_or([1.0, 0.0, 0.0, 0.0]);
    quat_mul(&qz, &quat_mul(&qy, &qx))
}

fn quat_to_euler(q: &Quat) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()]
}

fn quat_slerp(a: &Quat, b: &Quat, t: f64) -> Quat {
    let (qa, mut qb) = (*a, *b);
    let mut dot: f64 = qa.iter().zip(qb.iter()).map(|(x, y)| x * y).sum();
    if dot < 0.0 {
        for component in qb.iter_mut() {
            *component = -*component;
        }
        dot = -dot;
    }
    dot = dot.clamp(-1.0, 1.0);
    if dot > 0.9995 {
        let mut out = [0.0; 4];
        for i in 0..4 {
            out[i] = qa[i] + t * (qb[i] - qa[i]);
        }
        let norm = quat_norm(&out);
        if norm > EPS {
            for component in out.iter_mut() {
                *component /= norm;
            }
        }
        return out;
    }
    let theta = dot.acos();
    let sin_theta = theta.sin();
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    [
        wa * qa[0] + wb * qb[0],
        wa * qa[1] + wb * qb[1],
        wa * qa[2] + wb * qb[2],
        wa * qa[3] + wb * qb[3],
    ]
}

// ---------------------------------------------------------------------------
// Rotación 2D y punto en triángulo (helpers puros)
// ---------------------------------------------------------------------------

fn rotate2d(p: &[f64], grados: f64, centro: &[f64]) -> [f64; 2] {
    let rad = grados.to_radians();
    let (sin, cos) = rad.sin_cos();
    let dx = p[0] - centro[0];
    let dy = p[1] - centro[1];
    [
        centro[0] + dx * cos - dy * sin,
        centro[1] + dx * sin + dy * cos,
    ]
}

fn cross2(origin: &[f64], a: &[f64], b: &[f64]) -> f64 {
    (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])
}

fn point_in_triangle(p: &[f64], a: &[f64], b: &[f64], c: &[f64]) -> bool {
    let d1 = cross2(a, b, p);
    let d2 = cross2(b, c, p);
    let d3 = cross2(c, a, p);
    let has_negative = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
    let has_positive = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
    !(has_negative && has_positive)
}

// ---------------------------------------------------------------------------
// Funciones de módulo
// ---------------------------------------------------------------------------

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "geometry.punto" => {
            expect_arity_range("geometry.punto", args, 1, 2)?;
            let mut coords = Vec::with_capacity(args.len());
            for arg in args {
                coords.push(value_to_f64(arg, "geometry.punto: cada coordenada")?);
            }
            Ok(to_list(&coords))
        }
        "geometry.punto3" => {
            expect_arity("geometry.punto3", args, 3)?;
            let mut coords = Vec::with_capacity(3);
            for arg in args {
                coords.push(value_to_f64(arg, "geometry.punto3: cada coordenada")?);
            }
            Ok(to_list(&coords))
        }
        "geometry.suma" | "geometry.resta" => {
            let what = id;
            expect_arity(what, args, 2)?;
            let a = expect_vec_1_to_3(&args[0], what)?;
            let b = expect_vec_1_to_3(&args[1], what)?;
            check_same_dim(&a, &b, what)?;
            let is_add = id == "geometry.suma";
            let out: Vec<f64> = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| if is_add { x + y } else { x - y })
                .collect();
            Ok(to_list(&out))
        }
        "geometry.escala" => {
            expect_arity("geometry.escala", args, 2)?;
            let factor = value_to_f64(&args[1], "geometry.escala: el factor")?;
            match &args[0] {
                Value::Model(fields) => scale_figure(fields, factor),
                other => {
                    let vec = expect_vec_1_to_3(other, "geometry.escala")?;
                    Ok(to_list(
                        &vec.iter().map(|n| n * factor).collect::<Vec<f64>>(),
                    ))
                }
            }
        }
        "geometry.norma" => {
            expect_arity("geometry.norma", args, 1)?;
            let vec = expect_vec_1_to_3(&args[0], "geometry.norma")?;
            Ok(num(vec_norm(&vec)))
        }
        "geometry.normalizar" => {
            expect_arity("geometry.normalizar", args, 1)?;
            let vec = expect_vec_1_to_3(&args[0], "geometry.normalizar")?;
            let norm = vec_norm(&vec);
            if norm <= EPS {
                return Err("geometry.normalizar: el vector cero no tiene dirección".to_string());
            }
            Ok(to_list(&vec.iter().map(|n| n / norm).collect::<Vec<f64>>()))
        }
        "geometry.producto_punto" => {
            expect_arity("geometry.producto_punto", args, 2)?;
            let a = expect_vec_1_to_3(&args[0], "geometry.producto_punto")?;
            let b = expect_vec_1_to_3(&args[1], "geometry.producto_punto")?;
            check_same_dim(&a, &b, "geometry.producto_punto")?;
            Ok(num(vec_dot(&a, &b)))
        }
        "geometry.distancia" => {
            expect_arity("geometry.distancia", args, 2)?;
            let a = expect_vec_1_to_3(&args[0], "geometry.distancia")?;
            let b = expect_vec_1_to_3(&args[1], "geometry.distancia")?;
            check_same_dim(&a, &b, "geometry.distancia")?;
            Ok(num(dist2(&a, &b)))
        }
        "geometry.punto_medio" => {
            expect_arity("geometry.punto_medio", args, 2)?;
            let a = expect_vec_1_to_3(&args[0], "geometry.punto_medio")?;
            let b = expect_vec_1_to_3(&args[1], "geometry.punto_medio")?;
            check_same_dim(&a, &b, "geometry.punto_medio")?;
            Ok(to_list(
                &a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x + y) / 2.0)
                    .collect::<Vec<f64>>(),
            ))
        }
        "geometry.angulo_entre" => {
            expect_arity("geometry.angulo_entre", args, 2)?;
            let a = expect_vec_1_to_3(&args[0], "geometry.angulo_entre")?;
            let b = expect_vec_1_to_3(&args[1], "geometry.angulo_entre")?;
            check_same_dim(&a, &b, "geometry.angulo_entre")?;
            let (na, nb) = (vec_norm(&a), vec_norm(&b));
            if na <= EPS || nb <= EPS {
                return Err(
                    "geometry.angulo_entre: el ángulo con el vector cero no está definido"
                        .to_string(),
                );
            }
            let cos = (vec_dot(&a, &b) / (na * nb)).clamp(-1.0, 1.0);
            Ok(num(cos.acos().to_degrees()))
        }
        "geometry.grados_a_radianes" => {
            expect_arity("geometry.grados_a_radianes", args, 1)?;
            Ok(num(
                value_to_f64(&args[0], "geometry.grados_a_radianes")?.to_radians()
            ))
        }
        "geometry.radianes_a_grados" => {
            expect_arity("geometry.radianes_a_grados", args, 1)?;
            Ok(num(
                value_to_f64(&args[0], "geometry.radianes_a_grados")?.to_degrees()
            ))
        }
        "geometry.intervalo" => {
            expect_arity("geometry.intervalo", args, 2)?;
            let a = value_to_f64(&args[0], "geometry.intervalo: el primer extremo")?;
            let b = value_to_f64(&args[1], "geometry.intervalo: el segundo extremo")?;
            Ok(make_intervalo(a, b))
        }
        "geometry.dentro_intervalo" => {
            expect_arity("geometry.dentro_intervalo", args, 2)?;
            let x = value_to_f64(&args[0], "geometry.dentro_intervalo: el valor")?;
            let fields = figure_fields(&args[1], "geometry.dentro_intervalo")?;
            expect_tipo(fields, "intervalo", "geometry.dentro_intervalo")?;
            let desde = figure_num(fields, "desde", "geometry.dentro_intervalo")?;
            let hasta = figure_num(fields, "hasta", "geometry.dentro_intervalo")?;
            Ok(Value::Bool(x >= desde - EPS && x <= hasta + EPS))
        }
        "geometry.interseccion" => {
            expect_arity("geometry.interseccion", args, 2)?;
            let first = figure_fields(&args[0], "geometry.interseccion")?;
            expect_tipo(first, "intervalo", "geometry.interseccion")?;
            let second = figure_fields(&args[1], "geometry.interseccion")?;
            expect_tipo(second, "intervalo", "geometry.interseccion")?;
            let desde = figure_num(first, "desde", "geometry.interseccion")?.max(figure_num(
                second,
                "desde",
                "geometry.interseccion",
            )?);
            let hasta = figure_num(first, "hasta", "geometry.interseccion")?.min(figure_num(
                second,
                "hasta",
                "geometry.interseccion",
            )?);
            Ok(model(vec![
                ("tipo", Value::Str("intervalo".to_string())),
                ("desde", num(desde)),
                ("hasta", num(hasta)),
                ("longitud", num((hasta - desde).max(0.0))),
                ("vacio", Value::Bool(hasta < desde)),
            ]))
        }
        "geometry.circulo" => {
            expect_arity("geometry.circulo", args, 3)?;
            let cx = value_to_f64(&args[0], "geometry.circulo: el centro x")?;
            let cy = value_to_f64(&args[1], "geometry.circulo: el centro y")?;
            let radio = positive(
                value_to_f64(&args[2], "geometry.circulo: el radio")?,
                "geometry.circulo: el radio",
            )?;
            Ok(make_circulo(cx, cy, radio))
        }
        "geometry.rectangulo" => {
            expect_arity("geometry.rectangulo", args, 4)?;
            let x = value_to_f64(&args[0], "geometry.rectangulo: la esquina x")?;
            let y = value_to_f64(&args[1], "geometry.rectangulo: la esquina y")?;
            let ancho = positive(
                value_to_f64(&args[2], "geometry.rectangulo: el ancho")?,
                "geometry.rectangulo: el ancho",
            )?;
            let alto = positive(
                value_to_f64(&args[3], "geometry.rectangulo: el alto")?,
                "geometry.rectangulo: el alto",
            )?;
            Ok(make_rectangulo(x, y, ancho, alto))
        }
        "geometry.triangulo" => {
            expect_arity("geometry.triangulo", args, 3)?;
            let p1 = expect_vec_dim(&args[0], "geometry.triangulo: p1", 2)?;
            let p2 = expect_vec_dim(&args[1], "geometry.triangulo: p2", 2)?;
            let p3 = expect_vec_dim(&args[2], "geometry.triangulo: p3", 2)?;
            Ok(make_triangulo(&p1, &p2, &p3))
        }
        "geometry.segmento" => {
            expect_arity("geometry.segmento", args, 2)?;
            let p1 = expect_vec_1_to_3(&args[0], "geometry.segmento: desde")?;
            let p2 = expect_vec_1_to_3(&args[1], "geometry.segmento: hasta")?;
            check_same_dim(&p1, &p2, "geometry.segmento")?;
            Ok(make_segmento(&p1, &p2))
        }
        "geometry.dentro_circulo" => {
            expect_arity("geometry.dentro_circulo", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.dentro_circulo: el punto", 2)?;
            let fields = figure_fields(&args[1], "geometry.dentro_circulo")?;
            expect_tipo(fields, "circulo", "geometry.dentro_circulo")?;
            let centro = figure_vec_dim(fields, "centro", 2, "geometry.dentro_circulo")?;
            let radio = figure_num(fields, "radio", "geometry.dentro_circulo")?;
            Ok(Value::Bool(dist2(&p, &centro) <= radio + EPS))
        }
        "geometry.dentro_rectangulo" => {
            expect_arity("geometry.dentro_rectangulo", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.dentro_rectangulo: el punto", 2)?;
            let fields = figure_fields(&args[1], "geometry.dentro_rectangulo")?;
            expect_tipo(fields, "rectangulo", "geometry.dentro_rectangulo")?;
            let esquina = figure_vec_dim(fields, "esquina", 2, "geometry.dentro_rectangulo")?;
            let ancho = figure_num(fields, "ancho", "geometry.dentro_rectangulo")?;
            let alto = figure_num(fields, "alto", "geometry.dentro_rectangulo")?;
            Ok(Value::Bool(
                p[0] >= esquina[0] - EPS
                    && p[0] <= esquina[0] + ancho + EPS
                    && p[1] >= esquina[1] - EPS
                    && p[1] <= esquina[1] + alto + EPS,
            ))
        }
        "geometry.dentro_triangulo" => {
            expect_arity("geometry.dentro_triangulo", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.dentro_triangulo: el punto", 2)?;
            let fields = figure_fields(&args[1], "geometry.dentro_triangulo")?;
            expect_tipo(fields, "triangulo", "geometry.dentro_triangulo")?;
            let p1 = figure_vec_dim(fields, "p1", 2, "geometry.dentro_triangulo")?;
            let p2 = figure_vec_dim(fields, "p2", 2, "geometry.dentro_triangulo")?;
            let p3 = figure_vec_dim(fields, "p3", 2, "geometry.dentro_triangulo")?;
            Ok(Value::Bool(point_in_triangle(&p, &p1, &p2, &p3)))
        }
        "geometry.se_cruzan" => {
            expect_arity("geometry.se_cruzan", args, 2)?;
            let first = figure_fields(&args[0], "geometry.se_cruzan")?;
            let second = figure_fields(&args[1], "geometry.se_cruzan")?;
            let (tipo_a, tipo_b) = (
                figure_tipo(first, "geometry.se_cruzan")?,
                figure_tipo(second, "geometry.se_cruzan")?,
            );
            let crosses = if tipo_a == "rectangulo" && tipo_b == "rectangulo" {
                let (ea, eb) = (
                    figure_vec_dim(first, "esquina", 2, "geometry.se_cruzan")?,
                    figure_vec_dim(second, "esquina", 2, "geometry.se_cruzan")?,
                );
                let (aa, ab) = (
                    figure_num(first, "ancho", "geometry.se_cruzan")?,
                    figure_num(second, "ancho", "geometry.se_cruzan")?,
                );
                let (ha, hb) = (
                    figure_num(first, "alto", "geometry.se_cruzan")?,
                    figure_num(second, "alto", "geometry.se_cruzan")?,
                );
                ea[0] <= eb[0] + ab + EPS
                    && eb[0] <= ea[0] + aa + EPS
                    && ea[1] <= eb[1] + hb + EPS
                    && eb[1] <= ea[1] + ha + EPS
            } else if tipo_a == "caja" && tipo_b == "caja" {
                let (ea, eb) = (
                    figure_vec_dim(first, "esquina", 3, "geometry.se_cruzan")?,
                    figure_vec_dim(second, "esquina", 3, "geometry.se_cruzan")?,
                );
                let dims_a = [
                    figure_num(first, "ancho", "geometry.se_cruzan")?,
                    figure_num(first, "alto", "geometry.se_cruzan")?,
                    figure_num(first, "profundidad", "geometry.se_cruzan")?,
                ];
                let dims_b = [
                    figure_num(second, "ancho", "geometry.se_cruzan")?,
                    figure_num(second, "alto", "geometry.se_cruzan")?,
                    figure_num(second, "profundidad", "geometry.se_cruzan")?,
                ];
                (0..3).all(|i| ea[i] <= eb[i] + dims_b[i] + EPS && eb[i] <= ea[i] + dims_a[i] + EPS)
            } else {
                return Err(format!(
                    "geometry.se_cruzan espera dos rectangulos o dos cajas; se obtuvo '{}' y '{}'",
                    tipo_a, tipo_b
                ));
            };
            Ok(Value::Bool(crosses))
        }
        "geometry.rotar" => {
            expect_arity_range("geometry.rotar", args, 2, 3)?;
            let p = expect_vec_dim(&args[0], "geometry.rotar: el punto", 2)?;
            let grados = value_to_f64(&args[1], "geometry.rotar: los grados")?;
            let centro = match args.get(2) {
                Some(value) => expect_vec_dim(value, "geometry.rotar: el centro", 2)?,
                None => vec![0.0, 0.0],
            };
            Ok(to_list(&rotate2d(&p, grados, &centro)))
        }
        "geometry.esfera" => {
            expect_arity("geometry.esfera", args, 4)?;
            let cx = value_to_f64(&args[0], "geometry.esfera: el centro x")?;
            let cy = value_to_f64(&args[1], "geometry.esfera: el centro y")?;
            let cz = value_to_f64(&args[2], "geometry.esfera: el centro z")?;
            let radio = positive(
                value_to_f64(&args[3], "geometry.esfera: el radio")?,
                "geometry.esfera: el radio",
            )?;
            Ok(make_esfera(cx, cy, cz, radio))
        }
        "geometry.caja" => {
            expect_arity("geometry.caja", args, 6)?;
            let x = value_to_f64(&args[0], "geometry.caja: la esquina x")?;
            let y = value_to_f64(&args[1], "geometry.caja: la esquina y")?;
            let z = value_to_f64(&args[2], "geometry.caja: la esquina z")?;
            let ancho = positive(
                value_to_f64(&args[3], "geometry.caja: el ancho")?,
                "geometry.caja: el ancho",
            )?;
            let alto = positive(
                value_to_f64(&args[4], "geometry.caja: el alto")?,
                "geometry.caja: el alto",
            )?;
            let profundidad = positive(
                value_to_f64(&args[5], "geometry.caja: la profundidad")?,
                "geometry.caja: la profundidad",
            )?;
            Ok(make_caja(x, y, z, ancho, alto, profundidad))
        }
        "geometry.dentro_esfera" => {
            expect_arity("geometry.dentro_esfera", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.dentro_esfera: el punto", 3)?;
            let fields = figure_fields(&args[1], "geometry.dentro_esfera")?;
            expect_tipo(fields, "esfera", "geometry.dentro_esfera")?;
            let centro = figure_vec_dim(fields, "centro", 3, "geometry.dentro_esfera")?;
            let radio = figure_num(fields, "radio", "geometry.dentro_esfera")?;
            Ok(Value::Bool(dist2(&p, &centro) <= radio + EPS))
        }
        "geometry.dentro_caja" => {
            expect_arity("geometry.dentro_caja", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.dentro_caja: el punto", 3)?;
            let fields = figure_fields(&args[1], "geometry.dentro_caja")?;
            expect_tipo(fields, "caja", "geometry.dentro_caja")?;
            let esquina = figure_vec_dim(fields, "esquina", 3, "geometry.dentro_caja")?;
            let dims = [
                figure_num(fields, "ancho", "geometry.dentro_caja")?,
                figure_num(fields, "alto", "geometry.dentro_caja")?,
                figure_num(fields, "profundidad", "geometry.dentro_caja")?,
            ];
            Ok(Value::Bool((0..3).all(|i| {
                p[i] >= esquina[i] - EPS && p[i] <= esquina[i] + dims[i] + EPS
            })))
        }
        "geometry.trasladar" => {
            expect_arity("geometry.trasladar", args, 2)?;
            let fields = figure_fields(&args[0], "geometry.trasladar")?;
            let d = expect_vec_1_to_3(&args[1], "geometry.trasladar: el desplazamiento")?;
            translate_figure(fields, &d)
        }
        "geometry.cuaternion" => {
            expect_arity("geometry.cuaternion", args, 4)?;
            let mut q = [0.0; 4];
            for (slot, arg) in q.iter_mut().zip(args.iter()) {
                *slot = value_to_f64(arg, "geometry.cuaternion: cada componente")?;
            }
            Ok(quat_to_value(&q))
        }
        "geometry.q_multiplicar" => {
            expect_arity("geometry.q_multiplicar", args, 2)?;
            let a = expect_quat(&args[0], "geometry.q_multiplicar: a")?;
            let b = expect_quat(&args[1], "geometry.q_multiplicar: b")?;
            Ok(quat_to_value(&quat_mul(&a, &b)))
        }
        "geometry.q_conjugado" => {
            expect_arity("geometry.q_conjugado", args, 1)?;
            let q = expect_quat(&args[0], "geometry.q_conjugado")?;
            Ok(quat_to_value(&[q[0], -q[1], -q[2], -q[3]]))
        }
        "geometry.q_inverso" => {
            expect_arity("geometry.q_inverso", args, 1)?;
            let q = expect_quat(&args[0], "geometry.q_inverso")?;
            let norm_sq = quat_norm(&q).powi(2);
            if norm_sq <= EPS {
                return Err("geometry.q_inverso: el cuaternión cero no tiene inverso".to_string());
            }
            Ok(quat_to_value(&[
                q[0] / norm_sq,
                -q[1] / norm_sq,
                -q[2] / norm_sq,
                -q[3] / norm_sq,
            ]))
        }
        "geometry.q_norma" => {
            expect_arity("geometry.q_norma", args, 1)?;
            let q = expect_quat(&args[0], "geometry.q_norma")?;
            Ok(num(quat_norm(&q)))
        }
        "geometry.q_normalizar" => {
            expect_arity("geometry.q_normalizar", args, 1)?;
            let q = expect_quat(&args[0], "geometry.q_normalizar")?;
            Ok(quat_to_value(&quat_normalized(
                &q,
                "geometry.q_normalizar",
            )?))
        }
        "geometry.desde_eje_angulo" => {
            expect_arity("geometry.desde_eje_angulo", args, 2)?;
            let eje = expect_vec_dim(&args[0], "geometry.desde_eje_angulo: el eje", 3)?;
            let grados = value_to_f64(&args[1], "geometry.desde_eje_angulo: los grados")?;
            let q = quat_from_axis_angle(&eje, grados, "geometry.desde_eje_angulo")?;
            Ok(quat_to_value(&q))
        }
        "geometry.a_eje_angulo" => {
            expect_arity("geometry.a_eje_angulo", args, 1)?;
            let raw = expect_quat(&args[0], "geometry.a_eje_angulo")?;
            let q = quat_normalized(&raw, "geometry.a_eje_angulo")?;
            let (w, eje) = if q[0] < 0.0 {
                (-q[0], [-q[1], -q[2], -q[3]])
            } else {
                (q[0], [q[1], q[2], q[3]])
            };
            let angle = 2.0 * w.clamp(-1.0, 1.0).acos().to_degrees();
            let sin_half = (1.0 - w * w).max(0.0).sqrt();
            let eje = if sin_half <= 1e-8 {
                [1.0, 0.0, 0.0]
            } else {
                [eje[0] / sin_half, eje[1] / sin_half, eje[2] / sin_half]
            };
            Ok(model(vec![("eje", to_list(&eje)), ("angulo", num(angle))]))
        }
        "geometry.girar" => {
            expect_arity("geometry.girar", args, 2)?;
            let p = expect_vec_dim(&args[0], "geometry.girar: el punto", 3)?;
            let raw = expect_quat(&args[1], "geometry.girar: el cuaternión")?;
            let q = quat_normalized(&raw, "geometry.girar")?;
            Ok(to_list(&quat_rotate_vec(&q, &p)))
        }
        "geometry.girar_eje" => {
            expect_arity("geometry.girar_eje", args, 3)?;
            let p = expect_vec_dim(&args[0], "geometry.girar_eje: el punto", 3)?;
            let eje = expect_vec_dim(&args[1], "geometry.girar_eje: el eje", 3)?;
            let grados = value_to_f64(&args[2], "geometry.girar_eje: los grados")?;
            let q = quat_from_axis_angle(&eje, grados, "geometry.girar_eje")?;
            Ok(to_list(&quat_rotate_vec(&q, &p)))
        }
        "geometry.desde_euler" => {
            expect_arity("geometry.desde_euler", args, 3)?;
            let rx = value_to_f64(&args[0], "geometry.desde_euler: x (roll)")?;
            let ry = value_to_f64(&args[1], "geometry.desde_euler: y (pitch)")?;
            let rz = value_to_f64(&args[2], "geometry.desde_euler: z (yaw)")?;
            Ok(quat_to_value(&quat_from_euler(rx, ry, rz)))
        }
        "geometry.a_euler" => {
            expect_arity("geometry.a_euler", args, 1)?;
            let raw = expect_quat(&args[0], "geometry.a_euler")?;
            let q = quat_normalized(&raw, "geometry.a_euler")?;
            let [x, y, z] = quat_to_euler(&q);
            Ok(model(vec![("x", num(x)), ("y", num(y)), ("z", num(z))]))
        }
        "geometry.slerp" => {
            expect_arity("geometry.slerp", args, 3)?;
            let a_raw = expect_quat(&args[0], "geometry.slerp: a")?;
            let b_raw = expect_quat(&args[1], "geometry.slerp: b")?;
            let t = value_to_f64(&args[2], "geometry.slerp: t")?;
            if !(0.0..=1.0).contains(&t) {
                return Err(format!(
                    "geometry.slerp: t debe estar entre 0 y 1 (se obtuvo {})",
                    t
                ));
            }
            let a = quat_normalized(&a_raw, "geometry.slerp")?;
            let b = quat_normalized(&b_raw, "geometry.slerp")?;
            Ok(quat_to_value(&quat_slerp(&a, &b, t)))
        }
        _ => Err(format!("Función de librería no encontrada: '{}'", id)),
    }
}

fn shift(vec: &[f64], d: &[f64]) -> Vec<f64> {
    vec.iter().zip(d.iter()).map(|(x, y)| x + y).collect()
}

fn check_shift_dim(vec: &[f64], d: &[f64], tipo: &str) -> Result<(), String> {
    if vec.len() != d.len() {
        return Err(format!(
            "geometry.trasladar: una figura '{}' es {}D pero el desplazamiento tiene {} componente(s)",
            tipo,
            vec.len(),
            d.len()
        ));
    }
    Ok(())
}

fn translate_figure(fields: &[(String, Value)], d: &[f64]) -> Result<Value, String> {
    let tipo = figure_tipo(fields, "geometry.trasladar")?;
    let what = "geometry.trasladar";
    match tipo.as_str() {
        "circulo" => {
            let centro = figure_vec_dim(fields, "centro", 2, what)?;
            check_shift_dim(&centro, d, &tipo)?;
            let centro = shift(&centro, d);
            let radio = figure_num(fields, "radio", what)?;
            Ok(make_circulo(centro[0], centro[1], radio))
        }
        "rectangulo" => {
            let esquina = figure_vec_dim(fields, "esquina", 2, what)?;
            check_shift_dim(&esquina, d, &tipo)?;
            let esquina = shift(&esquina, d);
            Ok(make_rectangulo(
                esquina[0],
                esquina[1],
                figure_num(fields, "ancho", what)?,
                figure_num(fields, "alto", what)?,
            ))
        }
        "triangulo" => {
            let p1 = figure_vec_dim(fields, "p1", 2, what)?;
            check_shift_dim(&p1, d, &tipo)?;
            Ok(make_triangulo(
                &shift(&p1, d),
                &shift(&figure_vec_dim(fields, "p2", 2, what)?, d),
                &shift(&figure_vec_dim(fields, "p3", 2, what)?, d),
            ))
        }
        "segmento" => {
            let desde = figure_vec_dim(fields, "desde", 2, what)?;
            check_shift_dim(&desde, d, &tipo)?;
            Ok(make_segmento(
                &shift(&desde, d),
                &shift(&figure_vec_dim(fields, "hasta", 2, what)?, d),
            ))
        }
        "esfera" => {
            let centro = figure_vec_dim(fields, "centro", 3, what)?;
            check_shift_dim(&centro, d, &tipo)?;
            let centro = shift(&centro, d);
            let radio = figure_num(fields, "radio", what)?;
            Ok(make_esfera(centro[0], centro[1], centro[2], radio))
        }
        "caja" => {
            let esquina = figure_vec_dim(fields, "esquina", 3, what)?;
            check_shift_dim(&esquina, d, &tipo)?;
            let esquina = shift(&esquina, d);
            Ok(make_caja(
                esquina[0],
                esquina[1],
                esquina[2],
                figure_num(fields, "ancho", what)?,
                figure_num(fields, "alto", what)?,
                figure_num(fields, "profundidad", what)?,
            ))
        }
        "intervalo" => {
            if d.len() != 1 {
                return Err(format!(
                    "geometry.trasladar: un intervalo es 1D pero el desplazamiento tiene {} componente(s)",
                    d.len()
                ));
            }
            let desde = figure_num(fields, "desde", what)? + d[0];
            let hasta = figure_num(fields, "hasta", what)? + d[0];
            Ok(make_intervalo(desde, hasta))
        }
        other => Err(format!(
            "geometry.trasladar: tipo de figura '{}' no soportado (circulo, rectangulo, triangulo, segmento, intervalo, esfera, caja)",
            other
        )),
    }
}

fn scale_vec(vec: &[f64], factor: f64) -> Vec<f64> {
    vec.iter().map(|n| n * factor).collect()
}

fn scale_figure(fields: &[(String, Value)], factor: f64) -> Result<Value, String> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(format!(
            "geometry.escala: el factor de una figura debe ser mayor que cero (se obtuvo {})",
            factor
        ));
    }
    let tipo = figure_tipo(fields, "geometry.escala")?;
    let what = "geometry.escala";
    match tipo.as_str() {
        "circulo" => {
            let centro = scale_vec(&figure_vec_dim(fields, "centro", 2, what)?, factor);
            Ok(make_circulo(
                centro[0],
                centro[1],
                figure_num(fields, "radio", what)? * factor,
            ))
        }
        "rectangulo" => {
            let esquina = scale_vec(&figure_vec_dim(fields, "esquina", 2, what)?, factor);
            Ok(make_rectangulo(
                esquina[0],
                esquina[1],
                figure_num(fields, "ancho", what)? * factor,
                figure_num(fields, "alto", what)? * factor,
            ))
        }
        "triangulo" => Ok(make_triangulo(
            &scale_vec(&figure_vec_dim(fields, "p1", 2, what)?, factor),
            &scale_vec(&figure_vec_dim(fields, "p2", 2, what)?, factor),
            &scale_vec(&figure_vec_dim(fields, "p3", 2, what)?, factor),
        )),
        "segmento" => Ok(make_segmento(
            &scale_vec(&figure_vec_dim(fields, "desde", 2, what)?, factor),
            &scale_vec(&figure_vec_dim(fields, "hasta", 2, what)?, factor),
        )),
        "esfera" => {
            let centro = scale_vec(&figure_vec_dim(fields, "centro", 3, what)?, factor);
            Ok(make_esfera(
                centro[0],
                centro[1],
                centro[2],
                figure_num(fields, "radio", what)? * factor,
            ))
        }
        "caja" => {
            let esquina = scale_vec(&figure_vec_dim(fields, "esquina", 3, what)?, factor);
            Ok(make_caja(
                esquina[0],
                esquina[1],
                esquina[2],
                figure_num(fields, "ancho", what)? * factor,
                figure_num(fields, "alto", what)? * factor,
                figure_num(fields, "profundidad", what)? * factor,
            ))
        }
        "intervalo" => Ok(make_intervalo(
            figure_num(fields, "desde", what)? * factor,
            figure_num(fields, "hasta", what)? * factor,
        )),
        other => Err(format!(
            "geometry.escala: tipo de figura '{}' no soportado (circulo, rectangulo, triangulo, segmento, intervalo, esfera, caja)",
            other
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn assert_vec_approx(got: &[f64], expected: &[f64]) {
        assert_eq!(
            got.len(),
            expected.len(),
            "largo: {:?} vs {:?}",
            got,
            expected
        );
        for (x, y) in got.iter().zip(expected.iter()) {
            assert!((x - y).abs() < 1e-9, "vec: {:?} vs {:?}", got, expected);
        }
    }

    #[test]
    fn vectores_1d_2d_3d() {
        assert!(approx(vec_norm(&[3.0, 4.0]), 5.0));
        assert!(approx(vec_norm(&[2.0, 3.0, 6.0]), 7.0));
        assert!(approx(dist2(&[0.0, 0.0], &[3.0, 4.0]), 5.0));
        assert!(approx(vec_dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0));
        assert!(approx(vec_norm(&[7.0]), 7.0));

        let empty = vec![0.0, 3.0, 4.0];
        assert!(approx(vec_norm(&empty), 5.0));

        // Rotación 2D de 90 grados: (1,0) -> (0,1); con centro (1,1): (2,1) -> (1,2).
        assert_vec_approx(&rotate2d(&[1.0, 0.0], 90.0, &[0.0, 0.0]), &[0.0, 1.0]);
        assert_vec_approx(&rotate2d(&[2.0, 1.0], 90.0, &[1.0, 1.0]), &[1.0, 2.0]);

        // Punto en triángulo: centro sí, esquina lejana no.
        let (a, b, c) = ([0.0, 0.0], [4.0, 0.0], [0.0, 4.0]);
        assert!(point_in_triangle(&[1.0, 1.0], &a, &b, &c));
        assert!(point_in_triangle(&[0.0, 0.0], &a, &b, &c)); // borde
        assert!(!point_in_triangle(&[3.0, 3.0], &a, &b, &c));
    }

    #[test]
    fn figuras_medidas() {
        // Circulo r=1: area π, perimetro 2π.
        let circle = make_circulo(0.0, 0.0, 1.0);
        let fields = figure_fields(&circle, "test").unwrap();
        assert!(approx(figure_num(fields, "area", "test").unwrap(), PI));

        // Triangulo recto 3-4-5: areas y perimetro exactos.
        let tri = make_triangulo(&[0.0, 0.0], &[3.0, 0.0], &[0.0, 4.0]);
        let fields = figure_fields(&tri, "test").unwrap();
        assert!(approx(figure_num(fields, "area", "test").unwrap(), 6.0));
        assert!(approx(
            figure_num(fields, "perimetro", "test").unwrap(),
            12.0
        ));
        assert_vec_approx(
            &figure_vec_dim(fields, "centro", 2, "test").unwrap(),
            &[1.0, 4.0 / 3.0],
        );

        // Esfera r=3: volumen = 36π; caja 2x3x4: volumen 24, area 52.
        let sphere = make_esfera(0.0, 0.0, 0.0, 3.0);
        let fields = figure_fields(&sphere, "test").unwrap();
        assert!(approx(
            figure_num(fields, "volumen", "test").unwrap(),
            36.0 * PI
        ));
        let bx = make_caja(0.0, 0.0, 0.0, 2.0, 3.0, 4.0);
        let fields = figure_fields(&bx, "test").unwrap();
        assert!(approx(figure_num(fields, "volumen", "test").unwrap(), 24.0));
        assert!(approx(figure_num(fields, "area", "test").unwrap(), 52.0));

        // Intervalo normalizado siempre desde <= hasta.
        let iv = make_intervalo(5.0, 1.0);
        let fields = figure_fields(&iv, "test").unwrap();
        assert!(approx(figure_num(fields, "desde", "test").unwrap(), 1.0));
        assert!(approx(figure_num(fields, "longitud", "test").unwrap(), 4.0));
    }

    #[test]
    fn cuaterniones_rotaciones() {
        let identity: Quat = [1.0, 0.0, 0.0, 0.0];
        let qz90 = quat_from_axis_angle(&[0.0, 0.0, 1.0], 90.0, "test").unwrap();
        assert!(approx(quat_norm(&qz90), 1.0));
        // Girar (1,0,0) 90° sobre Z da (0,1,0).
        assert_vec_approx(&quat_rotate_vec(&qz90, &[1.0, 0.0, 0.0]), &[0.0, 1.0, 0.0]);

        // q * q_inverso = identidad; identidad no cambia nada.
        let q = quat_from_axis_angle(&[1.0, 2.0, 3.0], 37.0, "test").unwrap();
        let norm_sq = quat_norm(&q).powi(2);
        let inv = [
            q[0] / norm_sq,
            -q[1] / norm_sq,
            -q[2] / norm_sq,
            -q[3] / norm_sq,
        ];
        let product = quat_mul(&q, &inv);
        assert_vec_approx(&product, &identity);
        assert_vec_approx(
            &quat_rotate_vec(&identity, &[3.0, -2.0, 5.0]),
            &[3.0, -2.0, 5.0],
        );

        // Dos giros de 45° sobre Z = uno de 90°.
        let half = quat_from_axis_angle(&[0.0, 0.0, 1.0], 45.0, "test").unwrap();
        let twice = quat_rotate_vec(&half, &quat_rotate_vec(&half, &[1.0, 0.0, 0.0]));
        assert_vec_approx(&twice, &[0.0, 1.0, 0.0]);

        // Eje-angulo ida y vuelta.
        let back = quat_from_axis_angle(&[0.0, 0.0, 2.0], 90.0, "test").unwrap();
        assert!(approx(back[0], qz90[0]) && approx(back[3], qz90[3]));

        // Euler ida y vuelta (orden Z·Y·X).
        let qe = quat_from_euler(10.0, 20.0, 30.0);
        let [rx, ry, rz] = quat_to_euler(&qe);
        assert!(
            approx(rx, 10.0) && approx(ry, 20.0) && approx(rz, 30.0),
            "euler: {}, {}, {}",
            rx,
            ry,
            rz
        );

        // Slerp al 50% entre identidad y 180° sobre Z es 90° sobre Z.
        let mid = quat_slerp(&identity, &[0.0, 0.0, 0.0, 1.0], 0.5);
        assert!(approx(quat_norm(&mid), 1.0));
        assert_vec_approx(&quat_rotate_vec(&mid, &[1.0, 0.0, 0.0]), &[0.0, 1.0, 0.0]);

        // Errores esperados.
        assert!(quat_from_axis_angle(&[0.0, 0.0, 0.0], 90.0, "test").is_err());
        assert!(quat_normalized(&[0.0, 0.0, 0.0, 0.0], "test").is_err());
    }

    #[test]
    fn resolve_y_errores() {
        assert!(matches!(
            resolve_member("geometry", "distancia").unwrap(),
            Value::NativeFn(_)
        ));
        assert!(matches!(
            resolve_member("geometry", "quaternion").unwrap(),
            Value::NativeFn(_)
        ));
        let error = resolve_member("geometry", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "{}", error);
        assert!(error.contains("distancia"), "{}", error);
    }
}
