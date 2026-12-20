//! Librería `hiperbolic`: geometría hiperbólica simple (curvatura −1).
//!
//! `collect hiperbolic` registra proxies livianos; nada se ejecuta hasta
//! llamar una función. Sin tipos nuevos: los puntos son listas `[x, y]`
//! (o `[x, y, z]` en el hiperboloide) y las geodésicas son `Model`.
//!
//! Modelos soportados y conversiones entre ellos: disco de Poincaré,
//! semiplano de Poincaré, disco de Beltrami-Klein e hiperboloide de
//! Lorentz. Los puntos del disco cumplen `x² + y² < 1` (el borde son
//! puntos ideales); en el semiplano, `y > 0`; en el hiperboloide,
//! `−x² − y² + z² = 1` con `z ≥ 1`.
//!
//! API pública:
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `sinh(x)` / `cosh(x)` / `tanh(x)` | `decimal` | Seno/coseno/tangente hiperbólicos |
//! | `asinh(x)` / `acosh(x)` / `atanh(x)` | `decimal` | Inversas (con dominio validado) |
//! | `distancia_disco(p, q)` | `decimal` | Distancia en el disco de Poincaré |
//! | `punto_medio_disco(p, q)` | lista | Punto medio hiperbólico en el disco |
//! | `punto_en_geodesica(p, q, t)` | lista | Punto a fracción `t` (0..1) del camino más corto |
//! | `geodesica(p, q)` | `Model` | La geodésica (arco ortogonal o diámetro) por dos puntos |
//! | `extremos(g)` | `Model` | Puntos ideales `e1`, `e2` de la geodésica en el borde |
//! | `paralelas_asintoticas(p, g)` | `Model` | Las dos rectas por `p` que comparten un extremo con `g` |
//! | `ultraparalela(p, g)` | `Model` | La perpendicular común a `g` que pasa por `p` |
//! | `angulos_triangulo(p1, p2, p3)` | `Model` | `angulos` (grados), `suma`, `defecto` |
//! | `area_triangulo(p1, p2, p3)` | `decimal` | Área = defecto (Gauss-Bonnet, en radianes) |
//! | `area_poligono(p1, p2, ...)` | `decimal` | Área por triangulación desde el primer vértice |
//! | `angulo_paralelismo(d)` | `decimal` | Π(d) = 2·atan(e^−d) en grados |
//! | `distancia_semiplano(p, q)` | `decimal` | Distancia en el semiplano de Poincaré |
//! | `geodesica_semiplano(p, q)` | `Model` | Línea vertical o semicírculo ortogonal al eje |
//! | `distancia_klein(p, q)` | `decimal` | Distancia en Beltrami-Klein (razón cruzada) |
//! | `disco_a_semiplano(p)` / `semiplano_a_disco(p)` | lista | Transformada de Cayley y su inversa |
//! | `disco_a_klein(p)` / `klein_a_disco(p)` | lista | Cambio de coordenadas en el disco |
//! | `disco_a_hiperboloide(p)` / `hiperboloide_a_disco(p)` | lista | Proyección estereográfica y su inversa |
//! | `distancia_hiperboloide(p, q)` | `decimal` | Distancia en el hiperboloide (Lorentz) |
//! | `isometria_disco(a, grados, z)` | lista | Automorfismo de Möbius e^{iθ}(z−a)/(1−āz) |
//! | `isometria_disco_inversa(a, grados, z)` | lista | Inversa de la anterior |
//! | `trasladar_semiplano(p, dx)` / `escalar_semiplano(p, f)` | lista | Traslación horizontal / dilatación del semiplano |
//! | `invertir_semiplano(p)` | lista | Inversión z → −1/z (isometría del semiplano) |
//! | `triangulo_lados(a, b, c)` | `Model` | De lados hiperbólicos a `angulos`, `defecto`, `area` (ley de cosenos) |
//! | `triangulo_angulos(A, B, C)` | `Model` | De ángulos (grados) a `lados`, `defecto`, `area` (ley dual) |

use crate::tensor::Tensor;
use crate::value::Value;

const PI: f64 = std::f64::consts::PI;
const EPS: f64 = 1e-9;
const MEMBERS: &str = "sinh, cosh, tanh, asinh, acosh, atanh, distancia_disco, punto_medio_disco, punto_en_geodesica, geodesica, extremos, paralelas_asintoticas, ultraparalela, angulos_triangulo, area_triangulo, area_poligono, angulo_paralelismo, distancia_semiplano, geodesica_semiplano, distancia_klein, disco_a_semiplano, semiplano_a_disco, disco_a_klein, klein_a_disco, disco_a_hiperboloide, hiperboloide_a_disco, distancia_hiperboloide, isometria_disco, isometria_disco_inversa, trasladar_semiplano, escalar_semiplano, invertir_semiplano, triangulo_lados, triangulo_angulos";

// ---------------------------------------------------------------------------
// Bindings y resolución (proxy lazy)
// ---------------------------------------------------------------------------

pub fn bindings() -> Vec<(String, Value)> {
    vec![(
        "hiperbolic".to_string(),
        Value::Library("hiperbolic".to_string()),
    )]
}

pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("hiperbolic", "sinh") => "hiperbolic.sinh",
        ("hiperbolic", "cosh") => "hiperbolic.cosh",
        ("hiperbolic", "tanh") => "hiperbolic.tanh",
        ("hiperbolic", "asinh") => "hiperbolic.asinh",
        ("hiperbolic", "acosh") => "hiperbolic.acosh",
        ("hiperbolic", "atanh") => "hiperbolic.atanh",
        ("hiperbolic", "distancia_disco") | ("hiperbolic", "disk_distance") => {
            "hiperbolic.distancia_disco"
        }
        ("hiperbolic", "punto_medio_disco") | ("hiperbolic", "midpoint_disk") => {
            "hiperbolic.punto_medio_disco"
        }
        ("hiperbolic", "punto_en_geodesica") | ("hiperbolic", "point_on_geodesic") => {
            "hiperbolic.punto_en_geodesica"
        }
        ("hiperbolic", "geodesica") | ("hiperbolic", "geodesic") => "hiperbolic.geodesica",
        ("hiperbolic", "extremos") | ("hiperbolic", "endpoints") => "hiperbolic.extremos",
        ("hiperbolic", "paralelas_asintoticas") | ("hiperbolic", "asymptotic_parallels") => {
            "hiperbolic.paralelas_asintoticas"
        }
        ("hiperbolic", "ultraparalela") | ("hiperbolic", "ultraparallel") => {
            "hiperbolic.ultraparalela"
        }
        ("hiperbolic", "angulos_triangulo") | ("hiperbolic", "triangle_angles") => {
            "hiperbolic.angulos_triangulo"
        }
        ("hiperbolic", "area_triangulo") | ("hiperbolic", "triangle_area") => {
            "hiperbolic.area_triangulo"
        }
        ("hiperbolic", "area_poligono") | ("hiperbolic", "polygon_area") => {
            "hiperbolic.area_poligono"
        }
        ("hiperbolic", "angulo_paralelismo") | ("hiperbolic", "parallel_angle") => {
            "hiperbolic.angulo_paralelismo"
        }
        ("hiperbolic", "distancia_semiplano") | ("hiperbolic", "halfplane_distance") => {
            "hiperbolic.distancia_semiplano"
        }
        ("hiperbolic", "geodesica_semiplano") => "hiperbolic.geodesica_semiplano",
        ("hiperbolic", "distancia_klein") | ("hiperbolic", "klein_distance") => {
            "hiperbolic.distancia_klein"
        }
        ("hiperbolic", "disco_a_semiplano") => "hiperbolic.disco_a_semiplano",
        ("hiperbolic", "semiplano_a_disco") => "hiperbolic.semiplano_a_disco",
        ("hiperbolic", "disco_a_klein") => "hiperbolic.disco_a_klein",
        ("hiperbolic", "klein_a_disco") => "hiperbolic.klein_a_disco",
        ("hiperbolic", "disco_a_hiperboloide") => "hiperbolic.disco_a_hiperboloide",
        ("hiperbolic", "hiperboloide_a_disco") => "hiperbolic.hiperboloide_a_disco",
        ("hiperbolic", "distancia_hiperboloide") => "hiperbolic.distancia_hiperboloide",
        ("hiperbolic", "isometria_disco") | ("hiperbolic", "mobius") => {
            "hiperbolic.isometria_disco"
        }
        ("hiperbolic", "isometria_disco_inversa") => "hiperbolic.isometria_disco_inversa",
        ("hiperbolic", "trasladar_semiplano") => "hiperbolic.trasladar_semiplano",
        ("hiperbolic", "escalar_semiplano") => "hiperbolic.escalar_semiplano",
        ("hiperbolic", "invertir_semiplano") => "hiperbolic.invertir_semiplano",
        ("hiperbolic", "triangulo_lados") => "hiperbolic.triangulo_lados",
        ("hiperbolic", "triangulo_angulos") => "hiperbolic.triangulo_angulos",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en 'hiperbolic': {}",
                path, member, MEMBERS
            ))
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

// ---------------------------------------------------------------------------
// Helpers de argumentos y complejos [x, y]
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

fn to_list(vec: &[f64]) -> Value {
    Value::List(
        vec.iter()
            .map(|&n| Value::Decimal(if n == 0.0 { 0.0 } else { n }))
            .collect(),
    )
}

fn num(number: f64) -> Value {
    Value::Decimal(number)
}

type C = [f64; 2];

fn c_abs2(z: &C) -> f64 {
    z[0] * z[0] + z[1] * z[1]
}

fn c_add(a: &C, b: &C) -> C {
    [a[0] + b[0], a[1] + b[1]]
}

fn c_sub(a: &C, b: &C) -> C {
    [a[0] - b[0], a[1] - b[1]]
}

fn c_mul(a: &C, b: &C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn c_conj(a: &C) -> C {
    [a[0], -a[1]]
}

fn c_div(a: &C, b: &C) -> C {
    let d = c_abs2(b);
    let numerator = c_mul(a, &c_conj(b));
    [numerator[0] / d, numerator[1] / d]
}

fn c_cross(a: &C, b: &C) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn c_unit(z: &C) -> C {
    let norm = c_abs2(z).sqrt();
    [z[0] / norm, z[1] / norm]
}

// Inversa de `mobius`: (w+a)/(1+conj(a) w).
fn mobius_inv(w: &C, a: &C) -> C {
    // Inversa: (w+a)/(1+conj(a) w)
    c_div(&c_add(w, a), &c_add(&[1.0, 0.0], &c_mul(&c_conj(a), w)))
}

fn mobius(z: &C, a: &C) -> C {
    c_div(&c_sub(z, a), &c_add(&[1.0, 0.0], &c_mul(&[-a[0], a[1]], z)))
}

fn expect_disk_point(value: &Value, what: &str, allow_boundary: bool) -> Result<C, String> {
    let vec = expect_vec_dim(value, what, 2)?;
    let point = [vec[0], vec[1]];
    let norm2 = c_abs2(&point);
    if allow_boundary {
        if norm2 > 1.0 + 1e-6 {
            return Err(format!(
                "{}: el punto ideal debe estar sobre el borde del disco (|p| = 1), pero |p|² = {}",
                what, norm2
            ));
        }
        // Solo se normaliza si está (casi) sobre el borde; un punto
        // interior se devuelve tal cual.
        if norm2 > 1.0 {
            Ok(c_unit(&point))
        } else {
            Ok(point)
        }
    } else if norm2 >= 1.0 {
        Err(format!(
            "{}: el punto ({}, {}) está fuera del disco de Poincaré (se necesita x² + y² < 1)",
            what, point[0], point[1]
        ))
    } else {
        Ok(point)
    }
}

fn expect_halfplane_point(value: &Value, what: &str) -> Result<C, String> {
    let vec = expect_vec_dim(value, what, 2)?;
    if vec[1] <= 0.0 {
        return Err(format!(
            "{}: en el semiplano la segunda coordenada debe ser mayor que cero (se obtuvo {})",
            what, vec[1]
        ));
    }
    Ok([vec[0], vec[1]])
}

fn expect_hyperboloid_point(value: &Value, what: &str) -> Result<[f64; 3], String> {
    let vec = expect_vec_dim(value, what, 3)?;
    let point = [vec[0], vec[1], vec[2]];
    let minkowski = point[2] * point[2] - point[0] * point[0] - point[1] * point[1];
    if (minkowski - 1.0).abs() > 1e-4 || point[2] <= 0.0 {
        return Err(format!(
            "{}: el punto ({}, {}, {}) no está en el hiperboloide (−x² − y² + z² = 1, z ≥ 1)",
            what, point[0], point[1], point[2]
        ));
    }
    Ok(point)
}

// ---------------------------------------------------------------------------
// Geodésicas del disco: arco ortogonal o diámetro (representación interna)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Geo {
    Arco { centro: C, radio: f64 },
    Diametro { direccion: C },
}

fn solve_center(p: &C, q: &C, rhs_p: f64, rhs_q: f64) -> Option<C> {
    // Resuelve [p; q] · c = [rhs_p; rhs_q] (det = cross(p, q)).
    let det = c_cross(p, q);
    if det.abs() <= 1e-12 {
        return None;
    }
    Some([
        (rhs_p * q[1] - rhs_q * p[1]) / det,
        (p[0] * rhs_q - q[0] * rhs_p) / det,
    ])
}

fn geodesic_geo(p: &C, q: &C, what: &str) -> Result<Geo, String> {
    let diff = c_sub(p, q);
    if c_abs2(&diff) <= 1e-18 {
        return Err(format!("{}: los dos puntos deben ser distintos", what));
    }
    if c_cross(p, q).abs() <= 1e-12 {
        let base = if c_abs2(p) > c_abs2(q) { *p } else { *q };
        return Ok(Geo::Diametro {
            direccion: c_unit(&base),
        });
    }
    let centro = solve_center(p, q, (1.0 + c_abs2(p)) / 2.0, (1.0 + c_abs2(q)) / 2.0)
        .ok_or_else(|| format!("{}: no se pudo calcular el centro de la geodésica", what))?;
    let radio2 = c_abs2(&centro) - 1.0;
    if radio2 <= 0.0 {
        return Err(format!(
            "{}: geodésica inválida (el centro calculado no es ortogonal al borde)",
            what
        ));
    }
    Ok(Geo::Arco {
        centro,
        radio: radio2.sqrt(),
    })
}

fn geodesic_extreme_geo(p: &C, e: &C) -> Geo {
    if c_cross(p, e).abs() <= 1e-12 {
        return Geo::Diametro { direccion: *e };
    }
    match solve_center(p, e, (1.0 + c_abs2(p)) / 2.0, 1.0) {
        Some(centro) => {
            let radio2 = (c_abs2(&centro) - 1.0).max(0.0);
            Geo::Arco {
                centro,
                radio: radio2.sqrt(),
            }
        }
        None => Geo::Diametro { direccion: *e },
    }
}

fn geo_extremos(geo: &Geo) -> (C, C) {
    match geo {
        Geo::Diametro { direccion } => (*direccion, [-direccion[0], -direccion[1]]),
        Geo::Arco { centro, .. } => {
            let norm = c_abs2(centro).sqrt();
            let base = [centro[0] / (norm * norm), centro[1] / (norm * norm)];
            let half_chord = (1.0 - 1.0 / (norm * norm)).max(0.0).sqrt();
            let n = [centro[0] / norm, centro[1] / norm];
            let perp = [-n[1], n[0]];
            (
                c_add(&base, &[perp[0] * half_chord, perp[1] * half_chord]),
                c_add(&base, &[-perp[0] * half_chord, -perp[1] * half_chord]),
            )
        }
    }
}

fn geo_tangent(geo: &Geo, at: &C, toward: &C) -> C {
    let toward_dir = c_sub(toward, at);
    let candidate = match geo {
        Geo::Arco { centro, .. } => {
            let radial = c_sub(at, centro);
            let norm = c_abs2(&radial).sqrt().max(EPS);
            [-radial[1] / norm, radial[0] / norm]
        }
        Geo::Diametro { direccion } => *direccion,
    };
    if candidate[0] * toward_dir[0] + candidate[1] * toward_dir[1] >= 0.0 {
        candidate
    } else {
        [-candidate[0], -candidate[1]]
    }
}

fn circumcenter(a: &C, b: &C, c: &C) -> Option<C> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() <= 1e-12 {
        return None;
    }
    let a2 = c_abs2(a);
    let b2 = c_abs2(b);
    let c2 = c_abs2(c);
    Some([
        (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
        (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d,
    ])
}

fn geodesic_from_three(a: &C, b: &C, c: &C, what: &str) -> Result<Geo, String> {
    if let Some(centro) = circumcenter(a, b, c) {
        let radio2 = c_abs2(&centro) - 1.0;
        if radio2 > 0.0 {
            return Ok(Geo::Arco {
                centro,
                radio: radio2.sqrt(),
            });
        }
    }
    // Colineales: si la recta pasa por el origen es un diámetro; si no,
    // la geodésica por los dos primeros puntos.
    if c_cross(a, b).abs() <= 1e-9 && c_cross(a, c).abs() <= 1e-9 {
        let base = if c_abs2(a) > c_abs2(b) { *a } else { *b };
        if c_abs2(&base) > EPS {
            return Ok(Geo::Diametro {
                direccion: c_unit(&base),
            });
        }
    }
    geodesic_geo(a, b, what)
}

fn geo_to_model(geo: &Geo, desde: &C, hasta: &C) -> Value {
    let mut fields: Vec<(String, Value)> = vec![
        ("tipo".to_string(), Value::Str("geodesica".to_string())),
        ("desde".to_string(), to_list(desde)),
        ("hasta".to_string(), to_list(hasta)),
    ];
    match geo {
        Geo::Arco { centro, radio } => {
            fields.push(("forma".to_string(), Value::Str("arco".to_string())));
            fields.push(("centro".to_string(), to_list(centro)));
            fields.push(("radio".to_string(), num(*radio)));
        }
        Geo::Diametro { direccion } => {
            fields.push(("forma".to_string(), Value::Str("diametro".to_string())));
            fields.push(("direccion".to_string(), to_list(direccion)));
        }
    }
    Value::Model(fields)
}

fn model_fields<'a>(value: &'a Value, what: &str) -> Result<&'a [(String, Value)], String> {
    match value {
        Value::Model(fields) => Ok(fields),
        other => Err(format!(
            "{} espera una geodésica (Model), pero se obtuvo {}",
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
        .ok_or_else(|| format!("la geodésica no tiene el campo '{}'", key))
}

fn geo_from_model(fields: &[(String, Value)], what: &str) -> Result<Geo, String> {
    match field_value(fields, "tipo")? {
        Value::Str(text) if text == "geodesica" => {}
        Value::Str(text) => {
            return Err(format!(
                "{} espera una geodésica, pero se obtuvo una figura '{}'",
                what, text
            ))
        }
        other => {
            return Err(format!(
                "{}: el campo 'tipo' debe ser stringt, pero es {}",
                what,
                other.type_name()
            ))
        }
    }
    match field_value(fields, "forma")? {
        Value::Str(text) if text == "arco" => {
            let centro_vec = expect_vec_dim(field_value(fields, "centro")?, what, 2)?;
            let radio = value_to_f64(field_value(fields, "radio")?, what)?;
            let centro = [centro_vec[0], centro_vec[1]];
            let orthogonality_gap = (c_abs2(&centro) - (radio * radio + 1.0)).abs();
            if radio <= 0.0 || orthogonality_gap > 1e-6 * c_abs2(&centro).max(1.0) {
                return Err(format!(
                    "{}: geodésica inválida (el centro y el radio no son ortogonales al borde del disco)",
                    what
                ));
            }
            Ok(Geo::Arco { centro, radio })
        }
        Value::Str(text) if text == "diametro" => {
            let dir = expect_vec_dim(field_value(fields, "direccion")?, what, 2)?;
            Ok(Geo::Diametro {
                direccion: c_unit(&[dir[0], dir[1]]),
            })
        }
        other => Err(format!(
            "{}: forma de geodésica desconocida ({})",
            what, other
        )),
    }
}

// ---------------------------------------------------------------------------
// Distancias y puntos intermedios por modelo (núcleo)
// ---------------------------------------------------------------------------

fn disk_distance(p: &C, q: &C) -> f64 {
    let diff2 = c_abs2(&c_sub(p, q));
    let den = (1.0 - c_abs2(p)) * (1.0 - c_abs2(q));
    (1.0 + 2.0 * diff2 / den).max(1.0).acosh()
}

fn disk_geodesic_point(p: &C, q: &C, t: f64) -> C {
    // Lleva p al origen con Möbius; ahí la geodésica es un diámetro y el
    // punto a fracción t es tanh(t·d/2) en la dirección de la imagen de q.
    let w = mobius(q, p);
    let w_norm = c_abs2(&w).sqrt();
    if w_norm <= 1e-15 {
        return *p;
    }
    let d = 2.0 * w_norm.atanh();
    let s = (t * d / 2.0).tanh();
    let direction = [w[0] / w_norm, w[1] / w_norm];
    let mid = [s * direction[0], s * direction[1]];
    mobius_inv(&mid, p)
}

fn triangle_angles_rad(p1: &C, p2: &C, p3: &C) -> Result<[f64; 3], String> {
    let what = "hiperbolic.angulos_triangulo";
    let g12 = geodesic_geo(p1, p2, what)?;
    let g23 = geodesic_geo(p2, p3, what)?;
    let g31 = geodesic_geo(p3, p1, what)?;
    let angle_at = |vertex: &C, other_a: &C, other_b: &C, ga: &Geo, gb: &Geo| -> f64 {
        let ta = geo_tangent(ga, vertex, other_a);
        let tb = geo_tangent(gb, vertex, other_b);
        let dot = (ta[0] * tb[0] + ta[1] * tb[1]).clamp(-1.0, 1.0);
        dot.acos()
    };
    Ok([
        angle_at(p1, p2, p3, &g12, &g31),
        angle_at(p2, p1, p3, &g12, &g23),
        angle_at(p3, p2, p1, &g23, &g31),
    ])
}

// ---------------------------------------------------------------------------
// Funciones de módulo
// ---------------------------------------------------------------------------

pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "hiperbolic.sinh" | "hiperbolic.cosh" | "hiperbolic.tanh" | "hiperbolic.asinh"
        | "hiperbolic.acosh" | "hiperbolic.atanh" => {
            expect_arity(id, args, 1)?;
            let x = value_to_f64(&args[0], id)?;
            let result = match id {
                "hiperbolic.sinh" => x.sinh(),
                "hiperbolic.cosh" => x.cosh(),
                "hiperbolic.tanh" => x.tanh(),
                "hiperbolic.asinh" => x.asinh(),
                "hiperbolic.acosh" => {
                    if x < 1.0 {
                        return Err(format!(
                            "hiperbolic.acosh: el argumento debe ser mayor o igual que 1 (se obtuvo {})",
                            x
                        ));
                    }
                    x.acosh()
                }
                _ => {
                    if x.abs() >= 1.0 {
                        return Err(format!(
                            "hiperbolic.atanh: el argumento debe estar entre -1 y 1 (se obtuvo {})",
                            x
                        ));
                    }
                    x.atanh()
                }
            };
            Ok(num(result))
        }
        "hiperbolic.distancia_disco" => {
            expect_arity("hiperbolic.distancia_disco", args, 2)?;
            let p = expect_disk_point(&args[0], "hiperbolic.distancia_disco: p", false)?;
            let q = expect_disk_point(&args[1], "hiperbolic.distancia_disco: q", false)?;
            Ok(num(disk_distance(&p, &q)))
        }
        "hiperbolic.punto_medio_disco" => {
            expect_arity("hiperbolic.punto_medio_disco", args, 2)?;
            let p = expect_disk_point(&args[0], "hiperbolic.punto_medio_disco: p", false)?;
            let q = expect_disk_point(&args[1], "hiperbolic.punto_medio_disco: q", false)?;
            Ok(to_list(&disk_geodesic_point(&p, &q, 0.5)))
        }
        "hiperbolic.punto_en_geodesica" => {
            expect_arity("hiperbolic.punto_en_geodesica", args, 3)?;
            let p = expect_disk_point(&args[0], "hiperbolic.punto_en_geodesica: p", false)?;
            let q = expect_disk_point(&args[1], "hiperbolic.punto_en_geodesica: q", false)?;
            let t = value_to_f64(&args[2], "hiperbolic.punto_en_geodesica: t")?;
            if !(0.0..=1.0).contains(&t) {
                return Err(format!(
                    "hiperbolic.punto_en_geodesica: t debe estar entre 0 y 1 (se obtuvo {})",
                    t
                ));
            }
            Ok(to_list(&disk_geodesic_point(&p, &q, t)))
        }
        "hiperbolic.geodesica" => {
            expect_arity("hiperbolic.geodesica", args, 2)?;
            let p = expect_disk_point(&args[0], "hiperbolic.geodesica: p", false)?;
            let q = expect_disk_point(&args[1], "hiperbolic.geodesica: q", false)?;
            let geo = geodesic_geo(&p, &q, "hiperbolic.geodesica")?;
            Ok(geo_to_model(&geo, &p, &q))
        }
        "hiperbolic.extremos" => {
            expect_arity("hiperbolic.extremos", args, 1)?;
            let fields = model_fields(&args[0], "hiperbolic.extremos")?;
            let geo = geo_from_model(fields, "hiperbolic.extremos")?;
            let (mut e1, mut e2) = geo_extremos(&geo);
            let clean = |z: C| {
                [
                    if z[0] == 0.0 { 0.0 } else { z[0] },
                    if z[1] == 0.0 { 0.0 } else { z[1] },
                ]
            };
            e1 = clean(e1);
            e2 = clean(e2);
            if e2[1].atan2(e2[0]) < e1[1].atan2(e1[0]) {
                std::mem::swap(&mut e1, &mut e2);
            }
            Ok(Value::Model(vec![
                ("e1".to_string(), to_list(&e1)),
                ("e2".to_string(), to_list(&e2)),
            ]))
        }
        "hiperbolic.paralelas_asintoticas" => {
            expect_arity("hiperbolic.paralelas_asintoticas", args, 2)?;
            let p = expect_disk_point(
                &args[0],
                "hiperbolic.paralelas_asintoticas: el punto",
                false,
            )?;
            let fields = model_fields(&args[1], "hiperbolic.paralelas_asintoticas")?;
            let geo = geo_from_model(fields, "hiperbolic.paralelas_asintoticas")?;
            let (e1, e2) = geo_extremos(&geo);
            Ok(Value::Model(vec![
                ("e1".to_string(), to_list(&e1)),
                ("e2".to_string(), to_list(&e2)),
                (
                    "hacia_e1".to_string(),
                    geo_to_model(&geodesic_extreme_geo(&p, &e1), &p, &e1),
                ),
                (
                    "hacia_e2".to_string(),
                    geo_to_model(&geodesic_extreme_geo(&p, &e2), &p, &e2),
                ),
            ]))
        }
        "hiperbolic.ultraparalela" => {
            expect_arity("hiperbolic.ultraparalela", args, 2)?;
            let p = expect_disk_point(&args[0], "hiperbolic.ultraparalela: el punto", false)?;
            let fields = model_fields(&args[1], "hiperbolic.ultraparalela")?;
            let geo = geo_from_model(fields, "hiperbolic.ultraparalela")?;
            let (ultra, segundo) = ultraparallel_geo(&p, &geo)?;
            Ok(geo_to_model(&ultra, &p, &segundo))
        }
        "hiperbolic.angulos_triangulo" => {
            expect_arity("hiperbolic.angulos_triangulo", args, 3)?;
            let p1 = expect_disk_point(&args[0], "hiperbolic.angulos_triangulo: p1", false)?;
            let p2 = expect_disk_point(&args[1], "hiperbolic.angulos_triangulo: p2", false)?;
            let p3 = expect_disk_point(&args[2], "hiperbolic.angulos_triangulo: p3", false)?;
            let angles = triangle_angles_rad(&p1, &p2, &p3)?;
            let sum_rad: f64 = angles.iter().sum();
            Ok(Value::Model(vec![
                (
                    "angulos".to_string(),
                    to_list(&angles.map(|a| a.to_degrees())),
                ),
                ("suma".to_string(), num(sum_rad.to_degrees())),
                ("defecto".to_string(), num((PI - sum_rad).to_degrees())),
            ]))
        }
        "hiperbolic.area_triangulo" => {
            expect_arity("hiperbolic.area_triangulo", args, 3)?;
            let p1 = expect_disk_point(&args[0], "hiperbolic.area_triangulo: p1", false)?;
            let p2 = expect_disk_point(&args[1], "hiperbolic.area_triangulo: p2", false)?;
            let p3 = expect_disk_point(&args[2], "hiperbolic.area_triangulo: p3", false)?;
            let angles = triangle_angles_rad(&p1, &p2, &p3)?;
            let sum_rad: f64 = angles.iter().sum();
            Ok(num((PI - sum_rad).max(0.0)))
        }
        "hiperbolic.area_poligono" => {
            if args.len() < 3 {
                return Err(format!(
                    "hiperbolic.area_poligono espera al menos 3 puntos, pero recibió {}",
                    args.len()
                ));
            }
            let mut points = Vec::with_capacity(args.len());
            for (i, arg) in args.iter().enumerate() {
                points.push(expect_disk_point(
                    arg,
                    &format!("hiperbolic.area_poligono: el punto {}", i + 1),
                    false,
                )?);
            }
            let mut area = 0.0;
            for i in 1..points.len() - 1 {
                let angles = triangle_angles_rad(&points[0], &points[i], &points[i + 1])?;
                let sum_rad: f64 = angles.iter().sum();
                area += (PI - sum_rad).max(0.0);
            }
            Ok(num(area))
        }
        "hiperbolic.angulo_paralelismo" => {
            expect_arity("hiperbolic.angulo_paralelismo", args, 1)?;
            let d = value_to_f64(&args[0], "hiperbolic.angulo_paralelismo: la distancia")?;
            if d < 0.0 {
                return Err(format!(
                    "hiperbolic.angulo_paralelismo: la distancia no puede ser negativa (se obtuvo {})",
                    d
                ));
            }
            Ok(num((2.0 * (-d).exp().atan()).to_degrees()))
        }
        "hiperbolic.distancia_semiplano" => {
            expect_arity("hiperbolic.distancia_semiplano", args, 2)?;
            let p = expect_halfplane_point(&args[0], "hiperbolic.distancia_semiplano: p")?;
            let q = expect_halfplane_point(&args[1], "hiperbolic.distancia_semiplano: q")?;
            let diff2 = c_abs2(&c_sub(&p, &q));
            Ok(num((1.0 + diff2 / (2.0 * p[1] * q[1])).max(1.0).acosh()))
        }
        "hiperbolic.geodesica_semiplano" => {
            expect_arity("hiperbolic.geodesica_semiplano", args, 2)?;
            let p = expect_halfplane_point(&args[0], "hiperbolic.geodesica_semiplano: p")?;
            let q = expect_halfplane_point(&args[1], "hiperbolic.geodesica_semiplano: q")?;
            if c_abs2(&c_sub(&p, &q)) <= 1e-18 {
                return Err(
                    "hiperbolic.geodesica_semiplano: los dos puntos deben ser distintos"
                        .to_string(),
                );
            }
            if (p[0] - q[0]).abs() <= 1e-12 {
                Ok(Value::Model(vec![
                    (
                        "tipo".to_string(),
                        Value::Str("geodesica_semiplano".to_string()),
                    ),
                    ("forma".to_string(), Value::Str("vertical".to_string())),
                    ("x".to_string(), num(p[0])),
                    ("desde".to_string(), to_list(&p)),
                    ("hasta".to_string(), to_list(&q)),
                ]))
            } else {
                let cx = ((q[0] * q[0] + q[1] * q[1]) - (p[0] * p[0] + p[1] * p[1]))
                    / (2.0 * (q[0] - p[0]));
                let radio = ((p[0] - cx).powi(2) + p[1].powi(2)).sqrt();
                Ok(Value::Model(vec![
                    (
                        "tipo".to_string(),
                        Value::Str("geodesica_semiplano".to_string()),
                    ),
                    ("forma".to_string(), Value::Str("semicirculo".to_string())),
                    ("centro".to_string(), to_list(&[cx, 0.0])),
                    ("radio".to_string(), num(radio)),
                    ("desde".to_string(), to_list(&p)),
                    ("hasta".to_string(), to_list(&q)),
                ]))
            }
        }
        "hiperbolic.distancia_klein" => {
            expect_arity("hiperbolic.distancia_klein", args, 2)?;
            let p = expect_disk_point(&args[0], "hiperbolic.distancia_klein: p", false)?;
            let q = expect_disk_point(&args[1], "hiperbolic.distancia_klein: q", false)?;
            Ok(num(klein_distance(&p, &q)))
        }
        "hiperbolic.disco_a_semiplano" => {
            expect_arity("hiperbolic.disco_a_semiplano", args, 1)?;
            let z = expect_disk_point(&args[0], "hiperbolic.disco_a_semiplano", false)?;
            // Cayley: w = i(1+z)/(1-z)
            let ratio = c_div(&c_add(&[1.0, 0.0], &z), &c_sub(&[1.0, 0.0], &z));
            Ok(to_list(&[-ratio[1], ratio[0]]))
        }
        "hiperbolic.semiplano_a_disco" => {
            expect_arity("hiperbolic.semiplano_a_disco", args, 1)?;
            let w = expect_halfplane_point(&args[0], "hiperbolic.semiplano_a_disco")?;
            // Inversa: z = (w-i)/(w+i)
            let z = c_div(&c_sub(&w, &[0.0, 1.0]), &c_add(&w, &[0.0, 1.0]));
            Ok(to_list(&z))
        }
        "hiperbolic.disco_a_klein" => {
            expect_arity("hiperbolic.disco_a_klein", args, 1)?;
            let p = expect_disk_point(&args[0], "hiperbolic.disco_a_klein", false)?;
            let denom = 1.0 + c_abs2(&p);
            Ok(to_list(&[2.0 * p[0] / denom, 2.0 * p[1] / denom]))
        }
        "hiperbolic.klein_a_disco" => {
            expect_arity("hiperbolic.klein_a_disco", args, 1)?;
            let k = expect_disk_point(&args[0], "hiperbolic.klein_a_disco", false)?;
            let denom = 1.0 + (1.0 - c_abs2(&k)).max(0.0).sqrt();
            Ok(to_list(&[k[0] / denom, k[1] / denom]))
        }
        "hiperbolic.disco_a_hiperboloide" => {
            expect_arity("hiperbolic.disco_a_hiperboloide", args, 1)?;
            let p = expect_disk_point(&args[0], "hiperbolic.disco_a_hiperboloide", false)?;
            let denom = 1.0 - c_abs2(&p);
            Ok(to_list(&[
                2.0 * p[0] / denom,
                2.0 * p[1] / denom,
                (1.0 + c_abs2(&p)) / denom,
            ]))
        }
        "hiperbolic.hiperboloide_a_disco" => {
            expect_arity("hiperbolic.hiperboloide_a_disco", args, 1)?;
            let point = expect_hyperboloid_point(&args[0], "hiperbolic.hiperboloide_a_disco")?;
            let denom = 1.0 + point[2];
            Ok(to_list(&[point[0] / denom, point[1] / denom]))
        }
        "hiperbolic.distancia_hiperboloide" => {
            expect_arity("hiperbolic.distancia_hiperboloide", args, 2)?;
            let p = expect_hyperboloid_point(&args[0], "hiperbolic.distancia_hiperboloide: p")?;
            let q = expect_hyperboloid_point(&args[1], "hiperbolic.distancia_hiperboloide: q")?;
            let cosh_d = p[2] * q[2] - p[0] * q[0] - p[1] * q[1];
            Ok(num(cosh_d.max(1.0).acosh()))
        }
        "hiperbolic.isometria_disco" => {
            expect_arity("hiperbolic.isometria_disco", args, 3)?;
            let a = expect_disk_point(&args[0], "hiperbolic.isometria_disco: a", false)?;
            let grados = value_to_f64(&args[1], "hiperbolic.isometria_disco: los grados")?;
            let z = expect_disk_point(&args[2], "hiperbolic.isometria_disco: z", true)?;
            Ok(to_list(&disk_isometry(&a, grados, &z)))
        }
        "hiperbolic.isometria_disco_inversa" => {
            expect_arity("hiperbolic.isometria_disco_inversa", args, 3)?;
            let a = expect_disk_point(&args[0], "hiperbolic.isometria_disco_inversa: a", false)?;
            let grados = value_to_f64(&args[1], "hiperbolic.isometria_disco_inversa: los grados")?;
            let w = expect_disk_point(&args[2], "hiperbolic.isometria_disco_inversa: w", true)?;
            Ok(to_list(&disk_isometry_inverse(&a, grados, &w)))
        }
        "hiperbolic.trasladar_semiplano" => {
            expect_arity("hiperbolic.trasladar_semiplano", args, 2)?;
            let p = expect_halfplane_point(&args[0], "hiperbolic.trasladar_semiplano: el punto")?;
            let dx = value_to_f64(&args[1], "hiperbolic.trasladar_semiplano: dx")?;
            Ok(to_list(&[p[0] + dx, p[1]]))
        }
        "hiperbolic.escalar_semiplano" => {
            expect_arity("hiperbolic.escalar_semiplano", args, 2)?;
            let p = expect_halfplane_point(&args[0], "hiperbolic.escalar_semiplano: el punto")?;
            let factor = value_to_f64(&args[1], "hiperbolic.escalar_semiplano: el factor")?;
            if factor <= 0.0 {
                return Err(format!(
                    "hiperbolic.escalar_semiplano: el factor debe ser mayor que cero (se obtuvo {})",
                    factor
                ));
            }
            Ok(to_list(&[p[0] * factor, p[1] * factor]))
        }
        "hiperbolic.invertir_semiplano" => {
            expect_arity("hiperbolic.invertir_semiplano", args, 1)?;
            let p = expect_halfplane_point(&args[0], "hiperbolic.invertir_semiplano")?;
            let denom = c_abs2(&p);
            Ok(to_list(&[-p[0] / denom, p[1] / denom]))
        }
        "hiperbolic.triangulo_lados" => {
            expect_arity("hiperbolic.triangulo_lados", args, 3)?;
            let a = value_to_f64(&args[0], "hiperbolic.triangulo_lados: el lado a")?;
            let b = value_to_f64(&args[1], "hiperbolic.triangulo_lados: el lado b")?;
            let c = value_to_f64(&args[2], "hiperbolic.triangulo_lados: el lado c")?;
            if a <= 0.0 || b <= 0.0 || c <= 0.0 {
                return Err(
                    "hiperbolic.triangulo_lados: los lados deben ser mayores que cero".to_string(),
                );
            }
            if a >= b + c || b >= a + c || c >= a + b {
                return Err(format!(
                    "hiperbolic.triangulo_lados: {}, {} y {} no forman un triangulo (cada lado debe ser menor que la suma de los otros dos)",
                    a, b, c
                ));
            }
            let angle_opposite = |side: f64, x: f64, y: f64| -> f64 {
                let cos =
                    ((x.cosh() * y.cosh() - side.cosh()) / (x.sinh() * y.sinh())).clamp(-1.0, 1.0);
                cos.acos().to_degrees()
            };
            let angles = [
                angle_opposite(a, b, c),
                angle_opposite(b, a, c),
                angle_opposite(c, a, b),
            ];
            let defect = 180.0 - angles.iter().sum::<f64>();
            Ok(Value::Model(vec![
                ("angulos".to_string(), to_list(&angles)),
                ("defecto".to_string(), num(defect)),
                ("area".to_string(), num(defect.to_radians())),
            ]))
        }
        "hiperbolic.triangulo_angulos" => {
            expect_arity("hiperbolic.triangulo_angulos", args, 3)?;
            let angles_deg = [
                value_to_f64(&args[0], "hiperbolic.triangulo_angulos: el angulo A")?,
                value_to_f64(&args[1], "hiperbolic.triangulo_angulos: el angulo B")?,
                value_to_f64(&args[2], "hiperbolic.triangulo_angulos: el angulo C")?,
            ];
            if angles_deg.iter().any(|&x| x <= 0.0 || x >= 180.0) {
                return Err(
                    "hiperbolic.triangulo_angulos: cada angulo debe estar entre 0 y 180 grados"
                        .to_string(),
                );
            }
            let defect_deg = 180.0 - angles_deg.iter().sum::<f64>();
            if defect_deg <= 0.0 {
                return Err(format!(
                    "hiperbolic.triangulo_angulos: la suma de angulos ({}) debe ser menor que 180 en hiperbolica (defecto positivo)",
                    angles_deg.iter().sum::<f64>()
                ));
            }
            let rad: Vec<f64> = angles_deg.iter().map(|a| a.to_radians()).collect();
            let side_opposite = |i: usize, j: usize, k: usize| -> f64 {
                let cosh_side =
                    (rad[i].cos() + rad[j].cos() * rad[k].cos()) / (rad[j].sin() * rad[k].sin());
                cosh_side.max(1.0).acosh()
            };
            let sides = [
                side_opposite(0, 1, 2),
                side_opposite(1, 0, 2),
                side_opposite(2, 0, 1),
            ];
            Ok(Value::Model(vec![
                ("lados".to_string(), to_list(&sides)),
                ("defecto".to_string(), num(defect_deg)),
                ("area".to_string(), num(defect_deg.to_radians())),
            ]))
        }
        _ => Err(format!("Función de librería no encontrada: '{}'", id)),
    }
}

fn klein_distance(p: &C, q: &C) -> f64 {
    let diff = c_sub(q, p);
    let len2 = c_abs2(&diff);
    if len2 <= 1e-18 {
        return 0.0;
    }
    let len = len2.sqrt();
    let u = [diff[0] / len, diff[1] / len];
    let pu = p[0] * u[0] + p[1] * u[1];
    let disc = (pu * pu - c_abs2(p) + 1.0).max(0.0).sqrt();
    let s_minus = -pu - disc;
    let s_plus = -pu + disc;
    let cross = ((-s_minus) * (s_plus - len)) / ((len - s_minus) * s_plus);
    (0.5 * cross.ln()).abs()
}

fn disk_isometry(a: &C, grados: f64, z: &C) -> C {
    // e^{iθ} (z-a)/(1-conj(a) z)
    let u = mobius(z, a);
    let theta = grados.to_radians();
    let (sin, cos) = theta.sin_cos();
    [u[0] * cos - u[1] * sin, u[0] * sin + u[1] * cos]
}

fn disk_isometry_inverse(a: &C, grados: f64, w: &C) -> C {
    // Inversa: desrotar por -θ y aplicar mobius_inv.
    let theta = grados.to_radians();
    let (sin, cos) = theta.sin_cos();
    let u = [w[0] * cos + w[1] * sin, -w[0] * sin + w[1] * cos];
    mobius_inv(&u, a)
}

fn ultraparallel_geo(p: &C, geo: &Geo) -> Result<(Geo, C), String> {
    let what = "hiperbolic.ultraparalela";
    // 1) Punto de la geodésica más cercano al origen.
    let z0: C = match geo {
        Geo::Diametro { .. } => [0.0, 0.0],
        Geo::Arco { centro, radio } => {
            let norm = c_abs2(centro).sqrt();
            let scale = (norm - radio) / norm;
            [centro[0] * scale, centro[1] * scale]
        }
    };
    // 2) Dirección del diámetro imagen (tras mandar z0 al origen).
    let (e1, _) = geo_extremos(geo);
    let mapped_e1 = mobius(&e1, &z0);
    let u = c_unit(&mapped_e1);
    // 3) Coordenadas del punto: primero Möbius, después rotar u a la real.
    let w1 = mobius(p, &z0);
    let w0 = c_mul(&c_conj(&u), &w1);
    // 4) Muestrear 3 puntos de la perpendicular en coordenadas rotadas:
    //    círculos con centro sobre el eje real, ortogonales al borde;
    //    o el diámetro imaginario si w0 está sobre el eje imaginario.
    let samples: Vec<C> = if w0[0].abs() <= 1e-9 {
        vec![[0.0, 0.5], [0.0, -0.5], [0.0, 0.25]]
    } else {
        let cx = (1.0 + c_abs2(&w0)) / (2.0 * w0[0]);
        let radio = (cx * cx - 1.0).max(0.0).sqrt();
        let base_angle = (w0[1]).atan2(w0[0] - cx);
        [-0.6, 0.0, 0.6]
            .iter()
            .map(|&off| {
                let ang = base_angle + off;
                [cx + radio * ang.cos(), radio * ang.sin()]
            })
            .collect()
    };
    // 5) Volver al disco original y ajustar la geodésica por esos puntos.
    let mapped: Vec<C> = samples
        .iter()
        .map(|w| mobius_inv(&c_mul(&u, w), &z0))
        .collect();
    let geo = geodesic_from_three(&mapped[0], &mapped[1], &mapped[2], what)?;
    Ok((geo, mapped[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    fn assert_point_approx(got: &C, expected: &C, tol: f64) {
        assert!(
            approx(got[0], expected[0], tol) && approx(got[1], expected[1], tol),
            "punto {:?} vs {:?}",
            got,
            expected
        );
    }

    #[test]
    fn distancia_y_punto_medio_disco() {
        let origin: C = [0.0, 0.0];
        // Del origen a (0.5, 0): 2*atanh(0.5) = ln(3).
        let d = disk_distance(&origin, &[0.5, 0.0]);
        assert!(approx(d, 3.0f64.ln(), 1e-12), "d = {}", d);
        assert!(approx(disk_distance(&origin, &origin), 0.0, 1e-12));
        // Simetría.
        let p: C = [0.3, -0.2];
        let q: C = [-0.4, 0.5];
        assert!(approx(disk_distance(&p, &q), disk_distance(&q, &p), 1e-12));
        // El punto medio está a mitad de camino en ambas mitades.
        let mid = disk_geodesic_point(&p, &q, 0.5);
        let total = disk_distance(&p, &q);
        assert!(approx(disk_distance(&p, &mid), total / 2.0, 1e-9));
        assert!(approx(disk_distance(&mid, &q), total / 2.0, 1e-9));
        // t=0 y t=1 devuelven los extremos.
        assert_point_approx(&disk_geodesic_point(&p, &q, 0.0), &p, 1e-12);
        assert_point_approx(&disk_geodesic_point(&p, &q, 1.0), &q, 1e-9);
    }

    #[test]
    fn geodésicas_y_extremos() {
        // Diámetro horizontal por (-0.5,0)-(0.5,0): extremos (±1, 0).
        let geo = geodesic_geo(&[-0.5, 0.0], &[0.5, 0.0], "test").unwrap();
        let (e1, e2) = geo_extremos(&geo);
        let as_set = approx(c_abs2(&e1), 1.0, 1e-12)
            && approx(c_abs2(&e2), 1.0, 1e-12)
            && ((approx(e1[0], -1.0, 1e-12) && approx(e2[0], 1.0, 1e-12))
                || (approx(e1[0], 1.0, 1e-12) && approx(e2[0], -1.0, 1e-12)));
        assert!(as_set, "extremos {:?} {:?}", e1, e2);

        // Arco por (0.5,0) y (0,0.5): el centro debe hacer ortogonal al
        // círculo unidad: |c|² = R² + 1, y los extremos en el borde.
        let geo = geodesic_geo(&[0.5, 0.0], &[0.0, 0.5], "test").unwrap();
        match &geo {
            Geo::Arco { centro, radio } => {
                assert!(approx(c_abs2(centro), radio * radio + 1.0, 1e-9));
                // equidista de los dos puntos
                let d1 = c_abs2(&c_sub(centro, &[0.5, 0.0])).sqrt();
                let d2 = c_abs2(&c_sub(centro, &[0.0, 0.5])).sqrt();
                assert!(approx(d1, *radio, 1e-9) && approx(d2, *radio, 1e-9));
            }
            other => panic!("se esperaba arco, se obtuvo {:?}", other),
        }
        let (e1, e2) = geo_extremos(&geo);
        assert!(approx(c_abs2(&e1), 1.0, 1e-9) && approx(c_abs2(&e2), 1.0, 1e-9));

        // Circuncentro de tres puntos colineales con el origen: None.
        assert!(circumcenter(&[0.1, 0.0], &[0.2, 0.0], &[0.3, 0.0]).is_none());

        // Geodésica por punto + extremo ideal comparte ese extremo.
        let g = geodesic_extreme_geo(&[0.0, 0.0], &[0.6, 0.8]);
        let (f1, f2) = geo_extremos(&g);
        let on = approx(f1[0], 0.6, 1e-9) && approx(f1[1], 0.8, 1e-9)
            || approx(f2[0], 0.6, 1e-9) && approx(f2[1], 0.8, 1e-9);
        assert!(on, "extremos {:?} {:?}", f1, f2);
    }

    #[test]
    fn angulos_defecto_y_area() {
        // Triángulo en el disco: suma < 180 y area = defecto en radianes.
        let angles = triangle_angles_rad(&[0.0, 0.0], &[0.5, 0.0], &[0.0, 0.5]).unwrap();
        let sum: f64 = angles.iter().sum();
        assert!(sum < PI, "suma = {}", sum.to_degrees());
        assert!(sum > 0.0);

        // Regresión: vértices que antes cruzaban las tangentes (ángulo
        // suplementario en el tercer vértice) y daban suma >= 180°.
        let angles2 = triangle_angles_rad(&[0.0, 0.0], &[0.5, 0.5], &[0.0, 0.5]).unwrap();
        let sum2: f64 = angles2.iter().sum();
        assert!(sum2 < PI, "suma2 = {}", sum2.to_degrees());
        assert!(PI - sum2 > 0.5, "defecto2 = {}", (PI - sum2).to_degrees());

        // Paralelismo: Π(0) = 90°, Π decrece.
        let pi0 = (2.0 * (0.0f64).exp().atan()).to_degrees();
        assert!(approx(pi0, 90.0, 1e-9));
        let pi1 = (2.0 * (-1.0f64).exp().atan()).to_degrees();
        assert!(pi1 > 40.0 && pi1 < 41.0, "Π(1) = {}", pi1);

        // Identidad hiperbólica cosh² − sinh² = 1.
        for x in [-2.0f64, -0.5, 0.0, 1.3] {
            assert!(approx(x.cosh().powi(2) - x.sinh().powi(2), 1.0, 1e-12));
        }
    }

    #[test]
    fn conversiones_entre_modelos() {
        let p: C = [0.3, -0.2];
        // Disco -> semiplano -> disco.
        let ratio = c_div(&c_add(&[1.0, 0.0], &p), &c_sub(&[1.0, 0.0], &p));
        let w = [-ratio[1], ratio[0]];
        assert!(w[1] > 0.0);
        let back = c_div(&c_sub(&w, &[0.0, 1.0]), &c_add(&w, &[0.0, 1.0]));
        assert_point_approx(&back, &p, 1e-12);

        // La distancia se conserva: disco vs semiplano de los convertidos.
        let q: C = [-0.4, 0.5];
        let ratio_q = c_div(&c_add(&[1.0, 0.0], &q), &c_sub(&[1.0, 0.0], &q));
        let wq = [-ratio_q[1], ratio_q[0]];
        let d_disk = disk_distance(&p, &q);
        let diff2 = c_abs2(&c_sub(&w, &wq));
        let d_half = (1.0 + diff2 / (2.0 * w[1] * wq[1])).acosh();
        assert!(approx(d_disk, d_half, 1e-9), "{} vs {}", d_disk, d_half);

        // Disco -> Klein -> disco, y la distancia de Klein coincide.
        let denom = 1.0 + c_abs2(&p);
        let kp = [2.0 * p[0] / denom, 2.0 * p[1] / denom];
        let denom_back = 1.0 + (1.0 - c_abs2(&kp)).sqrt();
        assert_point_approx(&[kp[0] / denom_back, kp[1] / denom_back], &p, 1e-12);
        let denom_q = 1.0 + c_abs2(&q);
        let kq = [2.0 * q[0] / denom_q, 2.0 * q[1] / denom_q];
        assert!(approx(klein_distance(&kp, &kq), d_disk, 1e-9));

        // Disco -> hiperboloide -> disco, y distancia de Lorentz coincide.
        let den = 1.0 - c_abs2(&p);
        let hp = [2.0 * p[0] / den, 2.0 * p[1] / den, (1.0 + c_abs2(&p)) / den];
        let mink = hp[2] * hp[2] - hp[0] * hp[0] - hp[1] * hp[1];
        assert!(approx(mink, 1.0, 1e-9));
        assert_point_approx(&[hp[0] / (1.0 + hp[2]), hp[1] / (1.0 + hp[2])], &p, 1e-12);
        let den_q = 1.0 - c_abs2(&q);
        let hq = [
            2.0 * q[0] / den_q,
            2.0 * q[1] / den_q,
            (1.0 + c_abs2(&q)) / den_q,
        ];
        let cosh_d = hp[2] * hq[2] - hp[0] * hq[0] - hp[1] * hq[1];
        assert!(approx(cosh_d.acosh(), d_disk, 1e-9));
    }

    #[test]
    fn isometrias_y_ultraparalela() {
        let p: C = [0.2, 0.1];
        let q: C = [-0.3, 0.4];
        let a: C = [0.4, -0.1];
        // La isometría conserva la distancia y tiene inversa.
        let pw = disk_isometry(&a, 30.0, &p);
        let qw = disk_isometry(&a, 30.0, &q);
        assert!(approx(disk_distance(&pw, &qw), disk_distance(&p, &q), 1e-9));
        assert_point_approx(&disk_isometry_inverse(&a, 30.0, &pw), &p, 1e-9);

        // Ultraparalela: no comparte extremos con la recta original y
        // pasa por el punto dado.
        let point: C = [0.1, 0.3];
        let line = geodesic_geo(&[-0.5, 0.0], &[0.5, 0.0], "test").unwrap();
        let (ultra, _segundo) = ultraparallel_geo(&point, &line).unwrap();
        let (u1, u2) = geo_extremos(&ultra);
        let (l1, l2) = geo_extremos(&line);
        let shared = [u1, u2].iter().any(|u| {
            approx(u[0], l1[0], 1e-6) && approx(u[1], l1[1], 1e-6)
                || approx(u[0], l2[0], 1e-6) && approx(u[1], l2[1], 1e-6)
        });
        assert!(!shared, "la ultraparalela no debe compartir extremos");
        // El punto dado está sobre la ultraparalela construida.
        let on_line = match &ultra {
            Geo::Diametro { direccion } => c_cross(direccion, &point).abs() < 1e-6,
            Geo::Arco { centro, radio } => {
                let d = c_abs2(&c_sub(centro, &point)).sqrt();
                approx(d, *radio, 1e-6)
            }
        };
        assert!(on_line, "el punto debe estar sobre la ultraparalela");
    }

    #[test]
    fn triangulo_lados_angulos_ida_y_vuelta() {
        // Lados 1,1,1 -> ángulos iguales, defecto > 0.
        let cosh1 = 1.0f64.cosh();
        let sinh1 = 1.0f64.sinh();
        let cos_a = ((cosh1 * cosh1 - cosh1) / (sinh1 * sinh1)).clamp(-1.0, 1.0);
        let angle = cos_a.acos().to_degrees();
        assert!(angle < 60.0 && angle > 0.0, "angulo = {}", angle);
        // Y de vuelta: con los tres ángulos iguales se recuperan lados 1.
        let cosh_side = (angle.to_radians().cos() + angle.to_radians().cos().powi(2))
            / angle.to_radians().sin().powi(2);
        assert!(approx(cosh_side.acosh(), 1.0, 1e-9));
    }
}
