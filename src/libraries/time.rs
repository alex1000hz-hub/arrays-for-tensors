//! Librería `time`: reloj y esperas, al estilo de `time` de Python.
//!
//! API pública (con `collect time`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `time.time()` | `decimal` | Segundos Unix desde 1970-01-01 (como `time.time()` de Python) |
//! | `time.sleep(segundos)` | `nil` | Duerme ese tiempo; acepta enteros y decimales (p. ej. `0.5`) |
//! | `time.fecha([ts])` | `Model` | Fecha UTC de `ts` (o de ahora): `anio`, `mes`, `dia`, `hora`, `minuto`, `segundo`, `dia_semana` (0 = lunes ... 6 = domingo) |
//! | `time.formatear(ts, patron)` | `stringt` | `ts` formateado con `%Y %m %d %H %M %S %y %j %%` |
//! | `time.desde_texto(texto[, patron])` | `decimal` | Timestamp de `texto`; sin patrón acepta `AAAA-MM-DD HH:MM:SS` y `AAAA-MM-DD` |
//! | `time.cronometro()` | `cronometro` | Objeto medidor: `.transcurrido()`/`.elapsed()` segundos desde su creación, `.reiniciar()`/`.reset()` vuelve a cero y devuelve `nil`, `.vuelta()`/`.lap()` segundos desde la última vuelta (o desde el inicio) y reinicia la marca de vuelta |
//! | `time.duracion(segundos)` | `Model` | Descompone segundos no negativos en `dias`, `horas`, `minutos`, `segundos` (resto < 60), `total_segundos` |
//!
//! `time.sleep` acepta `number` o `decimal` y exige un valor finito y no
//! negativo (máximo 1 000 000 s). Devuelve `nil`, igual que `write`.
//! Las fechas son UTC (sin zona horaria ni dependencias): conversión
//! de calendario propia, válida antes y después de 1970.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::value::Value;

const TIME_MEMBERS: &str = "time, sleep, fecha, formatear, desde_texto, cronometro, duracion";
const CRONO_METHODS: &str = "transcurrido, elapsed, reiniciar, reset, vuelta, lap, duracion_modelo";

/// Cronómetros vivos (`time.cronometro()`): instante de creación y
/// marca de la última vuelta, por id. Igual que el registro de
/// imágenes de `vision`: el valor del lenguaje guarda solo el id.
struct CronoState {
    start: Instant,
    lap_mark: Instant,
}

static CRONOS: OnceLock<Mutex<HashMap<usize, CronoState>>> = OnceLock::new();
static NEXT_CRORO_ID: AtomicUsize = AtomicUsize::new(1);

fn lock_cronos() -> Result<MutexGuard<'static, HashMap<usize, CronoState>>, String> {
    CRONOS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "El registro de cronómetros está bloqueado por un error previo".to_string())
}

/// Crea un cronómetro nuevo y devuelve su `Value`.
fn new_cronometro() -> Value {
    let id = NEXT_CRORO_ID.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut map) = lock_cronos() {
        let now = Instant::now();
        map.insert(
            id,
            CronoState {
                start: now,
                lap_mark: now,
            },
        );
    }
    Value::Cronometro(id)
}

/// Texto corto de un cronómetro para `write(cronometro)`.
pub fn describe_cronometro(id: usize) -> String {
    match crono_snapshot(id) {
        Ok(state) => format!("cronometro({}s)", state.start.elapsed().as_secs_f64()),
        Err(_) => "cronometro(?)".to_string(),
    }
}

/// Métodos de un cronómetro: `transcurrido()`/`elapsed()`,
/// `reiniciar()`/`reset()` (devuelve nil), `vuelta()`/`lap()`
/// (segundos desde la última vuelta o desde el inicio; actualiza la
/// marca) y `duracion_modelo()` (Model como `time.duracion`).
pub fn cronometro_method(id: usize, name: &str, args: &[Value]) -> Result<Value, String> {
    expect_no_args(name, args)?;
    match name {
        "transcurrido" | "elapsed" | "tiempo" => {
            let state = crono_snapshot(id)?;
            Ok(Value::Decimal(state.start.elapsed().as_secs_f64()))
        }
        "reiniciar" | "reset" => {
            let mut map = lock_cronos()?;
            let state = map
                .get_mut(&id)
                .ok_or_else(|| "cronometro: este cronómetro ya no existe".to_string())?;
            let now = Instant::now();
            state.start = now;
            state.lap_mark = now;
            Ok(Value::Nil)
        }
        "vuelta" | "lap" => {
            let mut map = lock_cronos()?;
            let state = map
                .get_mut(&id)
                .ok_or_else(|| "cronometro: este cronómetro ya no existe".to_string())?;
            let now = Instant::now();
            let secs = now.duration_since(state.lap_mark).as_secs_f64();
            state.lap_mark = now;
            Ok(Value::Decimal(secs))
        }
        "duracion_modelo" => {
            let state = crono_snapshot(id)?;
            Ok(duracion_model(state.start.elapsed().as_secs_f64()))
        }
        _ => Err(format!(
            "El cronómetro no tiene el método '{}'. Métodos disponibles: {}",
            name, CRONO_METHODS
        )),
    }
}

/// Descompone segundos (>= 0) en días/horas/minutos/segundos.
fn duracion_model(seconds: f64) -> Value {
    let total = seconds.max(0.0);
    let whole = total.floor() as i64;
    let dias = whole / 86_400;
    let horas = (whole % 86_400) / 3600;
    let minutos = (whole % 3600) / 60;
    let segs = whole % 60;
    Value::Model(vec![
        ("dias".to_string(), Value::Number(dias)),
        ("horas".to_string(), Value::Number(horas)),
        ("minutos".to_string(), Value::Number(minutos)),
        ("segundos".to_string(), Value::Number(segs)),
        ("total_segundos".to_string(), Value::Decimal(total)),
    ])
}

fn crono_snapshot(id: usize) -> Result<CronoState, String> {
    let map = lock_cronos()?;
    map.get(&id)
        .map(|s| CronoState {
            start: s.start,
            lap_mark: s.lap_mark,
        })
        .ok_or_else(|| {
            "cronometro: este cronómetro ya no existe (el programa terminó o fue liberado)"
                .to_string()
        })
}

fn expect_no_args(name: &str, args: &[Value]) -> Result<(), String> {
    if !args.is_empty() {
        return Err(format!(
            "'{}' espera 0 argumentos, pero recibió {}",
            name,
            args.len()
        ));
    }
    Ok(())
}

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
        ("time", "fecha") | ("time", "date") => Ok(Value::NativeFn("time.fecha".to_string())),
        ("time", "formatear") | ("time", "format") => {
            Ok(Value::NativeFn("time.formatear".to_string()))
        }
        ("time", "desde_texto") | ("time", "parse") => {
            Ok(Value::NativeFn("time.desde_texto".to_string()))
        }
        ("time", "cronometro") | ("time", "cronometer") | ("time", "stopwatch") => {
            Ok(Value::NativeFn("time.cronometro".to_string()))
        }
        ("time", "duracion") | ("time", "duration") => {
            Ok(Value::NativeFn("time.duracion".to_string()))
        }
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
        "time.fecha" => {
            if args.len() > 1 {
                return Err(format!(
                    "time.fecha espera 0 o 1 argumentos ([timestamp]), pero recibió {}",
                    args.len()
                ));
            }
            let ts = match args.first() {
                None => unix_now(),
                Some(value) => expect_timestamp(value, "time.fecha")?,
            };
            Ok(fecha_model(ts))
        }
        "time.formatear" => {
            if args.len() != 2 {
                return Err(format!(
                    "time.formatear espera 2 argumentos (timestamp, patron), pero recibió {}",
                    args.len()
                ));
            }
            let ts = expect_timestamp(&args[0], "time.formatear")?;
            let patron = expect_str(&args[1], "time.formatear: el patron")?;
            Ok(Value::Str(format_with(ts, &patron)?))
        }
        "time.desde_texto" => {
            if args.is_empty() || args.len() > 2 {
                return Err(format!(
                    "time.desde_texto espera 1 o 2 argumentos (texto[, patron]), pero recibió {}",
                    args.len()
                ));
            }
            let texto = expect_str(&args[0], "time.desde_texto: el texto")?;
            let ts = match args.get(1) {
                Some(value) => {
                    let patron = expect_str(value, "time.desde_texto: el patron")?;
                    parse_with(&texto, &patron)?
                }
                None => parse_default(&texto)?,
            };
            Ok(Value::Decimal(ts))
        }
        "time.cronometro" => {
            if !args.is_empty() {
                return Err(format!(
                    "time.cronometro espera 0 argumentos, pero recibió {}",
                    args.len()
                ));
            }
            Ok(new_cronometro())
        }
        "time.duracion" => {
            if args.len() != 1 {
                return Err(format!(
                    "time.duracion espera 1 argumento (segundos), pero recibió {}",
                    args.len()
                ));
            }
            let seconds = expect_seconds_nonneg(&args[0], "time.duracion")?;
            Ok(duracion_model(seconds))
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

fn expect_timestamp(value: &Value, fname: &str) -> Result<f64, String> {
    let ts = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(dec) => *dec,
        other => {
            return Err(format!(
                "{} espera un timestamp number/decimal, pero recibió {}",
                fname,
                other.type_name()
            ))
        }
    };
    if !ts.is_finite() {
        return Err(format!("{} espera un timestamp finito", fname));
    }
    Ok(ts)
}

fn expect_str(value: &Value, what: &str) -> Result<String, String> {
    match value {
        Value::Str(text) => Ok(text.clone()),
        other => Err(format!(
            "{} debe ser un stringt, pero se obtuvo {}",
            what,
            other.type_name()
        )),
    }
}

struct Civil {
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    /// 0 = lunes ... 6 = domingo.
    weekday: i64,
}

fn civil_from_ts(ts: f64) -> Civil {
    let total = ts.floor() as i64;
    let days = total.div_euclid(86_400);
    let secs = total.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    Civil {
        year,
        month,
        day,
        hour: (secs / 3600) as u32,
        minute: ((secs % 3600) / 60) as u32,
        second: (secs % 60) as u32,
        // El día 0 (1970-01-01) fue jueves: lunes = 0, jueves = 3.
        weekday: (days.rem_euclid(7) + 3) % 7,
    }
}

/// Días desde 1970-01-01 -> (año, mes, día). Algoritmo de calendario
/// estándar (Howard Hinnant), con división euclidiana para negativos.
fn civil_from_days(z_in: i64) -> (i64, u32, u32) {
    let z = z_in + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

/// (año, mes, día) -> días desde 1970-01-01 (inverso de `civil_from_days`).
fn days_from_civil(year_in: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year_in - 1 } else { year_in };
    let era = year.div_euclid(400);
    let yoe = year.rem_euclid(400);
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn is_leap(year: i64) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn day_of_year(year: i64, month: u32, day: u32) -> u32 {
    let mut total = day;
    for m in 1..month {
        total += days_in_month(year, m);
    }
    total
}

fn fecha_model(ts: f64) -> Value {
    let c = civil_from_ts(ts);
    Value::Model(vec![
        ("anio".to_string(), Value::Number(c.year)),
        ("mes".to_string(), Value::Number(c.month as i64)),
        ("dia".to_string(), Value::Number(c.day as i64)),
        ("hora".to_string(), Value::Number(c.hour as i64)),
        ("minuto".to_string(), Value::Number(c.minute as i64)),
        ("segundo".to_string(), Value::Number(c.second as i64)),
        ("dia_semana".to_string(), Value::Number(c.weekday)),
    ])
}

const SPEC_MSG: &str = "soportados: %Y %m %d %H %M %S %y %j %%";

fn format_with(ts: f64, patron: &str) -> Result<String, String> {
    let c = civil_from_ts(ts);
    let mut out = String::new();
    let mut chars = patron.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            None => {
                return Err(format!(
                    "time.formatear: '%' al final del patron ({})",
                    SPEC_MSG
                ))
            }
            Some(spec) => match spec {
                'Y' => out.push_str(&format!("{:04}", c.year)),
                'y' => out.push_str(&format!("{:02}", c.year.rem_euclid(100))),
                'm' => out.push_str(&format!("{:02}", c.month)),
                'd' => out.push_str(&format!("{:02}", c.day)),
                'H' => out.push_str(&format!("{:02}", c.hour)),
                'M' => out.push_str(&format!("{:02}", c.minute)),
                'S' => out.push_str(&format!("{:02}", c.second)),
                'j' => out.push_str(&format!("{:03}", day_of_year(c.year, c.month, c.day))),
                '%' => out.push('%'),
                other => {
                    return Err(format!(
                        "time.formatear: especificador no soportado '%{}' ({})",
                        other, SPEC_MSG
                    ))
                }
            },
        }
    }
    Ok(out)
}

fn parse_default(texto: &str) -> Result<f64, String> {
    parse_with(texto, "%Y-%m-%d %H:%M:%S").or_else(|_| parse_with(texto, "%Y-%m-%d"))
}

fn parse_err(texto: &str, patron: &str) -> String {
    format!(
        "time.desde_texto: no se pudo interpretar '{}' con el patron '{}' ({})",
        texto, patron, SPEC_MSG
    )
}

fn parse_with(texto: &str, patron: &str) -> Result<f64, String> {
    let t: Vec<char> = texto.chars().collect();
    let p: Vec<char> = patron.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    let (mut year, mut ordinal) = (None::<i64>, None::<i64>);
    let (mut month, mut day) = (1u32, 1u32);
    let (mut hour, mut minute, mut second) = (0u32, 0u32, 0u32);

    fn read_digits(t: &[char], ti: &mut usize, min: usize, max: usize) -> Result<i64, ()> {
        let mut value = 0i64;
        let mut count = 0usize;
        while *ti < t.len() && count < max && t[*ti].is_ascii_digit() {
            value = value * 10 + (t[*ti] as i64 - '0' as i64);
            *ti += 1;
            count += 1;
        }
        if count < min {
            Err(())
        } else {
            Ok(value)
        }
    }

    while pi < p.len() {
        if p[pi] != '%' {
            if ti >= t.len() || t[ti] != p[pi] {
                return Err(parse_err(texto, patron));
            }
            ti += 1;
            pi += 1;
            continue;
        }
        pi += 1;
        if pi >= p.len() {
            return Err(parse_err(texto, patron));
        }
        let bad = || parse_err(texto, patron);
        match p[pi] {
            'Y' | 'y' => {
                let (min, max) = if p[pi] == 'Y' { (4, 4) } else { (2, 2) };
                let v = read_digits(&t, &mut ti, min, max).map_err(|_| bad())?;
                year = Some(match p[pi] {
                    'Y' => v,
                    _ if v <= 69 => 2000 + v,
                    _ => 1900 + v,
                });
            }
            'm' => month = read_digits(&t, &mut ti, 1, 2).map_err(|_| bad())? as u32,
            'd' => day = read_digits(&t, &mut ti, 1, 2).map_err(|_| bad())? as u32,
            'H' => hour = read_digits(&t, &mut ti, 1, 2).map_err(|_| bad())? as u32,
            'M' => minute = read_digits(&t, &mut ti, 1, 2).map_err(|_| bad())? as u32,
            'S' => second = read_digits(&t, &mut ti, 1, 2).map_err(|_| bad())? as u32,
            'j' => ordinal = Some(read_digits(&t, &mut ti, 1, 3).map_err(|_| bad())?),
            '%' => {
                if ti >= t.len() || t[ti] != '%' {
                    return Err(bad());
                }
                ti += 1;
            }
            other => {
                return Err(format!(
                    "time.desde_texto: especificador no soportado '%{}' ({})",
                    other, SPEC_MSG
                ))
            }
        }
        pi += 1;
    }
    if ti != t.len() {
        return Err(parse_err(texto, patron));
    }
    let Some(year) = year else {
        return Err(format!(
            "time.desde_texto: el patron '{}' no incluye %Y ni %y",
            patron
        ));
    };
    if !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return Err(parse_err(texto, patron));
    }
    let (month_fin, day_fin) = match ordinal {
        Some(ord) => {
            let max = if is_leap(year) { 366 } else { 365 };
            if ord < 1 || ord > max {
                return Err(parse_err(texto, patron));
            }
            let (_, m, d) = civil_from_days(days_from_civil(year, 1, 1) + ord - 1);
            (m, d)
        }
        None => {
            if day < 1 || day > days_in_month(year, month) {
                return Err(parse_err(texto, patron));
            }
            (month, day)
        }
    };
    let ts = days_from_civil(year, month_fin, day_fin) * 86_400
        + hour as i64 * 3600
        + minute as i64 * 60
        + second as i64;
    Ok(ts as f64)
}

/// Segundos finitos >= 0 sin tope (para `time.duracion`).
fn expect_seconds_nonneg(value: &Value, fname: &str) -> Result<f64, String> {
    let seconds = match value {
        Value::Number(number) => *number as f64,
        Value::Decimal(dec) => *dec,
        other => {
            return Err(format!(
                "{} espera un número de segundos, pero recibió {}",
                fname,
                other.type_name()
            ))
        }
    };
    if !seconds.is_finite() {
        return Err(format!("{} espera un número finito de segundos", fname));
    }
    if seconds < 0.0 {
        return Err(format!(
            "{} espera segundos >= 0, pero recibió {}",
            fname, seconds
        ));
    }
    Ok(seconds)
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
        assert_eq!(
            native_fn(&resolve_member("time", "fecha").unwrap()),
            "time.fecha"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "date").unwrap()),
            "time.fecha"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "formatear").unwrap()),
            "time.formatear"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "format").unwrap()),
            "time.formatear"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "desde_texto").unwrap()),
            "time.desde_texto"
        );
        assert_eq!(
            native_fn(&resolve_member("time", "parse").unwrap()),
            "time.desde_texto"
        );
        let error = resolve_member("time", "noexiste").unwrap_err();
        assert!(
            error.contains("time, sleep, fecha, formatear, desde_texto"),
            "error: {}",
            error
        );
    }

    #[test]
    fn time_devuelve_decimal_positivo() {
        let value = call("time.time", &[]).unwrap();
        match value {
            Value::Decimal(seconds) => assert!(seconds > 0.0, "segundos: {}", seconds),
            other => panic!("se esperaba decimal, se obtuvo {:?}", other),
        }
    }

    fn field<'a>(model: &'a [(String, Value)], name: &str) -> &'a Value {
        &model.iter().find(|(k, _)| k == name).unwrap().1
    }

    #[test]
    fn fecha_epoch_bisiesto_y_negativo() {
        let Value::Model(m) = call("time.fecha", &[Value::Number(0)]).unwrap() else {
            panic!("fecha debe devolver un Model");
        };
        assert_eq!(field(&m, "anio"), &Value::Number(1970));
        assert_eq!(field(&m, "mes"), &Value::Number(1));
        assert_eq!(field(&m, "dia"), &Value::Number(1));
        assert_eq!(field(&m, "hora"), &Value::Number(0));
        assert_eq!(field(&m, "dia_semana"), &Value::Number(3)); // jueves

        // 2000-02-29 12:00:00 UTC (martes) = 951825600.
        let Value::Model(m) = call("time.fecha", &[Value::Number(951_825_600)]).unwrap() else {
            panic!("fecha debe devolver un Model");
        };
        assert_eq!(field(&m, "anio"), &Value::Number(2000));
        assert_eq!(field(&m, "mes"), &Value::Number(2));
        assert_eq!(field(&m, "dia"), &Value::Number(29));
        assert_eq!(field(&m, "hora"), &Value::Number(12));
        assert_eq!(field(&m, "dia_semana"), &Value::Number(1)); // martes

        // Un segundo antes del epoch: vuelta de día correcta.
        let Value::Model(m) = call("time.fecha", &[Value::Number(-1)]).unwrap() else {
            panic!("fecha debe devolver un Model");
        };
        assert_eq!(field(&m, "anio"), &Value::Number(1969));
        assert_eq!(field(&m, "mes"), &Value::Number(12));
        assert_eq!(field(&m, "dia"), &Value::Number(31));
        assert_eq!(field(&m, "segundo"), &Value::Number(59));
        assert_eq!(field(&m, "dia_semana"), &Value::Number(2)); // miércoles

        // Sin argumentos: el año actual (no puede ser <= 2000 a estas alturas).
        let Value::Model(m) = call("time.fecha", &[]).unwrap() else {
            panic!("fecha debe devolver un Model");
        };
        assert!(matches!(field(&m, "anio"), Value::Number(y) if *y > 2000));
        assert!(call("time.fecha", &[Value::Str("ayer".to_string())]).is_err());
        assert!(call("time.fecha", &[Value::Number(0), Value::Number(1)]).is_err());
    }

    #[test]
    fn formatear_patrones_y_errores() {
        let out = call(
            "time.formatear",
            &[
                Value::Number(951_825_600),
                Value::Str("%Y-%m-%d %H:%M:%S".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(out, Value::Str("2000-02-29 12:00:00".to_string()));

        let out = call(
            "time.formatear",
            &[
                Value::Number(951_825_600),
                Value::Str("%d/%m/%y dia %j %%".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(out, Value::Str("29/02/00 dia 060 %".to_string()));

        let error = call(
            "time.formatear",
            &[Value::Number(0), Value::Str("%Q".to_string())],
        )
        .unwrap_err();
        assert!(error.contains("no soportado"), "error: {}", error);
        assert!(call("time.formatear", &[Value::Number(0), Value::Number(1)]).is_err());
        assert!(call("time.formatear", &[Value::Number(0)]).is_err());
    }

    #[test]
    fn desde_texto_ida_y_vuelta_y_errores() {
        let with_time = call(
            "time.desde_texto",
            &[Value::Str("2000-02-29 12:00:00".to_string())],
        )
        .unwrap();
        assert_eq!(with_time, Value::Decimal(951_825_600.0));

        let date_only = call("time.desde_texto", &[Value::Str("2000-02-29".to_string())]).unwrap();
        assert_eq!(date_only, Value::Decimal(951_782_400.0));

        let custom = call(
            "time.desde_texto",
            &[
                Value::Str("29/02/2000".to_string()),
                Value::Str("%d/%m/%Y".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(custom, Value::Decimal(951_782_400.0));

        // %y con pivote: 70 -> 1970.
        let y70 = call(
            "time.desde_texto",
            &[
                Value::Str("01/01/70".to_string()),
                Value::Str("%d/%m/%y".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(y70, Value::Decimal(0.0));

        // %j: día 60 de 2000 es el 29/02.
        let ord = call(
            "time.desde_texto",
            &[
                Value::Str("2000-060".to_string()),
                Value::Str("%Y-%j".to_string()),
            ],
        )
        .unwrap();
        assert_eq!(ord, Value::Decimal(951_782_400.0));

        // 2023 no es bisiesto: el 29/02 no existe.
        assert!(call("time.desde_texto", &[Value::Str("2023-02-29".to_string())]).is_err());
        assert!(call("time.desde_texto", &[Value::Str("2026-13-01".to_string())]).is_err());
        assert!(call("time.desde_texto", &[Value::Str("no es fecha".to_string())]).is_err());
        assert!(call("time.desde_texto", &[]).is_err());
        assert!(call("time.desde_texto", &[Value::Number(1)]).is_err());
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
