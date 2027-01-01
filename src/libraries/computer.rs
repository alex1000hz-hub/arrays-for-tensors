//! Librería `computer`: información del equipo donde corre AFT.
//!
//! API pública (todo con `collect computer`):
//!
//! | Llamada | Devuelve | Qué hace |
//! |---|---|---|
//! | `computer.os()` | `stringt` | Sistema operativo (`windows`, `linux`, `macos`, ...) |
//! | `computer.arch()` | `stringt` | Arquitectura (`x86_64`, `aarch64`, ...) |
//! | `computer.cores()` | `number` | CPUs lógicas disponibles |
//! | `computer.hostname()` | `stringt` | Nombre del equipo (`""` si no se puede) |
//! | `computer.processor()` | `stringt` | Nombre/modelo del procesador (best-effort) |
//! | `computer.gpu.available()` | `bool` | `true` si se detecta una GPU/adaptador |
//! | `computer.gpu.name()` | `stringt` | Nombre de la primera GPU detectada (`""` si no hay) |
//! | `computer.gpu.count()` | `number` | Cantidad de GPU detectadas |
//! | `computer.cuda.available()` | `bool` | `true` si se detecta CUDA |
//! | `computer.cuda.version()` | `stringt` | Versión de CUDA detectada (`""` si no hay) |
//! | `computer.env(nombre[, defecto])` | `stringt` | Variable de entorno (o `defecto` si no existe) |
//! | `computer.cwd()` | `stringt` | Carpeta actual de trabajo (con `/`) |
//! | `computer.home()` | `stringt` | Carpeta personal del usuario (`""` si no se puede) |
//! | `computer.temp()` | `stringt` | Carpeta temporal del sistema (con `/`) |
//! | `computer.user()` | `stringt` | Nombre del usuario actual (`""` si no se puede) |
//! | `computer.pid()` | `number` | PID del proceso actual |
//! | `computer.info()` | `Model` | Resumen del equipo (os, arch, cores, ..., gpu/cuda, disco/RAM) |
//! | `computer.disk_memory([ruta])` | `Model` | Disco de `ruta` (o la carpeta actual): `ruta`, `total`, `libre`, `libre_total`, `usado`, `porcentaje_usado`, `ram_total`, `ram_libre` (bytes; RAM 0 si el SO no la reporta) |
//! | `computer.uptime()` | `number` | Segundos que lleva encendida la máquina (0 si el SO no lo reporta) |
//! | `computer.bateria()` | `Model` | Batería: `porcentaje` (0..100, -1 si no hay), `cargando` (bool), `disponible` (bool) |
//!
//! Tras el `collect` también valen las formas cortas `os()`, `arch()`,
//! `cores()`, `hostname()`, `processor()`, `gpu.available()`,
//! `gpu.name()`, `gpu.count()`, `cuda.available()`, `cuda.version()`,
//! `env(...)`, `cwd()`, `home()`, `temp()`, `user()`, `pid()`, `info()`,
//! `disk_memory(...)` y `uptime()`.
//!
//! `info()` devuelve un `Model` sin campo `name` con: `os`, `arch`,
//! `cores`, `hostname`, `processor`, `user`, `home`, `cwd`, `temp`,
//! `pid`, `gpu_available`, `gpu_name`, `gpu_count`, `cuda_available`,
//! `cuda_version`, `disco_total`, `disco_libre`, `ram_total`,
//! `ram_libre` y `uptime_segundos`.
//!
//! Las detecciones que lanzan procesos (`reg`, `lspci`,
//! `system_profiler`, `nvcc`, `nvidia-smi`) se hacen una sola vez y se
//! cachean: llamar dos veces a `computer.gpu.name()` no vuelve a
//! consultar el hardware.

use std::process::Command;
use std::sync::OnceLock;

use crate::value::Value;

const COMPUTER_MEMBERS: &str =
    "gpu, cuda, processor, os, arch, cores, hostname, env, cwd, home, temp, user, pid, info, disk_memory, uptime, bateria";
const GPU_MEMBERS: &str = "available, name, count";
const CUDA_MEMBERS: &str = "available, version";

/// Bindings que registra `collect computer`.
///
/// Esto NO carga ni ejecuta nada: son proxies livianos que solo guardan
/// un nombre ("computer", "computer.gpu") o un id ("computer.os").
/// La función real recién se resuelve al acceder a un miembro y se
/// ejecuta recién al llamarla.
pub fn bindings() -> Vec<(String, Value)> {
    vec![
        (
            "computer".to_string(),
            Value::Library("computer".to_string()),
        ),
        (
            "gpu".to_string(),
            Value::Library("computer.gpu".to_string()),
        ),
        (
            "cuda".to_string(),
            Value::Library("computer.cuda".to_string()),
        ),
        (
            "processor".to_string(),
            Value::NativeFn("computer.processor".to_string()),
        ),
        ("os".to_string(), Value::NativeFn("computer.os".to_string())),
        (
            "arch".to_string(),
            Value::NativeFn("computer.arch".to_string()),
        ),
        (
            "cores".to_string(),
            Value::NativeFn("computer.cores".to_string()),
        ),
        (
            "hostname".to_string(),
            Value::NativeFn("computer.hostname".to_string()),
        ),
        (
            "env".to_string(),
            Value::NativeFn("computer.env".to_string()),
        ),
        (
            "cwd".to_string(),
            Value::NativeFn("computer.cwd".to_string()),
        ),
        (
            "home".to_string(),
            Value::NativeFn("computer.home".to_string()),
        ),
        (
            "temp".to_string(),
            Value::NativeFn("computer.temp".to_string()),
        ),
        (
            "user".to_string(),
            Value::NativeFn("computer.user".to_string()),
        ),
        (
            "pid".to_string(),
            Value::NativeFn("computer.pid".to_string()),
        ),
        (
            "info".to_string(),
            Value::NativeFn("computer.info".to_string()),
        ),
        (
            "disk_memory".to_string(),
            Value::NativeFn("computer.disk_memory".to_string()),
        ),
        (
            "uptime".to_string(),
            Value::NativeFn("computer.uptime".to_string()),
        ),
        (
            "bateria".to_string(),
            Value::NativeFn("computer.bateria".to_string()),
        ),
    ]
}

fn available_members(path: &str) -> &'static str {
    match path {
        "computer" => COMPUTER_MEMBERS,
        "computer.gpu" => GPU_MEMBERS,
        "computer.cuda" => CUDA_MEMBERS,
        _ => "",
    }
}

/// Resuelve perezosamente un miembro de un proxy de esta librería.
/// Solo valida contra la tabla de miembros conocidos; no ejecuta nada.
pub fn resolve_member(path: &str, member: &str) -> Result<Value, String> {
    let id = match (path, member) {
        ("computer", "gpu") => return Ok(Value::Library("computer.gpu".to_string())),
        ("computer", "cuda") => return Ok(Value::Library("computer.cuda".to_string())),
        ("computer", "processor") => "computer.processor",
        ("computer", "os") => "computer.os",
        ("computer", "arch") => "computer.arch",
        ("computer", "cores") => "computer.cores",
        ("computer", "hostname") => "computer.hostname",
        ("computer", "env") => "computer.env",
        ("computer", "cwd") => "computer.cwd",
        ("computer", "home") => "computer.home",
        ("computer", "temp") => "computer.temp",
        ("computer", "user") => "computer.user",
        ("computer", "pid") => "computer.pid",
        ("computer", "info") => "computer.info",
        ("computer", "disk_memory") => "computer.disk_memory",
        ("computer", "uptime") => "computer.uptime",
        ("computer", "bateria") | ("computer", "battery") => "computer.bateria",
        ("computer.gpu", "available") => "computer.gpu.available",
        ("computer.gpu", "name") => "computer.gpu.name",
        ("computer.gpu", "count") => "computer.gpu.count",
        ("computer.cuda", "available") => "computer.cuda.available",
        ("computer.cuda", "version") => "computer.cuda.version",
        _ => {
            return Err(format!(
                "La librería '{}' no tiene '{}'. Disponibles en '{}': {}",
                path,
                member,
                path,
                available_members(path)
            ))
        }
    };
    Ok(Value::NativeFn(id.to_string()))
}

/// Ejecuta una función nativa de esta librería. Es el único momento en
/// que se corre código de la librería (y se detecta el hardware/SO).
pub fn call(id: &str, args: &[Value]) -> Result<Value, String> {
    match id {
        "computer.env" => call_env(args),
        "computer.os" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(os_name()))
        }
        "computer.arch" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(arch_name()))
        }
        "computer.cores" => {
            expect_no_args(id, args)?;
            Ok(Value::Number(cpu_count() as i64))
        }
        "computer.hostname" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(hostname()))
        }
        "computer.processor" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(processor()))
        }
        "computer.cwd" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(cwd()))
        }
        "computer.home" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(home()))
        }
        "computer.temp" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(temp()))
        }
        "computer.user" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(user()))
        }
        "computer.pid" => {
            expect_no_args(id, args)?;
            Ok(Value::Number(std::process::id() as i64))
        }
        "computer.info" => {
            expect_no_args(id, args)?;
            Ok(computer_info())
        }
        "computer.disk_memory" => {
            if args.len() > 1 {
                return Err(format!(
                    "'computer.disk_memory' espera 0 o 1 argumentos ([ruta]), pero recibió {}",
                    args.len()
                ));
            }
            let ruta = match args.first() {
                None => cwd(),
                Some(Value::Str(text)) if !text.trim().is_empty() => text.trim().to_string(),
                Some(Value::Str(_)) => {
                    return Err(
                        "'computer.disk_memory': la ruta no puede estar vacía".to_string()
                    )
                }
                Some(other) => {
                    return Err(format!(
                        "computer.disk_memory: la ruta debe ser un stringt, pero se obtuvo {}",
                        other.type_name()
                    ))
                }
            };
            disk_memory_model(&ruta)
        }
        "computer.uptime" => {
            expect_no_args(id, args)?;
            Ok(Value::Number(u64_to_i64(uptime_secs())))
        }
        "computer.bateria" => {
            expect_no_args(id, args)?;
            Ok(battery_model())
        }
        "computer.gpu.available" => {
            expect_no_args(id, args)?;
            Ok(Value::Bool(gpu_available()))
        }
        "computer.gpu.name" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(gpu_name()))
        }
        "computer.gpu.count" => {
            expect_no_args(id, args)?;
            Ok(Value::Number(gpu_count() as i64))
        }
        "computer.cuda.available" => {
            expect_no_args(id, args)?;
            Ok(Value::Bool(cuda_available()))
        }
        "computer.cuda.version" => {
            expect_no_args(id, args)?;
            Ok(Value::Str(cuda_version().unwrap_or_default()))
        }
        _ => Err(format!(
            "Función de librería no encontrada: '{}'. Disponibles: computer.os, computer.arch, computer.cores, computer.hostname, computer.processor, computer.gpu.available, computer.gpu.name, computer.gpu.count, computer.cuda.available, computer.cuda.version, computer.env, computer.cwd, computer.home, computer.temp, computer.user, computer.pid, computer.info, computer.disk_memory, computer.uptime, computer.bateria",
            id
        )),
    }
}

fn call_env(args: &[Value]) -> Result<Value, String> {
    if args.is_empty() || args.len() > 2 {
        return Err(format!(
            "'computer.env' espera 1 o 2 argumentos (nombre[, defecto]), pero recibió {}",
            args.len()
        ));
    }
    let name = match &args[0] {
        Value::Str(text) if !text.trim().is_empty() => text.trim().to_string(),
        Value::Str(_) => {
            return Err("'computer.env': el nombre de la variable no puede estar vacío".to_string())
        }
        other => {
            return Err(format!(
                "'computer.env': el nombre debe ser un stringt, pero se obtuvo {}",
                other.type_name()
            ))
        }
    };
    let default = match args.get(1) {
        Some(Value::Str(text)) => Some(text.clone()),
        Some(other) => {
            return Err(format!(
                "'computer.env': el valor por defecto debe ser un stringt, pero se obtuvo {}",
                other.type_name()
            ))
        }
        None => None,
    };
    match std::env::var(&name) {
        Ok(value) => Ok(Value::Str(value)),
        Err(_) => match default {
            Some(value) => Ok(Value::Str(value)),
            None => Err(format!(
                "La variable de entorno '{}' no está definida (podés pasar un valor por defecto: computer.env(\"{}\", \"...\"))",
                name, name
            )),
        },
    }
}

fn path_display(path: &std::path::Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let trimmed = text.trim_end_matches('/');
    if trimmed.is_empty() {
        return text;
    }
    // Conserva la barra de raíces como "/" o "C:/".
    let bytes = trimmed.as_bytes();
    if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return format!("{}/", trimmed);
    }
    trimmed.to_string()
}

fn cwd() -> String {
    std::env::current_dir()
        .map(|path| path_display(&path))
        .unwrap_or_default()
}

fn home() -> String {
    let keys: &[&str] = if cfg!(windows) {
        &["USERPROFILE", "HOME"]
    } else {
        &["HOME", "USERPROFILE"]
    };
    for key in keys {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                return value.replace('\\', "/").trim_end_matches('/').to_string();
            }
        }
    }
    if cfg!(windows) {
        if let (Ok(drive), Ok(path)) = (std::env::var("HOMEDRIVE"), std::env::var("HOMEPATH")) {
            let combined = format!("{}{}", drive.trim(), path.trim());
            if !combined.is_empty() {
                return combined
                    .replace('\\', "/")
                    .trim_end_matches('/')
                    .to_string();
            }
        }
    }
    String::new()
}

fn temp() -> String {
    path_display(&std::env::temp_dir())
}

fn user() -> String {
    let keys: &[&str] = if cfg!(windows) {
        &["USERNAME", "USER", "LOGNAME"]
    } else {
        &["USER", "LOGNAME", "USERNAME"]
    };
    for key in keys {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
    }
    String::new()
}

fn u64_to_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// (total, libre disponible, libre total) en bytes del disco de `path`.
#[cfg(windows)]
fn disk_space(path: &str) -> Option<(u64, u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free_avail: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = std::ffi::OsStr::new(path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let (mut avail, mut total, mut free_total) = (0u64, 0u64, 0u64);
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free_total) };
    if ok == 0 {
        None
    } else {
        Some((total, avail, free_total))
    }
}

#[cfg(unix)]
fn disk_space(path: &str) -> Option<(u64, u64, u64)> {
    extern "C" {
        fn statvfs(path: *const std::ffi::c_char, buf: *mut u64) -> i32;
    }
    let cpath = std::ffi::CString::new(path).ok()?;
    let mut buf = [0u64; 32];
    let rc = unsafe { statvfs(cpath.as_ptr(), buf.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // Primeros campos (u64 en LP64): bsize, frsize/iosize, blocks, bfree, bavail.
    let bsize = buf[0];
    Some((
        buf[2].saturating_mul(bsize),
        buf[4].saturating_mul(bsize),
        buf[3].saturating_mul(bsize),
    ))
}

#[cfg(not(any(windows, unix)))]
fn disk_space(_path: &str) -> Option<(u64, u64, u64)> {
    None
}

/// (RAM total, RAM libre) en bytes; (0,0) si el SO no la reporta.
#[cfg(windows)]
fn ram_memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: 64,
        dw_memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        (0, 0)
    } else {
        (status.total_phys, status.avail_phys)
    }
}

#[cfg(target_os = "macos")]
fn ram_memory() -> (u64, u64) {
    fn sysctl_u64(name: &[u8]) -> u64 {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut u64,
                oldlenp: *mut usize,
                newp: *mut u8,
                newlen: usize,
            ) -> i32;
        }
        let Ok(cname) = std::ffi::CString::new(name) else {
            return 0;
        };
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                &mut value,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            0
        } else {
            value
        }
    }
    let total = sysctl_u64(b"hw.memsize\0");
    let page_size = sysctl_u64(b"hw.pagesize\0");
    let free_pages =
        sysctl_u64(b"vm.page_free_count\0") + sysctl_u64(b"vm.page_speculative_count\0");
    let libre = free_pages.saturating_mul(page_size);
    (total, libre.min(total))
}

#[cfg(target_os = "linux")]
fn ram_memory() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let (mut total, mut avail) = (0u64, 0u64);
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next()) {
            (Some("MemTotal:"), Some(kb)) => {
                total = kb.parse::<u64>().unwrap_or(0).saturating_mul(1024)
            }
            (Some("MemAvailable:"), Some(kb)) => {
                avail = kb.parse::<u64>().unwrap_or(0).saturating_mul(1024)
            }
            _ => {}
        }
    }
    (total, avail)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn ram_memory() -> (u64, u64) {
    (0, 0)
}

/// Segundos que lleva encendida la máquina; 0 si el SO no lo reporta.
#[cfg(windows)]
fn uptime_secs() -> u64 {
    extern "system" {
        fn GetTickCount64() -> u64;
    }
    (unsafe { GetTickCount64() }) / 1000
}

#[cfg(target_os = "linux")]
fn uptime_secs() -> u64 {
    std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse::<f64>().ok())
        .map(|v| v.max(0.0) as u64)
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn uptime_secs() -> u64 {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut u8,
            oldlenp: *mut usize,
            newp: *mut u8,
            newlen: usize,
        ) -> i32;
    }
    #[repr(C)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i32,
    }
    let Ok(cname) = std::ffi::CString::new("kern.boottime") else {
        return 0;
    };
    let mut tv = Timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let mut len = std::mem::size_of::<Timeval>();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            &mut tv as *mut Timeval as *mut u8,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || tv.tv_sec <= 0 {
        return 0;
    }
    let now = crate::libraries::time::unix_now() as i64;
    (now - tv.tv_sec).max(0) as u64
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn uptime_secs() -> u64 {
    0
}

/// (porcentaje 0..100 o -1, cargando, disponible) de la batería.
#[cfg(windows)]
fn battery_raw() -> (i64, bool, bool) {
    #[repr(C)]
    struct PowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        reserved1: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    extern "system" {
        fn GetSystemPowerStatus(buf: *mut PowerStatus) -> i32;
    }
    let mut status = PowerStatus {
        ac_line_status: 255,
        battery_flag: 255,
        battery_life_percent: 255,
        reserved1: 0,
        battery_life_time: 0,
        battery_full_life_time: 0,
    };
    let ok = unsafe { GetSystemPowerStatus(&mut status) };
    if ok == 0 || status.battery_flag == 255 {
        return (-1, false, false);
    }
    let percent = if status.battery_life_percent == 255 {
        -1
    } else {
        status.battery_life_percent as i64
    };
    (percent, status.ac_line_status == 1, true)
}

#[cfg(target_os = "linux")]
fn battery_raw() -> (i64, bool, bool) {
    let base = std::path::Path::new("/sys/class/power_supply");
    let Ok(mut entries) = std::fs::read_dir(base) else {
        return (-1, false, false);
    };
    let mut percent = -1i64;
    let mut charging = false;
    let mut found = false;
    while let Some(Ok(entry)) = entries.next() {
        let dir = entry.path();
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .map(|s| s.trim().to_string())
        };
        let kind = read("type").unwrap_or_default();
        if kind != "Battery" {
            continue;
        }
        found = true;
        if let Some(cap) = read("capacity") {
            percent = cap.parse::<i64>().unwrap_or(-1);
        }
        if let Some(status) = read("status") {
            charging =
                status.eq_ignore_ascii_case("Charging") || status.eq_ignore_ascii_case("Full");
        }
        break;
    }
    (percent, charging, found)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn battery_raw() -> (i64, bool, bool) {
    (-1, false, false)
}

fn battery_model() -> Value {
    let (percent, charging, available) = battery_raw();
    Value::Model(vec![
        ("porcentaje".to_string(), Value::Number(percent)),
        ("cargando".to_string(), Value::Bool(charging)),
        ("disponible".to_string(), Value::Bool(available)),
    ])
}

fn disk_and_ram(path: &str) -> (u64, u64, u64, u64) {
    let (total, libre, libre_total) = disk_space(path).unwrap_or((0, 0, 0));
    let _ = libre_total;
    let (ram_total, ram_libre) = ram_memory();
    (total, libre, ram_total, ram_libre)
}

fn disk_memory_model(ruta: &str) -> Result<Value, String> {
    let target = if ruta.trim().is_empty() {
        cwd()
    } else {
        ruta.trim().to_string()
    };
    let p = std::path::Path::new(&target);
    if std::fs::symlink_metadata(p).is_err() {
        return Err(format!(
            "computer.disk_memory: no existe la ruta '{}'",
            target
        ));
    }
    let query = if p.is_file() {
        p.parent()
            .map(|parent| parent.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| ".".to_string())
    } else {
        target.clone()
    };
    let (total, libre, libre_total) = disk_space(&query).ok_or_else(|| {
        format!(
            "computer.disk_memory: no se pudo consultar el disco de '{}'",
            target
        )
    })?;
    let (ram_total, ram_libre) = ram_memory();
    let usado = total.saturating_sub(libre_total);
    let porcentaje = if total > 0 {
        usado as f64 / total as f64 * 100.0
    } else {
        0.0
    };
    Ok(Value::Model(vec![
        ("ruta".to_string(), Value::Str(target)),
        ("total".to_string(), Value::Number(u64_to_i64(total))),
        ("libre".to_string(), Value::Number(u64_to_i64(libre))),
        (
            "libre_total".to_string(),
            Value::Number(u64_to_i64(libre_total)),
        ),
        ("usado".to_string(), Value::Number(u64_to_i64(usado))),
        ("porcentaje_usado".to_string(), Value::Decimal(porcentaje)),
        (
            "ram_total".to_string(),
            Value::Number(u64_to_i64(ram_total)),
        ),
        (
            "ram_libre".to_string(),
            Value::Number(u64_to_i64(ram_libre)),
        ),
    ]))
}

fn computer_info() -> Value {
    let gpu_version = cuda_version().unwrap_or_default();
    let (disco_total, disco_libre, ram_total, ram_libre) = disk_and_ram(&cwd());
    Value::Model(vec![
        ("os".to_string(), Value::Str(os_name())),
        ("arch".to_string(), Value::Str(arch_name())),
        ("cores".to_string(), Value::Number(cpu_count() as i64)),
        ("hostname".to_string(), Value::Str(hostname())),
        ("processor".to_string(), Value::Str(processor())),
        ("user".to_string(), Value::Str(user())),
        ("home".to_string(), Value::Str(home())),
        ("cwd".to_string(), Value::Str(cwd())),
        ("temp".to_string(), Value::Str(temp())),
        ("pid".to_string(), Value::Number(std::process::id() as i64)),
        ("gpu_available".to_string(), Value::Bool(gpu_available())),
        ("gpu_name".to_string(), Value::Str(gpu_name())),
        ("gpu_count".to_string(), Value::Number(gpu_count() as i64)),
        ("cuda_available".to_string(), Value::Bool(cuda_available())),
        ("cuda_version".to_string(), Value::Str(gpu_version)),
        (
            "disco_total".to_string(),
            Value::Number(u64_to_i64(disco_total)),
        ),
        (
            "disco_libre".to_string(),
            Value::Number(u64_to_i64(disco_libre)),
        ),
        (
            "ram_total".to_string(),
            Value::Number(u64_to_i64(ram_total)),
        ),
        (
            "ram_libre".to_string(),
            Value::Number(u64_to_i64(ram_libre)),
        ),
        (
            "uptime_segundos".to_string(),
            Value::Number(u64_to_i64(uptime_secs())),
        ),
    ])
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

fn command_ok(program: &str, args: &[&str]) -> bool {
    Command::new(program)
        .args(args)
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

fn os_name() -> String {
    std::env::consts::OS.to_string()
}

fn arch_name() -> String {
    std::env::consts::ARCH.to_string()
}

fn cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

fn hostname() -> String {
    #[cfg(target_os = "linux")]
    if let Ok(text) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
        let value = text.trim();
        if !value.is_empty() {
            return value.to_string();
        }
    }
    for key in ["COMPUTERNAME", "HOSTNAME"] {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(output) = Command::new("hostname").output() {
        if output.status.success() {
            let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !value.is_empty() {
                return value;
            }
        }
    }
    String::new()
}

/// Nombre del procesador, cacheado: la detección puede lanzar `reg` o
/// `sysctl` y no hace falta repetirla.
fn processor() -> String {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE.get_or_init(detect_processor).clone()
}

fn detect_processor() -> String {
    #[cfg(windows)]
    if let Some(name) = windows_processor() {
        return name;
    }
    #[cfg(target_os = "linux")]
    if let Some(name) = linux_processor() {
        return name;
    }
    #[cfg(target_os = "macos")]
    if let Some(name) = macos_processor() {
        return name;
    }
    if let Ok(name) = std::env::var("PROCESSOR_IDENTIFIER") {
        let name = name.trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }
    if let Ok(name) = std::env::var("PROCESSOR_ARCHITECTURE") {
        let name = name.trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }
    std::env::consts::ARCH.to_string()
}

#[cfg(windows)]
fn windows_processor() -> Option<String> {
    let output = Command::new("reg")
        .args([
            "query",
            r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            "/v",
            "ProcessorNameString",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        if line.contains("ProcessorNameString") {
            if let Some((_, value)) = line.split_once("REG_SZ") {
                let value = value.trim();
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn linux_processor() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("model name") {
            let value = value.trim().trim_start_matches(':').trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn macos_processor() -> Option<String> {
    let output = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

/// Nombres de las GPU detectadas (sin repetir). Se cachea.
fn gpu_names() -> &'static [String] {
    static CACHE: OnceLock<Vec<String>> = OnceLock::new();
    CACHE.get_or_init(detect_gpu_names)
}

fn detect_gpu_names() -> Vec<String> {
    #[cfg(windows)]
    {
        let names = windows_gpu_names();
        if !names.is_empty() {
            return names;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let names = linux_gpu_names();
        if !names.is_empty() {
            return names;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let names = macos_gpu_names();
        if !names.is_empty() {
            return names;
        }
    }
    Vec::new()
}

fn gpu_available() -> bool {
    if !gpu_names().is_empty() {
        return true;
    }
    #[cfg(windows)]
    if windows_gpu() {
        return true;
    }
    #[cfg(target_os = "linux")]
    if linux_gpu() {
        return true;
    }
    #[cfg(target_os = "macos")]
    if macos_gpu() {
        return true;
    }
    command_ok("nvidia-smi", &["-L"])
}

fn gpu_name() -> String {
    gpu_names().first().cloned().unwrap_or_default()
}

fn gpu_count() -> usize {
    let detected = gpu_names().len();
    if detected > 0 {
        detected
    } else if gpu_available() {
        1
    } else {
        0
    }
}

#[cfg(windows)]
fn windows_gpu_names() -> Vec<String> {
    let output = Command::new("reg")
        .args([
            "query",
            r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
            "/s",
            "/v",
            "DriverDesc",
        ])
        .output();
    let output = match output {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut names: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some((_, value)) = line.split_once("REG_SZ") {
            let value = value.trim();
            if !value.is_empty() && !names.iter().any(|name| name == value) {
                names.push(value.to_string());
            }
        }
    }
    names
}

#[cfg(target_os = "linux")]
fn linux_gpu_names() -> Vec<String> {
    let output = match Command::new("lspci").output() {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut names: Vec<String> = Vec::new();
    for line in text.lines() {
        let lower = line.to_lowercase();
        if !(lower.contains("vga compatible controller")
            || lower.contains("3d controller")
            || lower.contains("display controller"))
        {
            continue;
        }
        let name = line
            .split_once(": ")
            .map(|(_, name)| name.trim())
            .unwrap_or_else(|| line.trim());
        if !name.is_empty() && !names.iter().any(|existing| existing == name) {
            names.push(name.to_string());
        }
    }
    names
}

#[cfg(target_os = "macos")]
fn macos_gpu_names() -> Vec<String> {
    let output = Command::new("system_profiler")
        .args(["SPDisplaysDataType"])
        .output();
    let output = match output {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut names: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(value) = line.trim().strip_prefix("Chipset Model:") {
            let value = value.trim();
            if !value.is_empty() && !names.iter().any(|name| name == value) {
                names.push(value.to_string());
            }
        }
    }
    names
}

#[cfg(windows)]
fn windows_gpu() -> bool {
    // Si aparece algún DriverDesc real de la clase de video hay GPU.
    !windows_gpu_names().is_empty()
}

#[cfg(target_os = "linux")]
fn linux_gpu() -> bool {
    let output = Command::new("lspci").output();
    match output {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout).to_lowercase();
            text.contains("vga") || text.contains("3d controller") || text.contains("display")
        }
        _ => false,
    }
}

#[cfg(target_os = "macos")]
fn macos_gpu() -> bool {
    let output = Command::new("system_profiler")
        .args(["SPDisplaysDataType"])
        .output();
    match output {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            text.contains("Graphics") || text.contains("Chipset Model")
        }
        _ => false,
    }
}

/// Versión de CUDA detectada (`None` si no hay). Cacheada.
fn cuda_version() -> Option<String> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE.get_or_init(detect_cuda_version).clone()
}

fn detect_cuda_version() -> Option<String> {
    if let Ok(path) = std::env::var("CUDA_PATH") {
        let path = path.trim();
        if !path.is_empty() {
            let version_file = std::path::Path::new(path).join("version.json");
            if let Ok(text) = std::fs::read_to_string(version_file) {
                if let Some(version) = json_string_field(&text, "version") {
                    return Some(version);
                }
            }
        }
    }
    if let Some(version) = nvcc_version() {
        return Some(version);
    }
    nvidia_smi_cuda_version()
}

/// Lee un campo string de un JSON chico sin dependencias externas.
fn json_string_field(text: &str, field: &str) -> Option<String> {
    let key = format!("\"{}\"", field);
    let start = text.find(&key)? + key.len();
    let rest = &text[start..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let value = &rest[..end];
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

fn nvcc_version() -> Option<String> {
    let output = Command::new("nvcc").arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let marker = "release ";
    let start = text.find(marker)? + marker.len();
    let rest = text[start..].trim_start();
    let version = rest
        .split(|ch: char| ch == ',' || ch.is_whitespace())
        .next()?
        .trim_end_matches(',');
    if version.is_empty() {
        None
    } else {
        Some(version.to_string())
    }
}

fn nvidia_smi_cuda_version() -> Option<String> {
    let output = Command::new("nvidia-smi").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let marker = "CUDA Version:";
    let start = text.find(marker)? + marker.len();
    let rest = text[start..].trim_start();
    let version = rest
        .split(|ch: char| ch.is_whitespace() || ch == '|')
        .next()?
        .trim();
    if version.is_empty() {
        None
    } else {
        Some(version.to_string())
    }
}

/// `true` si se detecta CUDA: `version.json`/`CUDA_PATH`, `nvcc` o
/// `nvidia-smi`. Cacheado.
fn cuda_available() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        if cuda_version().is_some() {
            return true;
        }
        if let Ok(path) = std::env::var("CUDA_PATH") {
            if !path.trim().is_empty() {
                return true;
            }
        }
        command_ok("nvcc", &["--version"]) || command_ok("nvidia-smi", &["-L"])
    })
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
    fn bindings_registran_proxies_y_formas_cortas() {
        let bindings = bindings();
        let names: Vec<&str> = bindings.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "computer",
                "gpu",
                "cuda",
                "processor",
                "os",
                "arch",
                "cores",
                "hostname",
                "env",
                "cwd",
                "home",
                "temp",
                "user",
                "pid",
                "info",
                "disk_memory",
                "uptime",
                "bateria"
            ]
        );
        assert_eq!(bindings[0].1, Value::Library("computer".to_string()));
        assert_eq!(bindings[1].1, Value::Library("computer.gpu".to_string()));
        assert_eq!(bindings[2].1, Value::Library("computer.cuda".to_string()));
        assert_eq!(native_fn(&bindings[3].1), "computer.processor");
        assert_eq!(native_fn(&bindings[4].1), "computer.os");
        assert_eq!(native_fn(&bindings[5].1), "computer.arch");
        assert_eq!(native_fn(&bindings[6].1), "computer.cores");
        assert_eq!(native_fn(&bindings[7].1), "computer.hostname");
        for (index, member) in [
            "env",
            "cwd",
            "home",
            "temp",
            "user",
            "pid",
            "info",
            "disk_memory",
            "uptime",
            "bateria",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                native_fn(&bindings[8 + index].1),
                format!("computer.{}", member).as_str()
            );
        }
    }

    #[test]
    fn resolve_member_conoce_todos_los_miembros() {
        assert_eq!(
            resolve_member("computer", "gpu").unwrap(),
            Value::Library("computer.gpu".to_string())
        );
        assert_eq!(
            resolve_member("computer", "cuda").unwrap(),
            Value::Library("computer.cuda".to_string())
        );
        for member in [
            "processor",
            "os",
            "arch",
            "cores",
            "hostname",
            "env",
            "cwd",
            "home",
            "temp",
            "user",
            "pid",
            "info",
            "disk_memory",
            "uptime",
            "bateria",
        ] {
            let value = resolve_member("computer", member).unwrap();
            assert_eq!(native_fn(&value), format!("computer.{}", member).as_str());
        }
        for member in ["available", "name", "count"] {
            let value = resolve_member("computer.gpu", member).unwrap();
            assert_eq!(
                native_fn(&value),
                format!("computer.gpu.{}", member).as_str()
            );
        }
        for member in ["available", "version"] {
            let value = resolve_member("computer.cuda", member).unwrap();
            assert_eq!(
                native_fn(&value),
                format!("computer.cuda.{}", member).as_str()
            );
        }
    }

    #[test]
    fn resolve_member_desconocido_es_error_con_disponibles() {
        let error = resolve_member("computer", "noexiste").unwrap_err();
        assert!(error.contains("no tiene 'noexiste'"), "error: {}", error);
        assert!(error.contains("processor"), "error: {}", error);
    }

    #[test]
    fn datos_basicos_no_vacios() {
        assert_eq!(os_name(), std::env::consts::OS);
        assert_eq!(arch_name(), std::env::consts::ARCH);
        assert!(!os_name().is_empty());
        assert!(!arch_name().is_empty());
        assert!(!processor().is_empty());
        assert!(cpu_count() >= 1);
    }

    #[test]
    fn call_valida_aridad_y_funciones() {
        let error = call("computer.os", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("espera 0 argumentos"), "error: {}", error);

        let value = call("computer.os", &[]).unwrap();
        assert_eq!(value, Value::Str(os_name()));

        let value = call("computer.cores", &[]).unwrap();
        match value {
            Value::Number(count) => assert!(count >= 1),
            other => panic!("cores debería ser number, se obtuvo {:?}", other),
        }

        let value = call("computer.gpu.available", &[]).unwrap();
        assert!(matches!(value, Value::Bool(_)));
        let value = call("computer.cuda.available", &[]).unwrap();
        assert!(matches!(value, Value::Bool(_)));

        let error = call("computer.noexiste", &[]).unwrap_err();
        assert!(error.contains("no encontrada"), "error: {}", error);
    }

    #[test]
    fn gpu_y_cuda_coherentes() {
        let names = gpu_names();
        let available = gpu_available();
        let count = gpu_count();
        if names.is_empty() {
            assert_eq!(gpu_name(), "");
            assert_eq!(count, if available { 1 } else { 0 });
        } else {
            assert_eq!(gpu_name(), names[0]);
            assert_eq!(count, names.len());
            assert!(available);
        }

        if let Some(version) = cuda_version() {
            assert!(!version.is_empty());
            assert!(cuda_available());
        }
    }

    #[test]
    fn hostname_no_paniquea() {
        let value = hostname();
        assert_eq!(value, value.trim().to_string());
    }

    #[test]
    fn env_lee_variable_y_usa_defecto() {
        let key = format!("TENSORLANG_COMPUTER_TEST_{}", std::process::id());
        std::env::remove_var(&key);
        let error = call("computer.env", &[Value::Str(key.clone())]).unwrap_err();
        assert!(error.contains("no está definida"), "error: {}", error);
        let value = call(
            "computer.env",
            &[Value::Str(key.clone()), Value::Str("respaldo".to_string())],
        )
        .unwrap();
        assert_eq!(value, Value::Str("respaldo".to_string()));

        std::env::set_var(&key, "valor_real");
        let value = call(
            "computer.env",
            &[Value::Str(key.clone()), Value::Str("respaldo".to_string())],
        )
        .unwrap();
        assert_eq!(value, Value::Str("valor_real".to_string()));
        std::env::remove_var(&key);

        let error = call("computer.env", &[]).unwrap_err();
        assert!(
            error.contains("espera 1 o 2 argumentos"),
            "error: {}",
            error
        );
        let error = call("computer.env", &[Value::Number(1)]).unwrap_err();
        assert!(error.contains("debe ser un stringt"), "error: {}", error);
        let error = call(
            "computer.env",
            &[Value::Str("X".to_string()), Value::Number(1)],
        )
        .unwrap_err();
        assert!(error.contains("valor por defecto"), "error: {}", error);
    }

    #[test]
    fn cwd_home_temp_user_pid_no_vacios() {
        let cwd_value = cwd();
        assert!(!cwd_value.is_empty());
        assert!(!cwd_value.contains('\\'), "cwd: {}", cwd_value);
        if cwd_value.len() > 3 {
            assert!(
                !cwd_value.ends_with('/'),
                "cwd con barra final: {}",
                cwd_value
            );
        }
        assert!(!temp().is_empty());
        assert!(!temp().contains('\\'), "temp: {}", temp());
        assert!(!home().contains('\\'), "home: {}", home());

        let pid = call("computer.pid", &[]).unwrap();
        assert_eq!(pid, Value::Number(std::process::id() as i64));
        let value = call("computer.cwd", &[]).unwrap();
        assert_eq!(value, Value::Str(cwd_value));
        let value = call("computer.temp", &[]).unwrap();
        assert_eq!(value, Value::Str(temp()));
        let value = call("computer.user", &[]).unwrap();
        assert!(matches!(value, Value::Str(_)));
    }

    #[test]
    fn info_devuelve_todos_los_campos() {
        let value = call("computer.info", &[]).unwrap();
        let Value::Model(fields) = value else {
            panic!("info debe devolver un Model");
        };
        let keys: Vec<&str> = fields.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "os",
                "arch",
                "cores",
                "hostname",
                "processor",
                "user",
                "home",
                "cwd",
                "temp",
                "pid",
                "gpu_available",
                "gpu_name",
                "gpu_count",
                "cuda_available",
                "cuda_version",
                "disco_total",
                "disco_libre",
                "ram_total",
                "ram_libre",
                "uptime_segundos"
            ]
        );
        let get = |name: &str| {
            fields
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
                .unwrap()
        };
        assert_eq!(get("os"), Value::Str(os_name()));
        assert_eq!(get("arch"), Value::Str(arch_name()));
        assert_eq!(get("cores"), Value::Number(cpu_count() as i64));
        assert_eq!(get("pid"), Value::Number(std::process::id() as i64));
        assert_eq!(get("gpu_available"), Value::Bool(gpu_available()));
        assert_eq!(get("gpu_count"), Value::Number(gpu_count() as i64));
        assert_eq!(get("cuda_available"), Value::Bool(cuda_available()));
    }

    #[test]
    fn call_valida_aridad_de_las_nuevas_funciones() {
        for id in [
            "computer.cwd",
            "computer.home",
            "computer.temp",
            "computer.user",
            "computer.pid",
            "computer.info",
            "computer.uptime",
            "computer.bateria",
        ] {
            let error = call(id, &[Value::Number(1)]).unwrap_err();
            assert!(error.contains("espera 0 argumentos"), "{}: {}", id, error);
        }
    }
}
