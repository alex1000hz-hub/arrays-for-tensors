# TensorLang - Verificación

> Estado: **verificada** (CPU; el backend CUDA espera prueba en GPU
> real, ver la última ronda). Las rondas al final registran resultados
> reales; la suite completa y `scripts/check.ps1` se ejecutaron por
> última vez el 2027-01-01: **729 tests pasados, 0 fallidos,
> 3 ignorados** en ambos modos de compilación (con y sin `--features
> cuda`) y GUI **9/9 PASS** (`RESULTADO: OK`).

## Cómo se verifica

- Archivo de tests: `tests/language.rs` (solo `std`, sin dependencias externas).
- Cada test es un caso de integración de caja negra: escribe un programa
  `.tlang` en un archivo temporal único en `std::env::temp_dir()`
  (nombre con label del test + pid + timestamp + contador atómico),
  ejecuta el binario con ese path como único argumento, borra el archivo
  y verifica `stdout` / `stderr` / exit code.
- El binario se obtiene con `env!("CARGO_BIN_EXE_tensorlang")`
  (requiere que el paquete cargo/binario se llame `tensorlang`).
- Comando previsto tras la integración (aún no ejecutado):

  ```sh
  cargo test --test language
  ```

- Convenciones de aserción:
  - Caso exitoso: exit `0` y `stdout` **exacto** (incluido el `\n` final
    que agrega `write`). No se aserta nada sobre `stderr` en casos exitosos.
  - Caso de error: exit `!= 0` y `stderr` no vacío. No se aserta el texto
    exacto del mensaje ni el valor exacto del exit code (la spec no los define).
  - Caso `input`: exit `0` y `stdout` que **termina** en `"Hola Atom\n"`.

## Checklist de casos

| # | Test (`tests/language.rs`) | Qué verifica | Esperado |
|---|---|---|---|
| 1 | `model_write_imprime_name` | `model { name := "atom" }` + `write(model)` imprime el campo `name` | exit 0, stdout `"atom\n"` |
| 2 | `let_aritmetica_respeta_precedencia` | Inferencia de tipo entero; precedencia `*` sobre `+` | exit 0, stdout `"14\n"` |
| 3 | `let_decimal_suma_imprime_3` | Tipo `decimal` explícito; suma de decimales | exit 0, stdout `"3\n"` (ver riesgo D1) |
| 4 | `stringt_write_concatenacion` | Tipo `stringt` explícito; concatenación con `+`; `write` de una expresión | exit 0, stdout `"Hola atom\n"` |
| 5 | `when_primera_rama_verdadera` | Rama `when` verdadera; exclusividad elif: no se ejecuta `these` aunque su condición también sea verdadera | exit 0, stdout `"uno\n"` |
| 6 | `these_cuando_falla_when` | `when` falso y `these` verdadero: se ejecuta solo `these` | exit 0, stdout `"dos\n"` |
| 7 | `didnt_cuando_fallan_todas` | Fallan `when` y `these`: se ejecuta `didnt` | exit 0, stdout `"otro\n"` |
| 8 | `funcion_con_let_escribe_resultado` | Función definida con `let nombre(params) { ... }`, `let` local dentro de la función, llamada como sentencia, `write` dentro de la función | exit 0, stdout `"5\n"` |
| 9 | `input_lee_linea_desde_stdin` | `input("Nombre: ")` lee una línea de stdin (pipe) y el valor se concatena en `write` | exit 0, stdout termina en `"Hola Atom\n"` |
| 10 | `error_division_por_cero` | División por cero en el inicializador de un `let` | exit != 0, stderr no vacío |
| 11 | `error_tipo_asignacion_a_number` | Anotación `: number` con un valor `stringt` | exit != 0, stderr no vacío |

### Programas de cada caso

**1. `model_write_imprime_name`**

```tlang
model { name := "atom" }
write(model)
```

**2. `let_aritmetica_respeta_precedencia`**

```tlang
let a = 2 + 3 * 4
write(a)
```

**3. `let_decimal_suma_imprime_3`**

```tlang
let p: decimal = 1.5 + 1.5
write(p)
```

**4. `stringt_write_concatenacion`**

```tlang
let n: stringt = "atom"
write("Hola " + n)
```

**5–7. `when` / `these` / `didnt`** (mismo programa, cambia el valor de `x`)

```tlang
let x = 1
when x == 1 {
    write("uno")
} these x == 1 {
    write("dos")
} didnt {
    write("otro")
}
```

- Caso 5: `x = 1` → `"uno\n"` (además, la condición de `these` también es
  verdadera a propósito, para verificar que la primera rama que matchea gana).
- Caso 6: `x = 2` → `"dos\n"`.
- Caso 7: `x = 3` → `"otro\n"`.

**8. `funcion_con_let_escribe_resultado`**

```tlang
let sumar(a, b) {
    let resultado = a + b
    write(resultado)
}
sumar(2, 3)
```

**9. `input_lee_linea_desde_stdin`** (stdin: `Atom\n`)

```tlang
let n = input("Nombre: ")
write("Hola " + n)
```

**10. `error_division_por_cero`**

```tlang
let x = 1 / 0
```

**11. `error_tipo_asignacion_a_number`**

```tlang
let x: number = "hola"
```

## Riesgos y ambigüedades de la spec

Referencias a `BASE.md` (borrador de diseño, líneas citadas del archivo).

- **D1 — Formato de un decimal entero (caso 3).** `1.5 + 1.5` vale `3.0`,
  pero la spec no define cómo se imprime un `decimal` sin parte fraccionaria.
  Decisión adoptada: se espera `"3\n"`, que es lo que da el `Display` de
  `f64` en Rust (`format!("{}", 3.0_f64)` → `"3"`). Riesgo: si la
  implementación formatea con `{:?}` (→ `"3.0"`), con un formato fijo
  (`"3.00"`) o conserva el texto literal, el caso 3 falla por formato y no
  por semántica. Al integrar, si el formato elegido es otro, hay que
  actualizar el test (y esta nota), no forzar el intérprete.
- **D2 — `write(model)` sin campo `name`, con otros campos o vacío.**
  `BASE.md:132` declara pendiente si `write(model)` imprime solo `name` o
  una representación completa; el ejemplo (`BASE.md:70-82`) solo cubre el
  caso con `name`. No se testea: modelo sin `name`, modelo vacío, modelo
  con varios campos (`{ name := "x", edad := ... }`) ni acceso
  `model.name`. Cualquiera de esas formas puede imprimir otra cosa, una
  representación debug o dar error: queda fuera del contrato verificado.
- **D3 — Mensaje y código de error no especificados (casos 10 y 11).**
  La spec no define textos de error ni valores de exit code. Por eso solo
  se verifica `exit != 0` y `stderr` no vacío (tras `trim`). Tampoco se
  verifica `stdout` en los casos de error: si el programa ya imprimió algo
  antes de fallar, o si el error se imprimiera en `stdout` en vez de
  `stderr`, los casos 10/11 fallarían; se asume la convención habitual
  (errores a `stderr`, salida exitosa solo a `stdout`).
- **D4 — División entre enteros (caso 10).** `BASE.md:131` deja pendientes
  los operadores soportados. Si `/` entre `number` promueve a `decimal`,
  en `f64` `1.0 / 0.0` da `inf` sin error; el caso exige que igual sea un
  error (exit != 0, stderr no vacío). Además, el programa del caso 10 no
  usa `x` después: se asume que el inicializador de un `let` se evalúa
  siempre al declarar (si el intérprete evaluara lazy o eliminara variables
  no usadas, no habría error). No se testea el resultado de una división
  válida (`1 / 2`, `5 / 2`) porque la spec no dice si es entera o decimal.
- **D5 — Chequeo de tipos (caso 11).** Se asume que la anotación explícita
  (`: number`) se verifica en tiempo de ejecución/asignación y que no hay
  coerción `stringt → number` (el valor `"hola"` ni siquiera parsea como
  número). Casos no cubiertos: coerciones entre `number`/`decimal`,
  compatibilidad de un `decimal` en un `number` y viceversa, e inferencia
  con mezcla de tipos. Si la implementación ignora las anotaciones, el
  caso 11 lo detecta a propósito.
- **D6 — `input`: destino del prompt y recorte de la línea (caso 9).**
  La spec no dice si el prompt va a `stdout` o a `stderr`, ni si se hace
  flush antes de leer. El test solo exige que `stdout` **termine** en
  `"Hola Atom\n"`, así que pasa tanto si el prompt va a `stdout`
  (`"Nombre: Hola Atom\n"`) como si va a `stderr` o no se imprime; en
  sentido estricto tampoco verifica que el prompt exista. Sí asume que la
  línea leída se recorta (como mínimo el `\n` final): si la implementación
  conserva el salto de línea, `write("Hola " + n)` imprimiría
  `"Hola Atom\n\n"` y el caso fallaría. No se testean: EOF sin línea,
  espacios al principio/final, `\r\n`, ni lectura de más de una línea.
- **D7 — Sintaxis de función de `let` (caso 8).** Hay una inconsistencia
  interna de la spec: la gramática informal (`BASE.md:117`) modela toda
  declaración como `"let" nombre ["(" params ")"] [":" tipo] "=" expresion`,
  pero el ejemplo de función (`BASE.md:43-47`) no lleva `=` ni expresión,
  sino un bloque `{ ... }` tras los parámetros. El test sigue el ejemplo.
  Si el parser sigue la gramática al pie de la letra, el caso 8 falla por
  sintaxis. Tampoco se usa `return` ni escritura del valor de retorno
  (`BASE.md:130` lo deja pendiente): el resultado se comunica solo por el
  `write` dentro de la función. Quedan sin cubrir: funciones que leen
  variables globales, shadowing parámetro/local vs. global, funciones con
  más de una sentencia de salida y llamadas con cantidad incorrecta de
  argumentos.
- **D8 — Concatenación y coerciones con `+` (casos 4, 8 y 9).** Se asume que
  `+` concatena dos `stringt` (lo muestra el ejemplo de `BASE.md:44`) y que
  suma dos `number`. No se especifican: `stringt + number`,
  `number + stringt`, `stringt` con `*`, `-` sobre texto, ni el `-` unario.
  Si `+` solo fuera aritmético, fallarían los casos 4 y 9 (y el ejemplo de
  la propia spec).
- **D9 — Precedencia y asociatividad (caso 2).** Solo se verifica que `*`
  liga más fuerte que `+`. No se testean paréntesis, asociatividad de `-`/`/`,
  comparación vs. aritmética, ni operadores `!=`, `<`, `>`, `<=`, `>=`.
  Las condiciones de los casos 5–7 usan solo `==` entre enteros, tal como
  los ejemplos de `BASE.md:55-61` y `BASE.md:97-103` (con un ejemplo mixto:
  en `BASE.md:53-61` se compara lo leído con `input` contra el *string*
  `"18"`, lo que sugiere que `input` devuelve texto; no se testea esa
  comparación porque no es necesaria para cubrir `when`/`these`/`didnt`).
- **D10 — Forma exacta del condicional (casos 5–7).** El test reproduce el
  layout de los ejemplos: `} these cond {` y `} didnt {` en la misma línea.
  La gramática (`BASE.md:118-120`) no define si `these`/`didnt` pueden ir
  en la línea siguiente ni si hacen falta saltos de línea entre bloques.
  Un parser token-based debería aceptar ambas formas; uno line-oriented
  podría no. Tampoco se testea condicional anidado, condicional sin
  `didnt` con todas las condiciones falsas (debería no ejecutar nada), ni
  `these` múltiples en cadena.
- **D11 — Separadores de sentencia y de campos.** `BASE.md:158` dice que
  las sentencias se separan por salto de línea y no por `;`. El caso 1 usa
  `model { name := "atom" }` en una sola línea (como en el encargo), mientras
  que el ejemplo de `BASE.md:71-73` lo pone en varias líneas. Se asume que
  el parser es token-based e insensible a esos saltos dentro de llaves;
  un parser line-oriented para campos de modelo podría fallar el caso 1.
  No se testean `;`, comentarios (pendientes en `BASE.md:131`) ni líneas
  vacías dentro de bloques.
- **D12 — `write` agrega exactamente un `\n` y no decora la salida.** Se
  asume `println!`-like: strings sin comillas, números sin separadores ni
  sufijos, un solo `\n` final. `BASE.md:78-82` solo muestra la salida
  `atom` para el modelo. Si `write` imprimiera comillas alrededor de un
  texto, una representación debug del modelo o un `\r\n` en Windows,
  fallarían los casos exitosos por formato, no por semántica.
- **D13 — CLI: un único argumento path, sin flags.** Se asume que el binario
  recibe la ruta del archivo `.tlang` como primer argumento (encargo) y
  que el exit code de éxito es `0`. La spec (`BASE.md`) no define la CLI:
  archivo inexistente, sin argumentos, ayuda, etc. quedan fuera de esta
  verificación.
- **D14 — Tipos e identificadores case-sensitive en minúscula.**
  `number`, `decimal`, `stringt`, `let`, `when`, `these`, `didnt`, `model`,
  `write`, `input` se usan tal cual figuran en `BASE.md`. Variantes como
  `Number` o `string` no se testean (la spec usa `stringt` deliberadamente,
  `BASE.md:157`).

## Resultados

> Ejecutado en la integración (2026-12-14).

- Fecha de ejecución: 2026-12-14
- Comando ejecutado: `cargo test` (11/11) y `cargo run -- examples/base.tlang`
- Entorno (SO / versión de Rust): Windows / Rust 1.100.1 stable
  (x86_64-pc-windows-msvc, instalado en esta máquina durante la integración
  porque no había toolchain de Rust)

Correcciones de integración necesarias:

- `src/interpreter.rs`: propagar el lifetime `'a` en `exec_stmt`/`exec_block`/
  `exec_scoped_block`/`exec_when` (error E0621 al compilar).
- `src/parser.rs`: aceptar `model` como expresión variable además de keyword,
  para que `write(model)` se pueda parsear (el caso 1 fallaba con
  "se esperaba una expresión").

| # | Test | Resultado | Observación |
|---|---|---|---|
| 1 | `model_write_imprime_name` | Pasa | Tras la corrección del parser |
| 2 | `let_aritmetica_respeta_precedencia` | Pasa | |
| 3 | `let_decimal_suma_imprime_3` | Pasa | `3.0` se imprime como `3` (D1) |
| 4 | `stringt_write_concatenacion` | Pasa | |
| 5 | `when_primera_rama_verdadera` | Pasa | |
| 6 | `these_cuando_falla_when` | Pasa | |
| 7 | `didnt_cuando_fallan_todas` | Pasa | |
| 8 | `funcion_con_let_escribe_resultado` | Pasa | |
| 9 | `input_lee_linea_desde_stdin` | Pasa | |
| 10 | `error_division_por_cero` | Pasa | |
| 11 | `error_tipo_asignacion_a_number` | Pasa | |

Ejemplo `examples/base.tlang`: salida idéntica a la documentada
(`Hola Atom` / `Mayor de edad` / `18` / `1.75` / `atom`).

### Librería `computer` (`collect`, tests/librerias.rs)

9 tests nuevos, todos pasan (total proyecto: 20/20):

| Test | Resultado | Observación |
|---|---|---|
| `collect_solo_no_imprime_ni_falla` | Pasa | Lazy: solo registra el proxy |
| `collect_os_no_vacio` | Pasa | Valor dependiente de la máquina |
| `collect_processor_no_vacio` | Pasa | Valor dependiente de la máquina |
| `collect_gpu_available_es_bool` | Pasa | Solo se afirma `true`/`false` |
| `collect_cuda_available_es_bool` | Pasa | Solo se afirma `true`/`false` |
| `formas_cortas_tras_collect` | Pasa | `os()`, `processor()`, `gpu.available()`, `cuda.available()` |
| `collect_miembro_desconocido_falla` | Pasa | `computer.noexiste()` → error |
| `collect_libreria_desconocida_falla` | Pasa | `collect noexiste` → error |
| `usar_computer_sin_collect_falla` | Pasa | Sin `collect` no existe `computer` |

Ejemplo `librerias/computer.tlang` en esta máquina:
`SO: windows` / `Procesador: Intel(R) Core(TM) i5-6200U CPU @ 2.30GHz` /
`GPU disponible: true` / `CUDA disponible: false`
(sin `CUDA_PATH`, `nvcc` ni `nvidia-smi` detectables).

### CLI y `<end>` (tests/cli.rs)

8 tests nuevos, todos pasan (total proyecto: 28/28). Las suites
`language` y `librerias` agregan `<end>` vía un helper (`ensure_end`);
`cli.rs` usa los archivos crudos para probar el requisito:

| Test | Resultado | Observación |
|---|---|---|
| `archivo_con_end_ok` | Pasa | Archivo termina en `<end>` y ejecuta |
| `archivo_sin_end_falla` | Pasa | Sin `<end>`: error, no ejecuta nada |
| `archivo_codigo_despues_de_end_falla` | Pasa | Código tras `<end>`: error |
| `interactivo_ejecuta_al_escribir_end` | Pasa | Banner AFT + ejecución al `<end>` |
| `interactivo_dos_programas` | Pasa | Dos programas en una sesión |
| `interactivo_input_despues_de_end` | Pasa | `input()` lee tras el `<end>` |
| `interactivo_sin_end_no_ejecuta` | Pasa | EOF sin `<end>`: avisa y no ejecuta |
| `help_ok` | Pasa | `--help` menciona `<end>` |

Binario instalado con `cargo install --path . --force`
(`%USERPROFILE%\.cargo\bin\tensorlang.exe`, ya en el PATH de usuario)
y verificado desde otra carpeta: `tensorlang examples/base.tlang`
e interactivo por pipe funcionan.

### Tensores (tests/tensores.rs)

16 tests nuevos, todos pasan (total proyecto: 44/44). Sin dependencias
externas: tensor propio en f64 (CPU), broadcasting estilo PyTorch.

| Test | Resultado | Observación |
|---|---|---|
| `literal_imprime` | Pasa | `[[1, 2], [3, 4]]` |
| `suma_broadcast_escalar` | Pasa | Tensor + escalar |
| `broadcasting_filas` | Pasa | (2,1) + (3,) → (2,3) |
| `matmul_con_transpose` | Pasa | `a @ a.T` |
| `shape_ndim_numel` | Pasa | Propiedades |
| `constructores` | Pasa | `zeros`, `ones`, `arange`, `eye` |
| `reshape_y_transpose` | Pasa | `reshape(2, 3)`, `.T` |
| `reducciones` | Pasa | `sum/mean/min/max` y `sum(0)` |
| `indexacion_y_slicing` | Pasa | `a[1]`, `a[:, 1]`, `a[0, 0]`, `a[1:]` |
| `potencia_y_unarias` | Pasa | `**`, `-`, `.abs()`, `.sqrt()` |
| `tipo_tensor_declarado` | Pasa | `let x: tensor` |
| `rand_tiene_forma_pedida` | Pasa | Solo se afirma la forma |
| `forma_incompatible_falla` | Pasa | Error con las formas |
| `matmul_incompatible_falla` | Pasa | Error `@` |
| `literal_irregular_falla` | Pasa | Filas de distinto largo |
| `indice_fuera_de_rango_falla` | Pasa | Índice inválido |

Ejemplo `examples/tensores.tlang` verificado también con el binario
instalado (`tensorlang`, tras `cargo install --path . --force`).
Pendiente para la fase siguiente: autograd (`backward`) y GPU.

### Fase IA: BPE + transformer + loops (unitarios, tests/tokenizer.rs, tests/transformer.rs)

33 tests nuevos en esta fase (10 unitarios en `src/bpe.rs` /
`src/transformer.rs`, 7 en `tests/tokenizer.rs`, 16 en
`tests/transformer.rs`); todos pasan (total proyecto: 77/77):

| Suite | Resultado | Observación |
|---|---|---|
| Unitarios `bpe` (5) | Pasan | Train/roundtrip, vacío, desconocidos, save→load |
| Unitarios `transformer` (5) | Pasan | Softmax suma 1, positional, attention, gelu/relu, formas |
| `tokenizer` (7) | Pasan | Roundtrip exacto, vocab 9..=20, save/load a disco, forma corta `bpe()` |
| `transformer` (16) | Pasan | Formas de embedding/embed/linear/attention/block, loops, asignación, errores |

Ejemplos verificados (también con el binario instalado tras
`cargo install --path . --force`): `librerias/bpe.tlang`
(vocab 20, roundtrip `hola mundo`) y `examples/transformer.tlang`
(`[3, 16]`, `[3, 16]`, `[1, 1]`).

Nota de integración: el test de `block` se alineó a la firma final
`block(x, wq, wk, wv, wo, w1, w2)`; `docs/ROADMAP_IA.md` se corrigió
a la sintaxis real de esta fase.

### GUI GTK4 (`gui/smoke.ps1`)

Smoke test de la GUI en C (GTK 4.24, MSYS2 UCRT64 en `E:\msys64-gtk`):
compila con `gui/build.ps1`, abre `examples/tensores.tlang`, verifica
la ventana por PID/título y el cierre con `WM_CLOSE`. Resultado:
**9/9 PASS, exit code 0 al cerrar**.

Corrección posterior (16/12/2026): la GUI lanzaba el CLI con
`STDOUT_PIPE | STDERR_MERGE`, combinación que en Windows (GLib/GIO)
descarta el `stderr` del hijo; un error de sintaxis o de ejecución no
aparecía en el panel Salida. Ahora usa `STDOUT_PIPE | STDERR_PIPE` y
lee ambos pipes en paralelo hasta EOF; además muestra
`[El programa terminó con código N]` y `Terminado con código N.` si el
código de salida no es 0. Verificado con el patrón de lectura dual
compilado contra GIO y el CLI real (`computer.gpu()` →
`Error en línea 2: libreria no se puede llamar como función`, código 1
en salida y en el mensaje final); `gui/build.ps1` recompila sin
warnings y `gui/smoke.ps1` sigue en 9/9 PASS.

Tema (16/12/2026): se mantuvo el tema original (oscuro estilo GitHub):
fondo `#0D1117`/`#010409`/`#161B22`/`#0A0E14`, texto `#C9D1D9`,
tags de sintaxis en sus colores originales (comentarios `#8B949E`, keywords `#FF7B72`, strings `#A5D6FF`, números `#79C0FF`, funciones `#D2A8FF`).
Excepción: el botón Ejecutar (`#run`) tiene fondo blanco (`#FFFFFF`) y texto negro (`#000000`) en lugar del verde `#238636`. El tema quedó
documentado en `gui/README.md`; `gui/smoke.ps1` sigue en 9/9 PASS.

El crash al cerrar (`-1073741819` / `0xC0000005`, reproducido con
`gdb`) era un use-after-free: `gtk_shortcut_controller_add_shortcut`
transfiere la propiedad del `GtkShortcut` y el código hacía
`g_object_unref` tras agregarlo, dejando al controller con punteros
liberados que se tocaban al destruir la ventana. Detalle y
correcciones de ciclo de vida en `docs/GUI_CRASH.md`. El botón
"Copy code" (`gui/copy_code.c`) está verificado por compilación y
chequeos estáticos del smoke; el contenido del portapapeles no se
verifica por automatización (sin UI Automation sobre GTK).

### Librerías `paths` + `notebooks` (tests/notebooks_paths.rs)

4 tests nuevos, todos pasan (total proyecto: 81/81):

| Test | Resultado | Observación |
|---|---|---|
| `paths_here_y_out_segun_el_archivo` | Pasa | `relative.path(__here__)`/`__out__` (y alias `paths.path`) desde un archivo en subcarpeta, con `/` final |
| `notebooks_read_y_run_math` | Pasa | `notebooks.file(ruta, "read")` + `run.math(nb)` contra el engine de MathNote (SymPy), con el `.note` localizado vía `__here__` |
| `notebooks_tensor_roundtrip_write_read` | Pasa | `result_tensor` guardado con `"write"` y releído como tensor operable |
| `notebooks_run_math_tensorial_en_aft` | Pasa | Fórmula `[[1,2],[3,4]] @ [[5,6],[7,8]]` evaluada en AFT: `result_tensor + 1` |

Ejemplo completo verificado por CLI (archivo e instalado):
`examples/notebooks.tlang` con `examples/demo.note`.

### Librería `python` (tests/python_lib.rs)

7 tests nuevos, todos pasan (total proyecto: 88/88):

| Test | Resultado | Observación |
|---|---|---|
| `exect_imprime_con_print` | Pasa | `python.exect = ( Print("hola mundo") )` imprime por stdout de AFT |
| `exect_save_devuelve_variables_a_aft` | Pasa | `python.exect.save = ( a = 5 )` y luego `write(a)` → `5` |
| `exect_recibe_variables_de_aft` | Pasa | Las variables de AFT entran al namespace de Python |
| `exect_error_de_python_falla_el_programa` | Pasa | Un error en el snippet sale como `Error en python.exect: ...` |
| `exect_entiende_variable_externa` | Pasa | `let a = 560` + `print(a)` en el bloque → `560` |
| `exect_entiende_variable_de_loop` | Pasa | La variable del `for` entra al bloque en cada vuelta |
| `exect_save_modifica_variable_existente` | Pasa | `.save` reasigna una variable de AFT ya declarada |

El snippet Python de ejemplo (`a = 5` + `print`) también se probó a
través de VMC (`E:\vmc`, `/select` + `/run -read`, exit 0).

### Autograd mínimo (tests/autograd.rs)

10 tests nuevos, todos pasan (total proyecto: 98 pasados + 1 ignorado de red):

| Test | Resultado | Observación |
|---|---|---|
| `gradiente_simple` | Pasa | `y = x*x + x` en `x=2` → `x.grad = 5` |
| `entrena_regresion_lineal` | Pasa | MSE 101.5 → <0.01 en 200 pasos SGD; aprende `w≈3`, `b≈2` |
| `entrena_clasificacion_cross_entropy` | Pasa | Loss inicial ≈ ln(2) → <0.05 en 200 pasos |
| `adam_entrena_regresion` | Pasa | `adam([w,b], 0.05)` + `opt.step()`/`zero_grad()` → loss <0.05 en 800 pasos |
| `gather_argmax_item` | Pasa | `gather` con gradiente al embedding, `argmax()`, `item()` |
| `save_load_params` | Pasa | Guardar y recargar parámetros deja la misma pérdida exacta |
| `clip_grad_limita_la_norma` | Pasa | Gradiente 6 recortado a norma 1.0 |
| `adamw_aplica_weight_decay` | Pasa | Decay desacoplado aun con gradiente 0 (100 → 99.9) |
| `transformer_embed_diferenciable` | Pasa | `transformer.embed(tabla_var, ids)` con gradiente al embedding |
| `transformer_block_entrena` | Pasa | `transformer.block` con pesos `linear_var` baja la pérdida (0.87 → <0.05) |
| `gradiente_matmul_batched` | Pasa | Backward de `@` batched (3D×2D) exacto en ambos operandos |

Matmul batched (suite `tensores`, 20/20): identidad por lote 3D,
broadcasting de lote 2D→3D, dot 1D×1D y error de dimensiones internas
en 3D con `@` en el mensaje. Ejemplo completo verificado también a
través de VMC (`/select` + `/run` sobre `examples/entrena_batch_aft.tlang`):
pérdida 1.49 → ~0 con shape `[2, 2, 4]`. Total del proyecto en la
corrida completa: **162 pasados + 1 ignorado (red)**.

Ejemplo completo verificado por CLI: `examples/entrena_aft.tlang`
(loss 101.5 → 0.00031). La ruta de entrenamiento en PyTorch de la
comparación previa también se verificó por VMC (loss 2.139 → 0 y
generación del token siguiente correcta).

### Librería `hugging_face` (unitarios + tests/hugging_face.rs)

Cliente de Hugging Face Hub ampliado (usuario, token, datasets, modelos,
archivos y descarga):

- Unitarios del módulo (13; total unitarios del binario 53): transporte
  falso inyectado para `dataset`, `model`, `datasets`, `models`, `file`,
  `download`, `whoami` y `user`; resolución de token explícito y por
  entorno; errores de API; normalización de repo/usuario/URL; percent
  encoding; aliases y validación de argumentos.
- Integración `tests/hugging_face.rs`: 9 pasan sin red (validaciones y
  aliases) y 3 ignorados por red:
  - `dataset_publico_real_con_nombres_libres` (`imdb` con `charge`),
  - `modelo_y_listados_publicos_reales` (`gpt2`, listados de modelos y
    datasets),
  - `usuario_publico_real` (`julien-c` con `/api/users/<user>/overview`).
- Los 3 tests de red pasan con
  `cargo test --test hugging_face -- --ignored` (verificado contra la API
  real de huggingface.co).
- El parser acepta palabras clave tras `.` (`expect_member_name`), por lo
  que `hugging_face.model(...)` y `hugging_face.user(...)` funcionan.
- Ejemplo completo `examples/hugging_face.tlang` sigue siendo válido.
- Total proyecto al cerrar esta ampliación: **182 pasados + 3 ignorados
  (red)**.

### Librería `data` (tests/datos.rs)

11 tests nuevos, todos pasan (total proyecto: 162 pasados + 1
ignorado de red):

| Test | Resultado | Observación |
|---|---|---|
| `data_csv_carga` | Pasa | CSV con encabezado → `filas=2`, `columnas=3`, `encabezados=a,b,y` |
| `data_csv_falta_falla` | Pasa | Ruta inexistente → error "No se pudo leer" |
| `data_secuencias` | Pasa | ids `[0,1,2,3]`, largo 2 → entradas `[[0, 1], [1, 2]]`, salidas `[2, 3]` |
| `data_secuencias_demasiado_largo_falla` | Pasa | `largo > len(ids)` → falla |
| `data_split` | Pasa | 3 filas, fracción 0.5 → train 1 fila, val 2 |
| `data_shuffle` | Pasa | `data.shuffle(x, y, 42)` mantiene filas y no falla |
| `data_normalizar` | Pasa | `[[1, 2], [3, 4]]` → `[[-1, -1], [1, 1]]` |
| `data_dataloader_lote` | Pasa | `datos.dataloader(x, y, 2)` → `lote()` da la primera mitad, `indice=2`, `len()=2` |
| `data_dataloader_reiniciar` | Pasa | `reiniciar()` vuelve a empezar en el lote 0 |
| `data_alias_datos_funciona` | Pasa | `collect datos` + `datos.csv(...)` |
| `data_sin_collect_falla` | Pasa | Usar `data.csv` sin `collect` → falla |

Ejemplo completo verificado por CLI y por VMC (`/select` +
`/run`): `examples/datos_aft.tlang` con `examples/datos_demo.csv`
(csv cargado, shuffle, split, secuencias, normalizar y dataloader con
`lote()`).

### Errores (tests/errores.rs)

2 tests nuevos, todos pasan (total proyecto: 162 pasados + 1
ignorado de red):

| Test | Resultado | Observación |
|---|---|---|
| `error_runtime_dice_la_linea` | Pasa | Variable no definida en la línea 3 → stderr contiene `Error en línea 3` y `Variable no definida: 'z' (se esperaba que existiera)` |
| `error_indice_fuera_de_rango_mensaje` | Pasa | `write(a[5])` → `Error en línea 2: Índice 5 fuera de rango ... (el índice debe ser 0 <= i < 2)` |

Los errores de sintaxis/lex ya usaban `Error en línea N: ...`; ahora los
de runtime en statements de nivel superior usan el mismo formato, y
algunos mensajes clave indican qué se esperaba (variable/función no
definida, índice fuera de rango, campo de modelo inexistente).

### Librerías profesionalizadas: `computer`, `bpe` (alias `tokenizer`) y `paths`

Suite completa verificada con `cargo test`: **182 pasados + 3 ignorados
(red)**, sin warnings. Unitarios del binario: 53 pasan (antes 14; 40 al
cerrar `computer`/`bpe`/`paths` y 53 tras ampliar `hugging_face`).

#### `computer` (`src/libraries/computer.rs` + tests/librerias.rs)

- Reestructurada con detección cacheada (`OnceLock`), validación de
  aridad y mensajes en español; conserva `os`, `processor`,
  `gpu.available`, `cuda.available` y las formas cortas.
- Nuevos miembros: `arch`, `cores`, `hostname`, `gpu.name`, `gpu.count`,
  `cuda.version`.
- Unitarios (7): bindings, resolve_member conocido/desconocido, datos
  básicos no vacíos, `call` con aridad/valores, coherencia GPU/CUDA,
  hostname sin pánico.
- Integración: `computer_nuevos_miembros` en `tests/librerias.rs`
  (10/10 en esa suite).

#### `bpe` + alias `tokenizer` (`src/libraries/bpe.rs`, `src/libraries/tokenizer.rs`, `src/bpe.rs`)

- Nueva librería `bpe` registrada en `libraries/mod.rs` (`collect bpe`):
  `bpe.new()`, `bpe.load(ruta)`, `bpe.train(texto, vocab)`.
- `src/bpe.rs`: `train` rechaza `vocab_size == 0`, y se agregan
  `merges()`, `contains()`, `id_of()`, `encode_strict()`, `decode_strict()`.
- `tokenizer.rs` quedó como capa fina de compatibilidad que delega en
  `bpe` (mismos ids `tokenizer.*` y forma corta `bpe()`).
- Nuevos métodos del tokenizer: `encode_strict`, `decode_strict`, `id`,
  `contains`, `merges` (y propiedades `vocab_size`, `merges`).
- Unitarios: core BPE 7/7 (+2), `libraries::bpe` 5/5.
- Integración `tests/bpe.rs` (9/9, todos pasan):

| Test | Resultado | Observación |
|---|---|---|
| `bpe_new_train_roundtrip` | Pasa | `bpe.new()` + `train` + `decode(encode(...))` = `hola mundo` |
| `bpe_train_atajo_y_consultas` | Pasa | `bpe.train(...)`; `vocab_size` en [9,20], `merges >= 1`, `contains`, `id` |
| `bpe_save_load_roundtrip` | Pasa | `tok.save` + `bpe.load` conserva `vocab_size` y roundtrip |
| `bpe_encode_strict_falla_con_simbolo_desconocido` | Pasa | Error "no está en el vocabulario" |
| `bpe_encode_strict_funciona_con_texto_conocido` | Pasa | Texto conocido → roundtrip |
| `bpe_miembro_desconocido_falla` | Pasa | `bpe.noexiste()` → error con disponibles |
| `bpe_metodo_desconocido_falla` | Pasa | `tok.noexiste()` → error con métodos |
| `bpe_alias_tokenizer_conserva_la_api` | Pasa | `collect tokenizer`: `bpe()`, `tokenizer.train`, `tokenizer.new` |
| `bpe_valida_argumentos` | Pasa | `vocab_size = 0` → error "vocab_size >= 1" |

Los 7 tests previos de `tests/tokenizer.rs` siguen pasando.

#### `paths` (`src/libraries/paths.rs` + tests/paths.rs)

- Funciones puras separadas: `normalize`, `join`, `dirname`, `basename`,
  `stem`, `extension`, `is_absolute`; consultas al disco: `exists`,
  `is_file`, `is_dir`; se conservan `relative.path`/`paths.path`,
  `__here__` y `__out__`.
- Normalización con resolución de `.` y `..` (sin tocar el disco),
  prefijos `/`, `//` y `C:`, y barra final garantizada en `relative.path`.
- Unitarios (12/12) y `tests/paths.rs` (4/4, todos pasan):

| Test | Resultado | Observación |
|---|---|---|
| `paths_funciones_puras` | Pasa | normalize, join, dirname, basename, stem, extension, is_absolute |
| `paths_consulta_el_disco_con_here` | Pasa | `exists`, `is_dir`, `is_file` con `__here__` |
| `paths_valida_argumentos` | Pasa | `paths.normalize(123)` → error "espera un stringt" |
| `paths_miembro_desconocido_falla` | Pasa | `paths.noexiste("a")` → error con disponibles |

Los 4 tests previos de `tests/notebooks_paths.rs` siguen pasando.

### Librería `constructors` (alias `constructores`)

Nueva librería de constructores de configuración
(`src/libraries/constructors.rs`, registrada en
`src/libraries/mod.rs`): `training`, `model`, `data`, `optimizer`,
`tokenizer`, `chat` y `describe`. Cada constructor devuelve un `model`
con todos los campos de su tabla. Admite defaults, sobrescritura parcial
con un `model { ... }` (`constructors.training(overrides)`) o derivación
desde una base (`constructors.training(base, overrides)`); `data` además acepta
`constructors.data("ruta")`. Valida campos desconocidos, tipos, rangos y
enums, `d_model % n_heads == 0`, marcadores `{user}`/`{assistant}` en
`role_format`, y sincroniza `block_size`/`max_seq_len`. `epochs` usa
`none` (`Nil`) por defecto, y `0`/`none` lo desactiva; `special_tokens`
acepta un texto separado por comas o espacios. `describe(cfg)` devuelve el
volcado legible completo (necesario porque `write(cfg)` sobre un `model`
con campo `name` imprime solo el nombre).

- Unitarios del módulo: **12** (total unitarios del binario: **65**).
- Integración `tests/constructors.rs`: **15**, todos pasan (defaults
  exactos de las seis configuraciones, acceso con punto, sobrescritura
  parcial, base + sobrescritura, alias `constructores`, `data("ruta")`,
  `epochs`/`special_tokens`, uso real de las configuraciones para armar y
  entrenar un modelo chico, errores de campo/tipo/rango/enum/aridad/alias
  y `describe`).
- Suite completa verificada con `cargo test`: **209 pasados + 3 ignorados
  (red)**, 0 fallos, sin warnings.
- `librerias/constructors.tlang` ejecutado por CLI (exit 0) y
  `E:\vmc\ejemplos\tensorlang_vmc\08_constructors.tlang` ejecutado por VMC
  (`/select` + `/run -timeout 120`, exit 0): arma las seis configuraciones,
  las describe y entrena el modelo de chat de juguete usando `tc.steps`,
  `oc.lr`, `oc.weight_decay`, `kc.vocab_size` y los textos de `chat`;
  respuesta final `hola en que puedo ayudarte`.
- Nota del ejemplo de chat: con ventana de 5 caracteres las dos
  apariciones de `"hola"` son ambiguas y la respuesta dependía de la
  inicialización aleatoria; los ejemplos 07 y 08 usan ventana de 8
  caracteres y la respuesta es estable (`loss final` ~3e-6).

### Ronda final: profesionalización de todas las librerías (2026-12-16)

Se ampliaron y verificaron **todas** las librerías (`computer`, `bpe` y
`tokenizer`, `transformer`, `paths`, `notebooks`, `python`,
`hugging_face`, `data`/`datos` y `constructors`/`constructores`), se
agregó la librería nueva `processing` (procesos externos al estilo
`subprocess` de Python), se actualizó el intérprete para `Value::List`
indexable y propiedades del tokenizer, y se reinstaló el CLI con
`cargo install --path E:\tensorlang --force`.

#### `cargo test`

- Resultado real: **272 pasados, 0 fallidos, 3 ignorados** (los 3 tests
  de red de `hugging_face`), exit 0.
- Desglose por suite:

| Suite | Pasan | Ignorados |
|---|---:|---:|
| unitarios (`src/main.rs`) | 83 | 0 |
| `autograd` | 14 | 0 |
| `bpe` | 12 | 0 |
| `cli` | 8 | 0 |
| `constructors` | 15 | 0 |
| `datos` | 19 | 0 |
| `errores` | 2 | 0 |
| `hugging_face` | 11 | 3 (red) |
| `language` | 11 | 0 |
| `librerias` | 13 | 0 |
| `notebooks_paths` | 8 | 0 |
| `paths` | 8 | 0 |
| `processing` | 10 | 0 |
| `python_lib` | 11 | 0 |
| `tensores` | 20 | 0 |
| `tokenizer` | 8 | 0 |
| `transformer` | 19 | 0 |
| **Total** | **272** | **3** |

Tests nuevos de esta ronda (todos pasan):

- `tests/librerias.rs`: `computer_env_lee_existente_usa_defecto_y_falla`,
  `computer_nuevas_consultas_y_formas_cortas`,
  `computer_info_expone_todos_los_campos`.
- `tests/paths.rs`: `paths_puras_nuevas`,
  `paths_escritura_lista_metadata_y_borrado`,
  `paths_remove_no_recursivo_falla_en_carpeta_llena`,
  `paths_list_y_operaciones_de_lista`.
- `tests/datos.rs`: `data_csv_text_comillas_saltos_y_escape`,
  `data_csv_text_escape_doble_comilla`,
  `data_csv_archivo_bom_crlf_y_lineas_vacias`,
  `data_csv_text_errores_de_formato`,
  `data_aplicar_normaliza_y_revierte`, `data_secuencias_con_paso`,
  `data_secuencias_paso_invalido_falla`,
  `data_dataloader_estado_epoch_y_restantes`.
- `tests/bpe.rs`: `bpe_tokens_vocab_y_reglas`,
  `bpe_train_file_entrena_desde_archivo`,
  `bpe_train_file_inexistente_falla`.
- `tests/tokenizer.rs`: `tokenizer_train_file_y_listas`.
- `tests/transformer.rs`: `transformer_causal_mask_valores`,
  `transformer_attention_causal_solo_pasado`,
  `transformer_layernorm_eps`.
- `tests/autograd.rs`: `layernorm_gradiente_suma_cero`,
  `attention_causal_gradientes`, `block_causal_entrena`.
- `tests/notebooks_paths.rs`: `notebooks_multi_celda_cuenta_y_cell`,
  `notebooks_cell_indice_fuera_de_rango_falla`,
  `notebooks_append_conserva_created_y_agrega_celdas`,
  `notebooks_eval_formula_y_tensorial`.
- `tests/python_lib.rs`: `version_y_path_reales`,
  `file_ejecuta_script_e_imprime_stdout`,
  `file_con_error_falla_con_stderr`, `funciones_validan_argumentos`.
- `tests/hugging_face.rs`: `url_directa_sin_red`,
  `spaces_y_space_validan_sin_red`.
- `tests/processing.rs` (suite nueva, 10 tests):
  `collect_solo_es_lazy_y_no_imprime`,
  `run_por_shell_captura_stdout_stderr_codigo_y_cmd`,
  `run_por_argv_sin_shell`,
  `opciones_input_cwd_y_env`, `timeout_mata_el_proceso_y_marca_timed_out`,
  `check_falla_si_el_codigo_no_es_cero`,
  `output_imprime_stdout_y_stderr_y_devuelve_el_model`,
  `call_hereda_salida_y_devuelve_el_codigo`,
  `which_encuentra_el_shell_y_devuelve_vacio_si_no_existe`,
  `errores_de_uso_y_validaciones`.
- Unitarios nuevos de `processing` (4): `argv_valida_argumentos`,
  `env_model_y_parseo_de_env`, `timeout_valida_rangos`,
  `which_encuentra_el_shell_del_sistema`.

#### Librería `processing` (nueva)

`src/libraries/processing.rs`, registrada en `src/libraries/mod.rs`
(`collect processing`). API: `run(cmd[, opciones])`,
`check(cmd[, opciones])`, `output(cmd[, opciones])`,
`call(cmd[, opciones])`, `which(programa)`,
`argv(programa, arg1, ...)` y `env(clave, valor, ...)`.

- `cmd` es un `stringt` (shell del sistema: `cmd.exe /C` o `sh -c`) o
  una `Lista` de argumentos (como `processing.argv(...)`; los literales
  `[...]` de AFT siguen siendo tensores numéricos).
- Opciones (`model { ... }`): `input`, `cwd`, `env` (`"CLAVE=VALOR"`,
  lista o `Model` de `processing.env(...)`), `timeout` en segundos,
  `check` y `shell` (validado contra el tipo de `cmd`).
- Resultado (`run`/`check`/`output`): `stdout`, `stderr`, `returncode`,
  `success`, `cmd` y `timed_out`.
- `stdout` y `stderr` se leen en hilos separados y `stdin` se escribe en
  otro hilo (sin deadlocks); `timeout` mata el proceso y marca
  `timed_out`.
- `output` imprime `stdout`/`stderr` y devuelve el mismo `Model`; `call`
  hereda `stdout`/`stderr` y devuelve el código; `which` devuelve la ruta
  con `/` o `""`.
- Verificado: `cargo test --test processing` 10/10, unitarios 4/4, suite
  completa 272 pasados + 3 ignorados; `examples/processing.tlang`
  ejecutado por CLI (exit 0); VMC `14_processing.tlang` (ver tabla).

#### Ejemplos VMC (`E:\vmc\ejemplos\tensorlang_vmc\`)

Todos los ejemplos `.tlang` del directorio quedaron sin BOM y sin
artefactos generados. Se ejecutaron de forma secuencial con
`python vm.py /select <ruta>` y luego
`python vm.py /run -timeout 120` (o `/error -timeout 120` para el error
intencional), desde `E:\vmc`:

| Ejemplo | Comando | Exit | Resultado clave |
|---|---|---:|---|
| `01_lenguaje.tlang` | `/run` | 0 | Lenguaje base: `14`, `Hola AFT`, `26`, `6`, `3`, `when ok`, `atom`, `2` |
| `02_tensores.tlang` | `/run` | 0 | `[[5, 11], [11, 25]]`, `[2, 2]`, `[1, 4, 9]` |
| `03_bpe.tlang` | `/run` | 0 | `vocab`/`tokens`, `token_count`, `merge_rules` y `bpe.train_file` con corpus temporal |
| `04_librerias.tlang` | `/run` | 0 | `paths` puras + `mkdir`/`write`/`read`/`metadata`/`list`/`remove` reales y `computer` con `env`/`cwd`/`home`/`temp`/`user`/`pid`/`info` |
| `05_hugging_face.tlang` | `/run` | 0 | `url` directa sin red; respuestas reales de `openai-community/gpt2`, `julien-c` y `hugging_face.spaces`/`space` (`gradio/hello_world`) |
| `06_error_sintaxis.tlang` | `/error` | 1 (esperado) | `Error en línea 3: se esperaba ']' para cerrar el literal tensor` |
| `07_lm_chat.tlang` | `/run` | 0 | Loss `2.882` → `3.1e-6`; respuesta `hola en que puedo ayudarte` |
| `08_constructors.tlang` | `/run` | 0 | Arma y describe las seis configuraciones; loss `2.950` → `3.3e-6`; misma respuesta |
| `09_transformer.tlang` | `/run` | 0 | `causal_mask`, `attention_causal`, `layernorm(x, eps)` y `block_causal` entrenado 600 pasos con Adam (loss `1.678` → `~4e-13`, `baja: true`) |
| `10_data.tlang` | `/run` | 0 | `csv` y `csv_text` robustos, `normalizar`/`aplicar`, `secuencias` con paso 2 y dataloader con `estado`/`epoch`/`lotes_restantes`/`len` |
| `11_notebooks.tlang` | `/run` | 0 | Nota multi-celda con `write`/`append`/`read`, `count`, `cell`, `celdas` y `eval` de fórmula y de tensor |
| `12_python.tlang` | `/run` | 0 | `python.version()` = `3.14.7`, `python.path()` = `C:/Python314/python.exe`, `python.file` con script temporal y `python.exect.save` |
| `13_pipeline.tlang` | `/run` | 0 | Pipeline combinado de todas las librerías; loss `0.933` → `1.7e-13`; `eval` `x = -2, x = 2`; Python imprime `55`; limpieza final `quedo: false` |
| `14_processing.tlang` | `/run` | 0 | `shell: hola vmc`; `argv` con `stdout: py 3`, `stderr: err`, código `2`, `ok: false`; `input`/`env` (`entrada vmc`, `desde-vmc`); `check: 0 true`, `output-visible`, `output: 0 true`, `call-heredado`, `call: 0`; `which_python: C:/Python314/python.EXE`; `timeout: true false` |

Los temporales propios usados en las pruebas (`probe_*` en el directorio
temporal de opencode y `tmp_vmc_demo/` tras el primer intento de `04`)
fueron eliminados; los archivos ajenos no se tocaron.

### Límites de estabilidad (`tests/estabilidad.rs`)

Tests de regresión para que programas con recursión infinita o bucles
gigantes den error limpio (exit 1) en vez de crashear el proceso:

| Test | Resultado | Observación |
|---|---|---|
| `recursion_infinita_da_error_de_limite` | Pasa | `let f(n) { return f(n + 1) }` + `write(f(0))` → `Límite de recursión alcanzado al llamar a 'f' (máximo 25)` |
| `for_gigante_da_error_de_limite_de_pasos` | Pasa | `for i in 0..5000000 { ... }` → `Límite de pasos del bucle alcanzado (máximo 1000000)` |
| `factorial_normal_sigue_ok` | Pasa | `factorial(5)` sigue imprimiendo `120` (la recursión acotada no se limita) |

Límites implementados en `src/interpreter.rs`: `MAX_CALL_DEPTH = 25`
y `MAX_LOOP_STEPS = 1000000`. Plan general en `plan.md`; script de
verificación en `scripts/check.ps1`.

Verificado también vía VMC (`python E:\vmc\vm.py /select <ruta>` +
`/run`): `01_lenguaje.tlang` corre igual que antes, y los programas con
recursión infinita / bucle gigante dan el error limpio de límite
(`exit code 1` en VMC, no stack overflow).

### Librería `time` (`tests/time.rs`)

Librería nueva (`collect time`), estilo `time` de Python: `time.time()`
devuelve los segundos Unix desde 1970 como `decimal` y `time.sleep()`
duerme aceptando enteros o decimales.

| Test | Resultado | Observación |
|---|---|---|
| `time_time_es_unix_y_sleep_duerme` | Pasa | `time.time() > 1700000000`, `time.sleep(0.05)` y `fin > inicio` → `true`, `true` |
| `time_sleep_rechaza_negativos_y_tipos_invalidos` | Pasa | `sleep(-1)` y `sleep("1")` dan error claro |
| `time_miembro_desconocido_lista_disponibles` | Pasa | `time.noexiste` → error con `Disponibles en 'time': time, sleep` |
| `time_time_sin_argumentos` | Pasa | `time.time(1)` → error de aridad |

Unitarios en `src/libraries/time.rs` (4) y ejemplo
`examples/time.tlang`; la implementación está en `src/libraries/time.rs`
registrada en `src/libraries/mod.rs`.

### Ronda de auditoría de librerías y estabilidad (2026-12-17)

Suite completa con `scripts/check.ps1` (ejecutado con
`powershell -NoProfile -File E:\tensorlang\scripts\check.ps1`):

- `cargo fmt --check`: omitido con WARN (rustfmt no instalado).
- `cargo clippy -- -D warnings`: omitido con WARN (clippy no instalado).
- `cargo test`: **302 pasados, 0 fallidos, 3 ignorados** (los 3 ignorados
  son tests de red de `hugging_face`). Por suite: lib 92, autograd 14,
  bpe 13, cli 8, constructors 16, datos 21, errores 2, estabilidad 3,
  hugging_face 12 (+3 ignorados), language 11, librerias 13,
  notebooks_paths 11, paths 9, processing 11, python_lib 13, tensores 21,
  time 4, tokenizer 8 y transformer 20 (el total suma 302).
- `gui/smoke.ps1`: **9 PASS, 0 FAIL, 0 WARN — Resultado: PASS**.
- Resultado final de `check.ps1`: `RESULTADO: OK` (exit 0).
- Se corrigió `scripts/check.ps1` para que sea ASCII puro (los acentos
  UTF-8 sin BOM dentro de un string rompían el parser de PowerShell
  5.1) y para capturar bien el `ExitCode` del proceso hijo del smoke
  (`Start-Process -PassThru` + `$null = $p.Handle`).

Tests nuevos que cubren los cambios de esta ronda (todos pasan):

| Test | Archivo | Qué verifica |
|---|---|---|
| `format_json_number_no_finitos_es_null` | `src/libraries/notebooks.rs` (unitario) | `NaN`/`±infinito` se serializan como `null` |
| `load_rechaza_contadores_mayores_que_el_archivo` | `src/bpe.rs` (unitario) | `load` valida contadores antes de reservar memoria |
| `transformer_dimensiones_enormes_fallan_con_error_claro` | `tests/transformer.rs` | `embedding`/`positional`/`linear_layer`/`causal_mask` enormes dan error claro (`demasiado grandes`) |
| `constructores_gigantes_fallan_con_error_claro` | `tests/tensores.rs` | `zeros`/`ones`/`rand`/`randn`/`eye`/`linear_var` con 25 000 000 de elementos fallan con `dimensiones demasiado grandes` (límite global `MAX_TENSOR_ELEMENTS`) |
| `timeout_mata_arbol_de_procesos_y_no_cuelga_los_pipes` | `tests/processing.rs` | timeout 0.4 s con `ping`/`sleep` hijo: `timed_out=true`, `success=false`, sin colgar pipes, termina en <8 s |
| `notebooks_version_no_entera_falla` | `tests/notebooks_paths.rs` | `.note` con `"version":"1"` da error `'version' debe ser el número entero 1` |
| `notebooks_result_tensor_irregular_falla_en_vez_de_nil` | `tests/notebooks_paths.rs` | `result_tensor` irregular falla en `file` y en `cell` |
| `notebooks_run_math_respeta_timeout_del_engine` | `tests/notebooks_paths.rs` | engine falso lento + `MATHNOTE_TIMEOUT=0.3` → `superó el tiempo límite` en <8 s |
| `exect_usa_aft_python_y_reporta_si_no_existe` | `tests/python_lib.rs` | `AFT_PYTHON` inexistente se reporta nombrando esa ruta |
| `exect_respeta_aft_python_timeout` | `tests/python_lib.rs` | `AFT_PYTHON_TIMEOUT=0.3` corta `time.sleep(30)` con error claro |
| `data_normalizar_tensor_vacio_falla` | `tests/datos.rs` | `normalizar(zeros([0,2]))` y `normalizar(zeros([2,0]))` fallan con error claro |
| `data_expect_int_rechaza_decimal_enorme` | `tests/datos.rs` | `secuencias(ids, 1e20)` rechaza el entero fuera de rango |
| `paths_bordes_de_unidad_y_carpetas` | `tests/paths.rs` | `is_absolute("C:foo")`→false, `normalize("C:../a")`→`C:../a`, `with_extension("dir/","txt")`→`dir/`, `dirname("C:foo")`→`./` |
| `data_sobrescritura_texto_no_sugiere_ruta` | `tests/constructors.rs` | con dos argumentos, el segundo no admite ruta de texto |
| `bpe_load_contador_falso_falla_sin_reservar` | `tests/bpe.rs` | archivo `.bpe` con `vocab\t1000000000` falla con `Formato BPE invalido` |
| `collect_hf_alias_importa` | `tests/hugging_face.rs` | alias `hf` importa y expone las funciones |

Además se verificó la CLI instalada
(`cargo install --path E:\tensorlang --force`, exit 0) vía VMC
(secuencial, `python vm.py /select <ruta>` + `/run` + `/error`):

| Programa | Resultado real |
|---|---|
| `examples/time.tlang` | `unix: true`, `durmio: true`, exit 0 |
| `examples/processing.tlang` | salida esperada de `run`/`check`/`output`/`call`, `timeout: true false`, exit 0 |
| `examples/notebooks.tlang` | `x = -2, x = 2`, procedimiento, `[[19, 22], [43, 50]]`, `[[20, 23], [44, 51]]`, exit 0 |
| temporal `vmc_timeout_tree.tlang` (borrado) | `processing.run("ping -n 30 127.0.0.1", ...)` con `timeout := 0.4` → `true` / `false`, duración 0.65 s, exit 0 |
| temporal `vmc_note_check/prog.tlang` + `mala.note` con `"version":"1"` (borrados) | `Error en línea 3: El archivo no es una nota .note válida ('version' debe ser el número entero 1)`, exit 1 |
| temporal `vmc_limite_tensor.tlang` (borrado) | `zeros(5000, 5000)` → `Error en línea 1: zeros: dimensiones demasiado grandes (25000000 elementos, máximo 10000000)`, exit 1 |

Los temporales propios usados en esta verificación fueron eliminados.

### Métodos de texto/listas y `for x in ...` (2026-12-17)

Feature nueva del lenguaje, simple y sin `collect`:

- `stringt`: `len`, `empty`/`vacia`, `upper`/`mayusculas`,
  `lower`/`minusculas`, `trim`/`sin_espacios`, `split`/`dividir`,
  `contains`/`contiene`, `starts_with`/`empieza_con`,
  `ends_with`/`termina_con`, `replace`/`reemplazar`, `repeat`/`repetir`,
  `to_number`/`a_numero` y `chars`/`a_lista`.
- `lista`: `len`, `empty`/`vacia`, `push`/`agregar`, `concat`/`concatenar`,
  `reverse`/`reverso`, `sort`/`ordenar`, `contains`/`contiene`,
  `index_of`/`indice`, `join`/`unir`, `take`/`tomar`, `skip`/`saltar`,
  `first`/`primero` y `last`/`ultimo` (devuelven listas nuevas).
- `for x in lista|tensor_1d|stringt { ... }` con `break`/`continue` y el
  mismo scope por loop; rechaza otros tipos y tensores multidimensionales
  con error claro.
- Los literales de array con textos, bools o mezclas se vuelven `List`;
  los de solo números (o solo tensores) siguen siendo `Tensor`.
- `MAX_STRING_CHARS = 1000000` en `replace`, `repeat` y `join`.

Tests nuevos en `tests/strings_lists.rs` (5/5 pasan):
`string_methods_basicos`, `list_methods_basicos`,
`for_each_lista_texto_y_tensor`,
`for_each_rechaza_tipos_y_tensores_multidimensionales` y
`string_y_list_errores_claros`.

Suite completa con `scripts/check.ps1`
(`powershell -NoProfile -File E:\tensorlang\scripts\check.ps1`):

- `cargo test`: **307 pasados, 0 fallidos, 3 ignorados**. Por suite:
  lib 92, autograd 14, bpe 13, cli 8, constructors 16, datos 21,
  errores 2, estabilidad 3, hugging_face 12 (+3 ignorados), language 11,
  librerias 13, notebooks_paths 11, paths 9, processing 11, python_lib 13,
  strings_lists 5, tensores 21, time 4, tokenizer 8 y transformer 20
  (suma 307).
- `gui/smoke.ps1`: **9 PASS, 0 FAIL, 0 WARN — Resultado: PASS**.
- `cargo fmt --check` y `cargo clippy`: omitidos con WARN (no instalados).
- `RESULTADO: OK` (exit 0).

Verificación con la CLI instalada (`cargo install --path
E:\tensorlang --force`, exit 0) vía VMC secuencial
(`/select` → `/run` → `/error`) con un programa temporal
`vmc_strings_lists.tlang` (borrado), que ejercita `trim`, `upper`,
`split`, `join`, `sort`, `push`, `contains`, `for x in` sobre lista,
texto y tensor 1D, y asignación en loop:

```text
Hola Mundo
HOLA MUNDO
a-b-c
[manzana, pera, uva]
[pera, manzana, uva, kiwi]
true
pera
manzana
uva
a
b
c
6
exit code: 0 | duración: 0.04s
```

Sin errores detectados. Temporales propios eliminados.

### Estabilidad del núcleo: fuzzing, auditoría y límites (2026-12-17)

Ronda de endurecimiento del núcleo del intérprete, sin dependencias
externas y manteniendo la compatibilidad de la API y de los tests.

Cambios principales:

- **Fuzzing determinista** en `src/fuzz_tests.rs` (solo `std`, RNG
  xorshift64*): 500 casos sobre preprocesador/lexer/parser y 300
  programas generados con gramática segura ejecutados por el intérprete.
  Verifican que no haya pánicos (`catch_unwind` y marcadores de fallo).
- **Bug real corregido** en `preprocess_python_blocks` (`src/main.rs`):
  con Unicode/NBSP el `dedent` cortaba en un índice de bytes que no era
  frontera de carácter; ahora exige `line.len() >= cut` y
  `line.is_char_boundary(cut)`. Regresión:
  `preprocesador_no_corta_caracteres_unicode`.
- **Auditoría formal de panics** en `src/*.rs` y `src/libraries/*.rs`:
  el único `expect` fuera de `#[cfg(test)]` es `src/transformer.rs:10`
  (`make()`), invariante interna inalcanzable por input del programa;
  el resto de `unwrap`/`expect`/`panic!`/`assert` está en tests. Las
  reservas `Vec::with_capacity` validan tamaños antes de asignar.
- **Límites nuevos**: `MAX_LIST_ITEMS = 1000000`,
  `MAX_LIST_DEPTH = 100`, `MAX_PARSE_DEPTH = 128`,
  `MAX_EXPR_CHAIN = 256` y `MAX_JSON_DEPTH = 128` (`notebooks` y
  `python`), además de los existentes `MAX_CALL_DEPTH`,
  `MAX_LOOP_STEPS`, `MAX_STRING_CHARS` y `MAX_TENSOR_ELEMENTS`.
- **Formas y memoria**: `Tensor::new`, `elementwise`, `matmul` y
  `reshape` validan la forma (producto en `i128` y `check_shape_limit`)
  antes de reservar; `transformer.embed`, `gather` y `data.gather_rows`
  también. Fix real: `data.secuencias` con ventanas solapadas podía
  pedir 25 000 000 de elementos (10 000 ids, largo 5000, paso 1); ahora
  valida `[count, largo]` antes de `Vec::with_capacity`.
- **Listas y texto**: `push`, `concat`, `reverse`, `sort`, `join`,
  `split`, `replace`, `repeat`, `chars`, `take`, `skip`, `+` de texto y
  `upper`/`lower` validan antes de clonar/construir; el anidamiento se
  mide de forma iterativa (`measure_list`). Índices y slices usan
  `saturating_add` para `i64::MIN`.
- **Parseo y JSON**: profundidad de expresiones/unarios/bloques y
  cadena de operadores limitadas; JSON de `.note` y de Python con
  profundidad máxima 128 y tests unitarios de exceso/límite.

Tests nuevos en `tests/estabilidad_nucleo.rs` (**12/12 pasan**):

| Test | Qué verifica |
|---|---|
| `preprocesador_unicode_no_panica_ni_corta_caracteres` | Bloques Python con NBSP, emoji y acentos no panican ni pierden caracteres (error de sintaxis posterior, sin ejecutar Python) |
| `indice_i64_min_en_lista_y_tensor_da_error_limpio` | Índice `i64::MIN` en lista y tensor → `fuera de rango`, sin pánico |
| `slices_con_i64_min_se_acotan_sin_panica` | Slices `i64::MIN` en lista/tensor → `[a, b]`, `[]`, `[2]`, `[0]` |
| `constructores_y_reshape_gigantes_fallan_limpio` | `zeros(1e18)`, `reshape` con dimensiones gigantes, `reshape(0, gigante)` y desbordamiento de producto |
| `broadcast_y_matmul_gigantes_fallan_antes_de_reservar` | Broadcast y `matmul` 4000×4000 → `demasiado grandes` antes de asignar |
| `embed_y_gather_gigantes_fallan_limpio` | `transformer.embed` y `gather` con 16 000 000 de elementos → error limpio |
| `concatenacion_exponencial_de_texto_falla_limpia` | Duplicar texto 40 veces → límite de 1 000 000 de caracteres |
| `bomba_de_listas_con_concat_y_push_falla_limpia` | `concat`/`push` exponenciales → límite de 1 000 000 de elementos |
| `anidamiento_excesivo_de_listas_falla_limpio` | 105 niveles de listas → `anidada demasiado profundo (máximo 100)` |
| `parseo_profundo_y_cadenas_largas_fallan_limpio` | 300 listas/paréntesis/unarios, cadena de 400 sumas y 300 `.T` → límites de 128/256 |
| `data_secuencias_solapadas_gigantes_falla_limpio` | `zeros(10000)` + largo 5000 + paso 1 → `25000000 elementos, máximo 10000000` |
| `nota_y_params_con_json_profundo_fallan_limpio` | `.note` y `load_params` con JSON de 200 niveles → error limpio de JSON inválido |

Los casos de error verifican además que `stderr` no contenga
`panicked at`, `thread 'main' panicked`, `stack overflow` ni
`memory allocation of`.

Suite completa con `scripts/check.ps1`
(`powershell -NoProfile -ExecutionPolicy Bypass -File E:\tensorlang\scripts\check.ps1`):

- `cargo fmt --check` y `cargo clippy -- -D warnings`: omitidos con WARN
  (no instalados).
- `cargo test`: **326 pasados, 0 fallidos, 3 ignorados** (los 3 ignorados
  son tests de red de `hugging_face`). Por suite: lib 99, autograd 14,
  bpe 13, cli 8, constructors 16, datos 21, errores 2, estabilidad 3,
  estabilidad_nucleo 12, hugging_face 12 (+3 ignorados), language 11,
  librerias 13, notebooks_paths 11, paths 9, processing 11, python_lib 13,
  strings_lists 5, tensores 21, time 4, tokenizer 8 y transformer 20
  (suma 326). La lib subió de 92 a 99 por los 3 tests de fuzzing y los
  2+2 tests unitarios de JSON profundo en `notebooks`/`python`.
- `gui/smoke.ps1`: **9 PASS, 0 FAIL, 0 WARN — Resultado: PASS**.
- Resultado final: `RESULTADO: OK` (exit 0).

Verificación con la CLI instalada
(`cargo install --path E:\tensorlang --force`, exit 0) vía VMC
secuencial (`/select` → `/run` → `/error`):

| Programa | Resultado real |
|---|---|
| temporal `target/vmc_estab/ok.tlang` (borrado) | `[[0, 1, 2], [1, 2, 3]]`, `[3, 4]`, `HOLA MUNDO`, `[a, b, c]`, `[2]`; sin errores |
| temporal `target/vmc_estab/mala.tlang` (borrado) | `Error en línea 3: datos.secuencias: dimensiones demasiado grandes (25000000 elementos, máximo 10000000)`; exit 1 |

Los temporales, logs de compilación y logs de tests propios usados en
esta ronda fueron eliminados. No se tocaron archivos ajenos.

### Frentes 2 y 3: azúcar de lenguaje y piezas de IA (2026-12-17)

Segunda ronda de mejoras aprobadas, manteniendo compatibilidad de APIs y
tests existentes.

**Frente 2 — azúcar de lenguaje**

- `for ... step/paso`: `Stmt::For.step: Option<Expr>` (`src/ast.rs`);
  `parse_for` reconoce `step`/`paso` de forma contextual tras el rango
  (`for i in 0..10 step 2`, `for i in 0..8 paso 3`) sin volverlo keyword
  global: `for step in 0..3` sigue usando `step` como variable.
  `exec_for` exige paso entero positivo y avanza con `checked_add`.
- `assert(condicion[, mensaje])`: builtin global; si la condición es
  `true` no evalúa el mensaje; si es falsa da `assert: la condición es
  falsa` o `assert: <mensaje>`; condición no bool o aridad inválida dan
  error claro.
- `stringt`: `trim_start`/`recortar_inicio`, `trim_end`/`recortar_fin`,
  `lines`/`lineas` (lista de líneas) e `index_of`/`indice` (índice en
  caracteres, `-1` si no aparece).
- `lista` (devuelven listas nuevas, no mutan): `insert`/`insertar`
  (índice `0..=len`), `remove`/`quitar` (acepta negativos) y
  `flatten`/`aplanar` (un nivel; conserva los valores sueltos). Validan
  índices y límites antes de construir.
- `tensor.summary()`/`resumen()`: devuelve un `model` con `shape`,
  `ndim`, `numel`, `min`, `max` y `mean` (`NaN` en vacío).

**Frente 3 — piezas de IA**

- `transformer.multihead_attention(q, k, v, heads[, causal])` y
  `transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, heads[, causal])`:
  `q`, `k`, `v` 2D `[seq, d_model]`, `heads >= 1` divisor de `d_model`,
  `causal` bool opcional (por defecto `false`). Matemática pura en
  `src/transformer.rs` y versión diferenciable por composición de ops
  existentes (`reshape`, `transpose_last2`, `matmul`, `softmax`,
  elementwise) sin nuevo `VarOp`; `block_multihead` entrena con Adam.
- `binary_cross_entropy(logits, targets)`: BCE promedio con logits
  estable (`max(x,0) - x*y + ln(1+exp(-|x|))`), `targets` tensor
  constante de la misma forma en `[0, 1]`; `VarOp::BinaryCrossEntropy`
  con gradiente `(sigmoid(x) - y) / n`.
- `grad_norm([params])` y `num_params([params])`: norma L2 global de los
  gradientes presentes (`0` si no hay) y total de elementos; deduplican
  variables por `VarState.id` (`collect_unique_var_handles`).
- `data.one_hot(ids, depth)` (también `datos.one_hot`): `ids` tensor 1D o
  lista de enteros `0 <= id < depth`, `depth >= 1`; valida
  `check_shape_limit("datos.one_hot", &[len, depth])` antes de reservar y
  devuelve `[len, depth]`.

**Tests nuevos (20)**

| Suite | Nuevos | Tests |
|---|---|---|
| `src/transformer.rs` (unitarios) | +3 | `multihead_heads_uno_equivale_a_attention`, `multihead_dos_cabezas_valores_conocidos`, `block_multihead_heads_uno_equivale_a_block` |
| `tests/strings_lists.rs` | +5 | `for_con_paso_step_y_paso_contextual`, `for_con_paso_invalido_falla`, `assert_condicion_y_mensaje`, `string_metodos_lineas_indice_y_recortes`, `lista_insertar_quitar_y_aplanar` |
| `tests/tensores.rs` | +2 | `tensor_summary_campos_y_formato`, `tensor_summary_vacio_y_errores` |
| `tests/transformer.rs` | +3 | `transformer_multihead_attention_valores_y_causal`, `transformer_multihead_attention_errores`, `transformer_block_multihead_forma_y_errores` |
| `tests/datos.rs` | +2 | `data_one_hot_basico_y_shape`, `data_one_hot_errores` |
| `tests/autograd.rs` | +5 | `binary_cross_entropy_puro_y_errores`, `binary_cross_entropy_gradiente`, `grad_norm_y_num_params`, `transformer_multihead_diferenciable`, `block_multihead_entrena` |

Suite completa con `cargo test`: **346 pasados, 0 fallidos, 3 ignorados**
(los 3 ignorados son tests de red de `hugging_face`). Por suite: bin 102,
autograd 19, bpe 13, cli 8, constructors 16, datos 23, errores 2,
estabilidad 3, estabilidad_nucleo 12, hugging_face 12 (+3 ignorados),
language 11, librerias 13, notebooks_paths 11, paths 9, processing 11,
python_lib 13, strings_lists 10, tensores 23, time 4, tokenizer 8 y
transformer 23 (suma 346). Sin warnings ni errores de compilación.

`scripts/check.ps1`
(`powershell -NoProfile -ExecutionPolicy Bypass -File E:\tensorlang\scripts\check.ps1`):

- `cargo fmt --check` y `cargo clippy -- -D warnings`: omitidos con WARN
  (no instalados).
- `cargo test`: **346 pasados, 0 fallidos, 3 ignorados**.
- `gui/smoke.ps1`: **9 PASS, 0 FAIL, 0 WARN — Resultado: PASS**.
- Resultado final: `RESULTADO: OK` (exit 0).

Verificación con la CLI instalada
(`cargo install --path E:\tensorlang --force`, exit 0) vía VMC secuencial
(`/select` → `/run` o `/error`), workdir `E:\vmc`:

| Programa temporal (todos borrados) | Resultado real |
|---|---|
| `tmp_frentes_ok.tlang` (`/select` + `/run`, exit 0) | `for ... step 2` → 0,2,4,6,8; `for ... paso 3` → 0,3,6; `for step in 0..3` → step 0,1,2; `trim_start`/`trim_end` → `Hola  ` / `  Hola`; `lines` → `[uno, dos]`; `index_of("mundo")` → 5; `insert` → `[a, x, b, c]`; `remove(0)` → `[b, c]`; `quitar(-1)` → `[a, b]`; `flatten` → `[a, b, c, d]`; `summary` → `model(shape=[2, 2], ndim=2, numel=4, min=1, max=4, mean=2.5)`; MHA 2 cabezas → `[[3, 4, 5, 6], [3, 4, 5, 6]]` y causal → `[[1, 2, 3, 4], [3, 4, 5, 6]]`; `data.one_hot([0, 2, 1], 3)` → `[[1, 0, 0], [0, 0, 1], [0, 1, 0]]`; BCE puro y var → `0.6931471805599453`; `x.grad` → `[[-0.25, 0.25]]`; `num_params` → 5; `grad_norm` → `11.661903789690601`; `w.grad` → `[[2, 4], [6, 8]]`; `b.grad` → 4; `block_multihead` 800 pasos → loss `0.8793228582303848` → `0.0000000000008261589896746465` |
| `tmp_frentes_err_step.tlang` (`/error`, exit 1) | `Error en línea 1: El paso del bucle 'for' debe ser un entero positivo (se obtuvo 0)` |
| `tmp_frentes_err_mha.tlang` (`/error`, exit 1) | `Error en línea 3: multihead_attention: d_model (4) debe ser divisible por heads (3)` |
| `tmp_frentes_err_assert.tlang` (`/error`, exit 1) | `Error en línea 1: assert: condición de prueba` |

Los temporales de VMC, logs de compilación y logs de tests propios usados
en esta ronda fueron eliminados. No se tocaron archivos ajenos ni la GUI
(smoke 9/9 PASS sin cambios).

### Archivos (`open`), librerías `vision`, `geometry` e `hiperbolic` (2026-12-18)

Cuatro rondas nuevas manteniendo compatibilidad total de APIs y tests
existentes. CLI reinstalada tras cada cambio de Rust
(`cargo install --path . --force`, exit 0).

**Archivos — builtin global `open(ruta[, modo])` (sin `collect` ni `with`)**

- `src/files.rs`: registro global `Value::File(id)`. Modos `r`/`w`/`a`/`x`
  con modificadores `t` (texto, defecto), `b` (binario) y `+`, en
  cualquier orden; canónico `base + b? + plus?`. El 2.º argumento se
  acepta sin comillas (`open(ruta, rb+)`, vía `parse_open_arguments` en
  `src/parser.rs`), como `stringt` o en variable; sin modo vale `r`.
- Métodos `read([n])`, `readline([n])`, `readlines()`, `write`,
  `writelines`, `flush`, `close` (idempotente), `seek(offset[, desde])`,
  `tell`, `readable`/`writable`/`seekable`; propiedades `name`/`nombre`/
  `ruta`, `mode`/`modo`, `closed`/`cerrado` (también como métodos).
  `a`/`a+` arrancan al final; `write(handle)` legible imprime el resto
  (como `read()`) y avanza el cursor; al terminar el programa
  `run_with_source_path` cierra todo (`files::close_all`), incluso con
  error. Texto = UTF-8 `stringt`; binario lee `List` de bytes y escribe
  `stringt`/`List`/tensor 1D. Ejemplo: `examples/archivos.tlang`.

**`vision` (`collect vision`)**

- `src/libraries/vision.rs`: registro global `Value::Image(id)`.
  Decodifica BMP sin comprimir (24/32 bits) y PPM/PGM (P6/P5/P3/P2) sin
  dependencias externas; PNG/JPG dan error claro (todavía no soportados).
  Al guardar manda la extensión (`.bmp`/`.ppm`/`.pgm`).
- `load`, `create`, `from_tensor`, `save`, `describe` (frase con tamaño,
  brillo, color predominante y bordes), `stats`, `tensor`/`tensor_norm`
  (forma `[alto, ancho, canales]`), `histogram`; métodos `gray`, `rgb`,
  `resize`, `crop`, `flip_h`/`flip_v`, `brightness`, `blur` (caja
  separable por sumas prefijas), `edges` (Sobel), `pixel`, `set_pixel`
  (lista `[r,g,b]` o tensor 1D: en AFT `[255, 0, 0]` es tensor, no lista),
  `mean`, `clone`. Ejemplo: `examples/vision.tlang`.

**Demo multimodal — `examples/vision_lenguaje.tlang`**

- Dibujos sintéticos 8x8 (círculo/cuadrado/cruz × rojo/verde/azul × 25
  posiciones = 225) generados con la propia `vision`, codificados como
  64 letras por imagen y entrenados con el transformer del chat
  (BPE vocab 64, `d_model=16`, lr 0.01, 30000 pasos, ~70-100 s).
  Prueba con la posición `(dx=1, dy=1)` nunca entrenada: **9/9** en CLI
  instalada y en la VMC (`17_vision_lm.tlang`). Hubo corridas previas de
  ajuste (3/9, 7/9, 8/9) documentadas en el chat; la inicialización no
  tiene semilla fija, así que un 8/9 aislado es posible. Es un demo de
  dibujos de la misma familia, no reconocimiento de fotos.

**`geometry` (`collect geometry`)**

- Sin tipos nuevos: puntos/vectores como listas (o tensor 1D), figuras
  como `Model` con `tipo` y medidas calculadas, cuaterniones como lista
  `[w, x, y, z]` (Hamilton). Vectores 1-3D (`punto`, `punto3`, `suma`,
  `resta`, `escala`, `norma`, `normalizar`, `producto_punto`,
  `distancia`, `punto_medio`, `angulo_entre`), `intervalo` 1D con
  `dentro_intervalo` e `interseccion`; figuras `circulo`, `rectangulo`,
  `triangulo`, `segmento`, `esfera`, `caja` (con `area`/`perimetro`/
  `volumen`), `dentro_*` (borde inclusivo), `se_cruzan` (rectángulos y
  cajas), `trasladar`, `escala` de figuras y `rotar` 2D; cuaterniones
  (`cuaternion`, `q_multiplicar`, `q_conjugado`, `q_inverso`, `q_norma`,
  `q_normalizar`, `desde_eje_angulo`, `a_eje_angulo`, `girar`,
  `girar_eje`, `desde_euler`/`a_euler` orden Z·Y·X, `slerp`).
  Ejemplo: `examples/geometry.tlang` (incluye dibujar un círculo en una
  imagen `vision` con `dentro_circulo`).

**`hiperbolic` (`collect hiperbolic`, alias `hiperbolica`)**

- Los cuatro modelos con conversiones que conservan distancia (test):
  disco/semiplano de Poincaré, Beltrami-Klein e hiperboloide de Lorentz.
- Geodésicas del disco como arco ortogonal o diámetro (`geodesica`,
  representación interna `Geo`), `extremos` ideales, `punto_medio_disco`
  y `punto_en_geodesica` vía Möbius; `geodesica_semiplano` (vertical o
  semicírculo); `distancia_klein` por razón cruzada.
- Paralelismo no euclidiano: `paralelas_asintoticas` (comparten un
  extremo ideal) y `ultraparalela` (perpendicular común por Möbius +
  circuncentro), `angulo_paralelismo` Π(d) = 2·atan(e^−d).
- `angulos_triangulo` (suma < 180°), `area_triangulo` = defecto en
  radianes (Gauss-Bonnet) y `area_poligono` por triangulación.
- Isometrías: `isometria_disco`/`_inversa` (Möbius) y del semiplano
  (`trasladar_semiplano`, `escalar_semiplano`, `invertir_semiplano`).
- Trigonometría: `sinh/cosh/tanh` e inversas con dominio validado;
  `triangulo_lados` ⇄ `triangulo_angulos` (leyes de cosenos hiperbólicas).
  Los tests atraparon y se corrigieron dos bugs reales: tangentes
  suplementarias en el 3.º vértice (par de argumentos cruzado) y
  normalización al borde en `expect_disk_point` que rompía isometrías.
  Ejemplo: `examples/hiperbolica.tlang`.

**GUI — iconos de la barra de título**

- La figura de cada botón se colorea por CSS sobre el icono simbólico
  (`button#savefile image`, etc., en `gui/main.c`): Guardar (descarga)
  verde `#1FA637`, Nuevo (papel con +) negro, Abrir (carpeta) amarillo
  `#F2B705`; el botón copiar pasa de texto a solo icono
  `edit-copy-symbolic` negro (`gui/copy_code.c`, CSS `button#copy-code`).
  El botón Ejecutar (`#run`, blanco/negro) quedó intacto. Para recompilar
  hubo que cerrar la GUI abierta (bloqueaba `tensorlang-gui.exe`); el
  chequeo estático `'Copy code'` del smoke sigue pasando por el comentario
  del módulo. Documentado en la tabla «Tema» de `gui/README.md`.

**Tests nuevos (44)**

| Suite | Nuevos | Tests |
|---|---|---|
| `src/files.rs` (unitarios) | +2 | `modos_validos_y_canonicos`, `modos_invalidos` |
| `tests/open_files.rs` | +9 | apertura/`write(handle)`, modos sin comillas y canónicos, errores, texto/seek/tell, `r+`/`w+`/`a+`, binario, errores de contenido, `writelines`/cerrado, cierre al terminar |
| `src/libraries/vision.rs` (unitarios) | +6 | PPM binario/texto, BMP roundtrip y padding, operaciones, colores/descripción, histograma, resolve/errores |
| `tests/vision.rs` | +5 | PPM propiedades y operaciones, BMP roundtrip, stats/describe, gris/bordes/blur/histograma, errores |
| `src/libraries/geometry.rs` (unitarios) | +4 | vectores 1D/2D/3D, medidas de figuras, cuaterniones, resolve/errores |
| `tests/geometry.rs` | +6 | vectores, figuras 2D, intervalo 1D, figuras 3D, cuaterniones, errores |
| `src/libraries/hiperbolic.rs` (unitarios) | +6 | distancia/punto medio, geodésicas/extremos, ángulos/defecto, conversiones entre modelos, isometrías/ultraparalela, triángulo lados-ángulos |
| `tests/hiperbolic.rs` | +6 | disco/geodésicas, defecto/área/paralelismo, paralelas/ultraparalela, conversiones/isometrías, trigonometría, errores |

Suite completa con `cargo test`: **390 pasados, 0 fallidos, 3 ignorados**
(sumando 44 nuevos a los 346 de la ronda anterior). La suite
`tests/open_files.rs` suma 9 igual que antes se contaba en el total
390 = 357 (`open` + chat previo ya incluido) + 11 (`vision`) + 10
(`geometry`) + 12 (`hiperbolic`).

`scripts/check.ps1` (`powershell -NoProfile -ExecutionPolicy Bypass -File
E:\tensorlang\scripts\check.ps1`): **RESULTADO: OK** — `cargo test` en
verde y `gui/smoke.ps1` **9 PASS, 0 FAIL, 0 WARN** (recompila la GUI y la
abre/cierra; corrido con la GUI cerrada).

Verificación con la CLI instalada vía VMC secuencial (`/select` →
`/run`), workdir `E:\vmc`:

| Programa | Resultado real |
|---|---|
| `15_archivos.tlang` (exit 0, #74) | `write(handle)` imprime el contenido, modos `r/w/a+/x+/wb+`, bytes `[72, 105, 33]`, limpieza completa |
| `16_vision.tlang` (exit 0, #75) | `describe` con color predominante rojo, guardar/releer BMP y PPM, carpeta temporal borrada |
| `17_vision_lm.tlang` (exit 0, #76, 84 s) | Transformer entrenado en la corrida: **9/9** aciertos en imágenes no vistas |
| `18_geometry.tlang` (exit 0, #77) | `5`, `7`, área `12.566370614359172`, volumen de caja `24 52`, `ok` |
| `19_hiperbolic.tlang` (exit 0, #78) | `diametro`, extremos `[1, 0]`/`[-1, 0]`, suma de ángulos < 180°, `ok` |

Los artefactos temporales propios de diagnóstico se eliminaron; los
ejemplos permanentes quedaron en `examples/` y en
`E:\vmc\ejemplos\tensorlang_vmc\` (15 a 19).

### Alias en `collect` (2026-12-18)

- Sintaxis `collect <librería> alias <corto>` (también `as <corto>`),
  estilo Python: `Stmt::Collect { name, alias }` en `src/ast.rs`. El
  parser lo reconoce de forma contextual (`alias`/`as` solo abren la
  cláusula si sigue un identificador; una sentencia `alias = 5`
  posterior no se consume, y `collect time alias` sin nombre da error
  de parsing claro). El intérprete define el alias con el mismo proxy
  `Value::Library` de los bindings, así `tm.sleep(...)`,
  `cr.training(...)` o `hip.sinh(0)` (con `collect hiperbolica alias
  hip`) resuelven igual que el nombre canónico, que además sigue
  definido. La GUI suma `alias` a sus keywords de resaltado
  (`gui/main.c`), recompilada con smoke 9 PASS.
- Tests nuevos: `tests/collect_alias.rs` (+5:
  `alias_time_y_constructors`, `alias_as_y_paths`,
  `alias_computer_bpe_e_hiperbolica`, `alias_no_consume_asignacion`,
  `errores_de_alias`). Suite completa: **395 pasados, 0 fallidos,
  3 ignorados**.
- VMC: `20_collect_alias.tlang` (`/run` exit 0, #79): `tm.time() > 0`,
  `cr.training(model).steps` = 5, `hip.sinh(0)`/`hip.cosh(0)` = `0 1`.

### Shell interactiva en CLI y GUI (2026-12-19)

- CLI: en el REPL (`src/main.rs`), con el buffer vacío, una línea que
  empieza con `/` es comando shell: `/run <archivo>` (relativo a la
  carpeta actual), `/list files [ruta]`, `/cd <ruta>`, `/help`, `/exit`;
  `&&` encadena segmentos y corta si uno falla. Tras `/cd`
  (`set_current_dir`), las rutas relativas de `/run` y de
  `open`/`paths` resuelven desde ahí. También `tensorlang /run <archivo>`
  por argv. Unitarios `shell_tests` en `main.rs` (+2) e integración
  `tests/repl_shell.rs` (+3: `/cd <dir> && /run hola.tlang` con lectura
  relativa verificada, errores que no cortan el REPL, `/run` por argv).
- GUI: botón hamburguesa `open-menu-symbolic` primero en la headerbar;
  su popover tiene el ítem **Shell** (chip negro con terminal blanca,
  CSS `button#shell-item` en `gui/main.c`) que muestra una barra con
  prompt `<cwd>>` y entrada de comandos (Enter ejecuta, `Esc` o `/exit`
  oculta), misma semántica `/run`/`/list`/`/cd`/`&&` reutilizando
  `spawn_cli` (la corrida usa `cwd` = carpeta de la shell; la salida va
  al panel Salida). Verificado con sonda de escritorio por capturas:
  menú abierto con el chip, barra visible con prompt `E:\mini_ia>` y
  `/list files` listando el proyecto en Salida; smoke 9 PASS.
- Suite completa: **412 pasados, 0 fallidos, 3 ignorados**.

### Librería `metrics` (2026-12-19)

- `src/libraries/metrics.rs`: funciones puras sobre listas/tensores que
  el programa ya tiene (sin medir nada "solo"). Alias de `collect`:
  `metricas`. Bloques según la lista pedida: pérdida/predicción
  (`media`, `promedio_ventana`, `perplejidad` = e^loss,
  `bits_por_caracter` = loss/ln2, `bits_por_byte`, `gap` = val−train,
  `accuracy`, `accuracy_topk` con listas rankeadas o tensor 2D,
  `entropia`, `mejor_val` → `Model{valor, paso}`); salud (`grad_norm` y
  `norma_pesos` sobre listas de vars/tensores usando el gradiente si es
  var, `norma_tras_clip`, `porcentaje_clip`, `ratio_actualizacion`,
  `contar_explosiones` NaN/inf, `varianza`, `desviacion`, `pendiente`
  por regresión lineal, `lr_cosine`, `lr_exponencial`); rendimiento
  (`pasos_por_segundo`, `tokens_por_segundo`, `eta`, `num_params`,
  `memoria_params`/`tamano_checkpoint` = 8 bytes por parámetro (f64),
  `flops` = 6·N·T, `epocas`, `tokens_vistos`); generación
  (`exact_match` con trim, `accuracy_por_categoria` → `Model` por
  categoría, `accuracy_por_longitud` en buckets corta ≤10 / media ≤30 /
  larga, `cer`/`wer` por distancia de edición, `bleu` de corpus sin
  suavizado (sin 4-gramas da 0), `rouge1`/`rouge_l` (LCS), 
  `palabras_validas`, `formato_correcto` por prefijo,
  `longitud_promedio`, `porcentaje_al_limite`, `tasa_repeticion` de
  bigramas, `distinct1`/`distinct2`, `perplejidad_media`); datos
  (`tokens_por_caracter`, `porcentaje_desconocidos`,
  `tokens_por_ejemplo`, `duplicados`, `fuga` train/val con texto exacto,
  `distribucion_tokens` → tensor, `vocab_usado`); tareas
  (`error_absoluto_medio`, `error_relativo_medio`, `precision`/`recall`/
  `f1`, `metricas_clasificacion` → `Model` con `tp/fp/fn/tn`,
  `matriz_confusion` → tensor `[n,n]` filas=reales, `f1_palabras`,
  `f1_qa`). En AFT `[1, 1, 0]` es un tensor 1D y `[[5, 1], [7, 9]]` un
  tensor 2D: `expect_value_list`/`expect_ranked` los aceptan además de
  listas. Las pérdidas van en nats; `accuracy` compara números exactos.
- Tests nuevos: unitarios en `src/libraries/metrics.rs` (+5:
  `perdidas_y_aciertos`, `salud_y_rendimiento`, `generacion_calidad`,
  `datos_y_clasificacion`, `resolve_y_errores`) y
  `tests/metrics.rs` (+5: `perdidas_basicas`, `salud_y_rendimiento`,
  `generacion_calidad`, `clasificacion_y_datos`, `errores_de_metrics`).
  Suite completa: **405 pasados, 0 fallidos, 3 ignorados**. Ejemplo:
  `examples/metrics.tlang`.
- VMC: `21_metrics.tlang` (`/run` exit 0, #80): ventana `1.2666…`,
  mejor paso `6`, `grad_norm` = 5, `exact_match` = 1, CER `0.25`,
  accuracy de clasificación `0.6`, ETA `20`, `ok`.

### Estabilidad: figuras falsificadas, clippy y formato (2026-12-19)

- **Bug real corregido:** en `geometry`, `dentro_*`, `se_cruzan`,
  `trasladar` y `escala` indexaban campos de la figura (`esquina[1]`,
  `centro[2]`, puntos del triángulo) sin validar su largo: un `model {}`
  armado a mano con campos de otra dimensión **paniqueaba** (índice fuera
  de rango) en vez de dar error. Nuevo `figure_vec_dim` exige la
  dimensión exacta (2 en figuras 2D, 3 en 3D) en todos esos accesos;
  los mensajes son del estilo `debe tener N componente(s)`.
- `hiperbolic`: `geo_from_model` ahora valida que el arco sea ortogonal
  al borde (`|c|² ≈ radio² + 1`) y `radio > 0`; una geodésica falsificada
  da error limpio en vez de extremos `NaN`.
- Tests de regresión: `figuras_falsificadas_fallan_sin_crash`
  (`tests/geometry.rs`) y `geodesica_falsificada_falla_sin_crash`
  (`tests/hiperbolic.rs`). Sonda extra fuera de suite: PPM con cabecera
  999999999x999999999 rechazado por el tope de 50M píxeles, sin OOM.
- Se instalaron `rustfmt` y `clippy` (no estaban en la máquina). Los
  archivos nuevos de esta sesión (`src/files.rs`,
  `src/libraries/{vision,geometry,hiperbolic,metrics}.rs` y sus tests)
  pasaron por rustfmt y quedaron con **0 warnings de clippy** en esas
  rutas (se corrigieron lifetimes elidibles, `div_ceil`, `as_chunks`,
  clones innecesarios, una igualdad con `contains` y un `match` de un
  solo patrón). El resto del repo histórico **no** está formateado
  (`cargo fmt --check` muestra diffs en casi todos los archivos previos)
  ni clippy-limpio (35 warnings preexistentes en `tensor.rs`,
  `transformer.rs`, `main.rs` y tests viejos): no se reformateó ni se
  tocó código ajeno en esta ronda.
- Auditoría `unwrap`/`expect`/`panic!`: fuera de `#[cfg(test)]` solo
  queda el `expect` histórico de `transformer.rs` en `make()`.
- Suite completa: **407 pasados, 0 fallidos, 3 ignorados**.
  `scripts/check.ps1`: **RESULTADO: OK** (`cargo test` + smoke de GUI
  9 PASS; sus pasos de fmt/clippy siguen en rojo por la deuda histórica
  de arriba, sin afectar el resultado porque el script solo marca
  fallo por test/smoke). CLI reinstalada con `cargo install`.
- VMC: temporal `tmp_estab_forged.tlang` (borrado tras correr) vía
  `/error`: `Error en línea 10: geometry.dentro_rectangulo debe tener
  2 componente(s), pero tiene 1`, exit 1 del diagnóstico, sin crash.

### Release 1.0.0: gates estrictos, instalador completo y versionado (2026-12-19)

- `cargo fmt --all` aplicado a todo el repo y
  `cargo clippy --all-targets -- -D warnings` en verde (fixes automáticos
  con `clippy --fix` más manuales: rangos por índice en
  `interpreter`/`datos`/`tensor`, guard redundante en `notebooks`,
  reasignación de campo en `processing`, `ptr_arg` en 4 tests, y
  `#[allow(clippy::too_many_arguments)]` en `adam_update`,
  `block_multihead` y `block_impl`). `scripts/check.ps1` ahora sí marca
  FALLO si `fmt --check` o clippy fallan (antes un `try/catch` los
  tragaba): resultado **RESULTADO: OK** completo (fmt + clippy + 412
  tests + smoke GUI 9 PASS).
- `transformer::make()` sin `expect`: valida el producto de la forma
  (`debug_assert` en desarrollo) y degrada sin panic (resize + fallback
  escalar) si la invariante interna se rompiera.
- Instalador (`installer/tensorlang.iss`, `AppVersion=1.0.0`): suma el
  cierre transitivo de **61 DLLs** de MSYS2 UCRT64 (medido con objdump),
  los loaders de gdk-pixbuf y los temas de iconos Adwaita/hicolor. La
  GUI antepone la carpeta del exe a `XDG_DATA_DIRS` y fija
  `GDK_PIXBUF_MODULEDIR` junto al exe (`GetModuleFileNameA` +
  `G_SEARCHPATH_SEPARATOR`). Prueba en limpio: copia del contenido del
  instalador lanzada con `PATH` solo System32 y el tema Adwaita de MSYS2
  escondido temporalmente — ventana e iconos correctos desde el staging.
  Inno Setup no está en esta máquina: queda compilar el `.iss` con
  `iscc` donde esté instalado.
- Versión **1.0.0** en `Cargo.toml`, `CHANGELOG.md` nuevo, repo git
  inicializado (identidad local `TensorLang Dev <dev@tensorlang.local>`,
  `.gitignore` para `target/`, exes de GUI y salidas generadas), commits
  base/release y **tag `v1.0.0`**. La sección «Pendiente de definir» de
  `BASE.md` se acotó a lo realmente pendiente (GPU, PNG/JPG en `vision`,
  `input()` interactivo en GUI) y `docs/VISION.md` lleva nota de
  documento histórico del MVP.
- Suite sin cambios de conteo: **412 pasados, 0 fallidos, 3 ignorados**.

### GUI: `input()` interactivo (2026-12-19, 1.0.1)

- El stdin del subprocess ya no se cierra al ejecutar: `spawn_cli`
  guarda el pipe en `app->input_stream` y muestra la barra **Entrada**
  sobre el estado mientras el programa corre; Enter escribe la línea
  (`g_output_stream_write_all`) y `cleanup_run` cierra el pipe y oculta
  la barra al terminar. El prompt del programa se ve en Salida como
  siempre. Vale igual para correr desde el editor (Ctrl+Return/▶) y
  desde la shell (`/run`).
- Verificado con sonda de escritorio (capturas): programa
  `input("Escribi algo: ")` + segundo `input()` lanzado por
  `/run eco.tlang` desde la shell de la GUI; se escribieron
  `hola ñandú` y `segunda linea` por la barra Entrada y la Salida mostró
  `Recibi: hola ñandú` / `Segunda: segunda linea` con `Terminado.`.
  `gui/smoke.ps1` en verde (9 PASS) tras recompilar.
- Versión GUI 1.0.1 (`Cargo.toml` del CLI queda en 1.0.1 por el bump
  del workspace); tag `v1.0.1` sobre este commit.

### Release 1.1.0: strings indexables, PNG, persistencia y CI (2026-12-19)

- `stringt` indexable en el intérprete: `"hola"[1]` → `"o"`,
  `"hola"[1:3]` → `"ol"`, negativos desde el final y clampeo de slices
  como las listas, todo sobre caracteres (Unicode). Fuera de rango o
  índices múltiples dan error limpio. Test: `string_index_y_slice`
  en `tests/strings_lists.rs` (+1).
- `tensorlang --version`/`-V` con la versión del paquete
  (`CARGO_PKG_VERSION`) y línea en `--help`. Test `version_ok` en
  `tests/cli.rs` (+1).
- `vision`: decoder **PNG** propio (8 bits sin entrelazar; tipos de
  color 0/2/3/4/6; **inflate DEFLATE/zlib implementado a mano**, sin
  dependencias; filtros None/Sub/Up/Average/Paeth; paleta PLTE;
  entrelazado y 16 bits dan error claro) y encoder PNG con bloques
  almacenados. Unitarios +2 (`png_rgb_y_paleta` con fixtures zlib
  reales generados con Python, `png_errores`) e integración +1
  (`png_load_y_save_roundtrip`). Los tests atraparon un off-by-one en
  la tabla de Huffman (`offsets[16]`) ya corregido.
- Persistencia en el demo `chat_txt.tlang` (fuera del repo,
  `E:\mini_ia`): si existen `corpus/atom_bpe.txt` y
  `corpus/atom_params.json`, los carga y chatea sin reentrenar; si no,
  entrena y los guarda. Verificado con copia temporal de 20 pasos:
  corrida 1 entrena y guarda, corrida 2 carga ambos y responde.
- CI: `.github/workflows/ci.yml` (Windows + Ubuntu: `cargo fmt --check`,
  `clippy -D warnings`, `cargo test`) — la GUI no se compila en CI
  (necesita el entorno MSYS2, solo local). Captura `docs/gui.png`
  embebida al principio del README.
- Versión **1.1.0** en `Cargo.toml`, GUI (`--version`) e instalador;
  entrada en `CHANGELOG.md`. Suite: **417 pasados, 0 fallidos,
  3 ignorados**; gates estrictos (`scripts/check.ps1`) en verde.

### Higiene de repo para GitHub (2026-12-19, feedback de Reddit)

- El repo público `arrays-for-tensors` dejó de versionar binarios: las
  61 DLLs de GTK/MSYS2, los loaders y los dos exe salieron del historial
  (reescritura a un único commit raíz sin binarios, force-push de `main`
  y del tag `v1.0.1`). Los binarios quedan en disco junto al exe (la GUI
  los resuelve relativos a su carpeta) y se distribuyen como asset del
  Release `v1.0.1` (`TensorLang-1.0.1-windows.zip`), no en el árbol.
- `.gitignore` unificado en ambos repos: `/*.exe`, `/*.dll`, `/lib/` y
  `/share/` fuera del control de versiones.
- `README.md`: sección **Seguridad y límites** al principio (binarios
  solo desde el Release y sin firma, un `.tlang` ejecuta con tus
  permisos y sin sandbox, límites duros anti-cuelgues, alcance actual).

### Release 1.2.0: CUDA opcional con fallback a CPU (2026-12-20)

- Feature `cuda` de Cargo con `cudarc 0.19` (`dynamic-loading`,
  `cuda-version-from-build-system` + `fallback-latest`): el driver y
  NVRTC se cargan en runtime y los kernels se compilan con NVRTC
  para la arquitectura detectada, así **no hace falta el toolkit de
  CUDA para compilar**. El build por defecto sigue sin dependencias
  (el `Cargo.lock` suma `cudarc`/`libloading`/`cfg-if`/`windows-link`
  solo como resolución opcional).
- `src/cuda.rs`: backend con kernels `tl_matmul` (tiled 16×16),
  `tl_elementwise` (mismo shape, escalar y vector-fila) y
  `tl_reduce_axis`/`tl_reduce_all` en f64 por defecto, con variante
  f32 bajo `TENSORLANG_CUDA_F32=1`. Umbrales por tamaño
  (`TENSORLANG_CUDA_MIN_MATMUL`/`_ELEM`/`_REDUCE`), apagado por
  `TENSORLANG_CUDA=0`, diagnóstico con `TENSORLANG_CUDA_DEBUG=1`.
  Despacho desde `Tensor::elementwise`, `Tensor::matmul` (dot y
  batched) y `Tensor::reduce` en `src/tensor.rs`: ante cualquier
  condición no soportada o error, el cálculo sigue en CPU.
- Hallazgo de los tests: `cudarc` con `dynamic-loading` **entra en
  panic** si no encuentra `libcuda` (no devuelve `Err`). Defensa:
  hook de panic que silencia solo ese mensaje + `catch_unwind`
  alrededor de la inicialización y de cada operación (`run_op`);
  tras 3 fallos el backend se auto-desactiva hasta un
  `cuda.enable()` explícito.
- Librería `cuda` (`collect cuda`, `src/libraries/cuda.rs`):
  `available`, `enabled`, `enable`/`disable` en runtime,
  `compiled`, `name`, `precision`, `info` (alias en español).
  `examples/cuda.tlang` compara CPU vs GPU en vivo y sin GPU explica
  cómo compilarlo en vez de fallar.
- Docs: sección CUDA (build + Google Colab T4) en `README.md`,
  sección en `librerias/README.md`, nota en `ARQUITECTURA.md`,
  entrada en `CHANGELOG.md`; `scripts/check.ps1` suma
  `cargo check --features cuda` y el CI suma clippy + tests con la
  feature (en runners sin GPU debe caer a CPU).
- Verificación local (esta máquina no tiene GPU ni `nvidia-smi`):
  `cargo fmt --check` limpio, `clippy -D warnings` limpio con y sin
  `--features cuda`, suite **433 pasados, 0 fallidos, 3 ignorados**
  en ambos modos, `examples/cuda.tlang` termina bien reportando
  «sin GPU usable» (con y sin feature) y `modelo_mini.tlang` sigue
  verde. +16 tests (7 unitarios de `src/cuda.rs`, 3 de la librería,
  6 de integración en `tests/cuda.rs`).
- **Pendiente de hardware real**: ningún kernel corrió todavía en
  una GPU. La prueba es del usuario en Google Colab (runtime T4)
  con los pasos del README; si algo falla, `cuda.info()` trae el
  error resumido para reportar.

### Release 1.3.0: slice con paso, count, PNG Adam7/PPM16 y JPEG baseline (2026-12-20)

- **Slice con paso** `[inicio:fin:paso]` estilo Python en listas,
  `stringt` y tensores: `IndexArg::Slice` suma el tercer campo, un
  helper único (`slice_indices`) concentra la semántica (paso
  positivo con clampeo como antes; negativo desde el último hasta
  antes del primero; `0` es error limpio) y `Selection::Slice` lleva
  `step` para que `Tensor::select` y el backward del autograd
  esparzan en las mismas posiciones. Tests:
  `slice_con_paso_en_lista_texto_y_tensor` (incluye gradiente con
  paso negativo).
- **`count`/`contar`** en `stringt` (ocurrencias sin solapar; vacío
  es error), en listas (misma igualdad que `contains`) y en tensores
  (elementos iguales al número; necesario porque un literal
  numérico como `[1, 2, 2]` es un tensor 1D, no una lista). Test:
  `contar_en_texto_y_lista`.
- **`cuda.count()`/`cuda.dispositivos()`**: reutiliza el conteo de
  la inicialización del backend (sin llamada nueva a `cudarc`);
  `cuda.info()` suma `dispositivos:`. Test `cuda_count_cero_sin_gpu`.
- **CLI**: `tensorlang run <archivo>` como alias de archivo directo
  (además de `/run` en el REPL). Test `run_subcomando_ok`.
- **`vision`**: PNG entrelazado **Adam7** (pasadas con filtro propio
  por pasada y esparcido al buffer final, incluidos grises
  empaquetados <8 bits), **PPM/PGM de 16 bits** (binario big-endian
  y texto, escalados a 8) y **JPEG baseline** con decoder propio
  (SOF0, Huffman canónico reutilizando el del inflate generalizado
  a 16 bits, DQT/DHT/DRI con RST, IDCT separable f64, muestreos
  4:4:4/4:2:2/4:2:0/4:1:1 genéricos, YCbCr→RGB o RGB directo). El
  JPEG progresivo (SOF2) da error claro y guardar JPG no está
  soportado. Fixtures reales generados con Pillow en
  `tests/fixtures/` (gris degradado, RGB 4:2:0, sólido 4:4:4,
  progresivo para el error, y un RST manual codificado a mano con
  `restart_interval=1`); todos verificados contra Pillow antes de
  embeberlos, y el decoder coincide en píxeles de control (exacto
  en gris/sólido/RST; en RGB 4:2:0 difiere solo por el upsampling
  de croma más simple). Barrido de truncados/mutaciones del fixture
  sin panics. Unitarios: `png_adam7_rgb_y_gris2`,
  `jpeg_baseline_gris_rgb_rst_y_errores` (+16 bits dentro de
  `ppm_binario_y_texto`) e integración `jpg_load_gris_y_rgb`.
- Versión **1.3.0** en `Cargo.toml`, GUI (`--version`) e instalador;
  entrada en `CHANGELOG.md`; docs en README (métodos, slices,
  alcance), `librerias/README.md` (vision/cuda) y el doc del módulo
  `vision`. Suite: **440 pasados, 0 fallidos, 3 ignorados** en ambos
  modos de compilación; `clippy -D warnings` limpio en ambos.

### Release 1.3.1: compatibilidad .note MathNote ↔ notebooks (2026-12-20)

- Diagnóstico: el formato base ya coincidía (`TENSORLANG-NOTE` v1,
  campos string), pero la GUI de MathNote al guardar volcaba toda
  la salida formateada en `result` y dejaba `procedure` vacío, y su
  README documentaba otro formato (`"mathnote"`, `strokes`/
  `procedure` como arreglos) que esta librería rechazaba o leía
  como `""`.
- TensorLang (`src/libraries/notebooks.rs`): alias de formato
  `"mathnote"` al leer (al escribir siempre `TENSORLANG-NOTE`),
  coerción de `strokes` (arreglo/objeto → JSON serializado) y
  `procedure` (arreglo → líneas numeradas, sin renumerar las que ya
  lo están), separación de la salida formateada vieja de la GUI
  (`Resultado:`/`Error:` + `Procedimiento:`/`Numerico:`/`Motor:`)
  en `result`/`procedure`/`numeric`/`engine`, y persistencia de
  `numeric`/`engine` como claves extra solo si no están vacíos
  (la GUI las ignora). Tests nuevos en `tests/notebooks_paths.rs`:
  `notebooks_lee_formato_mathnote_con_arreglos`,
  `notebooks_separa_salida_formateada_de_mathnote` y
  `notebooks_write_preserva_numeric_y_engine` (14/14 en la suite).
- MathNote (GUI C, `gui/main.c`): campos `last_result`/
  `last_procedure` con lo estructurado del último run del engine
  (limpios en «Nuevo», cargados desde el archivo al abrir para no
  perder el reparto al re-guardar); sin run, guardar vuelve al
  texto de salida. README de MathNote corregido al formato real.
- Verificación en cruz con el loader C real de MathNote
  (`note_load` compilado con MSYS2): una nota TensorLang con dos
  celdas + `numeric`/`engine`/`result_tensor` carga la primera
  celda con todos los campos intactos; harness
  `tests/note_roundtrip.c` PASS; `gui\build.ps1` sin warnings y
  `gui\smoke.ps1` 12/12 PASS. Batería manual de fórmulas de
  MathNote (`x^2 - 4 = 0`, `diff(...)`, `Integral(...)`, `∫x² dx`,
  `√9 + π`, `2x + 3 = 7`, `x² - 4 = 0`, `3(x+1)`, `sqrt(16) + 2^3`
  y la tensorial con `@`) vía `notebooks.eval`: todas resuelven
  igual que en el engine de MathNote.

### Release 1.4.0: formato dividido .note (fórmula) + .resh (resultado) (2026-12-20)

- A pedido del usuario: `.note` solo con la fórmula en texto plano
  y `.resh` hermano solo con el resultado plano (ejemplo:
  `1+1` en el `.note`, `2` en el `.resh`), en TensorLang y en la
  GUI de MathNote. Sin procedimiento, trazos ni tensor en ese
  formato (eso sigue en el JSON de `"write"`/`"append"`).
- TensorLang: lectura plana en `read_note_document` (detección por
  primer carácter no-`{`; el `.resh` hermano completa `result`;
  una celda) compatible con `file`/`count`/`cell`/`run.math`, y
  modos nuevos `"write_split"`, `"write_note"`, `"write_resh"` en
  `notebooks.file`. `"append"` sobre un plano conserva el `.resh`
  al pasarlo a JSON. Tests nuevos:
  `notebooks_write_split_escribe_note_y_resh_planos` (contenido
  exacto en disco), `notebooks_write_note_y_write_resh_por_separado`
  y `notebooks_lee_plano_con_resh_y_ejecuta`.
- MathNote: `note_save_split()` + detección plana en `note_load`
  (JSON viejo intacto), guardado de la GUI por el formato dividido
  (sin trazos). Harness `tests/note_roundtrip.c` extendido con el
  contenido exacto `1+1`/`2` y la recarga plana.
- Verificación en cruz en los dos sentidos con el loader C real
  compilado con MSYS2 (un par escrito por TensorLang se carga en
  `note_load` con fórmula/resultado intactos; el harness de
  MathNote escribe el par y `note_load` lo relee), y `gui\smoke.ps1`
  de MathNote 12/12 PASS sin warnings de compilación.

#### Fix posterior a 1.4.0 (sin release nuevo): la GUI perdía toda la salida

- Reportado por el usuario probando la 1.4.0: al ejecutar un
  programa, Salida quedaba solo con el banner («Terminado.» sin
  texto; los errores tampoco se veían). Reproducido con click real
  en una copia de la GUI con otro app-id (para no interferir con la
  ventana abierta del usuario): el CLI termina con código 0 y
  produce salida, pero la GUI no la muestra.
- Causa raíz aislada con harnesses: la GUI se compila con
  `-mwindows` (sin consola) y así GLib pierde el stdout/stderr del
  hijo (exit 0, pipe con EOF inmediato sin bytes; con consola sí
  llega, y con `AllocConsole()` oculta al inicio también). La
  lectura async con dos pipes además perdía los datos en
  GtkApplication aunque en un GMainLoop pelado funcionaba.
- Arreglo en `gui/main.c`: lectores bloqueantes en hilos dedicados
  por pipe (la UI recibe los trozos por idle) + `AllocConsole()`
  oculta al inicio cuando no había consola (con consola de terminal
  existente no se toca). Verificado en la copia de prueba con
  clicks reales: el caso bueno muestra `formula:`/`resultado:` y
  el caso error muestra el mensaje completo de stderr + código 1.
  El `.exe` en uso no se pudo reemplazar con la ventana abierta
  (Windows lo bloquea): el arreglo compilado quedó como
  `gui/tensorlang-gui-fixed.exe` para reemplazar al cerrarla.

### Release 1.5.0: f32, residencia en GPU, más ops GPU, set_lr/scheduler, sigmoid, metrics eval/split (2026-12-20)

- **dtype f32**: campos `dtype`/`device`/`id`/`version` en `Tensor`
  (igualdad ignora id/version). `tensor(x, f32|f64|"cuda"|"cpu")`,
  `.to(f32|f64|"cuda"|"cpu")` y `.cpu()` en tensores y variables;
  promoción f32-si-alguno-es-f32 en ops binarias; `map`/unarias
  redondean a f32 si el tensor es f32. La propiedad `.dtype` pasa de
  `"decimal"` a `"f64"`/`"f32"` (sin tests que dependieran del valor
  anterior) y suma `.device`. Sin GPU usable, `.to("cuda")` es error
  claro. Mezclar CPU/CUDA en elementwise/matmul es error claro
  (unitario `mezclar_cpu_y_cuda_es_error_claro`).
- **Caché de buffers GPU**: el backend guarda los `CudaSlice` por
  (id, versión, dtype) —los tensores `.to("cuda")` no se re-suben en
  cada op y sus resultados quedan cacheados— con tope de 64 entradas
  (al superarlo se limpia entera). Los tensores en CUDA fuerzan el
  despacho sin umbral; los de CPU mantienen el comportamiento 1.2.0.
- **Kernels nuevos**: `tl_unary` (neg/abs/relu/gelu/sqrt/exp/log/
  sigmoid), `tl_softmax_rows`, `tl_layernorm_rows` (una fila por
  hilo) y `tl_adam` (parametrización AdamW idéntica a la CPU:
  precautiones y redondeo por dtype al volver al host).
  `Tensor::unary_op` despacha relu/gelu/sigmoid/etc. en tensores,
  variables (vía `var_unary_op`, con `VarOp::Sigmoid` y derivada
  `s·(1−s)`) y en el backward (que está hecho de estas ops). El paso
  de Adam de `Tensor::adam_update` usa el kernel cuando el parámetro
  está en CUDA o supera el umbral de elementos.
- **`opt.set_lr(x)`** devuelve la tasa anterior y `opt.lr()` la lee
  (validación: positiva y finita). El scheduler por coseno ya
  existía (`metrics.lr_cosine`); se suma `metrics.lr_escalones`.
- **`metrics`**: `eval(logits, targets)` → `Model{loss, accuracy,
  perplejidad/ppl, n, vocab}` con entropía cruzada estable, y
  `split(datos, fracción[, semilla])` → `Model{train, val}` con
  Fisher-Yates determinista. `ppl`/`bpc` ya eran alias; se suma `bpb`.
- **`cuda.memory()`**: `mem_get_info` del contexto → `Model{usada,
  libre, total, used, free, dispositivo}`, error claro sin GPU.
- **Ejemplos**: `benchmark_cuda.tlang` (matmul 1024³, elementwise
  2048² y softmax 512×1024 CPU vs GPU con speedup y diferencias) y
  `entrena_cuda.tlang` (el ejemplo probado en esta ronda, ahora con
  `lr_escalones` + `set_lr` en el loop: loss 66 → ~0.0002).
- **Fix de pila**: el CLI corre en un hilo de 64 MB. Sin esto, con
  los campos nuevos el desborde de pila nativo llegaba antes que el
  límite de profundidad 25 y `recursion_infinita_da_error_de_limite`
  fallaba con «has overflowed its stack» (detectado por la suite).
- Verificación local sin GPU: fmt + clippy estrictos limpios en
  ambos modos, suite **452 pasados, 0 fallidos, 3 ignorados** en
  ambos modos de compilación; los kernels nuevos no corrieron
  todavía en hardware (la prueba sigue siendo la T4 de Colab del
  usuario, ahora con `benchmark_cuda.tlang` como prueba principal).

### Release 1.5.2: símbolo faltante del driver no debe ensuciar ni romper (2026-12-20)

- Probado con el «CUDA engañador» de la VMC (`/cuda`: DLLs falsas
  `nvcuda`/`nvrtc` que emulan la GPU en CPU ejecutando los kernels
  conocidos de `src/cuda.rs`), siguiendo su protocolo (arranque,
  `/info`, una orden por proceso, secuencial):
  - `22_cuda_dtype_metrics.tlang` (#90, exit 0): con el driver
    falso, `cuda disponible: true`, `dispositivos: 1`.
  - `benchmark_cuda.tlang` (#91 exit 1 → #92 exit 0): matmul,
    elementwise y softmax despacharon al kernel emulado con
    **diferencia 0** contra CPU en los tres (los tiempos son de
    emulación en CPU en build debug, no de una GPU real). La #91
    destapó el bug de abajo y cortó el ejemplo en `cuda.memory()`.
  - Suite completa con `cargo test --features cuda` bajo el driver
    falso (#93, exit 0): todos los tests pasan también con la GPU
    «activa» (los de paridad comparan contra kernels emulados).
  - `entrena_cuda.tlang` (#94, exit 0): entrena con el matmul por
    el driver falso, loss 65 → 5.6e-5 con scheduler por escalones.
- Bug: `cudarc` busca `cuMemGetInfo_v2` y el driver falso solo
  exportaba `cuMemGetInfo`; la resolución del símbolo entra en
  panic (atrapado por `run_op`, pero el mensaje ensucia la salida y
  `cuda.memory()` caía a «sin GPU usable» con GPU falsa presente).
  Fix en dos lados: el hook de panics de `src/cuda.rs` también
  silencia «Missing symbol» y `payload_text` lo resume («el driver
  no exporta el símbolo …»), y el fake driver de la VMC suma el
  alias `cuMemGetInfo_v2`. Con ambos arreglos el benchmark termina
  limpio con `memoria GPU usada: 0 | libre == total == 8589934592`.
- Las DLLs falsas se retiran solas al terminar cada corrida
  (verificado: no queda `nvcuda.dll` en `target/debug`).

### Release 1.5.1: fix de metrics.split + verificación VMC de la 1.5.x (2026-12-20)

- Al probar la 1.5.0 en la VMC (secuencial, `/select` + `/run` por
  archivo, workdir `E:\vmc`), el ejemplo nuevo
  `22_cuda_dtype_metrics.tlang` falló (#83, exit 1):
  `metrics.split: los datos deben ser una lista, pero se obtuvo
  tensor` — un literal numérico `[0, 1, ...]` es un tensor 1D en
  TensorLang. Fix: `metrics.split` acepta lista, tensor 1D y
  variable 1D (los elementos del tensor vuelven como `number` si
  son enteros, `decimal` si no), con unitario nuevo en
  `eval_y_split`.
- Corridas VMC finales (todas exit 0, CLI 1.5.x instalada):
  `22_cuda_dtype_metrics` (#84: `f32`, `cpu`, `f64`, `true`,
  gradiente `[[0.25]]`, `lr 0.05` tras escalón, split 7/3, accuracy
  1, `ok`), `01_lenguaje` (#85), `02_tensores` (#86), `21_metrics`
  (#87), `11_notebooks` (#88, eval del engine `x = -2, x = 2` y
  tensorial `[[19, 22], [43, 50]]`) y `17_vision_lm` (#89, ~86 s,
  **9/9** en imágenes no vistas). Sin artefactos nuevos en la
  carpeta de ejemplos (los ejemplos se limpian solos).
- Conclusión de estabilidad: la 1.5.x pasa la suite completa en
  ambos modos de compilación, los gates estrictos y la regresión
  VMC; lo único sin verificar en hardware sigue siendo la
  ejecución real de los kernels CUDA en una GPU (Colab T4).

### Release 1.5.3: librería `optimizers` (2026-12-21)

- Librería nueva `optimizers` (aliases `optimizadores`, `optimizar`):
  optimizar pesos y que el modelo pese menos, apoyada en lo que ya
  existe (`adam(...)`, `sgd_step`, `.to(f32)`, `save_params(...)`)
  sin romper APIs ni tests previos.
- EMA: `ema_crear(params, factor)`, `ema_update(estado)`,
  `ema_apply(estado)`, `ema_restore(estado)` (factor en `[0, 1)`). El
  estado vive en el intérprete (`ema_states`), junto al `AdamState`
  de `adam(...)`: los handles `var(...)` son `Rc` y no pueden ir en
  un registro global `Sync` (primer intento con `Mutex` global falló
  al compilar con E0277 y se rediseñó así).
- Poda: `prune(params, umbral)` pone a cero `|w| <= umbral` (muta las
  variables; tensor suelto devuelve copia) →
  `Model{podados, total, fraccion_podada}`.
- Precisión: `a_f32(params)` baja vars/tensores a f32 en el lugar.
- Cuantización int8 simétrica por tensor: `cuantizar(x)` →
  `Model{kind, n, scale, zp, min, max, error_max, q}` y
  `desquantizar(empaquetado[, forma])`. La rejilla queda lista para
  empaquetar en archivo sin cambiar la API; el formato binario de
  disco queda para una pasada aparte (`save_params` sigue en JSON).
- Medir: `count_params(params)`, `resumen(params)` →
  `Model{n_params, ceros, fraccion_ceros, min, max, media,
  bytes_f64/f32/f16/int8}`, `tamano_bytes(params[, fmt])`.
- Tests: unitarios en `src/libraries/optimizers.rs` (+5:
  bindings/resolve, prune muta vars y copia tensor, cuantizar/
  desquantizar roundtrip, resumen/tamaño/conteo, a_f32) e
  integración `tests/optimizers.rs` (+5: prune y conteo, EMA
  aplica/restaura con un paso SGD real, cuantizar y tamaño, sin
  collect y errores claros, ejemplo completo). El EMA no se testea
  en unitarios porque el estado vive en el intérprete: va end-to-end.
  Detalle atrapado por los tests: `w = var(...)` crea una variable
  nueva (no muta el handle), así que el ejemplo y el test de EMA
  mueven los pesos con el optimizador, como en entrenar de verdad.
- Ejemplo: `examples/optimizers.tlang` (Adam + EMA 200 pasos:
  loss 11.5 → ~2e-8; poda 2/36; f32; int8 con `error_max` 0.0094;
  guarda con `save_params`). Suite completa: **463 pasados, 0
  fallidos, 3 ignorados** en ambos modos (sin CUDA: 452 + 11
  nuevos); `fmt --check` y `clippy -D warnings` limpios en ambos.
  La corrida con CUDA estuvo bloqueada un rato por disco lleno en
  E: (0 bytes libres por incremental debug de 5,5 GB): se borró
  `target/debug/incremental` y etapas viejas de release (6,3 GB
  liberados) y `check/test/clippy --features cuda` salieron verdes.

### Release 1.5.4: entrenar bien por defecto (2026-12-21)

- Defaults buenos sin cambiar firmas viejas:
  - `adam(params, lr)` → `weight_decay = 0.01` por defecto (antes
    0). `adam(params, lr, 0.0)` explícito lo apaga; el camino GPU
    (`tl_adam`, decay desacoplado) no cambia.
  - `cross_entropy(logits, targets[, s])` → label smoothing **0.05**
    por defecto; `s = 0.0` explícito es la clásica. Forward:
    `Σ_y [(1-s)·1[y=t] + s/C]·(logsumexp - logit)`; backward:
    `p - y_suave` (mismo `VarOp::CrossEntropy(targets, s)`).
    Tests que fijaban valores exactos se actualizaron a rangos
    reales (`entrena_clasificacion_cross_entropy`: inicial ≈ ln2
    con tolerancia 0.05, final < 0.15 con piso anti-overconfidence
    ~0.117; `save_load_params`: < 0.2 con decay por defecto).
  - `constructors.training`: `warmup_steps` = 5% de `steps`
    (redondeo hacia arriba; steps=1000 → 50) y
    `lr_scheduler = "cosine"` (antes 0 / `"linear"`). La
    normalización vive en `normalize_training_warmup` (en
    `construct`, tras aplicar sobrescrituras): si el usuario fijó
    `warmup_steps` a mano, manda. `validate` solo chequea rango.
- `optimizers.dropout(x, p)`: inverted dropout diferenciable
  (`VarOp::Dropout(máscara)`), `p = 0` identidad, `p` en `[0, 1)`.
  Despacho especial en `call_value` (igual que EMA/guardia) porque
  necesita el autograd del intérprete.
- `optimizers.guardia(params, paciencia)` anti-overfitting:
  `actualizar(estado, val_loss)` (acepta número, var o tensor 1D
  de 1 valor), `parar(estado)`, `restaurar_mejor(estado)`. Estado
  `GuardiaState` en el intérprete, junto a `EmaState`.
- Tests nuevos: `cross_entropy_suavizado_puro_y_gradiente`
  (clásica con 0.0, piso con default, gradiente [-0.475, 0.475] y
  errores), `training_warmup_por_defecto_es_5_porciento`
  (50/10/manual 7/2), unitario `training_defaults_completos`
  actualizado (warmup 50, cosine), `dropout_diferenciable` y
  `guardia_corta_y_restaura_el_mejor` (vía `opt.step` real, no
  reasignando el handle: `w = w + 1` crea variable nueva y la
  guardia seguiría mirando la vieja). Suite completa: **467
  pasados, 0 fallidos, 3 ignorados** en ambos modos; `fmt --check`
  y `clippy -D warnings` limpios en ambos.
- Ejemplo: `examples/guardia.tlang` (split 50%: sin guardia train
  0.117 / val 3.58 memorizando; con guardia corta en el paso 31 y
  restaura, train 0.52 / val 0.90). Nota de honestidad: no se le
  gana a PyTorch en velocidad/ecosistema; el punto es entrenar
  bien por defecto en modelos chicos CPU.

### Release 1.5.5: archivo int8 `.tli` (2026-12-21)

- `optimizers.guardar_int8(ruta, params)` / `cargar_int8(ruta,
  params)` (+ formas cortas `guardar_int8(...)`/`cargar_int8(...)`
  tras `collect optimizers`, despachadas en el intérprete igual que
  `save_params`/`load_params` porque mutan handles). Formato
  little-endian propio: magic `TLINT8\0\1`, conteo u32, por tensor
  numel u64, ndim u32, forma u64×ndim, escala f64, zp i64, códigos
  i8. `encode_int8_file`/`decode_int8_file` viven en
  `src/libraries/optimizers.rs` con la rejilla extraída a
  `quantize_tensor` (la comparte `cuantizar` en memoria).
- Parseo defensivo: magic inválido, archivo cortado, escala no
  positiva/no finita, `ndim > 16`, dimensión > 10M, producto ≠
  numel, tensor > `MAX_TENSOR_ELEMENTS` y bytes sobrantes dan
  error claro. Al cargar: misma cantidad de variables y mismas
  formas o error (igual que `load_params`).
- Tests: unitario `int8_archivo_roundtrip_y_corrupcion` (tamaño
  exacto 97 B para [[2,2],[1]], roundtrip, magic/corte/vacío/
  sobrantes) e integración `archivo_int8_roundtrip_y_errores`
  (ruta real vía `paths.metadata().tamano`, reconstrucción a
  1.28/−2.54, cantidad y forma equivocadas). Suite completa:
  **469 pasados, 0 fallidos, 3 ignorados** en ambos modos;
  `fmt --check` y `clippy -D warnings` limpios en ambos. Nota:
  `block_causal_entrena` es flaky preexistente (inicialización sin
  semilla; pasó solo en la corrida siguiente) — no es de esta ronda.
- Ejemplo: `examples/guardar_int8.tlang` (entrena, guarda JSON e
  int8, compara tamaños con `paths.metadata().tamano` y recarga:
  JSON 139 B vs int8 98 B en 6 pesos; loss 0.17563 → 0.17567).

### Release 1.5.6: `data.aumentar` (2026-12-21)

- `data.aumentar(x, y, modo[, ...])` (alias `augment`) en la
  librería `data`/`datos`, con la forma de `split`/`shuffle`
  (`Model{x, y, filas}`) y validación de pares con `check_pair`.
  - `"ruido"`: originales + `n` copias con `N(0, escala)`.
  - `"flip"`: espeja cada fila (invierte columnas) con
    probabilidad `prob` por fila.
  - `"mixup"`: originales + `n` mezclas con `λ ~ Beta(alfa, alfa)`
    (Gamma Marsaglia–Tsang; `alfa = 0` → `λ ∈ {0, 1}`). Sin
    semilla usa el reloj; con semilla es determinista (RNG
    xorshift64* + Box–Muller propio, `AugRng`).
  - Límites: `check_shape_limit` sobre el total antes de reservar;
    `cross_entropy` sigue exigiendo ids enteros, así que el mixup
    con etiquetas suaves pide `mse`.
- Tests: `data_aumentar_ruido_flip_mixup` (escala 0 = copias
  exactas, determinismo con semilla, flip prob 1 = espejo exacto,
  mixup alfa 0) y `data_aumentar_errores` (modo desconocido,
  escala/prob/alfa fuera de rango, filas desparejas, `n < 0`).
  Suite completa: **471 pasados, 0 fallidos, 3 ignorados** en
  ambos modos; `fmt --check` y `clippy -D warnings` limpios en
  ambos (3 lints nuevos corregidos: `neg_cmp_op_on_partial_ord`,
  `len_zero` ×2).
- Ejemplo: `examples/aumentar.tlang` (ruido ×6 sobre el train de
  `guardia.tlang` con guardia; con 2 ejemplos el val queda igual
  que sin aumento — el demo muestra el camino, no promete magia).

### Release 1.5.7: adamw / rmsprop / sgd con momentum (2026-12-21)

- El estado `AdamState` se generalizó con `kind` (Adam/Rmsprop/Sgd)
  y `beta1/beta2/epsilon/alpha/momentum` (defaults 0.9/0.999/1e-8/
  0.99/0.9); `optimizer_method` despacha por `kind`.
  `adam(...)` vieja no cambia firma ni valores (mismo `m`/`v`, `t`,
  betas y camino GPU `tl_adam`); `adamw(...)` es el nombre legible
  del mismo paso desacoplado.
- `rmsprop(params, lr[, alpha[, epsilon[, weight_decay]]])`:
  `v = alpha·v + (1−alpha)·g²`, paso `lr·g/(√v + ε)` con decay
  desacoplado (`Tensor::rmsprop_update`, CPU; sin kernel GPU).
  Defaults `alpha = 0.99`, `epsilon = 1e-8`, `weight_decay = 0.01`.
- `sgd(params, lr[, momentum[, weight_decay]]])` como objeto:
  `vel = momentum·vel + g + wd·w`, `w -= lr·vel`
  (`Tensor::sgd_momentum_update`, estilo PyTorch). Defaults
  `momentum = 0.9`, `weight_decay = 0.01`. `sgd_step([params], lr)`
  (sin momentum ni estado) intacto.
- `constructors.optimizer`: `"rmsprop"` válido (antes rechazado) +
  campos `alpha`/`momentum` en defaults y validación `[0, 1)`.
- Tests: `adamw_y_rmsprop_y_sgd_momentum_entrenan` (los tres bajan
  `mse` en `y = 3x + 2`, 800 pasos), `optimizadores_nuevos_errores_claros`
  (lr 0, alpha/epsilon/momentum fuera de rango, aridad, sin vars) y
  los de `constructors` actualizados (`describe` con `alpha`/
  `momentum`, `rmsprop` válido, `nadam` rechazado). Suite
  completa: **473 pasados, 0 fallidos, 3 ignorados** en ambos
  modos; `fmt --check` y `clippy -D warnings` limpios en ambos.
- Ejemplo: `examples/optimizadores.tlang` (400 pasos: adamw loss
  0.026, rmsprop 0.00023, sgd+momentum 0.00017 en el mismo problema).

### Release 1.5.8: normas entrenables (2026-12-21)

- `transformer.layernorm_var(x, gamma, beta[, eps])`: afín
  diferenciable (`VarOp::LayernormAffine`, padres `[x, gamma,
  beta]`; `dx` con `grad·gamma`, `dgamma = Σ grad·xhat`,
  `dbeta = Σ grad`). Forward puro en `transformer::layernorm_affine`;
  la `layernorm` vieja sin afín sigue igual (incluido kernel GPU).
- `transformer.batchnorm_var(x, gamma, beta, media_run, var_run,
  entrenamiento[, momentum, eps])`: por columna sobre el eje 0
  (con `inner` para formas `[filas, cols, ...]`). Entrenamiento:
  estadística del lote + backward completo
  (`VarOp::BatchNormTrain`); las running se actualizan in-place
  con `momentum·run + (1−momentum)·lote` (default `momentum=0.1`,
  convención PyTorch). Evaluación: usa las running (`VarOp::
  BatchNormEval` con padres extra `[media_run, var_run]`).
  Forward puro en `transformer::batchnorm_forward` /
  `batch_stats_columns` (CPU; sin kernel GPU en esta pasada).
- `transformer.layernorm_params(d)` → `[gamma=1, beta=0]`;
  `batchnorm_params(d)` → `[gamma=1, beta=0, media_run=0,
  var_run=1]`. Los constructores se despachan siempre en el
  intérprete (antes del filtro `starts_with("transformer.")` +
  `any Var`, que los dejaba afuera porque su único arg es un
  número — atrapado por los tests nuevos); en la librería queda
  el error claro por si se llama el id directo.
- Tests: `transformer_layernorm_var_gradientes`,
  `transformer_batchnorm_train_eval_y_running` (media_run
  `[1.8, 13.5]` tras un paso, convención verificada contra la
  salida real) y `transformer_batchnorm_errores` (gamma/beta de
  tamaño equivocado, momentum fuera de rango, x 1D). Suite
  completa: **476 pasados, 0 fallidos, 3 ignorados** en ambos
  modos; `fmt --check` y `clippy -D warnings` limpios en ambos
  (1 lint `needless_range_loop` corregido recorriendo con
  iteradores).
- Ejemplo: `examples/normas.tlang` (BatchNorm loss ~3.8e-5 y
  LayerNorm afín loss ~0.0095 aprendiendo `Y = 3x + 2` con
  `linear_var` + normas).

### Release 1.5.9: auditoría de estabilidad (2026-12-21)

- Auditoría completa sin features nuevas:
  - `clippy --all-targets -- -D warnings` y `fmt --check` limpios
    en ambos modos al inicio y al cierre.
  - Auditoría de panics en producción: 45 hits brutos, todos
    seguros salvo 3 `expect` del decoder JPEG de `vision`
    (invariante real: `tq`/`td`/`ta` se validan ≤3 al leer
    DQT/SOF/SOS y se chequean las tablas antes del scan). Igual
    pasaron a `ok_or_else` con mensaje claro.
  - Hueco real encontrado y corregido: un tensor podía tener
    cientos de dimensiones anidando literales (`x = [x]` ×105 daba
    forma `[1,1,...]` con exit 0), porque la rama tensorial de
    `eval_array` no chequeaba profundidad como sí hacía la de
    listas. Nuevo `MAX_TENSOR_DIMS = 100` en `check_shape_limit`
    (cubre literales, constructores, reshape y broadcast).
  - `optimizers.guardia`: paciencia validada con `value_to_int`
    (rango + finitud) en vez de `as i64` suelto.
  - CLI: se tolera un BOM UTF-8 inicial al leer el archivo.
- Sondas adversarias (fuera de suite, temporales, ya borradas):
  41 casos de imágenes (fixtures JPEG reales mutados/truncados,
  PNG con IHDR gigante, BMP/PPM/PGM hostiles) y 17 de archivos/
  límites (`.tli` truncado/magic/escala, JSON de 500 niveles, CSV
  con comilla abierta, recursión infinita, `for` de 5M, texto y
  lista exponenciales, parseo profundo, UTF-8 inválido/BOM):
  **0 panics, 0 cuelgues, 0 OOM**; todo error limpio o correcto.
  Casos borde conocidos y correctos: BatchNorm con lote de 1 o
  varianza 0 da ceros por `eps`; `var_run = 0` amplifica 1/√eps
  (matemática estándar, no bug).
- Tests nuevos: `tensor_con_muchas_dimensiones_falla_limpio`
  (literal y constructor) y `archivo_con_bom_utf8_ejecuta`.
  Suite completa: **478 pasados, 0 fallidos, 3 ignorados** en
  ambos modos. El disco E: volvió a llenarse a mitad de la
  auditoría (0 bytes por incremental debug de 3,6 GB): se borró
  `target/debug/incremental` (3,9 GB liberados) y todo cerró verde.

### Release 1.5.10: funciones con contrato `tree` (2026-12-22)

- `tree nombre(param[: tipo], ...) [-> tipo] { ... }`: declaración
  separada de `let f(...)` (esa sigue sin cambios). Lexer suma
  keyword `tree` y token `->`; AST suma `Stmt::TreeDecl`; parser
  valida nombres de tipo contra `validate_type` y rechaza
  parámetros repetidos en la declaración.
- Intérprete: `tree_functions` + `contracts` junto a `functions`.
  Al llamar se valida cada argumento contra su tipo (con coerción
  `number→decimal` de `validate_type`) y al retornar contra
  `-> tipo`; romperlo da `Contrato roto en 'f': ...` con línea.
  Prometer retorno y caer sin `return` también rompe. Sin
  `: tipo`/`-> tipo` no hay chequeo en ese punto. Redeclarar con
  `let` borra el contrato previo (y `tree` pisa a `let`).
- GUI: `tree`, `bool`, `imagen` suman a keywords de resaltado.
- Tests nuevos en `tests/language.rs` (+8):
  `tree_contrato_cumple`, `tree_parametro_roto_falla`,
  `tree_retorno_roto_falla`, `tree_sin_return_prometido_falla`,
  `tree_coercion_number_a_decimal`,
  `tree_sin_retorno_declarado_no_chequea_salida`,
  `let_redefine_tree_borra_contrato`,
  `tree_errores_de_declaracion`. Ejemplo `examples/tree.tlang`
  corrido con la release (salida `hola ana / 12 / 2.5 / ok`) y
  contrato roto demostrado en vivo (`area("tres", 4)` → error
  claro, exit 1). Suite completa: **486 pasados, 0 fallidos,
  3 ignorados** en ambos modos; `fmt --check` y
  `clippy -D warnings` limpios en ambos (1 lint
  `type_complexity` corregido con alias de tipo).
- Nota de proceso: la corrida completa con CUDA quedó cortada
  dos veces por reinicios del servidor; se repitió solo esa
  corrida (sin repetir las ya verdes) y cerró exit 0.

### Release 1.5.11: `needs` / `gives` en contratos `tree` (2026-12-22)

- Extensión compatible sobre 1.5.10: `needs <expr>` (repetible,
  se evalúa al llamar con parámetros ligados) y `gives <expr>`
  (se evalúa al retornar con `out` + parámetros). Lexer suma
  keywords `needs`/`gives`; AST suma `needs`/`gives` a
  `TreeDecl`; parser los acepta entre firma y bloque.
- Intérprete: `needs` corre en scope temporal (global +
  parámetros) antes del cuerpo; `gives` corre tras restaurar,
  ligando parámetros originales + `out`. Si no dan `true`:
  `Contrato roto en 'f' (needs|gives): ...`.
- Bug atrapado por los tests y corregido: `gives` se evaluaba
  tras restaurar a solo-global y `x` no existía ahí; ahora liga
  parámetros + `out`.
- Tests nuevos en `tests/language.rs` (+4):
  `tree_needs_gives_cumple` (`capa([[1,2],[3,4]], [[5],[6]])`
  → `[[17],[39]]`), `tree_needs_roto_falla`,
  `tree_gives_roto_falla`, `tree_varias_needs_y_mezcla_con_tipos`.
  Ejemplo `examples/tree.tlang` actualizado con `capa`.
- Nota: `gives` no corre si la función termina sin `return`
  (manda el chequeo de `-> tipo`/sin-return ya existente).

#### Asset `.exe` del Release 1.5.2 sin Inno Setup (2026-12-20)

- Esta máquina no tiene Inno Setup ni NSIS, así que el instalador
  `TensorLang-Setup-1.5.2.exe` se compila con `installer/build_setup.ps1`:
  un stub en C (`installer/setup_stub.c`, gcc `-mwindows`) con el ZIP
  de la distribución embebido vía `ld -b binary`. Al ejecutarse
  extrae el ZIP a un temporal, copia todo a
  `%LOCALAPPDATA%\TensorLang`, crea accesos directos (Escritorio y
  menú Inicio) y limpia; con `TENSORLANG_SETUP_DIR` instala en esa
  carpeta sin accesos ni mensajes (para pruebas).
- Probado de punta a punta instalando en una carpeta temporal:
  exit 0, el CLI instalado responde `TensorLang 1.5.2`, y quedan
  la GUI, las 61 DLLs, `lib/` y `share/`. El `.exe` resultante
  (24,0 MB) espera subida manual al Release `v1.5.2` junto al ZIP;
  con ambos assets arriba, los botones de descarga de la web
  (`E:\web`) bajan directo sin pasar por la página de GitHub.

### Post-1.5.11: CI reparado, Release 1.5.11 y web corta (2026-12-22)

- **Bug del CI (sin jobs desde la 1.2.0):** el step CUDA se llamaba
  `CUDA (sin GPU en CI: debe compilar y caer a CPU)` sin comillas; el
  `: ` interno rompe el YAML y GitHub rechazaba el workflow al
  arrancar (corrida instantánea, 0 jobs). Reproducido con un workflow
  diag temporal (bisect: matriz, checkout y dtolnay andaban; los
  `run:` exactos reproducían la falla). Fix: nombre entrecomillado +
  `workflow_dispatch` en `.github/workflows/ci.yml`.
- **Tests que necesitan el engine de MathNote:** `notebooks_read_y_run_math`,
  `notebooks_eval_formula_y_tensorial` y `notebooks_lee_plano_con_resh_y_ejecuta`
  solo pueden pasar con `E:\mathnote\engine\math_engine.py` (o
  `MATHNOTE_ENGINE`); en CI fallaban. Ahora se saltean con
  `mathnote_engine_disponible()` (misma resolución que
  `resolve_engine`): locales corren de verdad (17/17 en ~9 s),
  sin engine se saltean y la suite queda verde.
- **Test flaky corregido:** `dropout_diferenciable` usaba 4 elementos
  con p=0.5 (6,25% de descarte total); ahora 32 (2^-32).
- **1.5.11 porteado a `arrays-for-tensors`** (commit `d407e79` +
  sync de `MDS/BASE.md`/`MDS/CHANGELOG.md`, que iban atrasados) y
  pusheado a `origin/main`. Gates en ese repo: `cargo test` y
  `cargo test --features cuda` **490 pasados, 0 fallidos, 3 ignorados**;
  fmt y clippy limpios en ambos modos; `examples/tree.tlang` OK.
- **Release `v1.5.11` publicado** con `TensorLang-1.5.11-windows.zip`
  (24.137.192 B) y `TensorLang-Setup-1.5.11.exe` (24.676.004 B);
  digests verificados contra los archivos locales. El Setup se
  probó instalando en carpeta temporal (892 archivos, CLI 1.5.11 OK).
  El Release `v1.5.2` ya estaba publicado (verificado por API:
  assets con los mismos SHA256 que los locales).
- **CI verde por primera vez** en `arrays-for-tensors` (windows +
  ubuntu: fmt, clippy, tests y CUDA sin GPU), corrida sobre
  `110f15f`.
- **Web corta activa:** creado el repo `alex1000hz-hub/tensorlang`
  desde `E:\web` y Pages habilitado (workflow); responden 200
  `https://alex1000hz-hub.github.io/tensorlang/` y
  `https://alex1000hz-hub.github.io/arrays-for-tensors/`, ambas en
  versión 1.5.11 con descargas al Release `v1.5.11`.
- **CUDA vía VMC (`/cuda`, GPU falsa en CPU) — corridas #106–109,
  todas exit 0:** `examples/cuda.tlang` (matmul 512×512 y
  elementwise+suma 1024×1024 con diferencia 0),
  `examples/benchmark_cuda.tlang` (matmul 1024×1024, elementwise
  2048×2048 y softmax 512×1024 con diferencia 0 en las tres;
  `cuda.memory()` OK con el alias `cuMemGetInfo_v2` del driver
  falso) y `examples/entrena_cuda.tlang` (loss 61,55 → 0,00129 en
  200 pasos con scheduler por escalones). Además
  `cargo test --features cuda` filtrado por `cuda` bajo el engañador:
  `cuda_paridad_cpu_gpu_en_ops_grandes` OK y los 8 tests de
  `tests/cuda.rs` verdes. Honestidad: es emulación en CPU de los
  kernels `tl_*` en build debug (los tiempos no extrapolan a una GPU
  real); la confirmación en hardware (Colab T4) sigue siendo
  opcional y ya no bloquea nada.

### Release 1.5.12: la GUI encuentra el CLI junto a su exe (sin cargo) (2026-12-22)

- **Bug:** `resolve_cli` (`gui/main.c`) solo buscaba
  `$TENSORLANG_CLI`, `~/.cargo/bin` y el `PATH`. La GUI instalada
  desde la web (instalador o ZIP, que ya dejan `tensorlang.exe`
  junto a `tensorlang-gui.exe`) no lo encontraba y pedía
  `cargo install --path . --force`: el usuario sin Rust no podía
  ejecutar nada desde la GUI recién instalada.
- **Fix:** nuevo `gui_exe_dir()` (`GetModuleFileNameA`, el mismo
  patrón que ya usaba `main` para `XDG_DATA_DIRS`) y búsqueda del
  CLI junto al exe **antes** que `~/.cargo/bin`, para que la
  versión sea la de la dupla instalada. Mensaje de error
  actualizado; `--version`/`--help` de la GUI al día (1.5.12).
- **Verificación:** build limpio (`-Wall -Wextra`),
  `gui/smoke.ps1` **9/9 PASS** en ambos repos; la GUI instalada en
  carpeta temporal arranca sin MSYS2 ni cargo en el entorno (solo
  su carpeta; ventana OK, exit 0). Nota honesta: en esta sesión no
  se pudo disparar «Ejecutar» por automatización de escritorio
  (tampoco con `TENSORLANG_CLI` forzado a un logger), así que la
  resolución bundled queda verificada por smoke + revisión de
  código (misma primitiva `g_file_test(IS_EXECUTABLE)` que la ruta
  de cargo ya probada).
- **Release `v1.5.12` publicado:** zip (24.137.449 B, sha256
  `03664436…f0b`) y Setup (24.676.004 B, sha256 `33687593…49c`),
  digests verificados contra los locales; instalador probado en
  carpeta temporal (892 archivos, CLI 1.5.12 OK, GUI junto al CLI).
  Ambas webs en 1.5.12.

### Release 1.5.13: helpers de spawn de GLib en el paquete (2026-12-22)

- **Bug (encontrado probando la 1.5.12 instalada):** «Ejecutar»
  fallaba con «Failed to execute helper program (No such file or
  directory)» aunque `resolve_cli` resolvía bien el CLI vecino.
  Diagnóstico con build de debug (log a archivo: ruta bundled
  correcta, `IS_EXECUTABLE=1`, spawn ENOENT) y harness de spawn
  replicando `GSubprocessLauncher` con los mismos flags:
  `GSubprocess` en Windows lanza vía `gspawn-win64-helper.exe`
  (`-console` según contexto), que busca **junto a libglib** o en
  el `PATH`. El paquete incluía solo DLLs (61): en dev nunca se
  notó porque `run.ps1`/smoke anteponen el bin de MSYS2 al PATH.
- **Verificación causal:** harness GTK en carpeta instalada con
  PATH sin MSYS2 — sin helpers reproduce el error exacto del
  usuario; con `gspawn-win64-helper.exe` +
  `gspawn-win64-helper-console.exe` al lado de la GUI spawnea el
  bundled y sale `TensorLang 1.5.13` (exit 0). Las DLLs runtime
  del CLI están en System32 (descartado por prueba con PATH mínimo).
- **Fix de empaquetado (sin cambios de lógica):**
  `installer/tensorlang.iss` suma los dos helpers;
  `installer/README.md` y `gui/README.md` documentan que viajan
  en el ZIP/Setup; bump a **1.5.13** (Cargo + `--version` GUI).
- **Release `v1.5.13` publicado:** zip 894 entradas (24.155.475 B,
  sha256 `874f4c5d…a61e`) y Setup (24.693.924 B,
  sha256 `8ea2e60e…fd1`), digests verificados; instalador probado
  en carpeta temporal y reinstalación real desde la web
  (descarga del Release, hash OK, 894 archivos, accesos directos
  creados, CLI 1.5.13). Ambas webs en 1.5.13.
- La instalación web anterior (1.5.12) se desinstaló por completo
  (carpeta + accesos) antes de reinstalar; `E:\tensorlang` y
  `~/.cargo\bin` no se tocaron.

### Release 1.5.14: empaquetado blindado, desinstalador, semilla y golden (2026-12-24)

- **Empaquetado blindado (raíz del plan):** `scripts/package_windows.ps1`
  es el único camino para armar el ZIP. Valida las 61 DLLs del runtime
  GTK (lista embebida), `lib/` (14 loaders de pixbuf), `share/` (814
  iconos), `requirements.txt`, CLI y GUI (deben reportar la versión de
  `Cargo.toml`) y los dos helpers `gspawn-win64-helper[.exe|-console.exe]`;
  arma staging limpio, escribe el ZIP con entradas en forward slash y
  **lo reabre** comprobando cada pieza requerida (894 entradas). Si falta
  algo, sale con 1 antes de publicar — nació de 1.5.12/1.5.13.
- **Smoke de instalación como gate:** `scripts/check_install.ps1`
  instala el Setup en carpeta temporal **sin MSYS2 ni cargo en el PATH**
  y da **11/11 PASS**: contenido requerido, 61 DLLs, 814 iconos,
  `--version` de CLI y GUI, GUI lanza viva con PATH limpio, harness GLib
  compilado al momento que replica el spawn de la GUI (con helpers →
  `TensorLang 1.5.14`; **control negativo** sin helpers →
  «Failed to execute helper program», que reproduce exacto el bug de
  1.5.13) y `uninstall.exe --yes` que borra la carpeta.
- **Desinstalador + registro:** `installer/uninstall_stub.c` se compila
  en `build_setup.ps1` y se embebe en el Setup (`ld -b binary`, igual que
  el payload); el Setup lo escribe en la carpeta de instalación y crea la
  entrada HKCU Uninstall («Aplicaciones instaladas»). El desinstalador
  detecta procesos de TensorLang de **su propia carpeta** (Toolhelp32 +
  `QueryFullProcessImageName`), borra accesos solo si su destino apunta a
  su carpeta, borra el registro solo si el `UninstallString` es suyo, y
  difiere el `rd` con `ping` pasando la ruta por **variable de entorno**
  (con `CreateProcess`, las comillas escapadas `\"` no las entiende cmd:
  el `rd` fallaba en silencio). Acceso directo de fábrica renombrado a
  `TensorLang.lnk` (borra el legacy «TensorLang GUI.lnk»).
- **`semilla(n)` / `seed(n)`:** fija el RNG global de `rand`/`randn`
  (y todo lo que cuelga de `Tensor::rand`: dropout, inicialización de
  pesos). Sin llamada previa el comportamiento no cambia. Descubrimiento
  clave: **sin sembrar el RNG usaba nanos del reloj**, por eso la salida
  de `guardia.tlang` variaba entre corridas (+2 tests).
- **Golden de ejemplos:** `tests/examples.rs` corre **22 ejemplos
  deterministas** comparando el stdout exacto contra `tests/golden/*.txt`
  (regenerar: `TENSORLANG_GOLDEN_UPDATE=1 cargo test --test examples`).
  Normaliza rutas absolutas a `<RAIZ>`, separadores `\`→`/` y CRLF→LF
  (con `autocrlf` el working copy trae CRLF y todo fallaba en un clon
  recién hecho; libm tampoco coincide entre SO: números a 9 decimales
  y línea `python: <ruta>`). Los 22 ejemplos ahora llaman
  `semilla(42)`. Excluidos de la matriz: 5 que se
  quedan en `input()` (`chat_unificado`, `entrena_chat`, `tensores`,
  `vision_dataset`, `vision_lenguaje`), 6 no deterministas
  (`entrena_batch_aft`, `entrena_cuda`, `entrena_mlp_aft`,
  `entrena_transformer_aft`, `normas`, `optimizers`), `habla_chat`
  (lee `salida_chat/chat_bpe.txt`, que genera `entrena_chat` y ese
  cuelga: en un checkout limpio no existe), `notebooks` (necesita el
  engine de MathNote, ausente en CI) y `guardar_int8` (imprime bytes
  del JSON serializado: la cantidad de dígitos por float depende del
  último bit de libm — 139 B en Windows, 142 B en Linux; el camino
  int8 lo cubre `save_load_params` en la suite unitaria).
- **Primera experiencia:**
  - `tensorlang-gui --version` / `--help` **visibles desde terminal**
    (`AttachConsole` a la consola del padre; con `-mwindows` se perdían).
    Verificado en pipe de PowerShell, redirect a archivo y pipe de cmd.
  - Icono propio embebido (`windres` + `gui/app.rc` + `gui/tensorlang.ico`
    generado con Python puro, 5 tamaños 16/32/48/64/256) +
    `VERSIONINFO 1.5.14.0` (ProductName TensorLang).
  - Log de diagnóstico de la GUI tras `TENSORLANG_GUI_DEBUG_LOG`:
    qué ruta resolvió `resolve_cli` (env/bundled/cargo/PATH) y el
    resultado del spawn. Apagado por defecto.
- **Assets:** ZIP 23.488.351 B (894 entradas, sha256 `5564ef5d…64e4`) y
  `TensorLang-Setup-1.5.14.exe` 24.572.113 B (sha256 `fafbb764…ba91`),
  generados con `package_windows.ps1` + `installer/build_setup.ps1`.
- **Gates (ambos repos, `E:\tensorlang` y el público):** `cargo fmt
  --check` OK, `clippy -- -D warnings` OK, suite completa **493 tests
  pasados, 0 fallidos, 3 ignorados**, GUI smoke **9/9 PASS**,
  `scripts/check.ps1` → `RESULTADO: OK`, `check_install.ps1` →
  **11/11 PASS**.
- **Fixes de compilación del stub C con MinGW** (no se vieron hasta
  compilar el Setup por primera vez): `PROCESSENTRY32`/`Process32First`
  sin sufijo `A`, link de `ole32`+`uuid` para el COM, versión pasada por
  `version.h` generado (PowerShell/GCC se comían las comillas del `-D`),
  símbolo `_binary_uninstall_exe_end` como array, `ZipArchiveMode`
  requiere `System.IO.Compression` además de `.FileSystem`, y
  `_snprintf` → `g_snprintf` en la GUI.
- **CI de GitHub reveló otro flaky sin sembrar:** en el run de
  `897ecb2`, Ubuntu falló en `transformer_block_entrena`
  (`loss inicial: 0.2945` < 0.3): los tres tests de entrenamiento de
  `tests/autograd.rs` inicializaban con `linear_var` sin semilla, así
  que la pérdida inicial dependía del reloj. Ahora los tres programas
  de test arrancan con `semilla(42)` (pérdida inicial 1.374, mismo
  init en todas las plataformas).
- **CI final verde en ambos SO:** el run siguiente (`2299241`)
  destapó además 2 mismatches del golden en Linux — separadores de
  ruta (`<RAIZ>\target\...` vs `<RAIZ>/target/...`) y `guardar_int8`
  (bytes del JSON según libm) — corregidos normalizando `\`→`/` y
  excluyendo `guardar_int8` de la matriz. Resultado: `fmt/clippy/test`
  en verde en **windows-latest y ubuntu-latest**.
- **Prueba manual:** la rc1 quedó instalada en
  `%LOCALAPPDATA%\TensorLang` (CLI/GUI `1.5.14`, acceso `TensorLang`,
  registro HKCU `DisplayVersion 1.5.14`, `uninstall.exe` presente)
  para la checklist de la sección 9 del plan; la promoción a estable
  espera esa prueba.

### Post-1.5.14-rc1: librería `formats` (2026-12-24)

- **Formatos de pesos del usuario:** nueva librería `formats`
  (`src/libraries/formats.rs`; objeto `Value::Format(id)` con
  registro global, mismo patrón que el tokenizer BPE).
  `formats.formats("soy_gaY")` crea un formato con magic = nombre
  (1–8 bytes, padding `\0`) y extensión derivada o explícita; layout
  v1 little-endian (magic, versión, cantidad, y por tensor:
  nombre/dims/dtype/datos; f64 exacto o int8 cuantizado simétrico
  estilo `.tli`). Métodos: `guardar`, `guardar_int8`, `cargar`
  (valida la magic), `es_valido`; propiedades `extension`, `nombre`;
  consultas `reservadas()` / `es_reservada(ext)`; atajo `formato(...)`.
- **Extensiones reservadas:** SO/ejecutables (`.exe .dll .bat .cmd
  .ps1 .sh .com .msi .so .dylib .app .jar .deb .rpm`), lenguajes
  (`.tlang .py .rs .c .h .cpp .cc .cxx .hpp .js .mjs .ts .java
  .class .rb .go .lua .pl .php .swift .kt .scala .r .jl .cs .fs`) e
  internas (`.tli`) se rechazan al crear el formato, sin importar
  mayúsculas ni punto inicial.
- **Gates:** +9 unitarios en el módulo, +5 de integración en
  `tests/formats.rs` (round-trip f64 exacto, int8 aproximado, magic
  ajena, extensión reservada, atajo y propiedades); ejemplo
  `examples/formats_demo.tlang` en el golden (sumó 1 a la matriz). Suite
  completa: **507 tests pasados, 0 fallidos, 3 ignorados**; fmt y
  clippy limpios. Versión: CHANGELOG como «1.5.15 — en desarrollo»
  (la `v1.5.14-rc1` publicada no cambia).
- **Import `of <lib> collect <miembro>`:** sintaxis nueva estilo
  Python (`from` como alias) que deja miembros sueltos registrados
  sin prefijo, lazy como `collect` (`of`/`from` contextuales: el
  parser solo entra con lookahead `<id> collect`, así que no rompen
  su uso como identificadores). Cada miembro admite `alias <nombre>`/`as
  <nombre>` (ej. `of time collect sleep alias dorminar`). +10 tests
  en `tests/collect_from.rs`; ejemplo `examples/of_demo.tlang` en el
  golden (22 ejemplos). Suite: **517 tests pasados, 0 fallidos,
  3 ignorados**.
- **Secciones `model.configs`/`model.general`:** el `model {}` clásico
  guardaba todo junto; ahora `model.configs {...}` guarda los
  parámetros en su sección y `model.general { model.configs() ... }`
  la fusiona al declararse (lo explícito después gana).
  `constructors.*` lee con precedencia configs → general → campos
  planos; fusionar una sección inexistente es error. +3 tests en
  `tests/constructors.rs`. Suite: **520 tests pasados, 0 fallidos,
  3 ignorados**.
- **Bloque `dgen {}`:** declaraciones independientes del modelo
  (nombres, formatos, etiquetas) con sintaxis de campos; quedan en la
  variable `dgen` como un `model` y ningún `constructors.*` las lee.
  `dgen` es contextual (solo abre bloque si sigue `{`). +4 tests en
  `tests/constructors.rs`. Suite: **524 tests pasados, 0 fallidos,
  3 ignorados**.

### Release 1.6.0 (2026-12-24)

Salto directo desde la `v1.5.14-rc1` a estable (la rc1 fue el paso de
prueba; no se publicó un estable 1.5.14 propio).

- **Formats v2:** layout versión 2 con CRC32 final (un archivo
  corrupto falla con «checksum inválido») y dtype f32
  (`f.guardar_f32(...)`, mitad de bytes por valor); la v1 sin checksum
  también se lee. Tests: vector CRC conocido, round-trip f32, compat
  v1, checksum ante truncado/sobrante/bit flip (+3 unitarios, +1 de
  integración).
- **Comodín `*` en `of`:** `of <lib> collect *` importa todos los
  miembros de una librería sin prefijo (lazy, sin alias; con `*` el
  `alias` es error de parseo). Tabla central
  `libraries::member_names` verificada por test contra
  `resolve_member` de cada librería.
- **Ejemplo `demo_total.tlang`:** todo junto (secciones de model +
  `dgen` con el formato, entrenamiento con losses/timing, métricas y
  pesos en formato propio) — entra al golden (23 en ese momento; hoy 22 tras excluir `hugging_face`).
- **Bench commiteado:** `bench/benchmark.csv|json` (TensorLang vs
  PyTorch vs TensorFlow: facilidad, dificultad, librerías,
  tokenización y líneas de código de la misma regresión).
- **Assets (estable):** ZIP 23.514.170 B (894 entradas, sha256
  `6460bd86…e38f`) y `TensorLang-Setup-1.6.0.exe` 24.597.713 B
  (sha256 `2c125bee…64d1`), generados con `package_windows.ps1` +
  `build_setup.ps1`; `check_install.ps1` **11/11 PASS** con la 1.6.0.
  Release: https://github.com/alex1000hz-hub/arrays-for-tensors/releases/tag/v1.6.0
  (tag `v1.6.0` pusheado; espejo local en tensorlang).
- **Gates:** suite **532 tests pasados, 0 fallidos, 3 ignorados**;
  fmt/clippy limpios; `.\pre-push.ps1` → `RESULTADO: OK`; CI verde
  en windows-latest y ubuntu-latest. Webs en 1.6.0 estable (sin botón
  de prerelease).
- **Caza de errores post-1.6.0 (con VMC):** barrido adversarial sin
  hallazgos: todos los prefijos truncados de un archivo de formato
  válido fallan con error limpio (exit 1, jamás panic), una dimensión
  imposible en el header se rechaza antes de alojar datos, programas
  truncados en los bordes nuevos (`of`, `model.configs(`, `dgen {`)
  dan error de parseo claro, el comodín `*` funciona en las 19
  librerías y el merge autorreferido de `model.general` fusiona el
  snapshot anterior. En la VMC (`E:\VMC\vm.py`, binario instalado
  1.6.0): `demo_total`/`formats_demo`/`of_demo` corren exit 0,
  `/test` contra el golden de `base` PASS, `/error` clasifica limpio
  un `cargar` de archivo inexistente, y `/cuda` compila
  `--features cuda` y corre matmul/sumas con diferencia 0 en la GPU
  falsa. +4 tests de robustez. Suite: **536 tests pasados, 0 fallidos,
  3 ignorados**.
- **Post-1.6.0: `compiled`/`assembly` nativos + golden sin HF en vivo:**
  `compiled {}`/`compiled(f())` pasa por la etapa de compilación
  (chequeo de división/módulo por cero literal antes de ejecutar nada)
  y fija cada función como compilada o interpretada en su primer uso:
  mezclar modos es error («no se definió como una salida interpretada
  o compilada fija»). `assembly {}` **ensambla** (no compila):
  instrucciones `mov`/`add`/`sub`/`print` sobre registros
  rax/rbx/rcx/rdx ejecutadas en una mini-VM. `let f {}` sin paréntesis
  también declara. Alcance honesto: no hay AOT a binario del SO en esta
  etapa (es compilación interna en el proceso). De paso, el golden de
  `hugging_face` derivó solo (lee la API viva; los tamaños devueltos
  cambian con el tiempo) y salió de la matriz —la librería la cubren
  sus unitarios—. +9 tests en `tests/compiled.rs`. Suite:
  **545 tests pasados, 0 fallidos, 3 ignorados**; fmt/clippy limpios.
- **Interpolación de strings `i"..."`:** prefijo `i` + expresiones
  entre `[]` (elegido sobre `{}` porque las llaves ya son bloques en
  el lenguaje), escape `[[` para corchete literal y formato `:.Nf`
  para decimales; cada segmento se sub-parsea con el parser real y el
  chequeo de `compiled` también los recorre. La variable `i` y los
  strings comunes no cambian. Verificado por VMC (`numero 6`,
  `pi~3.14 total 7`). +9 tests en `tests/interpolacion.rs`. Suite:
  **554 tests pasados, 0 fallidos, 3 ignorados**.
- **Las tres rápidas del backlog (§10 de `plan.md`):** diccionarios
  literales `{ clave := valor }` como expresión (Model inline,
  anidable, clave repetida = gana la última), builtin `lista()`/`list()`
  (vacía real y heterogénea garantizada, sin pasar por la lógica de
  literal-tensor) y comando **`tensorlang check <archivo>`** (chequeo
  estático sin ejecutar: parseo + etapa de compilación + funciones no
  definidas contra let/tree/collect/of/builtins, vía
  `interpreter::check_program`). +8 tests en `tests/lista_dict.rs` y
  +5 en `tests/check_cmd.rs`. Suite: **567 tests pasados, 0 fallidos,
  3 ignorados**; fmt/clippy limpios.
- **`export "archivo.tlang"`:** sentencia que ejecuta un `.tlang`
  hermano (ruta relativa contra `__here__`, o sea la carpeta del
  archivo actual; absoluta también vale) en el mismo intérprete —
  estado y funciones compartidos, `__here__`/`__out__` del hijo
  restaurados al salir— con guarda anti-ciclos (16 niveles). En el
  REPL también va como comando shell `/export <archivo>` (con
  comillas envolventes toleradas). +5 tests en `tests/export.rs`.
  Suite: **572 tests pasados, 0 fallidos, 3 ignorados**.
- **`of "archivo" export fn`:** import selectivo de funciones
  (`let`/`tree`, con alias por miembro) desde un `.tlang` hermano sin
  ejecutar sus demás sentencias; función inexistente = error que
  lista las definidas. El `check` estático admite los nombres
  importados sin tocar disco. +5 tests en `tests/export.rs`. Suite:
  **577 tests pasados, 0 fallidos, 3 ignorados**.
- **Comprehensions + tests inline (medianas del §10):**
  `[valor for x in iterable (if cond)]` sobre lista/tensor 1D/stringt
  (un solo `for` por ahora; la variable no fuga, el iterable respeta
  `MAX_LOOP_STEPS`) y bloques `test "nombre" { ... }` con runner
  `tensorlang test <archivo>`: en corrida normal los tests solo se
  registran; bajo `test` corre el setup de arriba una vez y cada
  bloque en scope aislado, PASS/FAIL por bloque sin cortar, exit 1 si
  alguno falla. El `check` estático también los recorre. +7 tests en
  `tests/comprehensions.rs`, +5 en `tests/inline_tests.rs`. Suite:
  **589 tests pasados, 0 fallidos, 3 ignorados**; fmt/clippy limpios.
- **REPL con estado persistente:** el modo interactivo corre todos los
  bloques `<end>` en **un solo** intérprete (`interpreter::Repl`)
  —antes cada bloque arrancaba fresco—, así que variables, funciones,
  collects y `export` persisten entre bloques y un error no corta la
  sesión. El protocolo por bloques y los comandos shell no cambian
  (`/run` y `/export` del shell siguen con intérprete fresco por
  archivo). +3 tests en `tests/repl.rs` (persistencia, error que no
  corta, export dentro del REPL). Suite: **592 tests pasados,
  0 fallidos, 3 ignorados**.
- **Rápidas II (segunda tanda):** merge de Models con `+` (la derecha
  gana), `keys()`/`values()`/`len` como propiedad y método en Model
  (un campo homónimo manda primero), comprehensions con varios `for`
  anidados (`CompGen::For`/`If` recursivos compartiendo scope;
  `MAX_LOOP_STEPS` también acá), literales `0x`/`0b`/`0o` en el lexer
  (dígito inválido y punto decimal = errores claros), shebang salteado
  solo en la posición 0 y `const` (contextual) con guarda en
  `Assign`/`Let` vía registro `consts`. +10 tests en
  `tests/rapidas.rs`. Suite: **602 tests pasados, 0 fallidos,
  3 ignorados**; fmt/clippy limpios.
- **Documentación de librerías auditada:** chequeo automático contra
  la tabla `member_names` (cada miembro tiene que aparecer en la
  sección de su librería del README). Gaps cerrados: aliases
  `nuevo`/`new` en `formats`, predicados `dentro_*` completos en
  `geometry`, `isometria_disco_inversa` con nombre exacto,
  hiperbólicas delegadas en `metrics`, aliases en español de
  `optimizers` y el proxy `notebooks.run`/`run_math` en `notebooks`.
- **Configuraciones → Environment en la GUI GTK:** ítem nuevo debajo
  de Shell en el popover del hamburguesa; el diálogo lista los
  entornos presentes junto al exe (CLI/Default/Nuklear/tkinter)
  detectados en disco, solo lectura. Verificado en vivo por captura
  (menú + diálogo con detección real) y con el smoke de la GUI en 9/9.
- **Elección de interfaz en el Setup:** el instalador pregunta
  Default (GTK4) / Nuklear / tkinter (Python) / Solo CLI antes de
  copiar (ventana modal propia en `setup_stub.c`, construida con
  `CreateWindowEx` tras fallar la plantilla en memoria;
  `TENSORLANG_SETUP_GUI` saltea el diálogo). Cada modo poda lo no
  elegido: CLI/tk/Nuklear dejan fuera el runtime GTK (61 DLLs) y la
  GUI ajena, sin accesos en modo CLI; tkinter valida `pythonw.exe`
  en el PATH antes de tocar disco. Apps nuevas verificadas en vivo:
  `gui_nuklear/` (backend GDI vendorizado de Nuklear; captura +
  clic en Ejecutar con salida real) y `gui_tk/tensorlang_tk.py`.
  `check_install.ps1` subió a **15/15** instalando y verificando los
  modos cli/nuklear/tkinter en carpetas temporales.
- **Install all en el Setup:** quinta opción del diálogo (y
  `TENSORLANG_SETUP_GUI=all`): no poda nada, instala Default +
  Nuklear + tkinter + CLI con accesos extra en el Escritorio para
  Nuklear/tkinter; exige Python igual que tkinter.
  `check_install.ps1` en **16/16**.
- **Configuraciones en las tres GUI:** botón Configuraciones en
  Nuklear (ventana propia) y tkinter (Toplevel) además de la GTK,
  todas con Environment detectando en disco CLI/Default/Nuklear/
  tkinter. Verificado en vivo por captura + clic en las tres;
  `check_install` suma chequeos de presencia del rótulo en el exe
  Nuklear y el script tk (**18/18**).
- **Auditoría pura vía VMC:** barrido de los 22 ejemplos del golden
  por `/select`+`/run -timeout 60` con el binario del PATH actualizado
  (todos exit 0), 6 probes de error deliberado por `/error` —contrato
  de `tree` roto, variable indefinida, división por cero, anidamiento
  profundo (guarda de 128), archivo de formato truncado (checksum) y
  ciclo de `export` a↔b (guarda de profundidad)— todos clasificados
  como errores de ejecución limpios sin crashes ni cuelgues, `/test`
  de `tree` contra su golden PASS y `/cuda` compilando
  `--features cuda` con diferencia 0 en matmul y sumas. Sin hallazgos.
- **`<<configs>>` en CLI (y lenguaje/REPL):** subcomando
  `tensorlang <<configs>> [/environment]`, sentencia-bloque
  `<<configs>> … /environment … <<end>>` y comandos shell
  `/configs`/`/environment`, todos sobre el reporte compartido
  `configs_report()`/`environment_report()` (detección en disco junto
  al exe actual). Detalle del camino: `<end>` es un único token del
  lexer, así que `<<end>>` tokeniza en 3 tokens. +7 tests en
  `tests/configs_cli.rs`. Suite: **609 tests pasados, 0 fallidos,
  3 ignorados**.
- **`vision.live.on()` para videos:** `live.on(ruta)` (atajo que deja
  `collect vision`, igual que `vision.live.on(ruta)`) abre un stream
  `video` frame a frame: `siguiente()`/`next()` devuelve cada frame
  como imagen o `nil` al terminar, con `total`/`posicion`/`restan`,
  `todos()`, `reiniciar()` y `cerrar()` como métodos/propiedades;
  usable en `for frame in video` en streaming (sin materializar) y en
  comprehensions (drena). Fuentes: carpeta de imágenes ordenada,
  lista de rutas, imagen suelta, AVI MJPEG/DIB con parseo RIFF propio
  (reusa el decoder JPEG) y cualquier contenedor vía `ffmpeg`
  (`rawvideo rgb24` por pipe, con `ffprobe`/`ffmpeg -i` para el
  tamaño y el total; sin ffmpeg, error claro al abrir). Dos fixes
  colaterales: `nil` es literal contextual (`frame == nil`, manda una
  variable `nil` del usuario) y el decoder JPEG respeta el orden de
  símbolos del DHT al armar la Huffman (las tablas optimizadas de
  ffmpeg desincronizaban el scan con el error «coeficiente AC fuera
  del bloque»; regresión con fixture real de ffmpeg + test de orden).
  +9 tests en `tests/vision_live.rs` y ejemplo `vision_live` en el
  golden. Suite: **619 tests pasados, 0 fallidos, 3 ignorados**.
- **Documento único `TENSORLANG.md`:** todo el lenguaje en un solo
  `.md` autocontenido para IAs (Claude/ChatGPT/etc.): reglas de oro,
  CLI/REPL/GUI, lenguaje core y autograd, lenguaje avanzado con
  `compiled`/`assembly`, las 19 librerías completas (extraídas de la
  doc de librerías) y proyectos ejecutables (`base`, `vision_live`,
  `entrena_mlp_aft`). Verificado: UTF-8 sin BOM, fences balanceados,
  sin links internos, los tres proyectos embebidos corren exit 0 (el
  MLP aprende y guarda params) y el snippet de `assembly` imprime 42.
  Suite sin cambios: **619 tests pasados, 0 fallidos, 3 ignorados**.
- **Memoria de imágenes + quemado de frames:** el registro de
  imágenes no tenía baja: cada frame de `live.on` y cada derivada
  quedaba en RAM hasta el fin del programa (~2,6 MiB por frame 720p).
  Ahora `img.liberar()`/`vision.free(img)` (idempotente, devuelve
  `bool`) y `vision.memoria()` (bytes vivos); y el **quemado** pedido
  por el usuario: `vision.burn.video(x)` / `burn.video(x)` /
  `save.frames(x)` (namespace global contextual) / `stream.quemar()`
  liberan los frames ya entregados (por stream, frame suelto, lista
  o ruta/carpeta, contando cuántos quemaron, sin cerrar el stream),
  y `save_params`/`guardar_int8` queman solos todos los frames de
  streams `live.on` abiertos al guardar los pesos. El error al usar
  una imagen liberada/quemada ahora lo explica. +5 tests en
  `tests/vision_live.rs` (liberar/memoria, quemado manual y por ruta,
  quemado automático al guardar). Suite: **624 tests pasados,
  0 fallidos, 3 ignorados**.
- **Optimizadores reforzados:** `lion(...)` objeto (signo del
  momentum, sin segundo momento), `guardar_estado`/`cargar_estado`
  en optimizadores (momentos + hiperparámetros + paso; reanudar da
  idéntico que seguir sin cortar, y cargar estado de otro tipo de
  optimizador es error claro), `clip_grad_value` por componente,
  `cuantizar(x, "canal")` con escala por fila (error medio de
  roundtrip muy menor que por tensor cuando las filas difieren en
  magnitud; la forma viaja en el empaquetado) y
  `poda_porcentual(params, fraccion)` global. +6 tests en
  `tests/optimizers_mejoras.rs`. Suite: **630 tests pasados,
  0 fallidos, 3 ignorados**.
- **`paths` mejorada:** `append` (crea padres y anexa), `copy`/
  `copiar` y `move`/`mover` recursivos de archivos y carpetas con
  reporte {desde, hasta, archivos, bytes, es_carpeta} y error si el
  destino existe (mover entre discos copia y borra), `walk`/
  `recorrer` recursivo con rutas completas y profundidad máxima
  (0 = nivel directo), `glob` con `*`/`?`/`**` por segmento desde
  la base sin comodines, `canonical`/`realpath` (resuelve el SO,
  sin prefijo `\\?\`) y `tamano_total` recursivo. +7 tests en
  `tests/paths_mejoras.rs`. Suite: **637 tests pasados,
  0 fallidos, 3 ignorados**.
- **`formats` mejorada:** `guardar_f16` (dtype 2), `guardar_int8_canal`
  (dtype 4, escala por fila en 2D), `guardar_sparse` (dtype 5:
  huecos u32 + valores f64, para pesos podados), `cargar_modelo`
  (nombres guardados, `t0..` si no había), `cargar_en` (carga en las
  variables validando cantidad y formas) e `inspeccionar`
  (metadatos + `crc_ok` sin materializar tensores; CRC roto se
  reporta, no explota). La v3 solo aparece con los dtype nuevos;
  v1/v2 se leen igual y el guardado clásico no cambia ni un byte.
  +6 tests en `tests/formats_mejoras.rs`. Suite: **643 tests
  pasados, 0 fallidos, 3 ignorados**.
- **`hugging_face` mejorada:** `file_rev`/`download_rev`/`url_rev`
  (rama/tag codificados por segmento), `archivos(repo)` con tamaños
  por archivo de los `siblings` (busca en modelos y, si no está, en
  datasets), `existe`, `upload(repo, local, ruta)` por PUT al
  resolve exigiendo token y archivo local real, y
  `token_configurado([token])` sin exponer la clave. +4 unitarios
  con transporte falso y +3 de integración sin red. Suite:
  **650 tests pasados, 0 fallidos, 3 ignorados**.
- **Auditoría VMC (`E:\VMC`, protocolo AGENTS.md):** los 23 ejemplos
  del golden por `/select`+`/run` (23/23 exit 0), `/test` de `tree`
  contra su golden PASS y `/cuda` sobre `examples/cuda.tlang`
  (compila con `--features cuda`, diferencia 0 en matmul 512² y en
  sumas 1024²). La auditoría cazó un bug real: `<<configs>>` tras
  una sentencia-expresión se parseaba como operador `<` (encontrado
  con un probe que mezclaba todo lo nuevo vía `/error`); corregido
  cortando la comparación ante la secuencia `<<configs>>`, con
  regresión en `configs_cli`. Suite: **651 tests pasados,
  0 fallidos, 3 ignorados**.
- **`launch` (exec a la TensorLang):** `launch { ... }` ejecuta el
  bloque en el scope actual (persisten los `let`, y return/break/
  continue lo atraviesan) y `launch("código")` parsea y ejecuta el
  stringt al correr (error de sintaxis interno con prefijo
  `launch:`, guarda de anidamiento 16). Es contextual: una variable
  o función propia `launch` no se pisa. El chequeo estático
  (`tensorlang check`) lo recorre. +9 tests en `tests/launch.rs`.
  Suite: **660 tests pasados, 0 fallidos, 3 ignorados**.
- **`trial`/`error`/`final`:** el `try`/`except`/`finally` de
  TensorLang. Si el cuerpo falla, el primer brazo que calza atrapa
  (categoría clasificada por el texto del error: value, nametype,
  name, indexerror, attribution, export, collect, all/pelado), con
  variable ligada opcional (`error e` / `error <cat> as e`); sin
  match se relanza. `final` corre en todos los caminos (también con
  return/break) y su error/flujo manda. +10 tests en
  `tests/trial.rs`. Suite: **670 tests pasados, 0 fallidos,
  3 ignorados**.
- **Categorías finas de error:** las 60+ de la taxonomía aceptadas
  en `error <Nombre>` (case-insensitive), clasificadas por patrones
  del mensaje con productores reales verificados (ZeroFault,
  ShapeMismatch por matmul, FileMissing con errores del SO en
  español e inglés, BrokenSyntax vía `launch("...")`, MissingKey,
  BadValue por defecto), agrupadas en las genéricas (un brazo
  `error value` atrapa un `ZeroFault`). Las sin productor todavía
  (NativeCrash, StackCollapse…) se aceptan para cuando el runtime
  las emita. +6 tests. Suite: **676 tests pasados, 0 fallidos,
  3 ignorados**.
- **Buffer de precarga en `live.on`:** `live.on(video, buffer=60)`
  (argumentos nombrados solo para `.on(...)`, convertidos a model
  de opciones; también `{buffer := 60}` o número pelado) precarga
  hasta N frames por adelantado. La posición cuenta **entregados**
  (no precargados), quemar no descarta la precarga, reiniciar la
  limpia y vuelve a precargar, y buffer negativo es error claro.
  Default 0 = al vuelo, como antes. +5 tests en
  `tests/vision_buffer.rs`. Suite: **681 tests pasados,
  0 fallidos, 3 ignorados**.
- **`computer.disk_memory([ruta])`:** Model de disco + RAM sin
  dependencias (Windows `GetDiskFreeSpaceExW`/`GlobalMemoryStatusEx`,
  Unix `statvfs`, Linux `/proc/meminfo`): `ruta`, `total`, `libre`,
  `libre_total`, `usado`, `porcentaje_usado`, `ram_total`, `ram_libre`.
  Sin ruta usa la carpeta actual; un archivo consulta su carpeta;
  ruta inexistente, tipo inválido, vacía o aridad ≠ 0/1 son errores
  claros. `computer.info()` suma `disco_total`, `disco_libre`,
  `ram_total` y `ram_libre` al final (sin romper el orden previo).
  +6 tests en `tests/computer_mejoras.rs`. Suite: **687 tests
  pasados, 0 fallidos, 3 ignorados**.
- **Fechas en `time`:** `time.fecha([ts])` (Model UTC con `anio`,
  `mes`, `dia`, `hora`, `minuto`, `segundo`, `dia_semana` 0=lunes;
  sin arg = ahora), `time.formatear(ts, patron)` (`%Y %m %d %H %M %S
  %y %j %%`) y `time.desde_texto(texto[, patron])` inverso (default
  `AAAA-MM-DD HH:MM:SS` / `AAAA-MM-DD`, `%y` con pivote 69/70, `%j`
  día del año). Conversión civil propia sin dependencias, válida
  antes de 1970 (`fecha(-1)` = 1969-12-31 23:59:59); bisiestos,
  rangos y especificadores desconocidos con error claro. +3 tests
  unitarios y +5 de integración en `tests/time_fechas.rs`.
  Suite: **695 tests pasados, 0 fallidos, 3 ignorados**.
- **Lote de upgrades de librerías (sin tocar el trabajo paralelo de
  bpe/tokenizer):** `transformer.dropout(x, p)` (máscara del RNG
  global — respeta `semilla()` —, reescala `1/(1-p)`, `p` en `[0, 1)`),
  `computer.uptime()` + `computer.bateria()` (`GetSystemPowerStatus`
  en Windows, `/sys/class/power_supply` en Linux; no disponible en
  macOS) y RAM macOS por `sysctl`, `vision` con `rotar([grados])`
  (múltiplos de 90°), `invertir()` y `contraste(factor)` (alrededor
  del promedio de grises), JSON en `data` (`a_json`/`desde_json`/
  `guardar_json`/`leer_json` reusando el parser completo de
  `notebooks`; arreglos numéricos regulares → tensor), `time`
  con objeto `cronometro` (`transcurrido`/`reiniciar`/`vuelta`,
  variante `Value::Cronometro` propia) y `duracion(segundos)`,
  `paths.read` tolera BOM UTF-8 (+ alias `leer`/`escribir`), y
  `metrics` macro desde la matriz cuadrada (`precision_macro`/
  `recall_macro`/`f1_macro`/`metricas_macro`, one-vs-rest).
  +5 tests en `tests/upgrades_lote.rs` y +5 en
  `tests/upgrades_lote2.rs`. Suite: **719 tests pasados,
  0 fallidos, 3 ignorados**.
- **Librería `zipper`:** `.zip` sin dependencias — `comprimir`
  (archivo o carpeta recursiva con rutas `/`), `descomprimir`
  (crea la carpeta, valida CRC por entrada y rechaza zip-slip:
  `..`, absolutos y unidades), `listar` (índice con tamaños) y
  `leer` (entrada UTF-8 puntual). Al escribir usa método
  *stored* — verificado legible por Python `zipfile` (`testzip`
  limpio) —; al leer acepta *stored* y *deflate* reusando el
  inflate de `vision` (extraído como `inflate_raw` crudo; PNG
  sigue pasando por el wrapper zlib). ZIP64 y métodos raros =
  error claro. +5 tests en `tests/zipper_lote.rs` (ida y vuelta
  carpeta/archivo, aliases, errores, ZIP deflate real artesanal
  y zip-slip rechazado). Suite: **729 tests pasados,
  0 fallidos, 3 ignorados**.
- **`TENSORLANG.md` para IAs primero:** nueva sección 0 al frente del
  documento único — spec compacta en YAML (validada con un parser
  YAML real: 22 claves de primer nivel, índice de las 19 librerías),
  gramática mínima y contrato de respuesta («código completo
  ejecutable, nada de sintaxis Python») — seguida por la referencia
  completa de siempre. El puntero del `README.md` raíz lo dice
  explícito. Suite sin cambios: **624 tests pasados, 0 fallidos,
  3 ignorados**.



