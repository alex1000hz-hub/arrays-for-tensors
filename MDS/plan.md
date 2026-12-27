# Plan de estabilidad de TensorLang

Plan para dejar TensorLang estable: sin crashes en entradas válidas o
inválidas, sin panics alcanzables, y con un comando de verificación
todo-en-uno.

Base verificada (estado real del proyecto, 2026-12-17):

- `cargo test`: 346 pasaron, 0 fallaron, 3 ignorados (red `hugging_face`).
- `scripts/check.ps1`: ejecutado completo → `RESULTADO: OK` (exit 0);
  fmt/clippy se omiten con WARN porque no están instalados.
- GUI: `gui/smoke.ps1` → 9/9 PASS (`Resultado: PASS`).
- Funciones existen con sintaxis `let f(x) { ... }` y `return`; la
  recursión funciona para casos acotados (p. ej. `factorial(5)` → 120).
- División entre números por cero ya da error limpio:
  `Error en línea 1: División por cero`.
- La recursión infinita (`let f(n) { return f(n + 1) }`) ya no crashea:
  da el error limpio de límite de profundidad.

## 1. Límites de recursión (primero) — HECHO

- Límite de profundidad de llamadas a funciones (`MAX_CALL_DEPTH = 25`).
- Al superarlo, error limpio:
  `Límite de recursión alcanzado al llamar a 'f' (máximo 25)`.
- Tests en `tests/estabilidad.rs`:
  `recursion_infinita_da_error_de_limite`, `for_gigante_da_error_de_limite_de_pasos`,
  `factorial_normal_sigue_ok`.
- Verificado con CLI: recursión infinita → error (exit 1); `factorial(5)`
  → `120`. Verificado también vía VMC (`/select` + `/run`).

## 2. Límites de bucles y recursos — HECHO

- Límite de pasos para `for`/`while` (`MAX_LOOP_STEPS = 1000000`).
- `for i in 0..5000000 { ... }` →
  `Límite de pasos del bucle alcanzado (máximo 1000000)`.
- Librería `transformer`: `MAX_TENSOR_ELEMENTS = 10000000` con
  `check_dims`; `embedding`, `positional`, `linear_layer` y
  `causal_mask` fallan con `demasiado grandes` / `se desbordan` antes
  de reservar memoria (test
  `transformer_dimensiones_enormes_fallan_con_error_claro`).
- `bpe.load` valida los contadores `vocab`/`merges` contra las líneas
  reales del archivo antes de reservar memoria (unitario
  `load_rechaza_contadores_mayores_que_el_archivo` y test de
  integración `bpe_load_contador_falso_falla_sin_reservar`).
- `data.normalizar` rechaza tensores vacíos o con filas vacías y los
  parámetros enteros de `data` rechazan decimales no enteros o fuera
  del rango de 64 bits (tests `data_normalizar_tensor_vacio_falla`,
  `data_expect_int_rechaza_decimal_enorme`).
- Procesos: `processing` mata el árbol de procesos al vencer `timeout`
  y no se cuelga con pipes heredados; `python.exect` respeta
  `AFT_PYTHON_TIMEOUT` (defecto 600 s); `run.math` respeta
  `MATHNOTE_TIMEOUT` (defecto 60 s).
- Límite global de elementos en `Tensor`
  (`MAX_TENSOR_ELEMENTS = 10000000`, en `src/tensor.rs`):
  `Tensor::new` rechaza datos mayores y `zeros`, `ones`, `rand`,
  `randn`, `eye` y `linear_var` validan la forma antes de reservar
  memoria (`dimensiones demasiado grandes` / `se desbordan`); `arange`
  también corta en el mismo límite. Test
  `constructores_gigantes_fallan_con_error_claro`.
- Textos: `MAX_STRING_CHARS = 1000000` en `replace`, `repeat` y
  `join` (métodos de `stringt`/`lista`); el bucle también corta a los
  1 000 000 de pasos.
- Listas y textos endurecidos (`src/interpreter.rs`):
  `MAX_LIST_ITEMS = 1000000`, `MAX_LIST_DEPTH = 100` y
  `MAX_STRING_CHARS = 1000000`; `push`, `concat`, `reverse`, `sort`,
  `join`, `split`, `replace`, `repeat`, `chars`, `take`, `skip`, `+` de
  texto y `upper`/`lower` validan antes de clonar o construir el
  resultado. El anidamiento se mide de forma iterativa
  (`measure_list`, `check_list_limits`), sin recursión.
- Índices y slices usan `saturating_add` para que `i64::MIN` no
  desborde (lista, tensor y cadenas).
- Formas de tensor (`src/tensor.rs`): `check_shape_limit` rechaza cada
  dimensión individual `> MAX_TENSOR_ELEMENTS` y productos que excedan
  el límite o desborden; `Tensor::new` valida forma, y `elementwise`,
  `matmul` y `reshape` validan en `i128` antes de reservar.
  `transformer.embed`, `gather` y `data.gather_rows` validan la forma
  con `check_shape_limit` antes de `Vec::with_capacity`. Fix real:
  `data.secuencias` con ventanas solapadas podía pedir 25 000 000 de
  elementos; ahora valida `[count, largo]` antes de reservar.
- Parseo (`src/parser.rs`): `MAX_PARSE_DEPTH = 128` (expresiones,
  unarios y bloques) y `MAX_EXPR_CHAIN = 256` (operadores binarios y
  postfijos encadenados; se reinicia por sentencia).
- JSON: `MAX_JSON_DEPTH = 128` en `notebooks` y `python`, con tests
  unitarios de anidamiento excesivo y de límite aceptado.
- Regresiones nuevas en `tests/estabilidad_nucleo.rs` (12/12 pasan):
  preprocesador Unicode, índice `i64::MIN`, slices, constructores y
  `reshape` gigantes, broadcast/matmul, `embed`/`gather`, texto y
  listas exponenciales, anidamiento de listas, parseo profundo/cadena
  de 400 sumas y 300 `.T`, `data.secuencias` solapadas y JSON profundo
  en `.note`/`load_params`.

## 3. Fuzzing del lexer/parser/intérprete — HECHO

- Harness determinista sin dependencias externas (solo `std`) en
  `src/fuzz_tests.rs`, declarado con `#[cfg(test)] mod fuzz_tests;` en
  `src/main.rs`; RNG xorshift64* con semillas fijas.
- 500 casos aleatorios sobre preprocesador/lexer/parser y 300
  programas generados con gramática segura ejecutados por el
  intérprete: nunca deben paniquear (`catch_unwind` + marcadores).
- Tests: `fuzz_preprocesador_lexer_parser_no_panican`,
  `fuzz_ejecucion_gramatica_segura_no_panica` y
  `preprocesador_no_corta_caracteres_unicode`.
- Bug real corregido en `src/main.rs` (`preprocess_python_blocks`):
  con Unicode/NBSP el `dedent` cortaba en un índice de bytes que no era
  frontera de carácter; ahora exige
  `line.len() >= cut && line.is_char_boundary(cut)`.

## 4. Auditoría de panics en `src/` — HECHO

- Revisadas las librerías activas (`src/libraries/*.rs`, `src/bpe.rs`):
  `processing` sin `unreachable!`/`todo!`; los `unwrap`/`expect`/`panic!`
  restantes de `bpe.rs` están dentro de `#[cfg(test)]`; los errores de
  uso, tipos, contadores, dimensiones y JSON salen como `Err(String)`
  con mensaje en español.
- Auditoría formal del núcleo (`src/*.rs`) y `src/libraries/*.rs` con
  búsqueda de `unwrap`/`expect`/`panic!`/`unreachable!`/`todo!`/
  `unimplemented!`/`assert`: el único `expect` fuera de
  `#[cfg(test)]` es `src/transformer.rs:10` (`make()`), que depende de
  una invariante interna (`data.len()` = producto de `shape`) y es
  inalcanzable por input del programa.
- Revisadas las reservas `Vec::with_capacity` y clones del intérprete
  y las librerías: las entradas gigantes se validan antes de reservar
  (`MAX_TENSOR_ELEMENTS`, `MAX_LIST_ITEMS`, `MAX_STRING_CHARS`,
  `MAX_JSON_DEPTH`, `MAX_PARSE_DEPTH`, `MAX_EXPR_CHAIN`).
- `tests/estabilidad_nucleo.rs` verifica errores limpios con
  marcadores de pánico (`panicked at`, `stack overflow`,
  `memory allocation of`) además de los mensajes esperados.
- Tests de regresión previos (ver `tests/VERIFICACION.md`, ronda
  2026-12-17): validación de `version`/`result_tensor` en `notebooks`,
  JSON no finito, timeout de `python.exect`/`run.math`/`processing`,
  `AFT_PYTHON`, límites de `transformer`, contadores de `bpe`,
  tensores vacíos en `data`, bordes de `paths` y sobrescritura de
  `constructors`.

## 5. Script de verificación todo-en-uno — HECHO

`scripts/check.ps1`; ejecuta:
1. `cargo fmt --check` (se salta con WARN si rustfmt no está instalado).
2. `cargo clippy -- -D warnings` (se salta con WARN si clippy no está instalado).
3. `cargo test`.
4. `gui\smoke.ps1` (GUI GTK4, 9/9 PASS esperado).

Estado (2026-12-17): corregido el script (ASCII puro para PowerShell
5.1 y captura fiable del `ExitCode` del smoke) y ejecutado completo tras
la auditoría del núcleo: `RESULTADO: OK`, exit 0, 326 tests pasados
(0 fallidos, 3 ignorados) y GUI 9/9 PASS. Esa corrida fue previa a los
Frentes 2 y 3; la corrida final con 346 tests está en §8.

Pendiente opcional: ejecutar cada `examples/*.tlang` y comparar salida
esperada (golden), y correr la suite en CI si se agrega.

## 6. Tests de regresión de errores — HECHO

Casos fijos que deben dar error limpio (exit 1, mensaje por stderr,
nunca panic):

- `let f(n) { return f(n + 1) }` con llamada (límite de recursión).
- división por cero entre números.
- índice fuera de rango, shape inválida, operación tensor con shapes
  incompatibles.
- sintaxis inválida: `let x = [`, falta `<end>`, etc.
- archivo inexistente, ruta a directorio, `input()` sin datos.
- timeout en `processing.run` y proceso que escanione stdout/stderr.

Casos cubiertos ahora:

- recursión infinita y bucle gigante (`tests/estabilidad.rs`);
- división por cero y errores básicos (`tests/errores.rs`);
- timeout de `processing` con árbol de procesos (`ping`/`sleep`) y
  pipes sin colgar (`tests/processing.rs`);
- `AFT_PYTHON` inexistente y `AFT_PYTHON_TIMEOUT` (`tests/python_lib.rs`);
- `MATHNOTE_TIMEOUT` con engine falso (`tests/notebooks_paths.rs`);
- `version` no entera y `result_tensor` irregular en `.note`
  (`tests/notebooks_paths.rs`);
- dimensiones enormes en `transformer` (`tests/transformer.rs`) y en
  los constructores globales (`tests/tensores.rs`);
- contadores falsos en `bpe.load` (`tests/bpe.rs` + unitario);
- tensores vacíos y decimal enorme en `data` (`tests/datos.rs`);
- bordes de unidad/carpetas en `paths` (`tests/paths.rs`);
- sobrescritura con texto en `constructors` (`tests/constructors.rs`);
- alias `hf` (`tests/hugging_face.rs`);
- `for x in` sobre tipos inválidos o tensores multidimensionales,
  separador vacío en `split`, `sort` con listas mixtas y métodos
  inexistentes de texto/lista (`tests/strings_lists.rs`);
- límites y estabilidad del núcleo (`tests/estabilidad_nucleo.rs`, 12
  tests): preprocesador Unicode, índice `i64::MIN`, slices `i64::MIN`,
  constructores/`reshape` gigantes, broadcast/matmul, `embed`/`gather`,
  texto y listas exponenciales, anidamiento de listas, parseo profundo,
  cadena de 400 sumas y 300 `.T`, `data.secuencias` solapadas y JSON
  profundo en `.note`/`load_params` (errores limpios con exit != 0 y,
  en los slices acotados, salida correcta sin marcadores de pánico).

## 7. Estado actual (para no perder el contexto)

- 346 tests pasan, 0 fallan, 3 ignorados (20 tests nuevos de los
  Frentes 2 y 3, ver §8); `scripts/check.ps1` OK;
  `cargo install --path E:\tensorlang --force` OK y CLI verificada por
  VMC (caso normal y casos inválidos con error limpio).
- GUI smoke 9/9 PASS (sin cambios en la GUI).
- Lenguaje: métodos integrados de `stringt` (`upper`, `lower`, `trim`,
  `trim_start`/`recortar_inicio`, `trim_end`/`recortar_fin`,
  `lines`/`lineas`, `split`, `contains`, `starts_with`, `ends_with`,
  `index_of`, `replace`, `repeat`, `to_number`, `chars`; alias en
  español) y de `lista` (`push`, `insert`, `remove`, `flatten`, `concat`,
  `reverse`, `sort`, `contains`, `index_of`, `join`, `take`, `skip`,
  `first`, `last`; alias en español), más `for x in lista|tensor1D|texto`,
  `for ... step/paso` y `assert(cond[, msg])`.
- Documentación actualizada: `README.md`, `librerias/README.md`,
  `BASE.md`, `aprendizaje.md`, `docs/ROADMAP_IA.md`,
  `tests/VERIFICACION.md`, `plan.md`.
- Documentación de funciones existente: `README.md` (sección «Función con
  `let`») y `BASE.md`; sintaxis de funciones:
  `let f(a, b) { return a + b }`, llamada `f(1, 2)`, sin `def`.
- Funciones no son de primera clase (sin lambdas, sin closures por ahora).
- Límites vigentes: `MAX_LIST_ITEMS = 1000000`, `MAX_LIST_DEPTH = 100`,
  `MAX_PARSE_DEPTH = 128`, `MAX_EXPR_CHAIN = 256`, `MAX_JSON_DEPTH = 128`
  (`notebooks`/`python`), `MAX_TENSOR_ELEMENTS = 10000000`,
  `MAX_STRING_CHARS = 1000000`, `MAX_CALL_DEPTH = 25` y
  `MAX_LOOP_STEPS = 1000000`.
- Pendiente opcional: golden de `examples/*.tlang` y CI si se agrega.

## 8. Frentes 2 y 3: azúcar de lenguaje y piezas de IA — HECHO (2026-12-17)

### Frente 2 — azúcar de lenguaje

- `Stmt::For.step: Option<Expr>` en `src/ast.rs`; `parse_for` reconoce
  `step`/`paso` contextualmente tras el rango (`for i in 0..10 step 2`,
  `for i in 0..10 paso 2`). No es keyword global: `for step in 0..5`
  sigue funcionando. `exec_for` evalúa el paso (por defecto 1), exige
  entero positivo (`El paso del bucle 'for' debe ser un entero positivo`)
  y avanza con `checked_add`.
- `assert(condicion[, mensaje])`: builtin global; condición `bool`; falla
  con `assert: la condición es falsa` o `assert: <mensaje>`. Si la
  condición es verdadera no evalúa el mensaje.
- `stringt`: `trim_start`/`recortar_inicio`, `trim_end`/`recortar_fin`,
  `lines`/`lineas` (lista de líneas) e `index_of`/`indice` (índice en
  caracteres, `-1` si no está).
- `lista` (devuelven listas nuevas, no mutan): `insert`/`insertar`
  (índice `0..=len`), `remove`/`quitar` (acepta negativos) y
  `flatten`/`aplanar` (un nivel; conserva los valores sueltos). Validan
  límites antes de construir.
- `tensor.summary()`/`resumen()`: devuelve un `model` con `shape`, `ndim`,
  `numel`, `min`, `max` y `mean` (`NaN` en tensor vacío).

### Frente 3 — piezas de IA

- `transformer.multihead_attention(q, k, v, heads[, causal])` y
  `transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, heads[, causal])`:
  `q`, `k`, `v` 2D `[seq, d_model]`, `heads >= 1` divisor de `d_model`,
  `causal` bool opcional (por defecto `false`). Matemática pura en
  `src/transformer.rs` y ruta diferenciable por composición de ops
  existentes (`reshape`, `transpose_last2`, `matmul`, `softmax`,
  elementwise) sin nuevo `VarOp`; `block_multihead` entrena con Adam.
- `binary_cross_entropy(logits, targets)`: BCE promedio con logits
  estable (`max(x,0) - x*y + ln(1+exp(-|x|))`), `targets` tensor
  constante misma forma en `[0, 1]`; `VarOp::BinaryCrossEntropy` con
  gradiente `(sigmoid(x) - y) / n`.
- `grad_norm([params])` y `num_params([params])`: norma L2 global de los
  gradientes presentes (`0` si no hay) y total de elementos; deduplican
  variables por `VarState.id` (`collect_unique_var_handles`).
- `data.one_hot(ids, depth)` (también `datos.one_hot`): `ids` tensor 1D o
  lista de enteros `0 <= id < depth`, `depth >= 1`; valida
  `check_shape_limit("datos.one_hot", &[len, depth])` antes de reservar y
  devuelve tensor `[len, depth]`.

### Tests y verificación final

- Tests nuevos: `tests/strings_lists.rs` +5 (`for_con_paso_step_y_paso_contextual`,
  `for_con_paso_invalido_falla`, `assert_condicion_y_mensaje`,
  `string_metodos_lineas_indice_y_recortes`,
  `lista_insertar_quitar_y_aplanar`), `tests/tensores.rs` +2
  (`tensor_summary_campos_y_formato`, `tensor_summary_vacio_y_errores`),
  `tests/transformer.rs` +3 (`transformer_multihead_attention_valores_y_causal`,
  `transformer_multihead_attention_errores`,
  `transformer_block_multihead_forma_y_errores`), `tests/datos.rs` +2
  (`data_one_hot_basico_y_shape`, `data_one_hot_errores`),
  `tests/autograd.rs` +5 (`binary_cross_entropy_puro_y_errores`,
  `binary_cross_entropy_gradiente`, `grad_norm_y_num_params`,
  `transformer_multihead_diferenciable`, `block_multihead_entrena`) y
  unitarios en `src/transformer.rs` +3
  (`multihead_heads_uno_equivale_a_attention`,
  `multihead_dos_cabezas_valores_conocidos`,
  `block_multihead_heads_uno_equivale_a_block`).
- `cargo test` completo: **346 pasados, 0 fallidos, 3 ignorados**.
  Por suite: bin 102, autograd 19, bpe 13, cli 8, constructors 16,
  datos 23, errores 2, estabilidad 3, estabilidad_nucleo 12,
  hugging_face 12 (+3 ignorados), language 11, librerias 13,
  notebooks_paths 11, paths 9, processing 11, python_lib 13,
  strings_lists 10, tensores 23, time 4, tokenizer 8, transformer 23.
- `cargo install --path E:\tensorlang --force`: exit 0.
- VMC secuencial con la CLI instalada (temporales borrados):
  - programa completo OK: `step`/`paso`, `assert` verdadero,
    `trim_start`/`trim_end`/`lines`/`index_of`, `insert`/`remove`/
    `flatten`, `summary`, MHA normal y causal, `data.one_hot`, BCE puro
    (`0.6931471805599453`) y gradiente `[[-0.25, 0.25]]`,
    `num_params` 5, `grad_norm` `11.661903789690601`, `w.grad`
    `[[2, 4], [6, 8]]`, `b.grad` 4 y `block_multihead` entrenado 800
    pasos (loss `0.8793` → `8.26e-13`).
  - errores limpios: `step 0` → `El paso del bucle 'for' debe ser un
    entero positivo (se obtuvo 0)`; MHA con `heads` 3 y `d_model` 4 →
    `d_model (4) debe ser divisible por heads (3)`; `assert(false,
    "condición de prueba")` → `assert: condición de prueba`.
- `scripts/check.ps1`: ejecutado al final → `RESULTADO: OK` (GUI 9/9
  PASS); ver `tests/VERIFICACION.md`.

## 9. Próxima versión (1.5.14): que la gente la pruebe y sea estable — HECHO (2026-12-22)

Objetivo doble, tras los bugs de empaquetado de 1.5.12/1.5.13 (la GUI
instalada desde la web no encontraba el CLI y después no podía
lanzarlo por faltar los helpers de spawn de GLib en el paquete):

- **Canales:** la web sigue ofreciendo la estable por defecto; la
  próxima sale como **prerelease** (`v1.5.14-rc1`) con botón
  secundario en la web («Probar la próxima versión»). Recién se
  promueve a estable cuando pasa la checklist de abajo.
- **Puertas de calidad (release):**
  1. `scripts/package_windows.ps1`: único camino de armado del ZIP,
     falla si falta cualquier pieza requerida (61 DLLs + `lib/` +
     `share/` + `gspawn-win64-helper[.exe|-console.exe]` + ambos
     exe + `requirements.txt`).
  2. `scripts/check_install.ps1`: instala el Setup en temporal,
     verifica contenido/versión, lanza la GUI instalada **sin
     MSYS2 ni cargo en el PATH** y prueba el spawn del CLI bundled
     con harness GLib compilado al momento (sin helpers debe
     fallar; con helpers debe dar `TensorLang 1.5.14`).
  3. Desinstalador: el Setup deja `uninstall.exe` en la carpeta de
     instalación (borra carpeta + accesos + registro en
     «Aplicaciones instaladas»); probado en instalación temporal.
  4. CI verde (windows + ubuntu) con la suite completa.
- **Estabilidad interna:**
  - Semilla determinista del lenguaje: `semilla(n)`/`seed(n)` fija
    el generador de `rand`/`randn` (y de todo lo que cuelga de
    `Tensor::rand`: dropout, inicialización de pesos). Sin llamada
    previa, el comportamiento actual (semilla temporal) no cambia.
    Mata la clase de tests flaky por azar no sembrado.
  - Golden de ejemplos: `tests/examples.rs` corre un subconjunto
    determinista de `examples/*.tlang` comparando stdout exacto en
    cada `cargo test` (entra solo al CI).
- **Primera experiencia:**
  - `tensorlang-gui --version`/`--help` visibles desde terminal
    (`AttachConsole` antes de `printf`; antes no se veía nada por
    ser `-mwindows`).
  - Acceso directo de fábrica llamado `TensorLang` (antes
    «TensorLang GUI») e icono propio embebido en el exe de la GUI
    (`windres`, `gui/app.rc` + `gui/tensorlang.ico`).
  - Log de diagnóstico de la GUI tras `TENSORLANG_GUI_DEBUG_LOG`
    (ruta resuelta por `resolve_cli` + resultado del spawn),
    apagado por defecto.
- **Promoción a estable:** cuando un usuario real ejecute desde el
  acceso directo de la rc sin errores y la checklist de arriba esté
  verde, se crea el tag estable y la web apunta ahí. Hasta entonces
  la estable sigue siendo la anterior.

## 10. Backlog post-1.6.0: ideas para el lenguaje — PENDIENTE (2026-12-25)

Ideas propuestas tras la 1.6.0, para ir siguiendo en orden. Nada de
esto está implementado todavía; cada ítem se tilda al cerrarlo, con su
commit de referencia.

### Rápidas, alto impacto

- [x] **Diccionarios literales** `{ clave := valor }` como expresión:
  hoy el único «dict» es el bloque `model {}`/`dgen {}` (sentencias).
  Un literal inline (`let cfg = { lr := 0.1, steps := 100 }`) cierra el
  hueco y habilita configs locales sin bloques globales. **Hecho:**
  `Expr::ModelLit` → `Value::Model` inline (anidable, clave repetida =
  gana la última, coma final opcional).
- [x] **`lista(...)` builtin**: `lista()` = lista vacía real (hoy `[]`
  es tensor vacío y el idioma es `["x"].skip(1)`) y
  `lista(1, "a", [3])` = lista heterogénea garantizada (los literales
  numéricos homogéneos suelen volverse tensor). **Hecho** (+ alias
  `list(...)`).
- [x] **`tensorlang check <archivo>`**: chequeo estático sin ejecutar
  (parseo + división/módulo por cero literal + funciones no definidas),
  reusando la etapa de `compiled`; útil en CI/pre-push. **Hecho:**
  `interpreter::check_program` (compilación + nombres definidos por
  let/tree/collect/of/builtins), sin ejecutar el programa.
- [x] **`export "archivo.tlang"`** (pedido del usuario): ejecuta un
  `.tlang` hermano (misma carpeta, resuelto contra `__here__`)
  compartiendo estado, con guarda anti-ciclos (16 niveles). También
  comando shell `/export <archivo>` en el REPL. **Hecho.**
- [x] **Importar funciones con `of "archivo" export fn`** (pedido del
  usuario): trae solo las funciones pedidas (let/tree, con alias) sin
  ejecutar el resto del archivo hermano. **Hecho.**

### Medianas, muy de lenguaje

- [x] **Interpolación de strings**: `"loss {x:.4f} en {pasos} pasos"`.
  Hecho como `i"..."` con `[]` en vez de `{}` (las llaves ya son
  bloques): `i"numero [a]"`, escape `[[`, formato `:.Nf`.
- [x] **Comprehensions**: `[x * 2 for x in xs]`,
  `[f(x) for x in xs if x > 0]`. **Hecho:** un solo `for` (+ `if`
  opcional), sobre lista/tensor 1D/stringt; la variable no fuga.
- [x] **`test {}` inline + `tensorlang test <archivo>`**: tests en el
  mismo lenguaje sin armar archivos Rust (`assert` ya es builtin).
  **Hecho:** `test "nombre" { ... }` no corre en la corrida normal;
  con `test` corre cada bloque aislado (setup compartido arriba) y
  reporta PASS/FAIL sin cortar, exit 1 si alguno falla.

### Grandes (después)

- [x] **REPL**: `tensorlang` sin argumentos abre prompt interactivo
  (el intérprete ya es stateful entre líneas). **Hecho:** estado
  persistente entre bloques `<end>` (variables, funciones, collects y
  exports viven en un solo `Repl`); el protocolo por bloques y los
  comandos shell (`/run`, `/export`, `/cd`, `/list`) no cambian.
  `/run` y `/export` del shell siguen corriendo el archivo en
  intérprete fresco (como siempre).
- [ ] **Módulos de archivo**: `collect "modulo.tlang"` para proyectos
  multi-archivo (hoy los programas son de un solo `.tlang`).
- [ ] **`tensorlang fmt`**: formateador con impresor de AST (el más
  trabajoso; recién ahí tiene sentido `tensorlang doc` con `///`).

Orden sugerido: diccionarios + `lista()` (un PR) → `check` →
interpolación. Al cerrar cada ítem: test + doc (README de librerías o
`MDS/BASE.md` si es sintaxis core) + tildar acá con el commit.

### Rápidas II (2026-12-26, segunda tanda)

- [x] **Merge de diccionarios con `+`**: `base + {lr := 0.5}` fusiona
  Models como expresión (la derecha gana en claves repetidas).
- [x] **`keys()` / `values()` / `len` en Model**: propiedades y métodos;
  un campo con ese nombre manda primero (retrocompatible).
- [x] **Comprehensions con varios `for`**: `[f(x, y) for x in xs for y
  in ys if ...]` anida generadores compartiendo scope.
- [x] **Literales `0x`/`0b`/`0o` y shebang** `#!/usr/bin/env tensorlang`
  como primera línea del archivo.
- [x] **`const NOMBRE = valor`**: reasignar o redeclarar con `let` es
  error de runtime con el nombre en el mensaje.
- [x] **`<<configs>>` en CLI** (pedido del usuario): subcomando
  `tensorlang <<configs>> [/environment]`, sentencia-bloque
  `<<configs>> … /environment … <<end>>` y comandos shell
  `/configs`/`/environment` en el REPL, con reporte compartido.
