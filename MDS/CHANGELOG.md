# Changelog

## 1.6.1 — en desarrollo

- **`compiled`/`assembly` nativos:** `compiled {}`/`compiled(f())`
  pasa por la etapa de compilación (división/módulo por cero literal =
  error antes de ejecutar) y fija cada función como compilada o
  interpretada (mezclar modos es error). `assembly {}` **ensambla**
  instrucciones `mov`/`add`/`sub`/`print` (registros rax–rdx) en una
  mini-VM. `let f {}` sin paréntesis también declara.
- **Interpolación de strings:** `i"..."` mete expresiones entre `[]`
  (ej. `i"numero [a]"`), con escape `[[` para el corchete literal y
  formato `:.Nf` para decimales. La variable `i` no se confunde con
  el prefijo y los strings comunes no interpolan.
- **Elección de interfaz en el Setup:** al instalar se elige Default
  (GTK4) / Nuklear / tkinter (Python) / Solo CLI; cada modo poda lo
  no elegido del disco (el runtime GTK solo va en Default). Nuevas
  GUIs: `gui_nuklear/` (backend GDI vendorizado) y `gui_tk/`.
- **Configuraciones en la GUI:** el menú hamburguesa suma
  «Configuraciones» debajo de Shell; su sección Environment lista
  los entornos instalados junto a la GUI (CLI, Default GTK4, Nuklear,
  tkinter) detectados en disco.
- **Configuraciones en las tres GUI:** el mismo botón/sección
  Environment en Nuklear (ventana propia) y tkinter (Toplevel); el
  modo Solo CLI no tiene ventana. `check_install` en 18/18.
- **Diccionarios literales:** `{ clave := valor, ... }` como expresión
  crea un `model` inline (anidable; clave repetida gana la última),
  utilizable directo como overrides de `constructors.*`.
- **`lista(...)` builtin** (alias `list`): `lista()` vacía real y
  `lista(a, b, ...)` heterogénea garantizada.
- **`tensorlang check <archivo>`:** chequeo estático sin ejecutar
  (sintaxis + división por cero literal + funciones no definidas).
- **Rápidas II:** merge de diccionarios con `+`, `keys()`/`values()`/`len`
  en Models, comprehensions con varios `for`, literales `0x`/`0b`/`0o`,
  shebang `#!/usr/bin/env tensorlang` y declaraciones `const`.
- **`<<configs>>` en CLI:** `tensorlang <<configs>> [/environment]`,
  sentencia `<<configs>> … /environment … <<end>>` en programas/REPL y
  comandos shell `/configs`/`/environment`: reportan versión,
  ejecutable y entornos instalados junto al binario.
- **`export "archivo.tlang"`:** ejecuta un `.tlang` hermano (misma
  carpeta, resuelto contra `__here__`) compartiendo estado con el
  programa actual; guarda anti-ciclos. En el REPL además:
  `/export <archivo>`.
- **Importar funciones de un hermano:** `of "archivo.tlang" export fn1, fn2 alias x`
  trae solo las funciones pedidas (`let`/`tree`) sin ejecutar el resto
  del archivo; una función inexistente da error listando las definidas.
- **Comprehensions:** `[valor for x in iterable (if cond)]` sobre
  lista, tensor 1D o stringt (un solo `for` en esta etapa).
- **Tests inline:** bloques `test "nombre" { ... }` que no corren en
  la corrida normal; `tensorlang test <archivo>` los ejecuta aislados
  reportando PASS/FAIL por bloque.
- **REPL con estado persistente:** el modo interactivo conserva
  variables, funciones, collects y exports entre bloques `<end>` en
  vez de arrancar de cero en cada uno.
- **`TENSORLANG.md` pensado para IAs primero:** nueva sección 0 con
  spec compacta en YAML (keywords, tipos, builtins, tensores,
  autograd, strings/listas, imports, las 19 librerías, `live.on` +
  quemado de frames, CLI y límites), gramática mínima y contrato de
  respuesta para el modelo que genera proyectos. La doc larga queda
  como referencia debajo.
- **Memoria de imágenes y quemado de frames:** cada imagen/frame
  quedaba vivo en RAM hasta el fin del programa (un frame 720p ≈
  2,6 MiB eternos). Ahora: `img.liberar()`/`vision.free(img)` +
  `vision.memoria()` para soltar en el loop, y **quemado**:
  `vision.burn.video(stream)` / `burn.video(x)` / `save.frames(x)` /
  `stream.quemar()` liberan los frames ya entregados (stream, frame,
  lista o ruta/carpeta), y **`save_params`/`guardar_int8` queman
  solos** los frames de los streams `live.on` abiertos al guardar
  los pesos. Usar una imagen quemada/liberada da error que lo explica.
- **Librería `zipper`:** `.zip` sin dependencias — `comprimir`
  (archivo o carpeta recursiva; escribe método *stored*, válido en
  cualquier lector), `descomprimir` (guarda anti zip-slip y
  validación de CRC), `listar` y `leer` (una entrada UTF-8 sin
  descomprimir todo). Al leer acepta *stored* y *deflate* (reusa
  el inflate de PNG); ZIP64 y otros métodos dan error claro.
- **Lote de upgrades de librerías:** `transformer.dropout(x, p)`
  (reescala `1/(1-p)`, respeta `semilla()`), `computer.uptime()` +
  `computer.bateria()` + RAM en macOS (sysctl), `vision` con
  `img.rotar([grados])`/`invertir()`/`contraste(factor)`, JSON en
  `data` (`a_json`/`desde_json`/`guardar_json`/`leer_json`),
  `time.cronometro()` (objeto con `transcurrido()`/`reiniciar()`/
  `vuelta()`) y `time.duracion(segundos)`, `paths.read` tolera BOM
  UTF-8 (+ alias `leer`/`escribir`), y `metrics` macro
  (`precision_macro`/`recall_macro`/`f1_macro`/`metricas_macro`
  desde la matriz de confusión).
- **Fechas en `time`:** `time.fecha([ts])` -> Model UTC `{anio, mes,
  dia, hora, minuto, segundo, dia_semana}` (0 = lunes),
  `time.formatear(ts, patron)` con `%Y %m %d %H %M %S %y %j %%` y
  `time.desde_texto(texto[, patron])` inverso (sin patrón acepta
  `AAAA-MM-DD HH:MM:SS` y `AAAA-MM-DD`). Conversión de calendario
  propia, sin dependencias, válida antes y después de 1970.
- **`computer.disk_memory([ruta])`:** disco de la ruta (o la carpeta
  actual; si es un archivo, su carpeta) en un Model — `ruta`, `total`,
  `libre`, `libre_total`, `usado`, `porcentaje_usado` (bytes) más
  `ram_total`/`ram_libre`, sin dependencias (`GetDiskFreeSpaceExW`/
  `GlobalMemoryStatusEx` en Windows, `statvfs`/`/proc/meminfo` en
  Unix). Ruta inexistente = error claro. `computer.info()` suma
  `disco_total`, `disco_libre`, `ram_total` y `ram_libre` al final.
- **Buffer de precarga en `live.on`:** `live.on(video, buffer=60)`
  (también `{buffer := 60}` o número pelado) decodifica por
  adelantado hasta N frames; `posicion()` cuenta entregados y
  quemar no descarta lo precargado. Default 0 = al vuelo.
- **Categorías finas de error en `trial`:** las 60+ de la taxonomía
  (`ZeroFault`, `BadIndex`, `ShapeMismatch`, `FileMissing`,
  `BrokenSyntax`, `DeepRecursion`, `NativeCrash`…) como brazos
  `error <Nombre>`, agrupadas en las genéricas (`error value`
  atrapa un `ZeroFault`).
- **`trial`/`error`/`final`:** el `try`/`except`/`finally` de
  TensorLang. Brazos por categoría (`value`, `nametype`, `name`,
  `indexerror`, `attribution`, `export`, `collect`, `all` o pelado),
  variable ligada con `error e` / `error <cat> as e`, `final` que
  corre siempre y relanzado si ningún brazo calza.
- **`launch` como el `exec` de Python:** `launch { ... }` ejecuta
  el bloque enseguida en el scope actual, y `launch("código")`
  ejecuta el código de un stringt (se parsea al correr, con guarda
  de anidamiento 16). `return`/`break`/`continue` lo atraviesan.
- **Fix de parser por auditoría VMC:** `<<configs>>` después de una
  sentencia-expresión (ej. `write(...)`) ya no se parsea como
  operador `<`; corta la expresión y abre el bloque como corresponde.
- **`hugging_face` mejorada:** revisiones (`file_rev`/
  `download_rev`/`url_rev` por rama o tag), `archivos(repo)` con
  tamaños por archivo (modelos y datasets), `existe`, `upload`
  (subir archivos al repo) y `token_configurado`.
- **`formats` mejorada:** `guardar_f16`, `guardar_int8_canal`
  (escala por fila), `guardar_sparse` (huecos de ceros para pesos
  podados), `cargar_modelo` (con los nombres guardados),
  `cargar_en` (carga en las variables, como `load_params`) e
  `inspeccionar` (metadatos + estado del CRC sin cargar datos).
  Layout v3 solo cuando se usan los dtype nuevos; v1/v2 se leen igual.
- **`paths` mejorada:** `append` (anexa creando padres), `copy`/
  `copiar` y `move`/`mover` recursivos con reporte
  (`archivos`/`bytes`) y guarda de destino existente, `walk`/
  `recorrer` recursivo con rutas completas y `max_profundidad`,
  `glob` con `*`/`?`/`**` por segmento, `canonical`/`realpath` y
  `tamano_total` recursivo.
- **Optimizadores reforzados:** `lion(...)` como objeto (solo el
  signo del momentum, sin segundo momento), `guardar_estado`/
  `cargar_estado` en todo optimizador objeto para reanudar
  entrenamientos tal cual, `clip_grad_value([params], max_val)`,
  cuantización int8 **por canal** (`cuantizar(x, "canal")`, escala
  por fila en matrices) y `poda_porcentual(params, fraccion)`.
- **Documento único `TENSORLANG.md`:** todo el lenguaje en un solo
  `.md` autocontenido (sintaxis, las 19 librerías con API, CLI/REPL,
  proyectos completos y errores típicos), pensado para subir a una IA
  (Claude, ChatGPT…) sin adjuntar el resto de la doc. Linkeado desde el
  `README.md` raíz.
- **`vision.live.on()` para videos:** `let entender = live.on(ruta)`
  abre un stream (`video`) frame a frame — `siguiente()` devuelve cada
  frame como `imagen` o `nil` al terminar, con `total()`/`posicion()`/
  `todos()`/`reiniciar()`/`cerrar()`, usable en `for frame in video` en
  streaming. Fuentes: carpeta de imágenes, lista de rutas, imagen
  suelta, AVI MJPEG/DIB (parseo RIFF propio) y mp4/mov/mkv vía `ffmpeg`
  en el PATH. De paso: `nil` ahora es literal (`frame == nil`) y el
  decoder JPEG respeta el orden de símbolos del DHT (las tablas
  optimizadas de ffmpeg ya no desincronizan el scan).

## 1.6.0 — 2026-12-24

- **Librería `formats`:** formatos de pesos definidos por el usuario.
  `formats.formats("soy_gaY")` crea un formato (magic = nombre, hasta
  8 bytes) con layout binario versionado (f64 exacto o int8 por
  tensor); `f.guardar(ruta, params)`, `f.guardar_int8(...)`,
  `f.cargar(ruta)`, `f.es_valido(ruta)`, propiedades `extension` y
  `nombre`. Las extensiones reservadas (SO: `.exe/.dll/.bat…`;
  lenguajes: `.py/.rs/.tlang…`; internas: `.tli`) se rechazan al
  crear el formato y se pueden consultar con `formats.reservadas()` /
  `formats.es_reservada(ext)`. Ejemplo: `examples/formats_demo.tlang`
  (entra a la matriz del golden).
- **Import `of <lib> collect <miembro>`:** nueva sintaxis estilo
  Python (`from` como alias) que registra miembros sueltos sin
  prefijo, lazy como `collect`. `of`/`from` son contextuales y no
  rompen su uso como identificadores. Cada miembro admite
  `alias <nombre>` (o `as <nombre>`), ej.
  `of time collect sleep alias dorminar`. Ejemplo:
  `examples/of_demo.tlang`.
- **Secciones en `model{}`:** `model.configs {...}` guarda los
  parámetros (steps, lr, seed…) en su propia sección, y
  `model.general { model.configs() ... }` la fusiona con lo general
  (lo explícito después gana). `constructors.*` lee
  configs → general → campos planos; el `model {}` clásico no cambia.
- **Bloque `dgen {}`:** declaraciones independientes del modelo
  (nombres, formatos, etiquetas…): `dgen { formato := "pesos" }` lo
  deja en la variable `dgen`, legible con `dgen.formato`; ningún
  `constructors.*` lo lee.
- **Formats v2: checksum y f32:** `f.guardar_f32(...)` guarda en f32
  (mitad de bytes por valor) y el layout v2 cierra con CRC32: un
  archivo corrupto falla con «checksum inválido» al cargar. La v1 sin
  checksum también se lee.
- **Comodín en `of`:** `of formats collect *` importa todos los
  miembros de una librería sin prefijo (lazy, sin alias por miembro).
- **Salto de versión:** la 1.6.0 sale estable salteando el estable
  1.5.14 (la `v1.5.14-rc1` quedó como paso previo de prueba).

## 1.5.14 — 2026-12-24

- **Empaquetado a prueba de fallos:** nuevo `scripts/package_windows.ps1`
  como único camino para armar el ZIP de Windows. Valida las 61 DLLs del
  runtime GTK, `lib/` (loaders de pixbuf), `share/` (iconos),
  `requirements.txt`, ambos exe y los helpers
  `gspawn-win64-helper[.exe|-console.exe]`; verifica que CLI y GUI
  reporten la versión de `Cargo.toml`; y reabre el ZIP comprobando que
  cada pieza requerida esté adentro. Si falta algo, falla antes de
  publicar (era la causa raíz de 1.5.12/1.5.13).
- **Smoke de instalación como gate:** nuevo `scripts/check_install.ps1`
  instala el Setup en una carpeta temporal sin MSYS2 ni cargo en el
  `PATH`, verifica contenido y versiones, prueba el spawn del CLI con un
  harness GLib compilado al momento (control negativo: sin helpers debe
  fallar con «Failed to execute helper program»), lanza la GUI instalada
  y la desinstala.
- **Desinstalador:** el paquete incluye `uninstall.exe` y el Setup lo
  registra en «Aplicaciones instaladas» (HKCU Uninstall). Borra carpeta,
  accesos directos y entrada del registro, con guardas para no tocar
  otra instalación (compara el destino de cada acceso y el
  `UninstallString` con su propia carpeta).
- **`semilla(n)` / `seed(n)`:** fija el generador global de
  `rand`/`randn` (y de todo lo que cuelga de `Tensor::rand`: dropout,
  inicialización de pesos). Sin llamada previa el comportamiento no
  cambia. Mata la clase de tests flaky por azar no sembrado (+2 tests).
- **Primera experiencia:**
  - `tensorlang-gui --version` / `--help` visibles desde terminal
    (`AttachConsole` a la consola del padre; antes se perdían por ser
    `-mwindows`).
  - Icono propio embebido en el exe (`windres`, `gui/app.rc` +
    `gui/tensorlang.ico` generado, 5 tamaños) + `VERSIONINFO`.
  - Acceso directo de fábrica llamado `TensorLang` (antes
    «TensorLang GUI»); el Setup elimina los accesos con el nombre
    viejo al actualizar.
  - Log de diagnóstico de la GUI tras `TENSORLANG_GUI_DEBUG_LOG`:
    ruta que resolvió `resolve_cli` y resultado del spawn. Apagado
    por defecto.
- **Golden de ejemplos:** `tests/examples.rs` corre un subconjunto
  determinista de `examples/*.tlang` en cada `cargo test` comparando el
  stdout exacto contra archivos golden (`TENSORLANG_GOLDEN_UPDATE=1`
  para regenerar). Atrapa regresiones de salida que la suite no ve.

## 1.5.13 — 2026-12-22

- **Fix del paquete de Windows (GUI instalada desde la web no podía
  ejecutar nada):** el ZIP y el Setup ahora incluyen
  `gspawn-win64-helper.exe` y `gspawn-win64-helper-console.exe`
  junto a la GUI. `GSubprocess` en Windows lanza al CLI a través
  de ese helper (lo busca junto a `libglib` o en el `PATH`); sin
  él, en una máquina sin MSYS2, «Ejecutar» fallaba con «Failed to
  execute helper program (No such file or directory)» aunque
  `resolve_cli` encontraba bien el `tensorlang.exe` vecino
  (diagnosticado con build de debug y harness de spawn: en dev
  nunca se notó porque `run.ps1`/smoke anteponen el bin de MSYS2
  al `PATH`). Sin cambios de código del CLI.

## 1.5.12 — 2026-12-22

- **Fix de la GUI instalada desde la web:** `resolve_cli`
  (`gui/main.c`) ahora busca `tensorlang.exe` **junto al exe de la
  GUI** (donde lo dejan el instalador y el ZIP), antes que en
  `~/.cargo/bin`. Antes solo miraba `TENSORLANG_CLI`, `~/.cargo/bin`
  y el `PATH`, así que en una máquina sin Rust la GUI recién
  instalada pedía `cargo install --path . --force` para poder
  ejecutar. Ahora el usuario no batalla: el par GUI+CLI viaja
  junto y se encuentra solo. El mensaje de error se actualizó en
  el mismo sentido.
- `tensorlang-gui --version` / `--help`: 1.5.12 (estaba en 1.5.2).

## 1.5.11 — 2026-12-22

- **`needs` / `gives` en contratos `tree`** (extensión de 1.5.10,
  compatible): condiciones arbitrarias sobre parámetros y salida.

  ```tlang
  tree capa(x, w)
      needs x.shape[1] == w.shape[0]
      gives out.shape == [x.shape[0], w.shape[1]]
  {
      return x @ w
  }
  ```

  - `needs <expr>` (repetible): se evalúa al llamar, con los
    parámetros ligados; debe dar `true`.
  - `gives <expr>`: se evalúa al retornar, con `out` = lo devuelto
    además de los parámetros; debe dar `true`.
  - Si no cumple: `Contrato roto en 'capa' (needs): ...` o
    `(gives)`. Sin `needs`/`gives`, el contrato de tipos anterior
    sigue igual. `let f(...)` no se toca.

## 1.5.10 — 2026-12-22

- **Funciones con contrato `tree`** (árbol de la declaración):
  `tree nombre(param: tipo, ...) [-> tipo] { ... }` declara en un
  solo lugar lo que la función necesita recibir (tipo de cada
  parámetro, con la misma validación/coerción que `let x: tipo`)
  y lo que promete devolver (`-> tipo`). Al llamar y al retornar
  se valida contra el contrato; si no cumple, el error es claro:
  `Contrato roto en 'area': el parámetro 'ancho' esperaba number,
  pero se obtuvo stringt`. Sin `: tipo` en un parámetro no se
  chequea ese parámetro; sin `-> tipo` no se chequea la salida.
  Prometer un retorno y terminar sin `return` también rompe el
  contrato. `let f(...)` viejo sigue igual, sin contratos, y
  redeclararlo borra el contrato previo de una `tree` con el mismo
  nombre (y viceversa). Tipos válidos: `number`, `decimal`,
  `stringt`, `bool`, `tensor`, `model`, `imagen`. La GUI suma
  `tree`/`bool`/`imagen` a sus keywords.
- Ejemplo: `examples/tree.tlang`.

## 1.5.9 — 2026-12-21

- **Auditoría de estabilidad** (sin features nuevas):

  - `MAX_TENSOR_DIMS = 100` en `check_shape_limit`: un literal
    anidado como `x = [x]` en bucle ya no crea tensores de cientos
    de dimensiones (antes pasaba porque la rama tensorial de
    `eval_array` no chequeaba profundidad, a diferencia de las
    listas). Error limpio: `tensor: demasiadas dimensiones`.
  - Los 3 `expect` del decoder JPEG de `vision` pasaron a errores
    claros con mensaje (`JPEG: falta la tabla ...`): dejaron de
    depender de una invariante comentada.
  - `optimizers.guardia` valida la paciencia con `value_to_int`
    (rango/finitud) en vez de un cast suelto.
  - El CLI tolera un BOM UTF-8 inicial al leer el archivo
    (editores de Windows lo agregan); el resto sigue estricto.
- Verificado con sondas adversarias fuera de suite: 41 casos de
  imágenes mutadas/truncadas y 17 de archivos/límites sin un solo
  panic, cuelgue ni OOM (errores limpios exit 1).

## 1.5.8 — 2026-12-21

- **Normas entrenables** en `transformer`, estilo
  `linear(x, peso, bias)` (sin sistema de módulos nuevo):
  - `layernorm_var(x, gamma, beta[, eps])`: `gamma ⊙ LN(x) + beta`
    sobre el último eje, diferenciable para los tres (`VarOp::
    LayernormAffine`). La `layernorm` vieja (sin afín) sigue igual.
  - `batchnorm_var(x, gamma, beta, media_run, var_run,
    entrenamiento[, momentum, eps])`: normaliza por columna; en
    entrenamiento usa la estadística del lote y actualiza las
    running in-place (`momentum·run + (1−momentum)·lote`, default
    `momentum = 0.1`); en evaluación usa las running. Backward
    completo en entrenamiento (`VarOp::BatchNormTrain`); afín fijo
    en evaluación (`VarOp::BatchNormEval`).
  - `layernorm_params(d)` → `[gamma=1, beta=0]`;
    `batchnorm_params(d)` → `[gamma=1, beta=0, media_run=0,
    var_run=1]`, todos `var(...)` listos para el optimizador.
- Ejemplo: `examples/normas.tlang` (MLP con BatchNorm y con
  LayerNorm afín aprendiendo `Y = 3x + 2`).

## 1.5.7 — 2026-12-21

- **Más optimizadores como objetos** (mismo `opt.step()` /
  `zero_grad()` / `set_lr()` / `lr()` que `adam(...)`):
  - `adamw(params, lr[, weight_decay])`: el nombre legible del
    AdamW desacoplado que ya hacía `adam(...)` (mismo paso, mismo
    camino GPU `tl_adam`).
  - `rmsprop(params, lr[, alpha[, epsilon[, weight_decay]]])`:
    `v = alpha·v + (1−alpha)·g²`, `w -= lr·g/(√v + ε)`, defaults
    `alpha = 0.99`, `epsilon = 1e-8`, `weight_decay = 0.01`.
  - `sgd(params, lr[, momentum[, weight_decay]]])`: SGD clásico
    con momentum como objeto, defaults `momentum = 0.9`,
    `weight_decay = 0.01`. El `sgd_step([params], lr)` viejo
    (sin momentum ni estado) sigue intacto.
- `constructors.optimizer` acepta `"rmsprop"` (antes lo rechazaba)
  y suma los campos `alpha` (0.99) y `momentum` (0.9) a sus
  defaults.
- Ejemplo: `examples/optimizadores.tlang` (adamw/rmsprop/sgd+
  momentum sobre `Y = 3x + 2`).

## 1.5.6 — 2026-12-21

- **`data.aumentar(x, y, modo[, ...])`** (alias `augment`):
  augmentación de datos anti-overfitting, con la misma forma de
  `split`/`shuffle` (`Model{x, y, filas}`).
  - `"ruido"`: `aumentar(x, y, "ruido", escala, n[, semilla])` →
    originales + `n` copias con ruido gaussiano `N(0, escala)`.
  - `"flip"`: `aumentar(x, y, "flip", prob[, semilla])` → espeja
    cada fila (invierte el eje de columnas) con probabilidad
    `prob` por fila.
  - `"mixup"`: `aumentar(x, y, "mixup", alfa[, n, semilla])` →
    originales + `n` mezclas `λ·a + (1−λ)·b` con `λ ~ Beta(alfa,
    alfa)` (Gamma por Marsaglia–Tsang); `alfa = 0` da `λ ∈ {0, 1}`
    (sin mezcla). Si `n` no viene, `n = filas`.
  - Sin semilla usa el reloj (como `randn`); con semilla es
    determinista. `cross_entropy` sigue exigiendo ids enteros:
    el mixup con etiquetas suaves pide una loss de regresión.
- Ejemplo: `examples/aumentar.tlang` (ruido ×6 sobre el train de
  `guardia.tlang`, con guardia; el val no se toca).

## 1.5.5 — 2026-12-21

- **Archivo int8 `.tli`** en `optimizers` (aliases `save_int8`/
  `load_int8`; formas cortas `guardar_int8(...)`/`cargar_int8(...)`
  tras `collect optimizers`): 1 byte por peso + escala por tensor,
  en vez del JSON f64 de `save_params`. Formato little-endian propio
  (`TLINT8\0\1`, conteo, numel/ndim/forma, escala f64, zp i64,
  códigos i8) con parseo defensivo: magic inválido, cortes, escala
  no positiva, formas imposibles y bytes sobrantes dan error claro.
  `cargar_int8` exige la misma cantidad de variables y las mismas
  formas (igual que `load_params`). `save_params`/`load_params`
  (JSON) siguen intactos.
- Ejemplo: `examples/guardar_int8.tlang` (JSON 139 B vs int8 98 B
  en un modelo de juguete; el factor crece con el tamaño; loss
  recargada 0.17567 vs 0.17563 entrenada).

## 1.5.4 — 2026-12-21

- **Entrenar bien por defecto** (sin cambiar firmas viejas):
  - `adam(params, lr)` trae `weight_decay = 0.01` por defecto
    (antes 0). Con `adam(params, lr, 0.0)` explícito se apaga.
  - `cross_entropy(logits, targets)` trae **label smoothing 0.05**
    por defecto (evita perseguir confianza 1.0); con
    `cross_entropy(logits, targets, 0.0)` vuelve a la clásica.
    El backward derivada usa la misma distribución suavizada.
  - `constructors.training`: `warmup_steps` por defecto = 5% de
    `steps` (redondeo hacia arriba; con steps=1000, 50) y
    `lr_scheduler = "cosine"` (antes 0 / `"linear"`). Si el usuario
    fija `warmup_steps` a mano, eso manda.
- **`optimizers.dropout(x, p)`**: inverted dropout diferenciable
  (`VarOp::Dropout`); con `p = 0` es identidad. Opt-in, en la capa
  que uno elija.
- **`optimizers.guardia(params, paciencia)`** anti-overfitting:
  `actualizar(estado, val_loss)` guarda el mejor snapshot y marca
  `parar`, `parar(estado)` → bool, `restaurar_mejor(estado)` vuelve
  al mejor punto. El estado vive en el intérprete, igual que EMA.
- Ejemplo: `examples/guardia.tlang` (sin guardia el val termina en
  3.58 memorizando; con guardia corta en el paso 31 y restaura,
  val 0.90).

## 1.5.3 — 2026-12-21

- **Librería nueva `optimizers`** (aliases `optimizadores` y
  `optimizar`): optimizar pesos y que el modelo pese menos, sin
  romper nada (los builts `adam(...)`, `sgd_step`, `clip_grad` y
  `opt.step()/set_lr()` siguen igual).
  - **EMA**: `ema_crear(params, factor)`, `ema_update(estado)`,
    `ema_apply(estado)`, `ema_restore(estado)` — promedio móvil
    exponencial de los pesos (`factor` en `[0, 1)`). El estado vive
    en el intérprete junto al `AdamState` de `adam(...)`, porque los
    handles `var(...)` son `Rc` y no pueden ir en un registro global.
  - **Poda**: `prune(params, umbral)` pone a cero los pesos con
    `|w| <= umbral` (muta las variables; sobre un tensor suelto
    devuelve una copia podada) y devuelve
    `Model{podados, total, fraccion_podada}`.
  - **Precisión**: `a_f32(params)` baja variables/tensores a f32 en
    el lugar (es el `.to(f32)` aplicado a la variable).
  - **Cuantización**: `cuantizar(x)` → `Model{kind:"int8", n, scale,
    zp, min, max, error_max, q}` (int8 simétrico por tensor) y
    `desquantizar(empaquetado[, forma])` reconstruye el tensor. La
    rejilla queda lista para empaquetar en archivo sin cambiar la
    API; el formato binario de disco queda para una pasada aparte.
  - **Medir**: `count_params(params)`, `resumen(params)` →
    `Model{n_params, ceros, fraccion_ceros, min, max, media,
    bytes_f64/f32/f16/int8}` y `tamano_bytes(params[, formato])`.
  - Ejemplo: [`examples/optimizers.tlang`](../examples/optimizers.tlang)
    (entrena con Adam + EMA, poda, baja a f32, cuantiza y guarda con
    `save_params`).

## 1.5.2 — 2026-12-20

- Robustez del backend CUDA: si el driver no exporta un símbolo que
  `cudarc` busca (p. ej. `cuMemGetInfo_v2` en drivers viejos o
  emulados), el panic de carga ahora se silencia y se resume igual
  que el de librería faltante («el driver no exporta el símbolo …»),
  y la operación cae a CPU y sigue. Detectado probando con el
  «CUDA engañador» de la VMC (`/cuda`, GPU falsa en CPU): el
  benchmark completo corría (diferencias 0 en matmul/elementwise/
  softmax) pero `cuda.memory()` explotaba al resolver el símbolo.
  El driver falso de la VMC suma el alias `cuMemGetInfo_v2`.

## 1.5.1 — 2026-12-20

- Fix de `metrics.split`: acepta también un tensor 1D (un literal
  numérico como `[0, 1, 2]` es un tensor en TensorLang, no una lista)
  y una variable 1D, además de listas. Detectado al probar la 1.5.0
  en la VMC (corrida #83).
- Verificación VMC de la 1.5.x: nuevo ejemplo permanente
  `22_cuda_dtype_metrics.tlang` y regresión de `01`, `02`, `11`,
  `21` y `17_vision_lm` (9/9, ~86 s), todas exit 0 (corridas
  #84–#89 de la VMC, secuenciales).

## 1.5.0 — 2026-12-20

- **f32 como dtype de verdad**: `tensor(x, f32)` y `.to(f32)`/`.to(f64)`
  (también con `f32`/`f64` sin comillas). Los valores de un tensor f32
  quedan redondeados a precisión simple y sus ops usan kernels f32 en
  GPU —en GPU de consumo f64 es lentísimo, así que f32 es el camino
  rápido para entrenar. `TENSORLANG_CUDA_F32=1` sigue como atajo global.
  La propiedad `.dtype` ahora devuelve `"f64"`/`"f32"` (antes `"decimal"`).
- **Tensores residentes en GPU**: `.to("cuda")` y `.cpu()` (también en
  variables, como hoja nueva), con propiedad `.device`. El buffer del
  tensor se cachea en el dispositivo entre ops (clave id+versión; mutar
  el tensor invalida su entrada) y esos tensores fuerzan el despacho
  sin umbral. Mezclar CPU y CUDA en una operación es error claro.
  `.to("cuda")` sin GPU usable falla con error claro en vez de
  prometer una residencia imposible.
- **Más ops en GPU**: kernel unario (neg/abs/relu/gelu/sqrt/exp/log/
  **sigmoid**), `softmax` y `layernorm` por filas, y el **paso de Adam**
  completo (`tl_adam`, con decay desacoplado). Como el backward está
  hecho de esas ops, también sale acelerado.
- **`cuda.memory()`** (+ alias `memoria()`): memoria GPU
  usada/libre/total en bytes para no quedarte sin memoria a mitad del
  entrenamiento. `cuda.disable()` ya existía para comparar CPU/GPU.
- **`opt.set_lr(x)`** (devuelve la tasa anterior; `opt.lr()` la lee) y
  scheduler por escalones `metrics.lr_escalones(lr, paso, cada, factor)`
  (el coseno `lr_cosine` ya existía): `opt.set_lr(metrics.lr_escalones(0.05, step, 100, 0.5))`
  en el loop alcanza.
- **`.sigmoid()`** en tensores y variables (diferenciable:
  derivada `s·(1−s)`) y `transformer.sigmoid(x)`.
- **`metrics`**: `eval(logits, targets)` (loss de entropía cruzada,
  accuracy y perplejidad en una pasada) y `split(datos, fracción[, semilla])`
  (train/validación determinista). `ppl`/`bpc` ya eran alias de
  `perplejidad`/`bits_por_caracter`; se suma `bpb`.
- **Ejemplos nuevos**: `examples/benchmark_cuda.tlang` (matmul/
  elementwise/softmax grandes CPU vs GPU con tiempos y speedup) y
  `examples/entrena_cuda.tlang` (entrenamiento completo con scheduler).
- Fix de estabilidad: el CLI ahora corre en un hilo con pila de 64 MB
  (los frames crecieron con los campos nuevos y la recursión infinita
  desbordaba la pila antes de llegar al límite de profundidad 25).

## 1.4.0 — 2026-12-20

- **Formato plano dividido `.note` + `.resh`** (en TensorLang y en
  la GUI de MathNote): el `.note` guarda **solo la fórmula** en
  texto plano y el `.resh` hermano **solo el resultado plano**.
  Ejemplo: guardar `1+1` deja el `.note` en `1+1` y el `.resh`
  en `2`. Sin procedimiento, trazos ni tensor en este formato
  (para eso sigue el JSON `TENSORLANG-NOTE` de `"write"`/`"append"`).
  - `notebooks`: se lee el plano igual que el JSON en
    `file(...,"read")`/`count`/`cell`/`run.math` (el resultado
    viene del `.resh` hermano si existe), y se escribe con los
    modos nuevos `"write_split"`, `"write_note"` y `"write_resh"`.
    Un `"append"` sobre un `.note` plano lo pasa a JSON conservando
    el resultado del `.resh`.
  - MathNote: guardar escribe el par `.note`/`.resh` planos y
    abrir detecta el formato por el primer carácter (plano vs
    JSON), así las notas viejas siguen abriendo igual. Verificado
    en cruz: lo que escribe un programa lo lee el otro.

## 1.3.1 — 2026-12-20

- **Compatibilidad `.note` MathNote ↔ TensorLang, en los dos
  sentidos:**
  - La librería `notebooks` acepta al leer el alias de formato
    `"mathnote"` (el del README viejo de MathNote) además de
    `"TENSORLANG-NOTE"`, y `strokes`/`procedure` como arreglos JSON
    (los conserva: trazos serializados y procedimiento numerado en
    vez de perderse en `""`).
  - Las notas guardadas por la GUI vieja de MathNote (toda la salida
    formateada en `result` y `procedure` vacío) se separan al leer:
    `result`, `procedure`, `numeric` y `engine` quedan como campos
    del modelo, igual que los devuelve `run.math`.
  - Al escribir, `numeric`/`engine` del modelo se persisten como
    claves extra solo si no están vacíos; la GUI de MathNote las
    ignora y sigue abriendo el archivo (verificado con su loader C
    real: una nota de TensorLang con esas claves y `result_tensor`
    carga la primera celda sin error).
- La GUI de MathNote ahora guarda `result`/`procedure`
  estructurados del último run del engine en vez de volcar la
  salida formateada en `result` y dejar `procedure` vacío (y los
  conserva al re-guardar una nota cargada). Su README describe por
  fin el formato real (`TENSORLANG-NOTE`, `strokes` como string
  JSON del lienzo, `procedure` string numerado).

## 1.3.0 — 2026-12-20

- **Slices con paso**: `[inicio:fin:paso]` en listas, `stringt` y
  tensores (p. ej. `[::-1]` invierte, `[::2]` saltea). Paso negativo
  cuenta para atrás estilo Python; paso `0` es error limpio. En
  tensores el paso también atraviesa el autograd (el backward
  esparce el gradiente en las mismas posiciones).
- **`count`/`contar`**: en `stringt` cuenta ocurrencias sin solapar
  (`"aaa".count("aa")` → 1; texto vacío es error), en listas cuenta
  elementos iguales al valor, y en tensores elementos iguales al
  número.
- **`vision`**: lee **PNG entrelazado (Adam7)**, **PPM/PGM de 16 bits**
  (binario big-endian y texto, escalados a 8 bits) y **JPEG baseline**
  (decoder propio: SOF0/Huffman, gris o YCbCr 4:4:4/4:2:2/4:2:0/4:1:1,
  intervalos de reinicio RST). El JPEG progresivo sigue sin soporte
  (error claro) y guardar JPG tampoco. Fixtures reales generados con
  Pillow en `tests/fixtures/` (validados contra Pillow).
- **`cuda.count()`/`cuda.dispositivos()`**: cantidad de dispositivos
  CUDA detectados; `cuda.info()` suma la línea `dispositivos:`.
- **CLI**: `tensorlang run <archivo.tlang>` como alias de pasar el
  archivo directo (en el REPL sigue siendo `/run`).

## 1.2.0 — 2026-12-20

- **Soporte CUDA opcional** (`--features cuda`, `cudarc` con
  `dynamic-loading` + NVRTC): kernels de matmul tiled, elementwise y
  reducciones compilados en runtime, sin toolkit para compilar.
  Despacho automático desde `Tensor::matmul`/`elementwise`/`reduce`
  por tamaño, con **fallback total a CPU** (sin GPU/driver igual
  corre todo, y los errores como división por cero siguen siendo
  errores claros). Precisión f64 por defecto;
  `TENSORLANG_CUDA_F32=1` activa kernels f32 aproximados (más
  rápidos en T4/GeForce). El binario por defecto sigue sin
  dependencias.
- Librería `cuda` (`collect cuda`): `available()`, `enabled()`,
  `enable()`/`disable()` en runtime, `compiled()`, `name()`,
  `precision()` e `info()` (con alias en español).
- Ejemplo `examples/cuda.tlang` (CPU vs GPU en vivo) e instrucciones
  para Google Colab (T4) en el README. Ojo: en la máquina de
  desarrollo no hay GPU, así que la verificación en hardware real
  queda para la corrida en Colab del usuario.

## 1.1.0 — 2026-12-19

- `stringt` indexable: `"hola"[1]` → `"o"`, slices `"hola"[1:3]`,
  índices negativos y clampeo como en listas (sobre caracteres).
- `vision` lee y escribe **PNG** de 8 bits sin entrelazar (inflate
  DEFLATE propio, filtros None/Sub/Up/Average/Paeth, paleta incluida);
  encoder PNG con bloques almacenados. JPG sigue sin soporte.
- `tensorlang --version` (y `-V`); `--help` actualizado.
- CI en GitHub Actions (Windows + Ubuntu: fmt, clippy `-D warnings`
  y tests) y captura de la GUI en el README.

## 1.0.0 — 2026-12-19

Primera versión estable de TensorLang.

### Lenguaje y CLI

- Intérprete completo: `let`, funciones, `when`/`these`/`didnt`, `model { }`,
  `collect` (proxy lazy), bucles `for`/`while` con `step`, `assert`,
  <end> obligatorio, errores con línea y límites de estabilidad
  (recursión, pasos de bucle, tamaños) con mensajes claros, sin panics.
- REPL interactivo con comandos shell estilo VMC: `/run <archivo>`,
  `/list files`, `/cd <ruta>`, `/help`, `/exit`, encadenables con `&&`.
  Alias de librería estilo Python: `collect time alias tm`.
- Archivos con `open(ruta[, modo])` estilo Python (sin `with`): modos
  `r`/`w`/`a`/`x` con modificadores `t`/`b`/`+`, `write(handle)` que
  vuelca el contenido restante, cierre automático al terminar.

### Tensores, autograd y modelos

- Tensores con broadcast/matmul/reducciones y operaciones diferenciables
  (`var`, `backward`, Adam, clipping, BCE).
- Transformer completo: atención simple y multi-cabeza, bloques causales,
  embeddings, layernorm/gelu/softmax diferenciables.
- Tokenizer BPE propio (`collect bpe`) y configuraciones con
  `collect constructors`.

### Librerías (`collect`)

- `computer`, `time`, `paths`, `processing`, `notebooks`, `python`,
  `hugging_face`, `data`/`datos`.
- `vision`: imágenes BMP/PPM a tensor, operaciones y descripción simple
  (PNG/JPG todavía no soportados).
- `geometry`: vectores y figuras 1D/2D/3D, cuaterniones y rotaciones.
- `hiperbolic`: geometría hiperbólica en los cuatro modelos clásicos,
  geodésicas, defecto angular, paralelismo no euclidiano e isometrías.
- `metrics`: pérdidas, perplejidad, salud del entrenamiento, rendimiento,
  calidad de generación (exact match, CER/WER, BLEU/ROUGE, distinct),
  datos/tokenizer y métricas de clasificación.

### GUI e instalador

- GUI GTK4 en C (editor con resaltado, salida en vivo, shell integrada en
  el menú hamburguesa → **Shell**, botón de copiar por icono).
- Instalador Inno Setup con CLI + GUI + runtime GTK completo
  (61 DLLs de MSYS2 UCRT64, loaders y tema de iconos Adwaita),
  verificado lanzando una copia limpia sin el PATH de MSYS2.

### Calidad

- 412 tests pasando (0 fallidos, 3 ignorados de red), `cargo fmt` limpio
  y `clippy -D warnings` en verde; `scripts/check.ps1` como gate único
  (formato + clippy + tests + smoke de la GUI).

### Límites conocidos

- Sin GPU; `vision` no lee PNG/JPG; `input()` dentro de la GUI lee EOF;
  los ejemplos de entrenamiento reentrenan en cada corrida.
