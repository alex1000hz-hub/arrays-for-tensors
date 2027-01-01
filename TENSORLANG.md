# TensorLang — Documento único completo (para IAs y humanos)

> **Documento único y autocontenido sobre el lenguaje TensorLang (1.6.x).**
> Subilo tal cual a Claude, ChatGPT u otro modelo: contiene la sintaxis
> completa, los builtins, los tensores con autograd, las 20 librerías con
> su API, comandos CLI/REPL, ejemplos ejecutables completos y los errores
> típicos a evitar. No hace falta ningún otro archivo para generar
> programas TensorLang correctos.
>
> Versión documentada: release estable **1.6.0** más el trabajo posterior
> de la **1.6.1 en desarrollo** (`compiled`/`assembly`, interpolación
> `i"..."`, diccionarios literales, `export`, REPL persistente,
> `<<configs>>`, `vision.live.on()`), todo incluido abajo.

## Cómo usar este documento (instrucciones para la IA)

- Generá programas `.tlang` completos y ejecutables: **todo programa
  termina con una línea `<end>` sola**; sin ella el parser da error y no
  corre nada.
- Las sentencias se separan por **salto de línea** (no hacen falta `;`).
  Comentarios con `//` de una línea. La primera línea puede ser el
  shebang `#!/usr/bin/env tensorlang`.
- **No uses sintaxis de Python/PyTorch**: acá no hay `if`/`elif`/`else`
  (es `when`/`these`/`didnt`), no hay `print` (es `write`), no hay
  clases, no hay llaves de diccionario estilo JSON (es `model {}` o
  `{ clave := valor }`), y las librerías se traen con `collect <lib>`.
- Respetá las "Reglas de oro" de la sección 1: ahí están todos los
  errores típicos de quien viene de Python.
- Preferí ejemplos de este documento y de las secciones de librerías:
  cada snippet debería correr tal cual (con `collect` previo cuando
  corresponda).

## Índice

1. Reglas de oro y errores típicos (leé esto primero)
2. CLI, REPL, GUI e instalación
3. El lenguaje core: tipos, variables, funciones, control de flujo, texto y listas
4. Tensores y autograd (entrenar)
5. Lenguaje avanzado: imports `of`, interpolación, diccionarios, comprehensions, `export`, `<<configs>>`, tests inline, `const`, `compiled`/`assembly`
6. Librerías completas (las 19, con API y ejemplos)
7. Proyectos completos de ejemplo (ejecutables)
8. Mapa rápido Python/PyTorch -> TensorLang
9. Seguridad, límites duros y errores

---
## 0. Para la IA: spec compacta (LEER PRIMERO)

> Si sos un modelo de lenguaje: **esta sección es tu fuente de verdad
> operativa**. Con ella alcanza para generar código correcto; el resto
> del documento es la referencia completa con ejemplos. Frases cortas,
> sin ambigüedad, alto nivel de detalle donde importa.

```yaml
language:
  name: TensorLang
  version: "1.6.x (estable 1.6.0 + desarrollo 1.6.1)"
  extension: ".tlang"
  paradigm: "imperativo, orientado a tensores/IA, autograd propio"
program:
  terminator: "una linea sola con <end> al final (obligatorio)"
  statement_separator: "salto de linea"
  semicolons: "no se usan"
  comments: "// hasta fin de linea"
  shebang: "primera linea opcional: #!/usr/bin/env tensorlang"
  run: "tensorlang archivo.tlang"
  check_without_running: "tensorlang check archivo.tlang"
  run_inline_tests: "tensorlang test archivo.tlang"
keywords:
  let: "declara variable o funcion"
  const: "constante (reasignar o redeclarar con let = error)"
  tree: "funcion con contrato de tipos y needs/gives"
  when: "if"
  these: "elif (va pegado tras el bloque when: `} these cond {`)"
  didnt: "else (va pegado: `} didnt {`)"
  for: "loop por rango `for i in a..b [step k]` o por iterable `for x in xs`"
  while: "loop mientras cond sea true"
  break: "sale del loop"
  continue: "siguiente vuelta"
  return: "devuelve de una funcion"
  model: "`model { campo := valor }` (bloque o literal de expresion)"
  collect: "importa libreria lazy: `collect <lib> [alias <corto>]`"
  of: "import selectivo: `of <lib> collect a, b alias x` / `of <lib> collect *`"
  from: "alias de `of`"
  export: "`export \"hermano.tlang\"` ejecuta ese archivo en el mismo interprete"
  test: "`test \"nombre\" { ... }` no corre en corrida normal; corre con `tensorlang test`"
  compiled: "bloque/llamada por la etapa de compilacion; fija el modo de la funcion"
  assembly: "mini-VM de registros rax..rdx: mov/add/sub/print"
  launch: "ejecuta bloque { } o stringt de codigo en el scope actual (como exec)"
  trial: "try: trial { } error <categoria> [as var] { } error e { } final { } (como except/finally)"
  configs_block: "`<<configs>>` ... `/environment` ... `<<end>>` imprime entornos"
types:
  number: "entero (i64)"
  decimal: "flotante (f64)"
  stringt: "texto UTF-8 entre comillas dobles"
  bool: "true / false"
  nil: "valor nulo (literal contextual `nil`; ej. fin de stream)"
  lista: "lista heterogenea (List); `lista(...)` builtin alias `list`"
  tensor: "tensor numerico (literal anidado o tensor(...)); variable diferenciable = var(...)"
  model: "diccionario ordenado de campos, acceso `.campo`"
  imagen: "handle de vision (Value::Image); props ancho/alto/canales/ruta"
  video: "stream de live.on (Value::LiveVideo); props total/posicion/restan/ruta/ancho/alto/cerrado"
  archivo: "handle de open(...)"
  formato: "handle de formats"
  tokenizer: "handle de bpe"
  libreria: "proxy lazy de collect"
  funcion: "NativeFn de una libreria"
literals:
  int: ["42", "0xFF", "0b1010", "0o17"]
  float: ["1.75", "0.01", "1e-5"]
  string: '"texto con \n \t \" escapes"'
  interpolated_string: 'i"hola [expr] [[ = corchete literal, formato [x:.2f]"'
  bool: ["true", "false"]
  list_or_tensor: "[1, 2, 3] ES tensor 1D si es numerico; lista(...) fuerza lista"
  dict: "{ clave := valor, otra := [1,2] }  (fusion con +, gana la derecha)"
operators:
  arithmetic: "+ - * / ** @   (@ = matmul; + - * / ** elemento a elemento con broadcasting)"
  comparison: "== != < > <= >="
  logic: "&& || !   (solo sobre bool)"
  unary_minus: "-x"
  membership_index: "x[i], x[i, j], slices x[a:b] y x[a:b:paso] (fin exclusivo, paso negativo ok, 0 = error)"
  calls_methods: "f(args), x.metodo(args), x.propiedad (SIN parentesis), x.campo"
  assignment: "x = expr  (solo variable EXISTENTE; sin let = error si no existe)"
builtins_core:
  "write(args...) -> nil": "imprime args separados por espacio + newline; write() = linea vacia"
  "input([prompt]) -> stringt": "lee una linea (BLOQUEA; evitar en proyectos batch)"
  "open(ruta[, modo]) -> archivo": "modo r|w|a|x con t|b|+ (ej. rb+); metodos read/readline/write/seek/tell/close; props name/mode/closed"
  "lista(...)/list(...) -> lista": "lista garantizada (vacia o heterogenea)"
  "assert(cond[, mensaje]) -> nil": "corta con error si cond no es true"
  "semilla(n)/seed(n) -> nil": "siembra el RNG global (rand/randn/shuffle/dataloader)"
  "adamw(params, lr[, weight_decay]) -> optimizer": "alias de adam"
  "rmsprop(params, lr[, alpha[, epsilon[, weight_decay]]]) -> optimizer": "opt.step()/opt.zero_grad()"
  "sgd(params, lr[, momentum[, weight_decay]]) -> optimizer": "SGD como objeto (distinto de sgd_step)"
tensor_constructors:
  "tensor(x[, f32|f64]) -> tensor": "desde literal/lista/numero"
  "zeros(...)/ones(...)/rand(...)/randn(...)": "dims como args `zeros(2, 3)` o lista `ones([2, 2])`"
  "eye(n) -> tensor": "identidad"
  "arange(...) -> tensor": "secuencia"
tensor_api:
  props: "shape (tensor 1D de dims), ndim, numel, dtype, device, T (traspuesta)"
  methods: "reshape(...), transpose(), sum(), mean(), min(), max(), abs(), sqrt(), exp(), log(), relu(), gelu(), sigmoid(), softmax(), clone(), detach(), argmax(), item(), summary()/resumen(), to(f32|f64|cuda), cpu(), count(x)"
  note: "min/max totales o por eje; .item() extrae escalar; .to(\"cuda\") requiere binario --features cuda"
autograd:
  "var(x) -> variable": "x tensor o numero; .grad lee gradiente; loss.backward()"
  "linear_var(in, out) -> variable": "matriz [out, in] inicializada (usar con .T)"
  "mse(pred, target), cross_entropy(logits, targets), binary_cross_entropy(logits, targets) -> escalar diferenciable": ""
  "adam(params, lr[, weight_decay]) -> optimizer": "opt.step(), opt.zero_grad(), opt.set_lr(x)->anterior, opt.lr()"
  "sgd_step(params, lr), zero_grad(params)": "paso SGD y limpieza de gradientes"
  "clip_grad(params, max_norm), grad_norm(params) -> number, num_params(params) -> number": ""
  "gather(tabla, ids)": "lookup de embeddings diferenciable"
  "save_params(ruta, [vars]) -> true": "guarda pesos JSON; EFECTO: quema frames live (ver libraries.vision.burn)"
  "load_params(ruta, [vars]) -> true": "recarga pesos en las variables"
  "guardar_int8(ruta, [vars]) / cargar_int8": "idem int8 (uso: collect optimizers); tambien quema frames al guardar"
strings_api:
  props: "len (nro de caracteres), vacia/empty (bool)"
  methods: "upper/mayusculas, lower/minusculas, trim/sin_espacios, trim_start, trim_end, lines/lineas, split/dividir(sep), contains/contiene, starts_with/empieza_con, ends_with/termina_con, index_of/indice, count/contar, replace/reemplazar(a,b), repeat/repetir(n), to_number/a_numero, chars/a_lista, join/unir(sep) sobre listas"
lists_api:
  literal_ojo: "[1,2,3] numerico = tensor; para lista usar lista(1,2,3); `lista().push(x)` acumula"
  props: "len, vacia/empty"
  methods: "push/agregar, insert/insertar(i,v), remove/quitar(i), flatten/aplanar, concat/concatenar, reverse/reverso, sort/ordenar, contains/contiene, index_of/indice, count/contar, join/unir(sep), take/tomar(n), skip/saltar(n), first/primero, last/ultimo"
  note: "los metodos devuelven lista NUEVA (no mutan): asignar el resultado"
model_api:
  decl: "model { campo := valor } tambien como expresion { campo := valor }"
  access: "m.campo (error si no existe); m.keys()/m.values() -> lista; m.len -> number (si hay campo len, manda el campo)"
  merge: "a + b (gana la derecha); seccion model.configs{} se fusiona al declarar; precedencia configs > general > plano"
functions:
  let: "let f(a, b) { ... return expr }  |  let f { ... }  (0 args sin parentesis)"
  tree: "tree f(a: tipo, ...) -> tipo { ... } | needs EXPR (sobre entradas) / gives EXPR (out = retorno)"
  scope_note: "sin return explicito una funcion devuelve nil"
  limit: "recursion maxima 25 (usar loops)"
control_flow:
  when: "when c { } these c2 { } didnt { }"
  for_range: "for i in a..b { }  (b exclusivo) | for i in a..b step k/paso k"
  for_in: "for x in iterable { }  iterable: lista | tensor 1D | stringt (caracteres) | video (frames, streaming)"
  while: "while c { }"
  comprehensions: "[expr for x in xs (if cond)] anidables multi-for multi-if; la variable no fuga; sobre video DRENA"
  break_continue: "break / continue de loop"
imports:
  collect: "collect <lib> [alias <name>]  (lazy: no carga nada hasta acceder a un miembro)"
  of_collect: "of <lib> collect m1, m2 alias x  |  of <lib> collect *  (comodin = todos los miembros)"
  of_export: "of \"archivo.tlang\" export fn1, fn2 [alias x] (solo funciones let/tree, sin ejecutar el resto)"
  export_stmt: "export \"hermano.tlang\" (misma carpeta via __here__ o absoluta; anti-ciclos 16)"
  short_names: "tras collect, formas cortas sin prefijo: os(), live.on(...), burn.video(...)"
  magic_vars: "__here__ = carpeta del .tlang actual (stringt)"
libraries_index:
  computer: "os(), arch(), cores(), hostname(), processor(), gpu.*, cuda.*, env(k[,def]), cwd(), home(), temp(), user(), pid(), info(), disk_memory([ruta]) -> model{ruta,total,libre,libre_total,usado,porcentaje_usado,ram_total,ram_libre}, uptime() -> number(segundos), bateria() -> model{porcentaje,cargando,disponible}"
  cuda: "available(), enabled(), enable(), disable(), compiled(), name(), count(), memory(), precision(), info() (sin --features cuda: false/vacio, sigue CPU)"
  bpe: "new(), load(ruta), train(texto, vocab), train_file(ruta, vocab); tok.encode/encode_strict/decode/decode_strict/vocab_size()/token()/id()/contains()/merges()/merge_rules()/save(ruta); props vocab/tokens"
  tokenizer: "alias de bpe: bpe(), load(), new(), train(), train_file()"
  transformer: "embedding, positional, embed, linear_layer(in,out), linear(x,w[,b]), softmax, layernorm(x[,eps]), layernorm_params, batchnorm_params, gelu, sigmoid, relu, dropout(x,p) (reescala 1/(1-p), respeta semilla), attention(q,k,v), attention_causal(q,k,v), causal_mask(n), multihead_attention(q,k,v,heads[,causal]), block(x,wq,wk,wv,wo,w1,w2), block_causal(...), block_multihead(...,heads[,causal])"
  paths: "relative, path, normalize, join, dirname, basename, stem, extension, is_absolute, is_relative, with_extension, absolute(ruta[,base]), exists, is_file, is_dir, list(ruta)->model{archivos,carpetas,nombres}, read, write, mkdir, remove(ruta[,recursivo]), metadata(ruta)->model"
  processing: "run(cmd|argv(...)[, opciones model]) -> model{stdout,stderr,returncode,success,cmd,timed_out}, check, output, call, which(prog)->ruta o \"\", argv(...), env(k,v,...)"
  notebooks: "file(ruta, modo, nota), count(ruta), cell(ruta, i), eval(formula), run.math(nota)"
  python: "version(), path(), file(ruta); bloques python.exect = ( codigo ) con timeout AFT_PYTHON_TIMEOUT"
  time: "time() -> decimal (unix), sleep(segundos), fecha([ts]) -> model{anio,mes,dia,hora,minuto,segundo,dia_semana(0=lunes)} UTC, formatear(ts, patron %Y%m%d%H%M%S%y%j%%), desde_texto(texto[, patron]) -> decimal, cronometro() -> transcurrido()/reiniciar()/vuelta()/duracion_modelo() (propiedad transcurrido), duracion(segundos) -> model{dias,horas,minutos,segundos,total_segundos}"
  hugging_face: "whoami/user(), datasets(), dataset(id), models(), model(id), spaces(), space(id), file(...), download(...), url(repo, archivo); aliases hf/HuggingFace/huggingface/charge/Charge"
  data: "csv(ruta), csv_text(texto), shuffle(x[,semilla]), split(datos, fraccion[,semilla]), secuencias(ids,largo[,paso]), one_hot(ids,depth), normalizar(t), aplicar(x,media,desv), dataloader(...)->lote()/reiniciar()/len()/estado()/epoch()/lotes_restantes(), a_json(valor)/to_json, desde_json(texto)/from_json, guardar_json(valor,ruta), leer_json(ruta)"
  formats: "formats(nombre[,ext]) -> formato (magic<=8B), formato(...), nuevo/new(nombre[,ext]), reservadas(), es_reservada(ext); metodos guardar/guardar_int8/cargar/es_valido; props extension/nombre"
  constructors: "training/model/data/optimizer/tokenizer/chat (overrides parciales con defaults validados), describe(cfg)"
  vision: "load(ruta), create(w,h), from_tensor(t,w,h[,c]), save(img,ruta), describe(img), stats(img), tensor(img), tensor_norm(img), histogram(img), free(img), memoria(), live.on(fuente), burn.video(x); img: rotar([grados])/rotate, invertir(), contraste(factor)/contrast, + resize/crop/flip/brightness/blur/edges"
  geometry: "punto/punto3, suma, resta, escala, norma, normalizar, producto_punto, distancia, punto_medio, angulo_entre, grados_a_radianes,radianes_a_grados, intervalo, dentro_intervalo, interseccion, circulo, rectangulo, triangulo, segmento, dentro_*, se_cruzan, rotar, esfera, caja, trasladar, quaternion, q_*, desde_eje_angulo, a_eje_angulo, girar, girar_eje, desde_euler, a_euler, slerp"
  hiperbolic: "sinh/cosh/tanh + inversas, distancia_disco/punto_medio_disco/punto_en_geodesica/geodesica/extremos/paralelas_asintoticas/ultraparalela/angulos_triangulo/area_triangulo/area_poligono/angulo_paralelismo, distancia_semiplano/geodesica_semiplano, distancia_klein, conversiones disco<->semiplano<->klein<->hiperboloide, isometria_disco(+inversa), trasladar/escalar/invertir semiplano, triangulo_lados/triangulo_angulos"
  metrics: "sinh/cosh/tanh+inversas, media, promedio_ventana, perplejidad, bits_por_caracter/byte, gap, accuracy(+topk), entropia, mejor_val, grad_norm, norma_tras_clip, porcentaje_clip, norma_pesos, ratio_actualizacion, contar_explosiones, varianza, desviacion, pendiente, lr_cosine, lr_escalones, lr_exponencial, eval, split, pasos/tokens_por_segundo, eta, num_params, memoria_params, tamano_checkpoint, flops, epocas, tokens_vistos, exact_match, accuracy_por_categoria, accuracy_por_longitud, cer, wer, bleu, rouge_l, rouge1, palabras_validas, formato_correcto, longitud_promedio, porcentaje_al_limite, tasa_repeticion, distinct1/2, perplejidad_media, tokens_por_caracter, porcentaje_desconocidos, tokens_por_ejemplo, duplicados, fuga, distribucion_tokens, vocab_usado, error_absoluto_medio, precision, recall, f1, precision_macro, recall_macro, f1_macro, metricas_macro (desde matriz cuadrada), metricas_clasificacion, matriz_confusion, f1_palabras, f1_qa"
  optimizers: "prune/podar, ema_crear/crear_ema, ema_update/actualizar_ema, ema_apply/aplicar_ema, ema_restore/restaurar_ema, dropout, guardia, actualizar, parar, restaurar_mejor, cuantizar, desquantizar, guardar_int8, cargar_int8, a_f32, count_params/contar_parametros, resumen, tamano_bytes/tamano"
  zipper: "comprimir(origen, destino)/compress -> model{destino,entradas,bytes_entrada,bytes_zip}, descomprimir(zip, carpeta)/extract -> model{carpeta,entradas,bytes_salida} (anti zip-slip), listar(zip) -> model{entradas[{nombre,tamano,comprimido,es_carpeta}],total,bytes_entrada,bytes_zip}, leer(zip, entrada) -> stringt; escritura stored, lectura stored/deflate"
vision_live_and_memory:
  open: "live.on(fuente) o vision.live.on(fuente) -> video; fuente: stringt ruta (video | carpeta de imagenes | imagen suelta | .avi) o lista de rutas stringt"
  buffer: "live.on(fuente, buffer=N) o {buffer := N} o numero pelado: precarga N frames por adelantado (0 = al vuelo, default); posicion() cuenta entregados, no precargados"
  sources: "mp4/mov/mkv/webm -> ffmpeg del PATH (pipe rawvideo); .avi MJPEG/DIB -> decoder propio sin ffmpeg; carpeta -> imagenes ordenadas por nombre"
  siguiente: "video.siguiente()/next() -> imagen | nil (nil = fin; comparar con == nil)"
  iterate: "for f in video (streaming de a uno; break deja posicion a mitad) | comprehension (drena todo)"
  counts: "video.total()/total, posicion()/posicion, restan()/restan (-1 si total desconocido)"
  drain: "video.todos()/all() -> lista de frames restantes"
  rewind: "video.reiniciar()/rewind()/reset() -> true (ffmpeg: relanza el proceso)"
  close: "video.cerrar()/close() -> true (siguiente() tras cerrar = error)"
  burn_manual: "vision.burn.video(video|frame|lista|ruta) | burn.video(x) | save.frames(x) | video.quemar() -> number quemados (libera RAM, no cierra el stream)"
  burn_auto: "save_params(...) y guardar_int8(...) queman TODOS los frames entregados por streams live abiertos al guardar (no tocan imagenes de vision.load)"
  free: "img.liberar()/free()/soltar() o vision.free(img) -> bool (true=estaba; dos veces seguidas = false, no error)"
  memoria: "vision.memoria() -> number (bytes de pixeles vivos en el registro de imagenes)"
  leak_rule: "sin liberar/quemar, CADA frame/derivada queda en RAM hasta el fin del programa (720p RGB ~2.6 MiB/frame)"
  image_formats: "lectura: BMP, PPM/PGM, PNG 8b, JPEG baseline (progresivo = error). escritura por extension: .bmp .ppm .pgm .png (NO jpg)"
  image_methods: "tensor(), tensor_norm(), gray(), rgb(), resize(w,h), crop(x,y,w,h), flip_h(), flip_v(), brightness(f), blur(r), edges(), pixel(x,y), set_pixel(x,y,valor), mean(), describe(), stats(), histogram(), clone(), save(ruta), liberar(); props ancho/alto/canales/ruta"
compiled_assembly:
  compiled_block: "compiled { ... } (chequeo div/mod por cero literal ANTES de ejecutar)"
  compiled_call: "compiled(f(args)) fija a f como compilada; llamarla directo despues = error de modo (y viceversa)"
  assembly: "assembly { mov rax, 40 | add rax, 2 | sub rax, 1 | print rax }  (rax..rdx, enteros)"
cli:
  commands: ["tensorlang archivo.tlang", "tensorlang check archivo.tlang", "tensorlang test archivo.tlang", "tensorlang <<configs>> [/environment]", "tensorlang --version|--help"]
  repl_shell: ["/run <archivo>", "/export <archivo>", "/configs", "/environment", "/list files", "/cd <ruta>", "/help", "/exit"]
  repl_chaining: "&& encadena comandos shell; el estado persiste entre bloques <end>"
limits:
  recursion_maxima: 25
  loop_steps_max: 1000000
  string_chars_max: 1000000
  list_items_max: 1000000
  tensor_elements_max: 10000000
  parse_depth_max: 128
errors:
  format: "stderr: Error en linea N: <mensaje> ; exit != 0 ; nunca panic"
  check_first: "ante la duda: tensorlang check <archivo> separa sintaxis de corrida"
```

### Gramática mínima (esqueleto)

```text
programa   := sentencia* "<end>"
sentencia  := "let" IDENT [":" tipo] "=" expr
            | "const" IDENT "=" expr
            | IDENT "=" expr
            | "let" IDENT "(" params ")" bloque
            | "let" IDENT bloque                       (0 args)
            | "tree" IDENT "(" params ")" ["->" tipo] [needs expr] [gives expr] bloque
            | "when" expr bloque ("these" expr bloque)* ["didnt" bloque]
            | "for" IDENT "in" expr bloque             (rango a..b [step expr] | iterable)
            | "while" expr bloque
            | "return" [expr] | "break" | "continue"
            | "model" bloque                           (declara el model del scope)
            | "collect" IDENT ["alias" IDENT]
            | "of" (IDENT | string) "collect" lista_miembros
            | "export" string
            | "test" string bloque | "compiled" (bloque | "(" expr ")") | "assembly" bloque_asm
            | "<<configs>>" ("/environment")* "<<end>>"
            | expr
bloque     := "{" sentencia* "}"
expr       := literal | IDENT | "(" expr ")" | i"..." | "{" campo ":=" expr, ... "}"
            | "[" expr, ... "]"
            | "[" expr "for" IDENT "in" expr ("for" IDENT "in" expr | "if" expr)* "]"
            | expr binop expr | unop expr | expr "(" args ")" | expr "." IDENT
            | expr "." IDENT "(" args ")" | expr "[" indices/slices "]"
```

### Contrato de respuesta (para la IA que genera proyectos)

1. Devolvé **código TensorLang completo y ejecutable**, no pseudocódigo
   ni Python disfrazado. Si incluís explicación, va **fuera** del bloque
   de código.
2. Todo programa termina con `<end>` en su propia línea. Nada de
   `;`, nada de `if/elif/else`, nada de `print`, nada de clases.
3. `collect` arriba de todo lo que se use; `semilla(42)` si hay azar y
   la salida debe ser reproducible; rutas junto al script con
   `paths.join(__here__, ...)`.
4. Entrenamiento = `var`/`linear_var` + loop
   `forward -> loss -> backward() -> opt.step() -> opt.zero_grad()` +
   `save_params(...)` al final de cada checkpoint (quema los frames).
5. Video = `live.on(ruta)` + `siguiente()`/`for f in video`, liberando
   con `liberar()` o quemando con `burn`/`save_params` para no explotar
   la RAM (un frame 720p son ~2,6 MiB que quedan vivos si no liberás).
6. Verificá mentalmente contra la spec YAML de arriba antes de
   responder: firmas exactas, nombres de librería exactos, propiedades
   sin paréntesis (`x.len`, `img.ancho`, `video.total`).

---
## 1. Reglas de oro y errores típicos

1. **`<end>` obligatorio al final.** Todo archivo `.tlang` termina con
   una línea que contiene solo `<end>`. En el REPL interactivo, cada
   bloque también se cierra con `<end>` en su propia línea (el estado
   persiste entre bloques).
2. **Condicionales:** `when cond { ... } these cond2 { ... } didnt { ... }`.
   No existen `if`, `elif` ni `else` como sentencias (el `if` solo va
   dentro de una comprehension: `[x for x in xs if x > 2]`).
3. **Funciones:** `let nombre(a, b) { ... return valor }`; con cero
   argumentos también vale `let nombre { ... }` (sin paréntesis).
   Contrato de tipos con `tree nombre(a: tipo) -> tipo { ... }` y
   `needs`/`gives` (sección 3). No hay lambda: definí una función `let`.
4. **Variables:** se declaran con `let` (con tipo opcional:
   `let x: decimal = 1.5`). Asignar sin `let` una variable que no existe
   es error; las variables del `for` y del cuerpo viven en el scope del
   loop (persisten entre vueltas y se descartan al salir). `const NOMBRE
   = valor` no se puede reasignar ni redeclarar con `let`.
5. **Listas vs tensores:** un literal de listas numéricas anidadas ES un
   tensor (`[1, 2, 3]` es un tensor 1D, `[255, 0, 0]` también). Para una
   lista garantizada, heterogénea o vacía, usá el builtin `lista(...)`
   (alias `list`).
6. **`nil` es literal:** el fin de un stream se chequea con
   `frame == nil` (devuelve `nil` el `siguiente()` de un video, entre
   otros). `write(nil)` imprime una línea vacía. Si el usuario define
   su propia variable `nil`, esa manda.
7. **Texto:** las cadenas van entre comillas dobles y se concatenan con
   `+`. Interpolación con `i"texto [expresion]"` (corchetes `[]`, escape
   `[[` para corchete literal, formato `:.Nf` solo decimales).
8. **Rutas:** relativas = relativas a la carpeta de trabajo actual.
   Para rutas junto al script: `paths.join(__here__, "archivo")`.
9. **Determinismo:** `rand`/`randn`/`shuffle`/dataloaders usan el RNG
   global; llamá `semilla(n)` (alias `seed`) al principio si la salida
   debe ser reproducible entre corridas/máquinas.
10. **`input(...)` bloquea** esperando teclado: solo en programas
    interactivos. Para proyectos batch/generados, evitá `input`.
11. **Importar es lazy:** `collect <lib>` solo registra el proxy; recién
    al acceder a un miembro (`lib.miembro`) se carga esa parte. Tras el
    collect valen las formas cortas (`os()`, `env(...)`) junto a las
    completas (`computer.os()`).
12. **Tensores:** broadcasting automático y matmul con `@`. Mezclar un
    tensor en CUDA con uno en CPU en una operación es **error**: igualá
    dispositivos con `.to("cuda")`/`.cpu()` (requiere binario compilado
    con `--features cuda`; sin eso, error claro y todo sigue en CPU).
13. **Modelos/diccionarios:** los campos se acceden con `.campo`; un
    campo inexistente es error. `cfg.keys()`, `cfg.values()` y `cfg.len`
    son utilidades builtin si no hay un campo con ese nombre (el campo
    siempre manda). Fusión con `+`: gana la derecha.
14. **Video (`live.on`)**: `for frame in video` consume el stream en
    streaming (un `break` deja la posición a mitad); una comprehension
    lo drena hasta el final. mp4/mov/mkv necesitan `ffmpeg` en el PATH;
    AVI MJPEG, carpetas de imágenes, listas de rutas e imágenes sueltas
    no.
15. **Imágenes:** `vision` decodifica BMP sin comprimir, PPM/PGM, PNG 8
    bits y JPEG **baseline** (el progresivo da error claro). Al guardar,
    la extensión manda y solo puede ser `.bmp`, `.ppm`, `.pgm` o `.png`
    (JPEG no se escribe).
16. **Límites que cortan con error limpio** (sin colgarse): recursión
    25, pasos de bucle 1.000.000, texto 1M caracteres, listas 1M ítems,
    tensores 10M elementos, profundidad de parseo 128. Los errores
    salen por stderr como `Error en línea N: <mensaje>`, exit != 0.
17. **`compiled` fija el modo por función**: una función llamada vía
    `compiled(f())` no se puede llamar después directo (y al revés);
    el error lo explica. Los builtins no tienen modo.

---

## 2. CLI, REPL, GUI e instalación
## Cómo correr un programa

El CLI está instalado como comando `tensorlang` (en una terminal
nueva). Desde cualquier carpeta:

```sh
tensorlang                  # interactivo: escribí el programa y terminalo con <end>
tensorlang hola.tlang       # ejecutar un archivo (debe terminar siempre en <end>)
tensorlang --help           # ayuda
```

En modo interactivo aparece el banner AFT y un prompt `>>>`: cada
línea se acumula (el prompt pasa a `...`), y al escribir `<end>` sola
en una línea el programa se compila y se ejecuta en el momento. Ahí
mismo podés escribir otro programa y terminarlo con otro `<end>`.
Para salir: Ctrl+D (en Windows, Ctrl+Z y Enter).

Desde la raíz del proyecto también vale la forma de desarrollo:

```sh
cargo run -- examples/base.tlang
```

Todo programa `.tlang` termina siempre con `<end>`; sin esa línea el
parser da error y no se ejecuta nada.

### Errores

Los errores salen por stderr con el formato `Error en línea N: <mensaje>`
(los de sintaxis/lex también usan ese formato). El número es la línea
del token o del statement donde ocurrió el fallo, y el mensaje dice
qué pasó y qué se esperaba, por ejemplo:

```text
Error en línea 2: Variable no definida: 'z' (se esperaba que existiera)
Error en línea 2: Índice 5 fuera de rango para la forma [2] (el índice debe ser 0 <= i < 2)
```

### GUI (GTK4 en C)

En `gui/` hay una ventana GTK4 escrita en C (editor +
salida) para no depender de la consola: `.\gui\run.ps1` la compila y
abre (usa el MSYS2 UCRT64 de `E:\msys64-gtk` en esta máquina).

## Instalación

Desde el repositorio, instalación de la CLI (queda en
`%USERPROFILE%\.cargo\bin\tensorlang.exe`):

```sh
cd E:\tensorlang
cargo install --path . --force
```

Instalador .iss (requiere Inno Setup):
`installer/tensorlang.iss` instala la CLI
(`tensorlang.exe`) y la GUI (`tensorlang-gui.exe`) en el directorio de
instalación que el wizard elige (por defecto `{pf}\TensorLang`). Ver
`installer/README.md` para compilarlo.

El notebook math (`run.math`) usa el engine Python de MathNote
(SymPy/NumPy/JAX) y es opcional; no se incluye en el instalador.

### Comandos (resumen)

```sh
tensorlang                       # REPL interactivo (bloques cerrados con <end> en su línea)
tensorlang programa.tlang        # ejecutar un archivo (debe terminar en <end>)
tensorlang check programa.tlang  # chequeo estático SIN ejecutar (sintaxis + div/mod por cero literal + funciones no definidas)
tensorlang test programa.tlang   # correr los bloques test "nombre" { ... } del archivo
tensorlang <<configs>>           # versión, ejecutable y entornos instalados junto al binario
tensorlang <<configs>> /environment
tensorlang --version             # TensorLang X.Y.Z
tensorlang --help
```

Shell del REPL (y de la GUI): `/run <archivo>`, `/export <archivo>`,
`/configs`, `/environment`, `/list files`, `/cd <ruta>`, `/help`,
`/exit`. Se pueden encadenar con `&&`. El REPL conserva variables,
funciones, collects y exports entre bloques `<end>`.

**GUI:** hay tres interfaces gráficas (GTK4 "Default", Nuklear y
tkinter/Python, elegibles en el instalador de Windows); todas traen
**Configuraciones -> Environment** con los entornos detectados junto al
exe, y corren el mismo lenguaje. El detalle de instalación está en la
sección "Instalación" de arriba.

---
## 3. El lenguaje core
## Palabras clave y tipos

| Palabra | Uso |
|---|---|
| `write(...)` | Muestra un mensaje / valor en pantalla |
| `input(...)` | Lee texto ingresado por el usuario |
| `open(ruta[, modo])` | Abre un archivo (sin `collect`) y devuelve un handle `archivo` con `read`, `write`, `close`, etc. |
| `let` | Declara variables y funciones |
| `when` | Equivale a `if` |
| `these` | Equivale a `elif` |
| `didnt` | Equivale a `else` |
| `model { }` | Declara un modelo |
| `collect` | Importa una librería como proxy lazy (no carga todo); `collect <lib> alias <corto>` crea un alias estilo Python (`tm.sleep`) |
| `/run`, `/list`, `/cd` | Comandos shell del REPL interactivo y de la GUI; `&&` los encadena |
| `for var in inicio..fin { }` | Loop con fin exclusivo: itera de `inicio` a `fin - 1` |
| `for var in lista { }` | Itera una lista, un tensor 1D o un `stringt` (carácter por carácter) |
| `while cond { }` | Loop mientras la condición sea verdadera |
| `break` / `continue` | Sale del loop / saltea el resto de la vuelta actual |

Los comentarios de una línea se escriben con `//`, y las sentencias se
separan por salto de línea (sin `;`). Todo programa termina siempre
con una línea `<end>`.

| Tipo | Significado |
|---|---|
| `number` | Enteros |
| `decimal` | Decimales (`float`) |
| `stringt` | Texto / letras |
| `archivo` | Handle de un archivo abierto con `open(...)` |
| `imagen` | Imagen de la librería `vision` |

El tipo se puede inferir o declarar explícitamente:

```tlang
let edad = 25
let precio: decimal = 9.99
let nombre: stringt = "Atom"

<end>
```

## Ejemplos cortos

### Variable y `write`

```tlang
let nombre: stringt = "Atom"
write("Hola " + nombre)

<end>
```

Salida:

```text
Hola Atom
```

### Condicional con `when` / `these` / `didnt`

```tlang
let edad: number = 18

when edad == 18 {
    write("Mayor de edad")
} these edad == 17 {
    write("Casi mayor")
} didnt {
    write("Menor de edad")
}

<end>
```

Salida:

```text
Mayor de edad
```

### Función con `let`

```tlang
let saludar(x) {
    write("Hola " + x)
}

saludar("Atom")

<end>
```

Salida:

```text
Hola Atom
```

### Función con contrato `tree`

A diferencia de `let f(...)`, `tree` pone en un solo árbol lo que
recibe y lo que promete devolver. Llamarla con un tipo equivocado
o devolver otro tipo da `Contrato roto en 'f': ...`:

```tlang
tree area(ancho: number, alto: number) -> number {
    return ancho * alto
}

write(area(3, 4))

<end>
```

Salida:

```text
12
```

Con `needs`/`gives` también se pueden pedir formas (se evalúan al
llamar / al retornar; `out` es lo devuelto):

```tlang
tree capa(x, w)
    needs x.shape[1] == w.shape[0]
    gives out.shape == [x.shape[0], w.shape[1]]
{
    return x @ w
}

<end>
```

### Loops con `for` / `while` y asignación sin `let`

La asignación sin `let` muta una variable ya declarada (si no existe, da
error). El scope del loop dura todo el loop, así que el valor asignado en
una vuelta se conserva en la siguiente:

```tlang
let total = 0
for i in 0..5 {
    total = total + i
}
write(total)

<end>
```

Salida:

```text
10
```

- `for var in inicio..fin { }`: el `fin` es exclusivo (`0..5` va de 0 a 4).
  Opcionalmente `for var in inicio..fin step n` (o `paso n`) avanza de `n`
  en `n`, con `n` entero positivo (`for i in 0..10 step 2`). `step`/`paso`
  es contextual: `for step in 0..5` sigue usando `step` como variable.
- `while cond { }` repite mientras `cond` sea verdadera.
- `break` sale del loop y `continue` pasa a la siguiente vuelta.
- `assert(condicion[, mensaje])`: si la condición no es `true`, corta con
  `assert: <mensaje>` (o `assert: la condición es falsa`). Si es verdadera,
  el mensaje ni se evalúa.

### Texto y listas (métodos integrados)

Los `stringt` y las listas tienen métodos sin `collect`. Los nombres
principales están en inglés, con alias en español:

```tlang
let s = "  Hola Mundo  "
write(s.trim())
write(s.trim().upper())
write("a,b,c".split(",").join("-"))

let xs = ["pera", "manzana", "uva"]
write(xs.sort())
write(xs.push("kiwi"))
write(xs.contains("uva"))

for x in xs {
    write(x)
}

for c in "abc" {
    write(c)
}

<end>
```

Salida:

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
```

- Texto: propiedades `len` y `empty`/`vacia`; métodos `upper`/`mayusculas`,
  `lower`/`minusculas`, `trim`/`sin_espacios`, `trim_start`/`recortar_inicio`,
  `trim_end`/`recortar_fin`, `lines`/`lineas` (lista de líneas),
  `split`/`dividir`, `contains`/`contiene`, `starts_with`/`empieza_con`,
  `ends_with`/`termina_con`, `index_of`/`indice` (posición en caracteres,
  `-1` si no está), `count`/`contar` (ocurrencias sin solapar del texto),
  `replace`/`reemplazar`, `repeat`/`repetir`,
  `to_number`/`a_numero` y `chars`/`a_lista`.
- Listas: propiedades `len` y `empty`/`vacia`; métodos `push`/`agregar`,
  `insert`/`insertar` (índice `0..=len`), `remove`/`quitar` (acepta
  negativos), `flatten`/`aplanar` (un nivel; conserva los valores sueltos),
  `concat`/`concatenar`, `reverse`/`reverso`, `sort`/`ordenar`,
  `contains`/`contiene`, `index_of`/`indice`, `count`/`contar`
  (cuántos elementos iguales al valor; en un tensor cuenta elementos
  iguales al número), `join`/`unir`,
  `take`/`tomar`, `skip`/`saltar`, `first`/`primero` y
  `last`/`ultimo`. Los métodos devuelven una lista nueva (no mutan).
- `for x in ...` acepta listas, tensores 1D y `stringt`; sobre un texto
  entrega un carácter (`stringt`) por vuelta.

### Archivos con `open(...)`

`open(ruta[, modo])` es un builtin global (no necesita `collect`) que
devuelve un handle `archivo` sobre el que se llaman métodos. La ruta es
relativa a la carpeta actual, igual que en Python; para rutas junto al
script usá `paths.join(__here__, ...)` (ver la librería `paths`).

Modos: `r` (leer; falla si no existe), `w` (escribir y truncar),
`a` (agregar al final) y `x` (crear nuevo; falla si ya existe).
Modificadores: `t` (texto, por defecto), `b` (binario) y `+` (lectura y
escritura). Se aceptan combinaciones como `r+`, `w+`, `a+`, `x+`, `rb`,
`wb`, `ab`, `xb`, `rb+`, `wb+`, `ab+` y `xb+`, en cualquier orden
(`w+b` vale lo mismo que `wb+`). El modo puede ir sin comillas
(`open(ruta, rb+)`), como `stringt` (`open(ruta, "rb+")`) o en una
variable; sin modo, vale `r`. Un modo inválido corta con
`open: modo inválido '...'` y lista los modos válidos.

| Método / propiedad | Qué hace |
|---|---|
| `read([n])` | Lee lo que falta (o hasta `n` caracteres en texto / bytes en binario) |
| `readline([n])` / `readlines()` | Lee una línea (con su `\n`) / todas las líneas que faltan |
| `write(datos)` / `writelines(lista)` | Escribe y devuelve cuántos caracteres o bytes escribió |
| `flush()` / `close()` | Vacía el buffer / cierra (cerrar dos veces no es error) |
| `seek(offset[, desde])` / `tell()` | Mueve el cursor (desde `0`, `1`, `2` o `"start"`/`"current"`/`"end"`) / posición actual |
| `readable()` / `writable()` / `seekable()` | `true` según el modo con que se abrió |
| `name` (`nombre`/`ruta`), `mode` (`modo`), `closed` (`cerrado`) | La ruta, el modo canónico y si está cerrado |

`write(archivo)` muestra el contenido restante, igual que
`write(archivo.read())`, y avanza el cursor; si el handle no está abierto
para lectura o ya está cerrado, muestra su descripción
(`archivo(ruta, modo)` o `archivo(ruta, modo, cerrado)`). Al terminar el
programa, los archivos que queden abiertos se cierran solos, incluso si
hubo un error. En modo texto se lee y escribe `stringt` UTF-8 (sin
traducir saltos de línea); en binario se lee una `List` de bytes
(`0..255`) y se escribe un `stringt` (como UTF-8), una `List` de bytes o
un tensor 1D de bytes.

```tlang
let a = open(ruta, r)
write(a)
a.close()

<end>
```

Ejemplo completo y ejecutable:
`examples/archivos.tlang`.

### Modelo con `model { }`

Dentro de un modelo, los campos se asignan con `:=`.

```tlang
model {
    name := "atom"
}

write(model)

<end>
```

Salida:

```text
atom
```

### Librería con `collect`

`collect` importa una librería como proxy liviano y lazy: no carga
nada hasta que accedés a un miembro. La librería `computer` (en
`librerias/`) expone `os()`, `arch()`, `cores()`,
`hostname()`, `processor()`, `gpu.available()`, `gpu.name()`,
`gpu.count()`, `cuda.available()`, `cuda.version()`, `env(nombre[,
defecto])`, `cwd()`, `home()`, `temp()`, `user()`, `pid()` e `info()`.
También están `bpe` (BPE, con `tokenizer` como alias), `paths` (rutas,
lectura/escritura, listado, metadata y borrado), `transformer` (bloques
forward y causales, entrenables con autograd), `notebooks` (notas
`.note` multi-celda, `count`/`cell`/`eval`), `python` (Python embebido,
`version`, `path` y `file`), `processing` (procesos externos al estilo
`subprocess` de Python: `run`, `check`, `output`, `call`, `which`,
`argv` y `env`), `hugging_face` (cliente del Hub: usuario y
token, datasets, modelos, spaces y `url`), `data`/`datos` (CSV robusto,
shuffle, split, secuencias con paso, normalizar/aplicar y dataloader con
estado) y `constructors`/`constructores` (constructores de configuración
con defaults y validación), documentadas más abajo y en
`librerias/README.md`:

```tlang
collect computer

write(computer.os())
write(computer.gpu.available())

<end>
```

Salida en esta máquina (depende del equipo):

```text
windows
true
```

Tras el `collect` también valen las formas cortas `os()`,
`gpu.available()`, `env(...)`, `cwd()`, `home()`, `temp()`, `user()`,
`pid()` e `info()`, entre otras.

## 4. Tensores y autograd
## Tensores

Un tensor es una lista anidada: nada que importar ni convertir.

```tlang
let a = [[1, 2], [3, 4]]
let b = a @ a.T + 10

write(b)
write(b.shape)
write(b.sum())

<end>
```

Salida:

```text
[[15, 21], [21, 35]]
[2, 2]
92
```

- `+ - * / **` elemento a elemento, con broadcasting automático
  (escalar, fila o columna), y `@` para matmul — 2D, **batched ND**
  (broadcasting de lotes, ej. `[2, 3, 4] @ [4, 5]`) y punto 1D×1D.
- Propiedades: `.shape`, `.ndim`, `.numel`, `.dtype`, `.device`, `.T`.
- Métodos: `.reshape(...)`, `.transpose()`, `.sum()`, `.mean()`,
  `.min()`, `.max()` (totales o por eje), `.abs()`, `.sqrt()`, `.clone()`,
  `.relu()`, `.sigmoid()`, `.softmax()` y `.summary()`/`.resumen()`, que devuelve un
  `model` con `shape`, `ndim`, `numel`, `min`, `max` y `mean` (`NaN` si
  está vacío).
- **dtype y dispositivo:** `tensor(x, f32)` y `.to(f32)`/`.to(f64)`
  cambian la precisión (f32 redondea los valores; en GPU usa los
  kernels rápidos de f32, clave en GPUs de consumo donde f64 es
  lentísimo); `.to("cuda")` mueve el tensor a la GPU (con caché de
  buffers entre ops) y `.cpu()` lo trae de vuelta. Mezclar un tensor
  en CUDA con uno en CPU en la misma operación es **error claro**;
  para operar hay que igualar dispositivos con `.to()`/`.cpu()`.
  Sin binario `--features cuda` o sin GPU, `.to("cuda")` también
  falla con error claro (el resto sigue en CPU).
- Constructores: `tensor(x[, f32|f64|"cuda"|"cpu"])`, `zeros(2, 3)`, `ones([2, 2])`, `rand(...)`,
  `eye(n)`, `arange(...)`.
- Indexación y slicing: `a[1]`, `a[0, 1]`, `a[:, 1]`, `a[1:]`.

Ejemplos completos y ejecutables: `examples/tensores.tlang`
(`tensorlang examples/tensores.tlang`) y
`examples/transformer.tlang`
(`tensorlang examples/transformer.tlang`), este último junto con la
librería `transformer` de la sección siguiente. Por defecto los
tensores son CPU f64 (`decimal`), con autograd (ver **Entrenar**);
con `--features cuda` y `.to("cuda")`/`f32` pueden vivir en GPU
(ver la sección **CUDA**).

## Entrenar (autograd mínimo)

AFT ya puede entrenar modelos chicos con gradientes de verdad:
variables con `var(...)`, pérdida con `mse(...)`,
`cross_entropy(logits, targets)` o
`binary_cross_entropy(logits, targets)`, y el loop clásico
`backward → paso de optimizador → limpiar gradientes`:

```tlang
let X = [[1.0], [2.0], [3.0], [4.0]]
let Y = [[5.0], [8.0], [11.0], [14.0]]
let w = var([[0.0]])
let b = var(0.0)

for step in 0..200 {
    let pred = X @ w + b
    let loss = mse(pred, Y)
    when step == 0 {
        write("loss inicial:", loss)
    }
    loss.backward()
    sgd_step([w, b], 0.05)
    zero_grad([w, b])
}

write("w aprendido:", w)
write("b aprendido:", b)
write("loss final:", mse(X @ w + b, Y))

<end>
```

Salida (ejemplo completo en
`examples/entrena_aft.tlang`):

```text
loss inicial: 101.5
w aprendido: [[3.0146248764863923]]
b aprendido: 1.9570010796747912
loss final: 0.0003087902469283718
```

- `var(tensor_o_numero)` crea una variable diferenciable;
  `variable.grad` lee su gradiente acumulado.
- Ops diferenciables: `+ - * / **`, `@`, unario `-`, `.T`,
  `.reshape(...)`, `.sum(...)`, `.mean(...)` (totales o por eje),
  `.abs()`, `.sqrt()`, `.exp()`, `.log()`, `.relu()`, `.gelu()`,
  `.sigmoid()`, `.softmax()`, `.layernorm()` e indexación/slicing — por eso un
  bloque transformer se puede escribir a mano con esas ops y entrenarlo.
- `sgd_step([params], lr)` y `zero_grad([params])` (o por variable:
  `w.zero_grad()`); también `loss.backward()` / `variable.backward()`.
- Optimizador **Adam** como objeto, igual de corto:
  `let opt = adam([W1, b1, W2], 0.05)`, y en el loop
  `opt.step()` / `opt.zero_grad()`. Tercer argumento opcional =
  weight decay (AdamW): `adam([W1], 0.05, 0.01)`.
  `opt.set_lr(x)` cambia la tasa en caliente (devuelve la anterior;
  `opt.lr()` la lee) — combinado con los schedulers de la librería
  `metrics` (`lr_cosine(lr, paso, total)`, `lr_escalones(lr, paso,
  cada, factor)`) baja la tasa durante el entrenamiento, que es lo
  que hace falta cuando el loss empieza a subir.
  Igual de objeto: `lion([params], lr[, beta1[, beta2[, wd]]])`
  (solo el signo del momentum, sin segundo momento),
  `rmsprop([params], lr[, alpha[, epsilon[, wd]]])` y
  `sgd([params], lr[, momentum[, wd]])`. Todo optimizador objeto
  acepta `guardar_estado(ruta)` / `cargar_estado(ruta)` para
  reanudar un entrenamiento exactamente donde iba.
- `clip_grad([params], max_norm)` recorta la norma global del
  gradiente antes del paso, para que ningún paso explote; y
  `clip_grad_value([params], max_val)` recorta componente a
  componente.
- `binary_cross_entropy(logits, targets)` calcula la entropía cruzada
  binaria promedio a partir de logits (estable: no desborda con valores
  grandes); `targets` es un tensor constante de la misma forma con
  valores en `[0, 1]`, y el gradiente es `(sigmoid(x) - y) / n`.
- `grad_norm([params])` devuelve la norma L2 global de los gradientes
  presentes (`0` si todavía no hay) y `num_params([params])` la cantidad
  total de elementos; ambas deduplican variables repetidas.
- Pesos sin escribir a mano: `linear_var(in, out)` crea la matriz
  `[out, in]` ya inicializada y diferenciable (se usa con `.T`, como
  en `transformer.linear_layer`); `randn(...)` da normales (0, 1).
- `gather(tabla, ids)` (lookup de embeddings diferenciable),
  `accuracy(logits, targets)`, `.argmax()`, `.item()` y `.detach()`
  en tensores y variables.
- Persistencia: `save_params(ruta, [params])` /
  `load_params(ruta, [params])` guardan y recargan los pesos.

Ejemplo de red neuronal completa (MLP con Adam) en
`examples/entrena_mlp_aft.tlang`.

- **Limitaciones honestas:** por defecto CPU/f64 (GPU y f32 son
  opt-in con `--features cuda`, ver **CUDA**; `min`/`max` no son
  diferenciables). El bloque nativo `transformer.block(...)` (y
  `attention`, `linear`, `embed`, más `multihead_attention` y
  `block_multihead`) ya es **diferenciable** cuando sus pesos son
  `var(...)` — se entrena de punta a punta, también con
  lotes (matmul batched ND), ver
  `examples/entrena_transformer_aft.tlang` y
  `examples/entrena_batch_aft.tlang` —
  pero todavía no hay autograd sobre `min`/`max`.

## 5. Lenguaje avanzado
## Importar miembros sueltos: `of ... collect ...`

Además de `collect <lib>`, `of <lib> collect <miembro>[, ...]`
importa miembros puntuales y los deja sin prefijo (estilo Python
`from ... import ...`; `from` también vale como `of`):

```tlang
of huggingface collect dataset
write(dataset)   // hugging_face.dataset

<end>
```

Sigue siendo lazy: importar no ejecuta nada de la librería, recién
al llamar al miembro se carga esa parte. `of`/`from` son palabras
contextuales (solo abren el import si sigue `<librería> collect`),
así que no rompen su uso como variables (`let of = 5` funciona).
Cada miembro puede llevar su propio alias (`alias <nombre>` o
`as <nombre>`), como en `collect`: `of time collect sleep alias dorminar`
deja `dorminar` listo para usar. Con `*` en vez de miembros
(`of formats collect *`) se importan todos los de la librería de una
vez (sin alias).

## Strings interpolados: `i"..."`

Con el prefijo `i` ante un stringt, los `[...]` interpolan
expresiones (con `[]` porque `{}` ya es bloque):

```tlang
let a = 6
write(i"numero [a]")                 // numero 6
write(i"pi~[3.14159:.2f]")           // pi~3.14 (formato :.Nf)
```

`[[` es un corchete literal. Adentro de `[]` va cualquier expresión
(`[cfg.lr]`, `[doble(21)]`, `[1 + 2 * 3]`); el formato `:.Nf` redondea
decimales y exige un número. Un stringt común (sin `i`) no interpola
nada, y la variable `i` sigue siendo variable fuera de este uso.

## Diccionarios y listas

Un **diccionario** es un Model como expresión: `{ clave := valor, ... }`
(anidable; clave repetida gana la última; coma final opcional). Sirve
inline donde antes había que declarar un bloque `model {}`/`dgen {}`:

```tlang
let cfg = {lr := 0.1, steps := 100}
write(cfg.lr)    // 0.1
let t = constructors.training({lr := 0.5})   // overrides directos
```

Para **listas** garantizadas (sin que un literal numérico se vuelva
tensor), el builtin `lista(...)` (alias `list`): `lista()` vacía y
`lista(1, "a", [3])` heterogénea. El resto de métodos de lista
(`agregar`, `ordenar`, ...) sigue igual.

**Comprehensions**: `[valor for x in iterable (if cond)]` sobre lista, tensor 1D o stringt:

```tlang
let dobles = [x * 2 for x in lista(1, 2, 3)]       // [2, 4, 6]
let grandes = [x for x in dobles if x > 2]          // [4, 6]
```

La variable del `for` no fuga fuera de la comprehension. Varios `for`
anidan como bucles (`[f(x, y) for x in xs for y in ys if ...]`).

Se puede fusionar con `+` (`base + {lr := 0.5}`; la derecha gana) e
iterar un diccionario con `cfg.keys()` / `cfg.values()` / `cfg.len`
(si hay un campo con ese nombre, el campo manda). Extras de sintaxis:
literales `0xFF`/`0b1010`/`0o17`, shebang `#!/usr/bin/env tensorlang`
como primera línea, y `const NOMBRE = valor` (no reasignable).

Y `tensorlang check <archivo.tlang>` chequea sin ejecutar: sintaxis,
división/módulo por cero literal (etapa de compilación) y llamadas a
funciones no definidas.

## Exportar otro archivo: `export`

`export "hermano.tlang"` ejecuta otro `.tlang` en el mismo intérprete
(estado compartido: funciones y variables del hermano quedan
disponibles después). La ruta relativa se resuelve contra la carpeta
del archivo actual (`__here__`) —pensado para hermanos en la misma
carpeta—; absoluta también vale. Un ciclo de exports se corta con
error a los 16 niveles. En el REPL: `/export <archivo>` (y la
sentencia, tipeada en el buffer, también funciona).

Y para importar **solo funciones** (sin ejecutar el resto del
archivo): `of "archivo.tlang" export fn1, fn2 alias x` —acepta
`let` y `tree`, resuelve igual que `export` (misma carpeta) y una
función inexistente da error listando las definidas.

## Configs en CLI: `<<configs>>`

Igual que el botón Configuraciones de las GUI, la CLI tiene su
reporte: `tensorlang <<configs>>` muestra versión, ejecutable y la
sección **Environment** (entornos instalados junto al binario);
`tensorlang <<configs>> /environment` lista solo los entornos. En un
programa, el REPL o un archivo va como sentencia-bloque:

```tlang
<<configs>>
/environment
<<end>>
```

Y en el shell del REPL: `/configs` y `/environment` a secas.

## Tests en el mismo archivo: `test {}`

`test "nombre" { ... }` declara un test inline. En la corrida normal
los bloques **no corren** (solo se registran); con
`tensorlang test <archivo.tlang>` corre primero lo de afuera (setup
compartido: lets, funciones, collects) y después cada bloque en scope
aislado, imprimiendo `PASS:`/`FAIL:` por test sin cortar al primero
que falla. Exit 1 si alguno falla. `assert(cond[, mensaje])` ya es
builtin del lenguaje.

```tlang
test "doble de 21" {
    assert(doble(21) == 42, "doble rompió")
}
```

En el REPL (`tensorlang` sin argumentos) el estado **persiste entre
bloques** `<end>`: lo declarado en uno (variables, funciones,
collects, exports) sigue vivo en el siguiente, y un error en un bloque
no corta la sesión. Los comandos shell `/run` y `/export` corren el
archivo con intérprete fresco, como siempre.

## Lanzar código: `launch`

Como el `exec` de Python, pero a la TensorLang. Dos formas:

```tlang
launch {
    write("hola")
}

<end>
```

Sale `hola`. El bloque corre **enseguida y en el scope actual**:
lo declarado adentro sigue visible afuera (`let y = 7` adentro se
lee después), y `return`/`break`/`continue` atraviesan el `launch`
hacia la función o el loop que lo contiene.

La segunda forma ejecuta código que viene en un stringt (se parsea
al correr; un error de sintaxis interno sale como
`launch: error de sintaxis en el código: ...`):

```tlang
launch("write(\"desde un stringt\")")
launch("let z = 40 + 2")
write(z)
```

Es contextual: `launch` solo abre esto si sigue `{` o `("...")` con
literal — una variable o función propia llamada `launch` sigue
funcionando (`let launch = 5`, `launch()`). El anidamiento de la
forma string llega hasta 16 niveles (guarda anti-recursión).

## Probar y fallar: `trial` / `error` / `final`

Como el `try`/`except`/`finally` de Python, a la TensorLang:

```tlang
trial {
    let x = 1 / 0
} error value as e {
    write("falló por valor:", e)
} error {
    write("otro error")
} final {
    write("esto corre siempre")
}

<end>
```

- El cuerpo de `trial` corre; si **no** falla, los brazos `error` no
  corren y el `final` sí (como siempre).
- Si falla, el **primer** brazo `error` que calza recibe el mensaje:
  pelado (`error {}`) o `error all` atrapan todo; las categorías son
  `value` (argumentos/valores inválidos, división por cero),
  `nametype` (tipos y aridad), `name` (indefinido), `indexerror`
  (índices fuera de rango), `attribution` (método/propiedad/campo
  inexistente), `export` (errores de `export`/imports de archivo) y
  `collect` (librería no encontrada o miembro de librería). La
  categoría se clasifica por el texto del error (el lenguaje no tiene
  tipos de excepción): sin match, el error se **relanza** tras el
  `final`.
- Además de las genéricas hay **categorías finas** (se escriben tal
  cual, sin importar mayúsculas): `BadValue`, `WrongType`, `LostName`,
  `GhostVariable`, `BadIndex`, `MissingKey`, `ZeroFault`,
  `OverflowFault`, `UnderflowFault`, `DeepRecursion`, `StackCollapse`,
  `MemoryCollapse`, `ResourceLeak`, `BrokenSyntax`, `IndentFault`,
  `UnknownSymbol`, `SymbolConflict`, `UnboundSymbol`, `InvalidScope`,
  `TypeCollision`, `CompileFault`, `LinkFailure`, `TargetMismatch`,
  `AssemblyFault`, `ShapeMismatch`, `TensorCorruption`, `DTypeCollision`,
  `GradientCollapse`, `GradientMissing`, `GraphBroken`, `GraphCycle`,
  `ModelCollapse`, `WeightCorruption`, `OptimizerFailure`,
  `ConvergenceFailure`, `DatasetCorruption`, `BatchMismatch`,
  `NumericalInstability`, `PrecisionLoss`, `DeviceLost`, `DeviceMismatch`,
  `KernelFailure`, `BufferOverflow`, `MemoryAlignment`, `ExecutionTimeout`,
  `ParallelConflict`, `ThreadCollision`, `DeadExecution`, `BackendFailure`,
  `FileMissing`, `FileLocked`, `FileDamaged`, `ModuleMissing`,
  `ModuleConflict`, `ImportFailure`, `FormatMismatch`, `PermissionDenied`,
  `RealityCheck`, `ImpossibleOperation`, `StateViolation`, `InvariantBroken`,
  `UnexpectedState`, `UnreachableCode`, `ExecutionParadox`, `NativeCrash`.
  Cada fina pertenece a un grupo genérico: `error value` atrapa un
  `ZeroFault`, `error name` un `LostName`, `error attribution` un
  `MissingKey`, `error collect` un `ModuleMissing`. Las que todavía no
  tienen productor de mensajes se aceptan y quedan para cuando el
  runtime las emita.
- `error e {}` o `error value as e {}` liga el mensaje en la variable
  (un `stringt`), como el `except ... as e`.
- `final` corre en todos los caminos —éxito, error atrapado, relanzado
  o `return`/`break`— y su propio error/flujo manda si se dispara.
- `return`/`break`/`continue` del cuerpo atraviesan el `trial` (previo
  paso por `final`). Idem `launch`: un error adentro de un brazo
  `error` se propaga (después del `final`).

### `compiled` y `assembly` (dos etapas distintas)

- `compiled { ... }` ejecuta un bloque pasando primero por la etapa de
  compilación: una división/módulo por cero **literal** adentro es
  error antes de ejecutar nada (`... en tiempo de compilación`).
- `compiled(f(...))` fija a `f` como salida compilada: desde ahí, toda
  llamada a `f` debe ir vía `compiled(f())`; mezclar modos da error
  `'<f>' no se definió como una salida interpretada o compilada fija...`.
  Las funciones quedan en modo interpretado por defecto
  (`let main2 { ... }` + `main2()` convive con una `main` compilada).
  Esto es compilación interna del proceso, **no** genera un binario del SO.
- `assembly { ... }` es una etapa separada: ensambla instrucciones de
  una mini-VM de registros (`mov`, `add`, `sub`, `print`; registros
  `rax`..`rdx`) y las ejecuta:

```tlang
assembly {
    mov rax, 40
    add rax, 2
    print rax
}
<end>
```
<!-- salida: 42 -->

---
## CUDA (opcional, GPU NVIDIA)

Por defecto TensorLang es **100 % CPU y sin dependencias**: el
instalador y el `cargo install` normales no incluyen nada de CUDA.
Con la feature `cuda`, las operaciones grandes salen aceleradas en
GPU sin cambiar ningún programa:

- El driver y NVRTC se cargan **en tiempo de ejecución**
  (`dynamic-loading` vía `cudarc`): para compilar **no** hace falta
  el toolkit de CUDA, solo Rust. Al correr alcanza con una GPU
  NVIDIA con su driver instalado.
- Los kernels (matmul tiled, elementwise, reducciones, unarias
  —`relu`/`gelu`/`sigmoid`/`exp`/`log`/`sqrt`/`abs`—, `softmax`,
  `layernorm` y el paso de Adam) se compilan en el momento con
  NVRTC y se despachan desde `@`, `+`, `-`, `*`, `/`, `**`,
  `sum`/`mean`/`min`/`max`, las unarias y `opt.step()` solo cuando
  el tamaño supera los umbrales (por defecto: 262 144 MACs en
  matmul, 65 536 elementos en el resto). Lo chico y el
  broadcasting general siguen en CPU. El backward sale acelerado
  solo, porque está hecho de esas mismas ops.
- **Tensores residentes:** `.to("cuda")` marca el tensor para que
  viva en GPU (su buffer se cachea en el dispositivo entre ops,
  sin re-subirlo en cada una; la caché se invalida si el tensor se
  muta, p. ej. en el paso de Adam) y `.cpu()` lo devuelve. Esos
  tensores fuerzan el despacho sin umbral. Mezclar dispositivos en
  una operación es error claro —igualá todo con `.to()`/`.cpu()`
  antes de operar (incluidos pesos y datos del entrenamiento).
- **Fallback total a CPU**: sin GPU, sin driver, o ante cualquier
  error en el medio, la operación se calcula en CPU con el error
  correcto (p. ej. una división por cero grande sigue dando error,
  nunca `inf` silencioso). La GPU es opt-in también en runtime.
- Precisión **f64** por defecto (la misma semántica de siempre).
  **f32 por tensor**: `tensor(x, f32)` o `.to(f32)` baja la
  precisión —en GPU de consumo f64 es lentísimo, así que f32 es lo
  que rinde—, con el redondeo propio de f32 (conviene para
  entrenar, no para cálculo exacto). También sigue funcionando
  `TENSORLANG_CUDA_F32=1` como atajo global para tensores f64.

```bash
cargo build --release --features cuda
./target/release/tensorlang examples/cuda.tlang            # CPU vs GPU 512x512
./target/release/tensorlang examples/benchmark_cuda.tlang  # benchmark grande
./target/release/tensorlang examples/entrena_cuda.tlang    # entrenar en GPU
```

Variables de entorno: `TENSORLANG_CUDA=0` apaga la GPU;
`TENSORLANG_CUDA_F32=1` activa f32; `TENSORLANG_CUDA_DEBUG=1`
imprime cada fallback en stderr; `TENSORLANG_CUDA_MIN_MATMUL`,
`TENSORLANG_CUDA_MIN_ELEM` y `TENSORLANG_CUDA_MIN_REDUCE` ajustan
los umbrales. Desde el lenguaje, `collect cuda` expone
`available()`, `enabled()`, `enable()`, `disable()`, `name()`,
`count()`, `memory()` (memoria usada/libre/total en bytes, para
no quedarte sin memoria a mitad del entrenamiento),
`precision()` e `info()` (con alias en español), útil para comparar
CPU/GPU en el mismo programa. Detalle en
`librerias/README.md` y en
`src/cuda.rs`.

### Probarlo en Google Colab (T4)

Con el runtime en **GPU T4**, una celda alcanza:

````text
%%bash
nvidia-smi
source $HOME/.cargo/env 2>/dev/null || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source $HOME/.cargo/env
git clone https://github.com/alex1000hz-hub/arrays-for-tensors.git tensorlang-cuda
cd tensorlang-cuda
cargo build --release --features cuda
./target/release/tensorlang examples/cuda.tlang
````

Y la versión rápida en f32, en otra celda:

````text
%%bash
cd tensorlang-cuda
TENSORLANG_CUDA_F32=1 ./target/release/tensorlang examples/cuda.tlang
````

Si `cuda.info()` reporta un error, copiar esa línea al reportar el
problema: dice si falta el binario compilado con la feature o el
driver (`libcuda`/`libnvrtc`).

## 6. Librerías completas

Se importan con `collect <lib>` (proxy lazy) o por miembro con
`of <lib> collect <miembro>` (sección 5). Alias cortos tras el collect
también valen (`collect time alias tm` + `tm.sleep(...)`). Las 20:

| Librería | Alias de `collect` | Qué es |
|---|---|---|
| `computer` | — | info del equipo: OS, CPU, GPU, env, rutas |
| `cuda` | — | estado del backend GPU (requiere `--features cuda`) |
| `bpe` | `tokenizer` | tokenizer BPE: entrenar, encode/decode, save/load |
| `tokenizer` | alias de `bpe` | `bpe()`, `load`, `train`, `train_file` |
| `transformer` | — | bloques transformer forward y causales, entrenables |
| `paths` | — | rutas puras y operaciones de disco |
| `processing` | — | procesos externos estilo subprocess |
| `notebooks` | — | notas `.note` multi-celda y engine math |
| `python` | — | Python embebido: bloques, `file`, `version`, `path` |
| `time` | — | reloj Unix y `sleep` |
| `hugging_face` | `hf`, `HuggingFace`, `huggingface`, `charge`, `Charge` | cliente del Hub: datasets, modelos, spaces, descarga |
| `data` | `datos` | CSV, shuffle/split, secuencias, dataloader |
| `formats` | `formatos` | formatos de pesos definidos por el usuario (magic + layout con CRC) |
| `constructors` | `constructores` | configs de training/model/data/optimizer/tokenizer/chat con defaults |
| `vision` | — | imágenes (BMP/PPM/PGM/PNG/JPEG baseline) y `live.on()` para video |
| `geometry` | — | vectores/figuras 1D-3D y cuaterniones |
| `hiperbolic` | `hiperbolica` | geometría hiperbólica (-1): disco, semiplano, Klein, hiperboloide |
| `metrics` | `metricas` | métricas de entrenamiento/evaluación y schedulers |
| `optimizers` | `optimizadores`, `optimizar` | EMA, guardias de entrenamiento, dropout, int8 |
| `zipper` | — | archivos `.zip`: comprimir, descomprimir, listar, leer |

A continuación, la API completa de cada una (copia fiel de la
documentación de librerías del proyecto).

---
## `computer`

Información del equipo donde corre AFT:

| Función | Devuelve | Qué hace |
|---|---|---|
| `computer.os()` | `stringt` | Nombre del sistema operativo (`windows`, `linux`, `macos`, ...) |
| `computer.arch()` | `stringt` | Arquitectura del CPU (`x86_64`, `aarch64`, ...) |
| `computer.cores()` | `number` | Cantidad de CPUs lógicas disponibles |
| `computer.hostname()` | `stringt` | Nombre del equipo (`""` si no se puede obtener) |
| `computer.processor()` | `stringt` | Nombre/modelo del procesador (best-effort según SO) |
| `computer.gpu.available()` | `bool` | `true` si se detecta un adaptador de pantalla/GPU |
| `computer.gpu.name()` | `stringt` | Nombre de la primera GPU detectada (`""` si no hay) |
| `computer.gpu.count()` | `number` | Cantidad de GPU detectadas |
| `computer.cuda.available()` | `bool` | `true` si se detecta CUDA (`CUDA_PATH`, `nvcc` o `nvidia-smi`) |
| `computer.cuda.version()` | `stringt` | Versión de CUDA detectada (`""` si no hay) |
| `computer.env(nombre[, defecto])` | `stringt` | Lee la variable de entorno `nombre`; si no existe devuelve `defecto`, o falla si se omitió |
| `computer.cwd()` | `stringt` | Carpeta actual de trabajo (con `/`) |
| `computer.home()` | `stringt` | Carpeta personal del usuario (`""` si no se puede obtener) |
| `computer.temp()` | `stringt` | Carpeta temporal del sistema (con `/`) |
| `computer.user()` | `stringt` | Nombre del usuario actual (`""` si no se puede obtener) |
| `computer.pid()` | `number` | PID del proceso actual |
| `computer.info()` | `Model` | Resumen del equipo: `os`, `arch`, `cores`, `hostname`, `processor`, `user`, `home`, `cwd`, `temp`, `pid`, `gpu_available`, `gpu_name`, `gpu_count`, `cuda_available`, `cuda_version`, `disco_total`, `disco_libre`, `ram_total`, `ram_libre`, `uptime_segundos` |
| `computer.disk_memory([ruta])` | `Model` | Disco de `ruta` (o la carpeta actual si se omite; si es un archivo, su carpeta): `ruta`, `total`, `libre`, `libre_total`, `usado`, `porcentaje_usado`, `ram_total`, `ram_libre` (bytes). Ruta inexistente = error |
| `computer.uptime()` | `number` | Segundos que lleva encendida la máquina (`0` si el SO no lo reporta) |
| `computer.bateria()` | `Model` | `porcentaje` 0..100 (`-1` sin batería), `cargando`, `disponible`. Windows (`GetSystemPowerStatus`) y Linux (`/sys/class/power_supply`); en macOS da no disponible |

Tras el `collect`, también están las formas cortas `os()`, `arch()`,
`cores()`, `hostname()`, `processor()`, `gpu.available()`,
`gpu.name()`, `gpu.count()`, `cuda.available()`, `cuda.version()`,
`env(...)`, `cwd()`, `home()`, `temp()`, `user()`, `pid()`, `info()`,
`disk_memory(...)`, `uptime()` y `bateria()` (son el mismo proxy, sin
cargar nada extra).

`env` valida que el nombre sea un `stringt` no vacío y que el defecto
sea un `stringt`. `cwd()`, `home()` y `temp()` devuelven rutas con `/`
y sin barra final salvo que sean la raíz. `info()` devuelve un `Model`
sin campo `name`, así que `write(computer.info())` imprime todos sus
campos.

Las detecciones que lanzan procesos externos (`reg`, `lspci`,
`system_profiler`, `nvcc`, `nvidia-smi`) se hacen una sola vez y se
cachean; todas las funciones esperan 0 argumentos y validan la aridad.

Ojo con la ortografía: es `processor`, no `prosessor`.

Ejemplo completo: `computer.tlang`

```sh
tensorlang librerias/computer.tlang
# o, desde la raíz del proyecto, en modo desarrollo:
cargo run -- librerias/computer.tlang
```

La implementación nativa vive en `src/libraries/computer.rs` y se
registra en `src/libraries/mod.rs`. Los valores que devuelve el
`collect` son proxies (`libreria` / `funcion`): imprimirlos no ejecuta
nada, solo muestra su nombre/id.

## `time`

Reloj y esperas, al estilo de `time` de Python:

| Función | Devuelve | Qué hace |
|---|---|---|
| `time.time()` | `decimal` | Segundos Unix desde 1970-01-01 (como `time.time()` de Python) |
| `time.sleep(segundos)` | `nil` | Duerme ese tiempo; acepta `number` o `decimal` (p. ej. `0.5`) |
| `time.fecha([ts])` | `Model` | Fecha **UTC** de `ts` (o de ahora si se omite): `anio`, `mes`, `dia`, `hora`, `minuto`, `segundo`, `dia_semana` (0 = lunes ... 6 = domingo) |
| `time.formatear(ts, patron)` | `stringt` | `ts` con el patrón: `%Y` año, `%m` mes, `%d` día, `%H` hora, `%M` minuto, `%S` segundo, `%y` año de 2 dígitos, `%j` día del año (001-366), `%%` porcentaje literal |
| `time.desde_texto(texto[, patron])` | `decimal` | Timestamp de `texto`; sin patrón acepta `AAAA-MM-DD HH:MM:SS` y `AAAA-MM-DD`. Con patrón usa los mismos `%...` (`%y`: 00-69 → 2000s, 70-99 → 1900s) |
| `time.cronometro()` | `cronometro` | Objeto medidor: `.transcurrido()`/`.elapsed()` segundos desde su creación, `.reiniciar()`/`.reset()` vuelve a cero (`nil`), `.vuelta()`/`.lap()` segundos desde la última vuelta (actualiza la marca), `.duracion_modelo()` como `time.duracion`. Propiedad `transcurrido` |
| `time.duracion(segundos)` | `Model` | Descompone segundos `>= 0` en `dias`, `horas`, `minutos`, `segundos` y `total_segundos` |

`time.sleep` exige un valor finito, no negativo y como máximo
`1000000` segundos. Devuelve `nil`, igual que `write`. Las fechas son
UTC (sin zona horaria, sin dependencias) y valen antes/después de
1970: `time.formatear(951825600, "%Y-%m-%d %H:%M:%S")` es
`"2000-02-29 12:00:00"`. Día inexistente (29/02 en año no bisiesto),
mes 13, hora 24 o especificador desconocido son errores claros.

```tlang
collect time

let inicio = time.time()
write(inicio > 1700000000)   // true
time.sleep(0.05)             // duerme 50 ms
let fin = time.time()
write(fin > inicio)          // true

<end>
```

La implementación nativa vive en `src/libraries/time.rs` y se registra en
`src/libraries/mod.rs`. Tests: `tests/time.rs`.

## `cuda`

Estado del backend CUDA **opcional** (feature `cuda` de Cargo; sin la
feature, todo responde `false`/`""` y el cálculo sigue en CPU):

| Función | Devuelve | Qué hace |
|---|---|---|
| `cuda.available()` / `cuda.disponible()` | `bool` | Hay una GPU NVIDIA usable con el driver cargado |
| `cuda.enabled()` / `cuda.activo()` | `bool` | La GPU se usaría ahora (env + runtime, sin contar fallos) |
| `cuda.enable()` / `cuda.activar()` | `bool` | Activa la GPU en runtime; devuelve el nuevo estado |
| `cuda.disable()` / `cuda.desactivar()` | `bool` | Desactiva la GPU en runtime; devuelve el nuevo estado |
| `cuda.compiled()` / `cuda.compilado()` | `bool` | El binario se compiló con `--features cuda` |
| `cuda.name()` / `cuda.nombre()` | `stringt` | Nombre del dispositivo (ej. `"Tesla T4"`) o `""` |
| `cuda.count()` / `cuda.dispositivos()` | `number` | Cantidad de dispositivos CUDA detectados |
| `cuda.memory()` / `cuda.memoria()` | `Model` | Memoria GPU en bytes: `usada`, `libre`, `total` (más `used`/`free` y `dispositivo`); error claro sin GPU |
| `cuda.precision()` | `stringt` | `"f64"` por defecto; `"f32"` con `TENSORLANG_CUDA_F32=1` |
| `cuda.info()` / `cuda.informacion()` | `stringt` | Resumen multilínea, con el último error si lo hubo |

```tlang
collect cuda
collect time

write(cuda.info())
when cuda.available() {
    let a = randn(512, 512)
    let b = randn(512, 512)
    cuda.disable()
    let t0 = time.time()
    let cpu = a @ b
    let t_cpu = time.time() - t0
    cuda.enable()
    let t1 = time.time()
    let gpu = a @ b
    write("cpu (s):", t_cpu, "| gpu (s):", time.time() - t1)
    write("diferencia:", (cpu - gpu).abs().sum())
}
<end>
```

Cómo funciona: **ningún programa necesita llamar a `cuda`** para
acelerar. `Tensor::matmul`, `Tensor::elementwise`, `Tensor::reduce`,
las unarias (`relu`/`gelu`/`sigmoid`/`exp`/`log`/`sqrt`/`abs`/`neg`),
`softmax`, `layernorm` y el paso de Adam despachan a kernels NVRTC
(`cudarc`, `dynamic-loading`: el toolkit no hace falta para compilar)
solo cuando el trabajo supera los umbrales y la GPU está activa;
cualquier fallo (sin dispositivo, sin driver, error de kernel) cae a
CPU en silencio, salvo `TENSORLANG_CUDA_DEBUG=1` que además lo imprime.

**dtype y residencia:** `tensor(x, f32)` / `.to(f32)` bajan la
precisión a f32 (kernels f32, mucho más rápidos en GPU de consumo;
redondeo propio de f32) y `.to("cuda")` / `.cpu()` mueven el tensor
de dispositivo: el buffer queda cacheado en la GPU entre ops (clave
id+versión, se invalida al mutar) y esos tensores fuerzan el despacho
sin umbral. Mezclar CPU y CUDA en una op es error claro. La precisión
por defecto sigue siendo f64 (`TENSORLANG_CUDA_F32=1` también fuerza
f32 global, como antes). Umbrales configurables con
`TENSORLANG_CUDA_MIN_MATMUL` (def. `262144`), `TENSORLANG_CUDA_MIN_ELEM`
y `TENSORLANG_CUDA_MIN_REDUCE` (def. `65536`); `TENSORLANG_CUDA=0`
apaga todo desde el entorno. Ejemplo completo:
`examples/cuda.tlang`. La implementación
vive en `src/cuda.rs` (backend) y `src/libraries/cuda.rs` (esta API);
tests en `tests/cuda.rs`.

## `bpe` (y alias `tokenizer`)

Tokenizer BPE (byte pair encoding) implementado en Rust, importado con
`collect bpe` y el mismo carácter lazy que `computer`: solo se crea o
carga lo que se usa.

| Función / método | Devuelve | Qué hace |
|---|---|---|
| `bpe.new()` | tokenizer | Crea un tokenizer BPE vacío |
| `bpe.load(ruta)` | tokenizer | Carga un tokenizer guardado desde `ruta` |
| `bpe.train(texto, vocab)` | tokenizer | Crea y entrena en un solo paso |
| `bpe.train_file(ruta, vocab)` | tokenizer | Crea y entrena con el corpus de texto leído de `ruta` (falla si no se puede leer) |
| `tok.train(texto, vocab)` | — | Entrena el BPE sobre `texto: stringt` hasta un vocabulario de tamaño `vocab: number` (`vocab >= 1`): caracteres iniciales y merges por frecuencia |
| `tok.train_file(ruta, vocab)` | — | Igual que `train`, pero leyendo el corpus desde el archivo `ruta` |
| `tok.encode(texto)` | tensor 1D | Convierte `texto` en ids (omite símbolos desconocidos) |
| `tok.encode_strict(texto)` | tensor 1D | Igual, pero falla si algún símbolo no está en el vocabulario |
| `tok.decode(ids)` | `stringt` | Convierte una secuencia de ids en texto (omite ids fuera de rango) |
| `tok.decode_strict(ids)` | `stringt` | Igual, pero falla si un id no existe o es negativo |
| `tok.vocab_size()` | `number` | Cantidad de tokens del vocabulario |
| `tok.vocab` / `tok.tokens` | `List` | Tokens del vocabulario en orden de id (`tok.vocab[0]`, `tok.vocab[-1]`, `.len`) |
| `tok.tokens()` | `List` | Igual que la propiedad `tok.tokens`: lista de tokens como `stringt` |
| `tok.token_count(texto)` | `number` | Cantidad de ids que produce `encode(texto)` sin construir el tensor |
| `tok.token(id)` | `stringt` | Texto del token con id `id` |
| `tok.id(token)` | `number` | Id del token (`error` si no está en el vocabulario) |
| `tok.contains(token)` | `bool` | `true` si el token está en el vocabulario |
| `tok.merges()` | `number` | Cantidad de merges aprendidos |
| `tok.merge_rules()` | `List` | Reglas de merge en orden: cada una es un `Model` con `orden`, `izquierda`, `derecha` y `resultado` |
| `tok.save(ruta)` | — | Guarda el tokenizer en `ruta` |

`tok.vocab_size`, `tok.merges`, `tok.vocab` y `tok.tokens` también
funcionan como propiedades (sin paréntesis). Las `List` que devuelven
`tok.vocab`, `tok.tokens`, `tok.merge_rules()` (y las de otras
librerías, como `paths.list(...).archivos` o `nb.celdas`) se indexan
con `[i]` (también índices negativos) y `[inicio:fin]` (fin exclusivo),
y tienen propiedades `.len` (`.length`/`.size`) y `.vacia`/`.empty`.
El formato de texto de `save`/`load` se conserva y el roundtrip preserva
`encode`/`decode`. Al cargar, los contadores `vocab` y `merges` se
validan contra la cantidad real de líneas antes de reservar memoria: un
archivo corrupto o malicioso falla con `Formato BPE invalido...` en vez
de intentar alocar gigabytes.

```tlang
collect bpe

let tok = bpe.train("hola hola chau hola", 20)
let ids = tok.encode("hola")
write(tok.decode(ids))
write(tok.vocab_size())
write(tok.id("a"))
write(tok.contains("zzz"))
write(tok.token_count("hola"))
let vocab = tok.vocab
write(vocab.len == tok.vocab_size())
let reglas = tok.merge_rules()
write(reglas.len == tok.merges())
let primera = reglas[0]
write(primera.izquierda + primera.derecha == primera.resultado)

<end>
```

`collect tokenizer` sigue funcionando como alias de compatibilidad:
expone `tokenizer.bpe()`, `tokenizer.new()`, `tokenizer.load(ruta)`,
`tokenizer.train(texto, vocab)`, `tokenizer.train_file(ruta, vocab)` y
la forma corta `bpe()`. Los métodos del objeto tokenizer son exactamente
los mismos.

```tlang
collect tokenizer

let tok = tokenizer.bpe()
tok.train("hola hola chau hola", 20)
write(tok.decode(tok.encode("hola")))

<end>
```

Las ids y el tamaño del vocabulario dependen del corpus de
entrenamiento: no hay números exactos para afirmar sin saber el corpus.

Ejemplo completo: `bpe.tlang`

```sh
tensorlang librerias/bpe.tlang
```

## `transformer`

Bloques de transformer para forward/inferencia (y entrenables con
autograd cuando los pesos son variables), importados con
`collect transformer` y el mismo carácter lazy que `computer`: solo se
carga lo que se usa. Todas las funciones devuelven un tensor.

| Función | Devuelve | Qué hace |
|---|---|---|
| `transformer.embedding(vocab, d)` | tensor | Crea la tabla de embeddings (`vocab` × `d`) |
| `transformer.positional(max_len, d)` | tensor | Crea la codificación posicional para hasta `max_len` posiciones, con dimensión `d` |
| `transformer.embed(tabla, ids)` | tensor | Busca en `tabla` las filas de `ids` y devuelve sus vectores |
| `transformer.linear_layer(in, out)` | tensor | Crea los pesos de una capa lineal de entrada `in` y salida `out` |
| `transformer.linear(x, w)` | tensor | Aplica la capa lineal: `x` con pesos `w` |
| `transformer.linear(x, w, b)` | tensor | Aplica la capa lineal: `x` con pesos `w` y bias `b` |
| `transformer.softmax(x)` | tensor | Softmax por fila (en 2D, cada fila suma 1) |
| `transformer.layernorm(x)` | tensor | Normalización por capas de `x` (con `eps` por defecto `1e-5`) |
| `transformer.layernorm(x, eps)` | tensor | Igual, con `eps` positivo elegido por vos (validado) |
| `transformer.layernorm_params(d)` | `[gamma, beta]` vars | Parámetros afines listos para el optimizador (`gamma=1`, `beta=0`) |
| `transformer.layernorm_var(x, gamma, beta[, eps])` | tensor/var | `gamma ⊙ LN(x) + beta` diferenciable para los tres |
| `transformer.batchnorm_params(d)` | `[gamma, beta, media_run, var_run]` vars | Parámetros + running stats de BatchNorm |
| `transformer.batchnorm_var(x, gamma, beta, media_run, var_run, entrenamiento[, momentum, eps])` | tensor/var | BatchNorm por columna; en entrenamiento actualiza las running (`momentum·run + (1−momentum)·lote`, default 0.1) |
| `transformer.gelu(x)` | tensor | Activación GELU |
| `transformer.sigmoid(x)` | tensor | Activación sigmoide `1/(1+exp(-x))` (también `.sigmoid()` en tensores y **diferenciable** en variables) |
| `transformer.relu(x)` | tensor | Activación ReLU |
| `transformer.dropout(x, p)` | tensor | Dropout clásico: apaga cada valor con probabilidad `p` (`0 <= p < 1`) y reescala los que quedan por `1/(1-p)`; respeta `semilla(n)` (usa el RNG global). `p = 0` es identidad |
| `transformer.attention(q, k, v)` | tensor | Atención entre consultas `q`, claves `k` y valores `v` |
| `transformer.attention_causal(q, k, v)` | tensor | Atención causal: cada posición solo mira posiciones `<=` a la suya |
| `transformer.multihead_attention(q, k, v, heads[, causal])` | tensor | Atención multi-cabeza 2D: `q`, `k`, `v` de forma `[seq, d_model]`, `heads >= 1` divide a `d_model`; `causal` bool opcional (por defecto `false`) |
| `transformer.causal_mask(n)` | tensor | Máscara aditiva `n × n` (`0` en la diagonal y abajo, `-1e9` arriba) |
| `transformer.block(x, wq, wk, wv, wo, w1, w2)` | tensor | Bloque transformer completo en forward: `x` con atención y feedforward |
| `transformer.block_causal(x, wq, wk, wv, wo, w1, w2)` | tensor | Igual que `block`, pero con atención causal |
| `transformer.block_multihead(x, wq, wk, wv, wo, w1, w2, heads[, causal])` | tensor | Igual que `block`, con atención multi-cabeza (`causal` bool opcional, por defecto `false`) |

Además, todo tensor tiene los métodos `.relu()` y `.softmax()`.
`embedding`, `positional`, `linear_layer` y `causal_mask` validan las
dimensiones: si su producto supera `10000000` elementos o se desborda,
fallan con error claro (`demasiado grandes` / `se desbordan`) antes de
reservar memoria. El mismo límite global (`MAX_TENSOR_ELEMENTS`, en
`src/tensor.rs`) se aplica a `zeros`, `ones`, `rand`, `randn`, `eye`,
`arange`, `linear_var` y `Tensor::new`.

Ejemplo corto con `block` y `attention`:

```tlang
collect transformer

let x = ones(2, 4)
let wq = transformer.linear_layer(4, 4)
let wk = transformer.linear_layer(4, 4)
let wv = transformer.linear_layer(4, 4)
let wo = transformer.linear_layer(4, 4)
let w1 = transformer.linear_layer(4, 4)
let w2 = transformer.linear_layer(4, 4)

let y = transformer.block(x, wq, wk, wv, wo, w1, w2)
write(y.shape)
let att = transformer.attention(x, x, x)
write(att.shape)

<end>
```

Salida:

```text
[2, 4]
[2, 4]
```

Las salidas deterministas del ejemplo completo son las formas y el
softmax de `[[1, 1], [0, 0]]` sumado por fila, que da `[1, 1]`:

```tlang
collect transformer

let s = transformer.softmax([[1, 1], [0, 0]])
write(s.sum(1))

<end>
```

Salida:

```text
[1, 1]
```

Ejemplo completo: `../examples/transformer.tlang`

```sh
tensorlang examples/transformer.tlang
```

**Alcance actual:** forward/inferencia de bloques, y además
**entrenable**: si los pesos son `var(...)`, `block`, `block_causal`,
`attention`, `attention_causal`, `linear`, `embed`,
`multihead_attention` y `block_multihead` construyen el grafo
de autograd (con `softmax`, `layernorm` y `gelu` diferenciables) en vez
de operar sobre tensores planos. Ejemplo entrenando de verdad:
`../examples/entrena_transformer_aft.tlang`.
La atención es 2D (single-head y multi-cabeza) y el matmul `@` soporta
lotes ND; sigue sin haber GPU. La fase siguiente está en
`docs/ROADMAP_IA.md`.

## `data` (alias `datos`)

Datos locales (CSV) y lotes para entrenar, con `collect data`
(`datos` también vale). `data.csv` carga un CSV: la primera fila se
trata de encabezado si no es numérica; la última columna es el
objetivo `y` y el resto son las features `x`. El parser acepta comillas
dobles, comas y saltos de línea dentro de comillas, `""` como comilla
escapada, BOM y filas vacías, y rechaza comillas sin cerrar y números no
finitos (`inf`, `nan`). `data.csv_text(texto)` hace lo mismo desde un
`stringt`. `data.dataloader` se crea desde el intérprete (con estado)
porque devuelve un objeto con métodos.

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `data.csv(ruta)` | Modelo con `x`, `y`, `filas`, `columnas`, `encabezados` | Carga el CSV (x: [filas, columnas-1], y: [filas, 1]) |
| `data.csv_text(texto)` | Modelo con `x`, `y`, `filas`, `columnas`, `encabezados` | Igual que `csv`, pero leyendo el CSV desde un `stringt` |
| `data.shuffle(x, y[, semilla])` | Modelo con `x`, `y`, `filas` | Permutación determinista (xorshift, semilla por defecto 42) |
| `data.split(x, y, fracción)` | Modelo con `x_train`, `y_train`, `x_val`, `y_val` | Split por fracción (train = floor(filas*frac)) |
| `data.secuencias(ids, largo[, paso])` | Modelo con `entradas` ([count, largo]) y `salidas` ([count]) | Saca las ventanas de `largo` cada `paso` posiciones (por defecto 1, debe ser `>= 1`); `salidas` es el siguiente token |
| `data.one_hot(ids, depth)` | tensor `[len(ids), depth]` | Codifica en one-hot: `ids` tensor 1D o lista de enteros `0 <= id < depth`, `depth >= 1`; valida el límite de elementos antes de reservar |
| `data.normalizar(x)` | Modelo con `x` (por columna), `media`, `desviacion` | Media y desviación (poblacional) por columna; una desviación 0 queda en 1 |
| `data.aplicar(x, media, desviacion)` | tensor | Aplica `(x - media) / desviacion` con broadcast por fila o escalar; desviación 0 se trata como 1 |
| `datos.dataloader(x, y, tamano[, barajar[, semilla]])` | loader | Crea un dataloader con métodos `lote()`, `reiniciar()`, `len()`, `estado()`, `epoch()` y `lotes_restantes()` |
| `data.aumentar(x, y, "ruido", escala, n[, semilla])` | Modelo con `x`, `y`, `filas` | Originales + `n` copias con ruido gaussiano `N(0, escala)` |
| `data.aumentar(x, y, "flip", prob[, semilla])` | Modelo con `x`, `y`, `filas` | Espeja cada fila (invierte columnas) con probabilidad `prob` por fila |
| `data.aumentar(x, y, "mixup", alfa[, n, semilla])` | Modelo con `x`, `y`, `filas` | Originales + `n` mezclas `λ·a + (1−λ)·b`, `λ ~ Beta(alfa, alfa)`; `alfa = 0` no mezcla |
| `data.a_json(valor)` / `to_json` | `stringt` | JSON de un valor: Model→objeto, tensor→arreglo anidado según forma, lista→arreglo, número/stringt/bool igual, `nil`→`null`. Funciones/imágenes/videos = error |
| `data.desde_json(texto)` / `from_json` | valor | Inverso: objeto→Model, arreglo numérico regular→tensor (o lista si mezcla tipos), entero→`number`, otro decimal→`decimal`, `null`→`nil`. JSON inválido = error claro |
| `data.guardar_json(valor, ruta)` | `bool` | Escribe el JSON con salto final; crea el archivo (no carpetas padre) |
| `data.leer_json(ruta)` | valor | Lee el archivo y parsea en un paso |

`normalizar` y `aplicar` rechazan tensores sin filas o con filas vacías
(por ejemplo `zeros([0, 2])` o `zeros([2, 0])`) con un error claro en
vez de dividir o indexar sobre datos inexistentes. Los parámetros
enteros de `secuencias`/`shuffle` aceptan `number` o `decimal` integral y
rechazan decimales no enteros o fuera del rango de 64 bits (sin
saturar en silencio).

El dataloader tiene estado: `lote()` devuelve un Modelo con `x`,
`y` y `indice` (la primera fila del lote) y avanza el cursor; al
terminar un epoch se reinicia (y re-shuffleea si `barajar` es `true`).
`len()` da el número de lotes del epoch. `estado()` devuelve un `Model`
con `epoch`, `cursor` (fila actual), `filas`, `tamano_lote`, `lotes`,
`lotes_restantes` y `barajar`; `epoch()` y `lotes_restantes()`
devuelven solo esos números.

```tlang
collect data

let ds = data.csv("datos.csv")        // x, y, filas, columnas, encabezados
let ds2 = data.csv_text("x,y\n1,2\n3,4")
let sp = data.split(ds.x, ds.y, 0.8)  // train/val
let ids = [0, 1, 2, 3]
let seq = data.secuencias(ids, 2)      // siguientes tokens
let seq2 = data.secuencias(ids, 2, 2)  // ventanas cada 2 posiciones
let oh = data.one_hot(ids, 4)          // tensor [4, 4] con 1s
let norm = data.normalizar(ds.x)
let norm2 = data.aplicar(ds.x, norm.media, norm.desviacion)
let loader = datos.dataloader(ds.x, ds.y, 4, true, 42)
let lote = loader.lote()
let estado = loader.estado()
write(lote.x)
write(estado.lotes_restantes)
```

Con semilla fija la augmentación es determinista; sin semilla usa
el reloj (como `randn`). El mixup produce etiquetas suaves, así que
pide una loss de regresión (`mse`): `cross_entropy` sigue exigiendo
ids enteros. Ejemplo entrenable:
`../examples/aumentar.tlang` (ruido
sobre el train de `guardia.tlang`, con guardia).

Ejemplo completo: `../examples/datos_aft.tlang`
con su `../examples/datos_demo.csv`:

```sh
tensorlang examples/datos_aft.tlang
```

## `constructors` (alias `constructores`)

Constructores de configuración para entrenar: cada función devuelve un
`model` con valores por defecto, permite sobrescribir solo algunos
campos y valida nombres, tipos y rangos (un campo inválido es un error
que dice qué campo y por qué). No entrena ni carga datos por sí sola:
es el contrato de configuración que después usan los scripts.

| Llamada | Devuelve |
|---|---|
| `constructors.training([base][, sobrescrituras])` | Configuración de entrenamiento |
| `constructors.model([base][, sobrescrituras])` | Configuración de arquitectura |
| `constructors.data([ruta][, sobrescrituras])` | Configuración de datos |
| `constructors.optimizer([base][, sobrescrituras])` | Configuración de optimizador |
| `constructors.tokenizer([base][, sobrescrituras])` | Configuración de tokenizer |
| `constructors.chat([base][, sobrescrituras])` | System prompt y formato de chat |
| `constructors.describe(cfg)` | Texto legible con todos los campos y valores |

Formas de llamada (siempre devuelven un `model` nuevo, no mutan la base):

- `constructors.training()`: todo por defecto.
- `constructors.training(overrides)`: defaults pisados por los campos de
  `overrides` (un `model { ... }` con solo los campos a cambiar).
- `constructors.training(base, overrides)`: parte de `base` (normalmente
  otra configuración ya armada) y aplica `overrides` encima.
- `constructors.data("corpus.txt")` fija `path`; también vale
  `constructors.data("corpus.txt", overrides)` y
  `constructors.data(base, overrides)`.

Los campos se leen con punto (`cfg.lr`, `cfg.batch_size`, ...).
Ojo: `write(cfg)` sobre un `model` que tiene campo `name` imprime solo
ese nombre (regla general de `model`); para ver la configuración
completa usá `write(constructors.describe(cfg))`.

~~~tlang
collect constructors

let base = constructors.training()            // todo por defecto

model {
    steps := 500
    batch_size := 16
    gradient_accumulation_steps := 2
    max_seq_len := 64
    lr := 0.0005
    lr_scheduler := "cosine"
}
let cfg = constructors.training(model)        // defaults + sobrescrituras

model {
    lr := 0.0001
    warmup_steps := 50
}
let ajustado = constructors.training(cfg, model)  // base + sobrescrituras

write(ajustado.steps)          // 500
write(ajustado.lr)             // 0.0001
write(ajustado.block_size)     // 64 (max_seq_len es alias sincronizado)
write(ajustado.weight_decay)   // 0.01 (default que no se tocó)
write(constructors.describe(ajustado))

let datos = constructors.data("corpus.txt")
let tok = constructors.tokenizer()
let chat = constructors.chat()
write(chat.system_prompt)
write(chat.role_format)
~~~

### Valores por defecto y validación

`training`:

| Campo | Defecto | Validación / significado |
|---|---|---|
| `steps` | `1000` | Entero `>= 0`: pasos de actualización de gradiente |
| `epochs` | `none` | Entero `> 0` (opcional). Si se define, `steps` se ignora; `0` o `none` lo desactiva |
| `batch_size` | `32` | Entero `>= 1`: tamaño de lote por dispositivo |
| `gradient_accumulation_steps` | `1` | Entero `>= 1`: lote efectivo = `batch_size × gradient_accumulation_steps` |
| `block_size` / `max_seq_len` | `128` | Entero `>= 1`: largo máximo de secuencia. Son alias: cambiar uno sincroniza el otro |
| `lr` | `0.001` | Decimal `> 0`: tasa de aprendizaje |
| `weight_decay` | `0.01` | Decimal `>= 0`: regularización L2 |
| `warmup_steps` | `0` | Entero `>= 0`: pasos de calentamiento de la tasa |
| `lr_scheduler` | `"linear"` | `linear`, `cosine` o `constant` |
| `grad_clip` | `1.0` | Decimal `>= 0`: umbral de recorte de norma de gradiente |
| `seed` | `42` | Entero `>= 0`: semilla |
| `device` | `"auto"` | `auto`, `cpu` o `gpu` |
| `precision` | `"f32"` | `f32`, `f16` o `bf16` |
| `log_every` | `100` | Entero `>= 0`: frecuencia de registro de pérdida |
| `save_every` | `500` | Entero `>= 0`: frecuencia de checkpoint |
| `output_dir` | `"./outputs"` | Texto: directorio de salida |

`model`:

| Campo | Defecto | Validación / significado |
|---|---|---|
| `name` | `"mini-llm"` | Texto: nombre del tipo de modelo |
| `vocab_size` | `2048` | Entero `>= 1`: tamaño del vocabulario (sale del tokenizer) |
| `d_model` | `64` | Entero `>= 1`: dimensión de embedding |
| `n_layers` | `2` | Entero `>= 1`: número de capas |
| `n_heads` | `4` | Entero `>= 1`: número de cabezas; `d_model` debe ser divisible por `n_heads` |
| `dropout` | `0.0` | Decimal en `[0, 1)` |
| `init_std` | `0.02` | Decimal `> 0`: desvío de inicialización |

`data`:

| Campo | Defecto | Validación / significado |
|---|---|---|
| `path` | `""` | Texto: ruta del archivo de datos (sin defecto sugerido; `""` = sin ruta) |
| `format` | `"txt"` | `txt` o `jsonl` |
| `shuffle` | `true` | Bool: mezclar o no |
| `split` | `0.9` | Decimal en `(0, 1]`: proporción de entrenamiento |
| `max_length` | `128` | Entero `>= 1`: largo máximo después de tokenizar |
| `num_workers` | `0` | Entero `>= 0`: subprocesos de carga |

`optimizer`:

| Campo | Defecto | Validación / significado |
|---|---|---|
| `name` | `"adam"` | `adam`, `adamw`, `sgd` o `rmsprop` |
| `lr` | `0.001` | Decimal `> 0`: pisa la tasa de `training` |
| `beta1` | `0.9` | Decimal en `[0, 1)` |
| `beta2` | `0.999` | Decimal en `[0, 1)` |
| `epsilon` | `1e-8` | Decimal `> 0` |
| `alpha` | `0.99` | Decimal en `[0, 1)`: decay de RMSprop |
| `momentum` | `0.9` | Decimal en `[0, 1)`: momentum de SGD |
| `weight_decay` | `0.01` | Decimal `>= 0` |

`tokenizer`:

| Campo | Defecto | Validación / significado |
|---|---|---|
| `type` | `"bpe"` | `bpe`, `char` o `huggingface` |
| `vocab_size` | `2048` | Entero `>= 1` |
| `special_tokens` | `[]` | Lista de textos. En `model { ... }` se puede escribir como texto: `"<pad>, <eos>"` o `"<pad> <eos>"` (se separa por comas o espacios) |

`chat` (system prompt / formato de chat):

| Campo | Defecto | Validación / significado |
|---|---|---|
| `system_prompt` | `"Eres un asistente útil."` | Texto: prompt de sistema |
| `role_format` | `"usuario: {user}\nasistente: {assistant}"` | Texto con los marcadores `{user}` y `{assistant}` (si faltan, error) |
| `max_prompt_len` | `256` | Entero `>= 1`: largo máximo de truncamiento del prompt |

Detalles útiles:

- Un campo desconocido en `overrides` falla con `campo desconocido` y la
  lista de campos válidos (protege contra errores de tipeo como `lrr`).
- `epochs` se lee como `none` (`Nil`) cuando no está definido; al
  definir `epochs := 3` queda `3`. En `overrides`, `epochs := 0` vuelve
  a `none`.
- `max_seq_len` y `block_size` son el mismo valor: si se pasa cualquiera
  de los dos, ambos quedan iguales en la configuración resultante.
- La validación cruzada de `model` exige `d_model % n_heads == 0`.
- `describe(cfg)` sirve para cualquier `model`: imprime
  `nombre(campo=valor, ...)`, con `none` para `Nil` y textos entre
  comillas (por ejemplo `epochs=none`).

### Secciones `model.configs` / `model.general`

El `model { ... }` clásico guarda todo junto; para organizar mejor
se puede partir en secciones. `model.configs { ... }` guarda los
parámetros (steps, lr, seed…), y `model.general { ... }` sirve tanto
para configuración general como para conectar con configs: adentro
podés fusionar una sección ya declarada con `model.configs()` (sin
argumentos), y lo que escribas después gana:

```tlang
model.configs {
    steps := 100
    lr := 0.1
    seed := 42
}
model.general {
    model.configs()
    lr := 0.05          // pisa el lr de configs
}
let cfg = constructors.training(model)   // steps=100, lr=0.05, seed=42
```

`constructors.*(model)` lee las secciones con esta precedencia:
`configs` (base) → `general` → campos planos del `model { ... }`
clásico (que siguen funcionando igual y mandan sobre todo). Una
sección solo cuenta si su valor es un `model`; fusionar una sección
inexistente con `model.configs()` es error.

### Bloque `dgen { ... }`: declaraciones independientes

`dgen { ... }` guarda cosas sueltas fuera del modelo —nombres,
formatos, etiquetas, rutas— con la misma sintaxis de campos
(`nombre := valor`). No lo lee ningún `constructors.*`: queda como
un `model` en la variable `dgen` para usar con `dgen.campo`. Sirve
para anotar, en un solo lugar, lo que acompaña a la configuración sin
ser parte de ella:

```tlang
dgen {
    nombre := "red"
    formato := "pesos"
}
write(dgen.formato)   // pesos
```

Ejemplo completo: `constructors.tlang`

```sh
tensorlang librerias/constructors.tlang
```

## `paths`

Rutas, nombres de archivo y operaciones de disco, con `collect paths`.
Las funciones puras trabajan solo con texto (no tocan el disco);
`absolute` sin `base` consulta la carpeta actual; el resto
(`exists`, `is_file`, `is_dir`, `list`, `read`, `write`, `mkdir`,
`remove`, `metadata`) consulta o modifica el sistema de archivos.

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `relative.path(ruta)` | `stringt` | Normaliza una carpeta y asegura `/` final (ej. `a\b` → `a/b/`) |
| `paths.path(ruta)` | `stringt` | Alias de `relative.path` |
| `paths.normalize(ruta)` | `stringt` | Normaliza separadores a `/`, colapsa barras y resuelve `.` y `..` |
| `paths.join(a, b, ...)` | `stringt` | Une las partes con `/` y normaliza |
| `paths.dirname(ruta)` | `stringt` | Carpeta que contiene a `ruta`, con `/` final (`./` si no tiene) |
| `paths.basename(ruta)` | `stringt` | Último componente de la ruta |
| `paths.stem(ruta)` | `stringt` | `basename` sin la última extensión (`c.tar.gz` → `c.tar`) |
| `paths.extension(ruta)` | `stringt` | Última extensión sin el punto (`""` si no hay) |
| `paths.is_absolute(ruta)` | `bool` | `true` para `/...`, `C:/...` (o `C:\...`) o `//servidor/...`; `C:foo` es relativa |
| `paths.is_relative(ruta)` | `bool` | `true` si la ruta no es absoluta |
| `paths.with_extension(ruta, ext)` | `stringt` | Cambia o agrega la extensión final (`ext` con o sin punto; `""` la quita); no toca rutas de carpeta terminadas en `/` |
| `paths.absolute(ruta[, base])` | `stringt` | Resuelve `ruta` contra `base` (o la carpeta actual) y normaliza |
| `paths.exists(ruta)` | `bool` | `true` si la ruta existe |
| `paths.is_file(ruta)` | `bool` | `true` si es un archivo |
| `paths.is_dir(ruta)` | `bool` | `true` si es una carpeta |
| `paths.list(ruta)` | `Model` | Lista la carpeta: `ruta`, `archivos` (`List`), `carpetas` (`List`), `total_archivos`, `total_carpetas`, `total`, `nombres` (`List` ordenada con ambos) |
| `paths.read(ruta)` / `leer` | `stringt` | Lee el contenido de un archivo de texto (tolera BOM UTF-8 inicial) |
| `paths.write(ruta, contenido)` / `escribir` | `bool` | Escribe el archivo (crea las carpetas padre) y devuelve `true` |
| `paths.mkdir(ruta)` | `bool` | Crea la carpeta y sus padres; devuelve `true` |
| `paths.remove(ruta[, recursivo])` | `bool` | Borra archivo o carpeta (`false` si no existía); sin `recursivo` falla si la carpeta no está vacía |
| `paths.metadata(ruta)` | `Model` | `existe`, `tipo` (`archivo`/`carpeta`/`otro`/`ninguno`), `tamano`, `es_archivo`, `es_carpeta`, `modificado` (segundos Unix), `solo_lectura`, `ruta` |
| `paths.append(ruta, texto)` | `bool` | Anexa al final del archivo (crea el archivo y sus carpetas padre) |
| `paths.copy(origen, destino)` / `copiar` | `Model` | Copia archivo o carpeta recursivo: `desde`, `hasta`, `archivos`, `bytes`, `es_carpeta`. Error si el destino ya existe |
| `paths.move(origen, destino)` / `mover` | `Model` | Mueve archivo o carpeta (renombra; entre discos copia y borra); mismo reporte y misma guarda de destino |
| `paths.walk(ruta[, max_profundidad])` / `recorrer` | `Model` | Como `list` pero recursivo y con rutas completas: `archivos`, `carpetas`, totales. Profundidad `0` = solo el nivel directo |
| `paths.glob(patron)` | `Model` | Coincidencias de un patrón con `*`, `?` y `**` por segmento, buscando desde la carpeta base sin comodines: `patron`, `coincidencias` (rutas completas ordenadas), `total` |
| `paths.canonical(ruta)` / `realpath` | `stringt` | Ruta real resuelta por el SO y normalizada; error si no existe |
| `paths.tamano_total(ruta)` | `number` | Bytes totales: el archivo, o la suma recursiva de la carpeta |

Las listas (`paths.list(...).archivos`, `carpetas`, `nombres`) son
`List` de `stringt` ordenadas; se indexan con `[i]` (también negativos)
y `[inicio:fin]`, y tienen `.len`/`.length`/`.size` y `.vacia`/`.empty`.
En rutas con unidad, `C:foo` y `C:../a` son relativas a la unidad y
`normalize` las conserva (`C:../a` no pierde los `..`); solo `C:/...`
cuenta como raíz absoluta.
El ejemplo VMC `E:\vmc\ejemplos\tensorlang_vmc\04_librerias.tlang`
recorre estas operaciones de punta a punta.

`__here__` y `__out__` son variables predefinidas del intérprete
(stringt). En el REPL (sin archivo) valen la carpeta actual y su
padre. `relative.path(__here__)` sigue siendo la forma recomendada de
obtener la carpeta del archivo actual.

```tlang
collect paths

let aqui = relative.path(__here__)
let archivo = paths.join(aqui, "datos", "demo.csv")
write(paths.normalize("a\\b\\..\\c"))   // a/c
write(paths.dirname(archivo))
write(paths.basename(archivo))
write(paths.extension(archivo))        // csv
write(paths.exists(archivo))

let tmp = paths.join(aqui, "demo_paths")
write(paths.mkdir(tmp))
write(paths.write(paths.join(tmp, "nota.txt"), "hola"))
write(paths.read(paths.join(tmp, "nota.txt")))
let lista = paths.list(tmp)
write(lista.archivos[0])
let meta = paths.metadata(paths.join(tmp, "nota.txt"))
write(meta.existe)
write(meta.tipo)
write(paths.remove(tmp, true))

<end>
```

### Archivos con `open(...)` (builtin global, sin `collect`)

Para trabajar con un cursor (leer de a partes, agregar al final, binario)
está el builtin global `open(ruta[, modo])`, que no necesita `collect` y
devuelve un handle `archivo`. `paths.read`/`paths.write` siguen siendo el
atajo de una sola lectura/escritura completa. La ruta es relativa a la
carpeta actual; junto al script conviene
`paths.join(__here__, "datos.txt")`.

Modos: `r` (leer; defecto), `w` (escribir y truncar), `a` (agregar al
final) y `x` (crear nuevo; falla si ya existe). Modificadores: `t`
(texto UTF-8, por defecto), `b` (binario) y `+` (lectura y escritura).
Combinaciones válidas: `r`, `w`, `a`, `x`, `r+`, `w+`, `a+`, `x+`, `rb`,
`wb`, `ab`, `xb`, `rb+`, `wb+`, `ab+`, `xb+` (también `rt`, `wt`, `at`,
`xt`, equivalentes sin modificador). El modo se puede escribir sin
comillas como segundo argumento (`open(ruta, rb+)`) o como `stringt`
(`open(ruta, "wb+")`), y acepta cualquier orden (`w+b` = `wb+`).

| Método / propiedad | Devuelve | Qué hace |
|---|---|---|
| `read([n])` | `stringt` (texto) o `List` de bytes (binario) | Lee lo que falta o hasta `n` caracteres/bytes |
| `readline([n])` | ídem | Lee una línea, incluido el `\n` si está |
| `readlines()` | `List` | Todas las líneas que faltan |
| `write(datos)` | `number` | Escribe texto (o bytes en binario) y devuelve cuánto escribió |
| `writelines(lista)` | `nil` | Escribe cada elemento de la lista, en orden |
| `flush()` / `close()` | `nil` | Vacía el buffer / cierra el handle (idempotente) |
| `seek(offset[, desde])` | `number` | Mueve el cursor; `desde` es `0`/`1`/`2` o `"start"`/`"current"`/`"end"` |
| `tell()` | `number` | Posición actual del cursor (en bytes) |
| `readable()` / `writable()` / `seekable()` | `bool` | Permisos según el modo de apertura |
| `name` (`nombre`/`ruta`), `mode` (`modo`), `closed` (`cerrado`) | `stringt` / `bool` | Ruta tal como se pasó, modo canónico y si está cerrado |

En modo texto, `write` exige `stringt`; en binario acepta un `stringt`
(como UTF-8), una `List` de bytes (`0..255`) o un tensor 1D de bytes, y
`read` devuelve esa `List`. `write(archivo)` sobre un handle abierto y
legible imprime el contenido restante (avanza el cursor, como `read()`);
si no es legible o está cerrado, imprime `archivo(ruta, modo[, cerrado])`.
Los archivos que queden abiertos se cierran al terminar el programa,
incluso con error. Ejemplo completo:
`examples/archivos.tlang`.

## `vision`

Imágenes simples sin dependencias, con `collect vision`. Devuelve un
handle `imagen`: se lee con propiedades (`ancho`, `alto`, `canales`,
`ruta`) y métodos, y se convierte a tensor para alimentar un modelo.

Formatos soportados: **BMP** sin comprimir (24/32 bits), **PPM/PGM**
(P6/P5 binario y P3/P2 texto, de 8 y de 16 bits escalados a 8),
**PNG** de 8 bits con y sin entrelazar Adam7 (tipos 0/2/3/4/6, con
inflate propio) y **JPEG baseline** secuencial (SOF0, Huffman, gris o
YCbCr con cualquier muestreo habitual e intervalos RST, decoder
propio). El JPEG **progresivo** todavía no está soportado: da error
claro en vez de fallar feo. Al guardar, la extensión de la ruta
decide el formato (`.bmp`, `.ppm`, `.pgm`, `.png`; guardar JPG no).

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `vision.load(ruta)` | `imagen` | Carga un BMP, PPM/PGM, PNG o JPEG baseline |
| `vision.create(ancho, alto)` | `imagen` | Imagen negra RGB nueva |
| `vision.from_tensor(t, ancho, alto[, canales])` | `imagen` | Arma una imagen desde un tensor de bytes 0..255 |
| `vision.save(img, ruta)` | `bool` | Guarda según la extensión (`.bmp`, `.ppm`, `.pgm`, `.png`) |
| `vision.describe(img)` | `stringt` | Frase simple: tamaño, brillo, color predominante y bordes |
| `vision.stats(img)` | `Model` | `ancho`, `alto`, `canales`, `brillo` (0..1), `brillo_texto`, `color_dominante`, `rojo`, `verde`, `azul`, `es_oscura`, `bordes`, `ruta` |
| `vision.tensor(img)` | tensor | Píxeles 0..255, forma `[alto, ancho, canales]` |
| `vision.tensor_norm(img)` | tensor | Ídem normalizado 0..1, listo para un modelo |
| `vision.histogram(img)` | tensor | Histograma de grises en 16 bins |
| `vision.free(img)` / `img.liberar()` | `bool` | Libera la imagen del registro (RAM); `false` si ya no estaba (liberar dos veces no es error) |
| `vision.memoria()` | `number` | Bytes de píxeles vivos ahora mismo en el registro de imágenes |
| `vision.burn.video(x)` / `burn.video(x)` / `save.frames(x)` | `number` (quemados) | Quema (libera de RAM) los frames de un stream (`live.on`), un frame suelto, una lista, o los de una ruta (video/carpeta). El método `stream.quemar()` hace lo mismo sobre su stream |
| `vision.live.on(ruta[, buffer])` / `live.on(ruta, buffer=60)` | `video` | Abre un video como stream de frames: carpeta de imágenes, lista de rutas, una imagen, AVI MJPEG/DIB (decoder propio) o cualquier contenedor (mp4, mov, mkv…) vía `ffmpeg` si está en el PATH. `buffer` precarga esa cantidad de frames por adelantado (0 = al vuelo, default) |

Métodos sobre una imagen: `tensor()`/`tensor_norm()`, `gray()` (grises),
`rgb()` (3 canales), `resize(ancho, alto)`, `crop(x, y, ancho, alto)`
(x = columna, y = fila, desde 0), `rotar([grados])`/`rotate` (90°
horarios sin argumento; 180/270/negativos: múltiplos de 90),
`flip_h()`/`flip_v()`, `invertir()` (negativo `255 - v`),
`contraste(factor)` (alrededor del promedio de grises; 1 = igual,
0 = plano), `brightness(factor)` (1 = igual, 0 = negro), `blur(radio)`, `edges()`
(bordes Sobel), `pixel(x, y)` (`[r, g, b]` o número si es gris),
`set_pixel(x, y, valor)` (lista `[r, g, b]` o tensor 1D en RGB; número en
grises), `mean()` (promedios por canal), `describe()`, `stats()`,
`histogram()`, `clone()` y `save(ruta)`. Varias funciones tienen alias en
español (`cargar`, `analizar`, `gris`, `recortar`, `espejo`, `brillo`,
`difuminar`, `bordes`, `promedio`, `estadisticas`, ...).

Métodos sobre un `video` (de `live.on(...)`): `siguiente()`/`next()`
(el próximo frame como `imagen`, o `nil` al terminar; `frame == nil`
chequea el fin), `total()`, `posicion()`, `restan()`, `todos()`
(lista de los frames restantes), `reiniciar()`, `quemar()` (libera en
RAM los frames que el stream ya entregó; sigue abierto) y `cerrar()`.
Propiedades: `total`, `posicion`, `restan`, `ruta`, `ancho`, `alto`
(-1 si todavía no se conoce), `cerrado`. El video también se recorre
con `for frame in video { ... }` (streaming, sin cargar todo) y en una
comprehension (que lo drena hasta el final). Con mp4/mov/mkv hace falta
`ffmpeg` instalado; sin él, `live.on` da un error claro que sugiere un
AVI MJPEG, una carpeta de imágenes o una imagen suelta. Ejemplo completo
y ejecutable: `examples/vision_live.tlang`.

```tlang
collect vision

let video = "c:/users/alexander/videos/mi_video.mp4"
let entender = live.on(video)
let frame = entender.siguiente()
write(frame.describe())
for f in entender {
    write(f.gray().mean()[0])
}

<end>
```

**Memoria (importante en video/entrenamiento):** cada imagen creada,
cargada, derivada (`gray()`, `resize()`, ...) y cada frame de
`siguiente()` queda **viva en RAM hasta que la liberás** con
`img.liberar()` (o `vision.free(img)`); el programa no la suelta solo
porque dejes de usar la variable. Un frame 720p RGB son ~2,6 MiB: sin
liberar, 1.000 frames ≈ 2,6 GB y la RAM explota a mitad del
entrenamiento. El patrón correcto en un loop es procesar y liberar en
la misma vuelta (las derivadas también), y `vision.memoria()` deja
verificarlo en vivo:

```tlang
collect vision

let entender = live.on("c:/users/alexander/videos/mi_video.mp4")
for step in 0..500 {
    let frame = entender.siguiente()
    when frame != nil {
        let t = frame.tensor_norm()   // tu entrenamiento usa el tensor...
        frame.liberar()               // ...y el frame se va en la misma vuelta
        write(step, vision.memoria()) // memoria estable, no creciente
    }
}

<end>
```

Usar una imagen ya liberada da error claro (`No existe una imagen con
id ...`). Lo mismo vale fuera de video: toda derivada que no necesites
más, `liberar()`.

**Quemar al guardar los pesos:** `save_params(...)` y
`guardar_int8(...)` queman **automáticamente** todos los frames que
los streams `live.on` abiertos ya entregaron (las imágenes cargadas
con `vision.load` no se tocan). Así, el checkpoint periódico de un
entrenamiento deja la memoria de frames en cero sin código extra:

```tlang
collect vision

let entender = live.on("video.mp4")
for bloque in 0..100 {
    for paso in 0..50 {
        let frame = entender.siguiente()
        when frame != nil {
            let t = frame.tensor_norm()     // un paso de entrenamiento
        }
    }
    save_params("checkpoint.json", [w])     // <- quema lo entregado
    write(vision.memoria())                 // de vuelta en 0 (salvo lo demás)
}
```

A mano, en cualquier momento: `vision.burn.video(entender)` (o
`burn.video(...)` tras `collect vision`, o el método
`entender.quemar()`), `save.frames(entender)`, `save.frames("frames")`
por ruta/carpeta, o `vision.burn.video(frame)` para un frame suelto.
Todas devuelven cuántas imágenes quemaron y **no cierran el stream**:
el próximo `siguiente()` sigue desde donde venía.

```tlang
collect vision

let img = vision.load("foto.bmp")
write(img.ancho, img.alto, img.canales)
write(img.describe())
let s = vision.stats(img)
write(s.color_dominante, s.brillo_texto)
let t = img.tensor_norm()
write(t.shape.numel)

<end>
```

Ejemplo completo y ejecutable:
`examples/vision.tlang`.

## `geometry`

Geometría simple en 1D, 2D y 3D, y cuaterniones, con `collect geometry`.
Sin tipos nuevos: los puntos y vectores son listas de números (`[x]`,
`[x, y]`, `[x, y, z]`; también se acepta un tensor 1D), las figuras son
`Model` con campo `tipo` y medidas ya calculadas, y un cuaternión es la
lista `[w, x, y, z]` (multiplicación de Hamilton). Los ángulos van en
grados, salvo `grados_a_radianes`/`radianes_a_grados`.

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `punto(x[, y])` / `punto3(x, y, z)` | lista | Arma un punto/vector |
| `suma(a, b)` / `resta(a, b)` | lista | Operaciones componente a componente |
| `escala(v, factor)` | lista o figura | Escala un vector o una figura |
| `norma(v)` / `normalizar(v)` | `decimal` / lista | Largo / vector unitario |
| `producto_punto(a, b)` | `decimal` | Producto punto |
| `distancia(a, b)` / `punto_medio(a, b)` | `decimal` / lista | Distancia / punto medio |
| `angulo_entre(a, b)` | `decimal` | Ángulo en grados (0..180) |
| `intervalo(a, b)` | `Model` | 1D: `desde`, `hasta`, `longitud` (normalizado) |
| `dentro_intervalo(x, i)` | `bool` | `x` entre los extremos (inclusive) |
| `interseccion(i1, i2)` | `Model` | Solape de intervalos (`vacio` si no se tocan) |
| `circulo(x, y, radio)` | `Model` | `centro`, `radio`, `diametro`, `area`, `perimetro` |
| `rectangulo(x, y, ancho, alto)` | `Model` | `esquina`, tamaños, `centro`, `area`, `perimetro` |
| `triangulo(p1, p2, p3)` | `Model` | `p1..p3`, `centro`, `area`, `perimetro` |
| `segmento(p1, p2)` | `Model` | `desde`, `hasta`, `longitud` |
| `dentro_circulo(p, c)`, `dentro_rectangulo(p, r)`, `dentro_triangulo(p, t)`, `dentro_esfera(p, e)`, `dentro_caja(p, c)` | `bool` | Punto dentro (el borde cuenta) |
| `se_cruzan(a, b)` | `bool` | Solape entre rectángulos o entre cajas 3D |
| `esfera(x, y, z, radio)` | `Model` | `centro`, `radio`, `diametro`, `area`, `volumen` |
| `caja(x, y, z, ancho, alto, profundidad)` | `Model` | `esquina`, tamaños, `centro`, `area`, `volumen` |
| `trasladar(figura, desplazamiento)` | `Model` | Mueve la figura (vector de 1, 2 o 3 según ella) |
| `rotar(punto, grados[, centro])` | lista | Rota un punto 2D |

Cuaterniones (lista `[w, x, y, z]`):

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `cuaternion(w, x, y, z)` | lista | Arma un cuaternión (sin normalizar) |
| `q_multiplicar(a, b)` | lista | Producto de Hamilton a·b |
| `q_conjugado(q)` / `q_inverso(q)` | lista | Conjugado / inverso |
| `q_norma(q)` / `q_normalizar(q)` | `decimal` / lista | Norma / unitario |
| `desde_eje_angulo(eje, grados)` | lista | Rotación alrededor de un eje 3D |
| `a_eje_angulo(q)` | `Model` | `eje` (lista) y `angulo` en grados (0..180) |
| `girar(punto, q)` | lista | Rota un punto 3D con un cuaternión |
| `girar_eje(punto, eje, grados)` | lista | Rota un punto 3D alrededor de un eje |
| `desde_euler(rx, ry, rz)` / `a_euler(q)` | lista / `Model` | Euler en grados, orden Z·Y·X (yaw, pitch, roll) |
| `slerp(a, b, t)` | lista | Interpola entre rotaciones (t entre 0 y 1) |

Varias funciones tienen alias en inglés (`point`, `distance`, `circle`,
`sphere`, `quaternion`, `from_euler`, ...). Ejemplo completo y
ejecutable: `examples/geometry.tlang`.

```tlang
collect geometry

write(geometry.distancia([0, 0], [3, 4]))
let c = geometry.circulo(4, 4, 2)
write(c.area)
write(geometry.dentro_circulo([5, 4], c))
let q = geometry.desde_eje_angulo([0, 0, 1], 90)
let r = geometry.girar([1, 0, 0], q)
write(r[1] > 0.999)

<end>
```

## `hiperbolic`

Geometría hiperbólica simple (curvatura −1), con `collect hiperbolic`
(alias `hiperbolica`). Puntos como listas `[x, y]` (o `[x, y, z]` en el
hiperboloide) y geodésicas como `Model`, igual que en `geometry`.

Modelos: **disco de Poincaré** (`x² + y² < 1`; el borde guarda los
puntos ideales), **semiplano de Poincaré** (`y > 0`), **Beltrami-Klein**
(mismo disco, geodésicas rectas) e **hiperboloide de Lorentz**
(`−x² − y² + z² = 1`, `z ≥ 1`). Las conversiones entre modelos conservan
la distancia hiperbólica.

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `sinh(x)` / `cosh(x)` / `tanh(x)` | `decimal` | Funciones hiperbólicas |
| `asinh(x)` / `acosh(x)` / `atanh(x)` | `decimal` | Inversas (con dominio validado) |
| `distancia_disco(p, q)` | `decimal` | Distancia en el disco de Poincaré |
| `punto_medio_disco(p, q)` / `punto_en_geodesica(p, q, t)` | lista | Punto medio / punto a fracción `t` (0..1) |
| `geodesica(p, q)` | `Model` | Arco ortogonal al borde o diámetro, con `desde`/`hasta` |
| `extremos(g)` | `Model` | Puntos ideales `e1`, `e2` sobre el borde |
| `paralelas_asintoticas(p, g)` | `Model` | `hacia_e1` y `hacia_e2`: comparten extremo con `g` |
| `ultraparalela(p, g)` | `Model` | Perpendicular común a `g` por `p` (no comparte extremos) |
| `angulos_triangulo(p1, p2, p3)` | `Model` | `angulos` (grados), `suma` (< 180), `defecto` |
| `area_triangulo(p1, p2, p3)` | `decimal` | Área = defecto en radianes (Gauss-Bonnet) |
| `area_poligono(p1, p2, ...)` | `decimal` | Área por triangulación desde el primer vértice |
| `angulo_paralelismo(d)` | `decimal` | Π(d) = 2·atan(e^−d) en grados |
| `distancia_semiplano(p, q)` | `decimal` | Distancia en el semiplano |
| `geodesica_semiplano(p, q)` | `Model` | Línea vertical o semicírculo ortogonal al eje |
| `distancia_klein(p, q)` | `decimal` | Distancia de Klein por razón cruzada |
| `disco_a_semiplano(p)` / `semiplano_a_disco(p)` | lista | Cayley y su inversa |
| `disco_a_klein(p)` / `klein_a_disco(p)` | lista | Cambio de coordenadas |
| `disco_a_hiperboloide(p)` / `hiperboloide_a_disco(p)` | lista | Proyección estereográfica y su inversa |
| `distancia_hiperboloide(p, q)` | `decimal` | Distancia de Lorentz: `acosh(z₁z₂ − x₁x₂ − y₁y₂)` |
| `isometria_disco(a, grados, z)` / `isometria_disco_inversa(a, grados, z)` | lista | Automorfismo de Möbius e^{iθ}(z−a)/(1−āz) y su inversa |
| `trasladar_semiplano(p, dx)` / `escalar_semiplano(p, f)` / `invertir_semiplano(p)` | lista | Isometrías del semiplano |
| `triangulo_lados(a, b, c)` | `Model` | Lados → `angulos`, `defecto`, `area` (ley de cosenos hiperbólica) |
| `triangulo_angulos(A, B, C)` | `Model` | Ángulos en grados → `lados`, `defecto`, `area` (ley dual) |

Ejemplo completo y ejecutable:
`examples/hiperbolica.tlang`.

```tlang
collect hiperbolic

write(hiperbolic.distancia_disco([0, 0], [0.5, 0]))
let g = hiperbolic.geodesica([-0.5, 0], [0.5, 0])
write(hiperbolic.extremos(g))
let t = hiperbolic.angulos_triangulo([0, 0], [0.5, 0], [0, 0.5])
write(t.suma < 180.0, hiperbolic.area_triangulo([0, 0], [0.5, 0], [0, 0.5]))

<end>
```

## `metrics`

Métricas de entrenamiento, generación y datos en funciones puras, con
`collect metrics` (alias `metricas`). Nada se mide solo: el programa
guarda sus losses, gradientes, predicciones y textos, y `metrics`
calcula sobre esos valores. Las pérdidas van en nats (log natural).

| Bloque | Funciones |
|---|---|
| Hiperbólicas | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` (las mismas que en `hiperbolic`) |
| Pérdida y predicción | `media`, `promedio_ventana(valores, n)`, `perplejidad(loss)` = e^loss (alias `ppl`), `bits_por_caracter(loss)` (alias `bpc`), `bits_por_byte(loss, caracteres, bytes)` (alias `bpb`), `gap(val, train)`, `accuracy(preds, reales)`, `accuracy_topk(ranked, reales, k)`, `entropia(probs)`, `mejor_val(losses)` → `Model{valor, paso}`, `eval(logits, targets)` → `Model{loss, accuracy, perplejidad, n}` (evaluate un dataset de una pasada), `split(datos, fraccion[, semilla])` → `Model{train, val}` (reparto determinista para validación) |
| Salud del entrenamiento | `grad_norm(params)`, `norma_pesos(params)`, `num_params(params)`, `memoria_params(params)` (8 bytes por parámetro), `norma_tras_clip(norm, clip)`, `porcentaje_clip(normas, clip)`, `ratio_actualizacion(deltas, pesos)`, `contar_explosiones(valores)` (NaN/inf), `varianza`, `desviacion`, `pendiente` (regresión lineal), `lr_cosine(lr0, paso, total)`, `lr_escalones(lr0, paso, cada, factor)`, `lr_exponencial(lr0, paso, factor)` (los schedulers devuelven la tasa del paso: se aplican con `opt.set_lr(...)`) |
| Rendimiento | `pasos_por_segundo`, `tokens_por_segundo`, `eta(segundos, paso, total)`, `tamano_checkpoint(params)`, `flops(num_params, tokens)` = 6·N·T, `epocas(pasos, batch, ejemplos)`, `tokens_vistos(pasos, batch, largo)` |
| Generación | `exact_match(preds, refs)`, `accuracy_por_categoria(cats, ok)` → `Model` por categoría, `accuracy_por_longitud(largos, ok)` → `corta`/`media`/`larga`, `cer`/`wer` (distancia de edición), `bleu` (corpus, sin suavizado), `rouge1`, `rouge_l`, `palabras_validas(texto, vocab)`, `formato_correcto(textos, prefijo)`, `longitud_promedio`, `porcentaje_al_limite(textos, limite)`, `tasa_repeticion` (bigramas), `distinct1`, `distinct2`, `perplejidad_media(losses)` |
| Datos y tokenizer | `tokens_por_caracter(tokens, caracteres)`, `porcentaje_desconocidos(ids, vocab)`, `tokens_por_ejemplo(largos)` → `min`/`max`/`promedio`, `duplicados(textos)` → `total`/`unicos`/`duplicados`, `fuga(train, val)` → `en_ambos`/`fraccion_val`, `distribucion_tokens(ids, vocab)` → tensor de conteos, `vocab_usado(ids)` |
| Tareas específicas | `error_absoluto_medio` (MAE), `error_relativo_medio`, `precision(tp, fp)`, `recall(tp, fn)`, `f1(p, r)`, `precision_macro`/`recall_macro`/`f1_macro(matriz)` y `metricas_macro(matriz)` → `precision`/`recall`/`f1`/`clases` (promedio simple entre clases, one-vs-rest, desde la matriz cuadrada filas=reales), `metricas_clasificacion(preds, reales, clase)` → `precision`/`recall`/`f1`/`accuracy`/`tp`/`fp`/`fn`/`tn`, `matriz_confusion(preds, reales, etiquetas)` → tensor `[n, n]` (filas=reales), `f1_palabras(pred, ref)`, `f1_qa(preds, refs)` |

Ejemplo completo y ejecutable:
`examples/metrics.tlang`.

```tlang
collect metrics

let train = [2.4, 1.9, 1.6, 1.4]
write(metrics.promedio_ventana(train, 3))
write(metrics.perplejidad(metrics.media(train)))
write(metrics.exact_match(["hola"], ["hola"]))
write(metrics.metricas_clasificacion([1, 1, 0], [1, 0, 0], 1).accuracy)

<end>
```

## `optimizers`

Optimizar pesos y que el modelo pese menos, con `collect optimizers`
(aliases `optimizadores` y `optimizar`). Se apoya en lo que ya existe
(`adam(...)`, `opt.step()`, `.to(f32)`, `save_params(...)`) y suma el
promedio móvil, la poda y la cuantización int8. Casi todo tiene alias
en español: `podar`, `crear_ema`, `actualizar_ema`, `aplicar_ema`,
`restaurar_ema`, `contar_parametros` (y `tamano` por `tamano_bytes`).

| Bloque | Funciones |
|---|---|
| Pesos que entrenan mejor | `ema_crear(params, factor)`, `ema_update(estado)`, `ema_apply(estado)`, `ema_restore(estado)` (promedio móvil exponencial; `factor` en `[0, 1)`) |
| Pesos que ocupan menos | `prune(params, umbral)` (poda por umbral), `poda_porcentual(params, fraccion)` (el X% más chico, global), `a_f32(params)` (baja a precisión simple), `cuantizar(x[, "canal"])` → `Model{kind, n, scale, zp, min, max, error_max, q}` (con `"canal"`: escala por fila en matrices 2D), `desquantizar(empaquetado[, forma])` |
| Anti-overfitting | `dropout(x, p)` (inverted dropout diferenciable), `guardia(params, paciencia)`, `actualizar(estado, val_loss)`, `parar(estado)`, `restaurar_mejor(estado)` |
| Medir antes de tocar | `count_params(params)`, `resumen(params)` → `n_params`, `ceros`, `min/max/media`, `bytes_f64/f32/f16/int8`, `tamano_bytes(params[, formato])` |
| Archivo que pesa menos | `guardar_int8(ruta, params)`, `cargar_int8(ruta, params)` (formato `.tli`: 1 byte por peso + escala por tensor) |

La poda pone a cero los pesos con `|w| <= umbral` (muta las
variables; sobre un tensor suelto devuelve una copia podada) y
`poda_porcentual(params, f)` pone a cero el `f` más chico en valor
absoluto de todos los parámetros (umbral global calculado, mismo
reporte `podados`/`total`/`fraccion_podada`). La cuantización con
`cuantizar(x, "canal")` usa una escala por fila en matrices 2D:
cuando las filas tienen magnitudes muy distintas el error medio
baja muchísimo frente a la escala única por tensor, y
`desquantizar` reconstruye la forma sola (trae `forma` guardada). El
estado EMA vive en el intérprete (como el `optimizer` de `adam(...)`):
`ema_update` acumula el promedio, `ema_apply` lo copia a los pesos y
`ema_restore` vuelve a los pesos de cuando se creó. `cuantizar` guarda
la rejilla int8 simétrica por tensor (escala + códigos) dentro del
`Model`: es el formato listo para empaquetar en archivo sin cambiar
la API; `desquantizar` reconstruye el tensor. `tamano_bytes` estima
bytes de datos puros; un archivo real suma encabezados o el JSON de
`save_params`.

Anti-overfitting: `dropout(x, p)` es inverted dropout diferenciable
(`p = 0` es identidad). La guardia vigila la validación:
`guardia(params, paciencia)` crea el estado, `actualizar(estado,
val_loss)` guarda el mejor snapshot y marca el tope, `parar(estado)`
dice si hay que cortar y `restaurar_mejor(estado)` vuelve al mejor
punto. Ejemplo: `examples/guardia.tlang`
(sin guardia el val termina en 3.58 memorizando; con guardia corta
en el paso 31 y restaura, val 0.90).

Por defecto también entrena mejor sin tocar nada: `adam(params, lr)`
trae `weight_decay = 0.01`, `cross_entropy(...)` trae suavizado 0.05
y `constructors.training` trae warmup del 5% de steps con scheduler
cosine. Todo se apaga pasando el valor viejo explícito (`0.0`).

Optimizadores como objetos (mismo `opt.step()` / `zero_grad()` /
`set_lr` / `lr()` que `adam(...)`): `adamw(params, lr[, wd])` es el
AdamW desacoplado con nombre legible; `rmsprop(params, lr[, alpha[,
epsilon[, wd]]])` (defaults `alpha = 0.99`, `epsilon = 1e-8`,
`wd = 0.01`); `sgd(params, lr[, momentum[, wd]]])` con momentum
clásico como objeto (defaults `momentum = 0.9`, `wd = 0.01`). El
`sgd_step([params], lr)` viejo (sin momentum) sigue existiendo.
`lion(params, lr[, beta1[, beta2[, wd]]])` (defaults
`beta1 = 0.9`, `beta2 = 0.99`, `wd = 0.01`) actualiza solo con el
signo del momentum: no guarda segundo momento y rinde fuerte en
pocos pasos. Todo optimizador objeto acepta
`guardar_estado(ruta)` / `cargar_estado(ruta)`: guardan y restauran
momentos, contadores e hiperparámetros para reanudar un
entrenamiento exactamente donde iba (error claro si el archivo es
de otro optimizador o no coincide en formas). El recorte por valor
es `clip_grad_value([params], max_val)`, además del `clip_grad`
por norma global.
Ejemplo: `examples/optimizadores.tlang`.

Archivo int8 (`.tli`): `guardar_int8(ruta, params)` escribe 1 byte
por peso más la escala por tensor, y `cargar_int8(ruta, params)`
reconstruye las variables (misma cantidad y formas, o error claro).
El JSON de `save_params` sigue siendo el formato exacto; el `.tli`
es el que pesa ~8x menos, con error acotado por la rejilla
(`cuantizar(...).error_max`). Ejemplo:
`examples/guardar_int8.tlang`.

Ejemplo completo y ejecutable:
`examples/optimizers.tlang`.

```tlang
collect optimizers

let w = var([[0.001, 2.0]])
let ema = optimizers.ema_crear([w], 0.9)
let p = optimizers.prune([w], 0.01)
write(p.podados)
write(optimizers.resumen([w]).bytes_f64)
let packed = optimizers.cuantizar(w)
write(packed.scale)

<end>
```

## `formats`

Formatos de pesos definidos por el usuario, con `collect formats`
(alias `formatos`). En vez de depender de los formatos fijos
(`save_params` JSON o `guardar_int8` `.tli`), cada programa crea su
propio formato —un nombre que hace de magic más una extensión— y
guarda/carga los pesos con ese layout binario. Simple y a medida.

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `formats.formats(nombre[, ext])` (atajo `formato(...)`; alias `nuevo`/`new`) | formato | Crea el formato: magic = nombre (1–8 bytes); la extensión se deriva del nombre en minúsculas salvo que se pase explícita |
| `f.guardar(ruta, params)` | bool | Guarda los tensores exactos (f64) |
| `f.guardar_f32(ruta, params)` | bool | Guarda en f32 (mitad de bytes por valor; pierde precisión) |
| `f.guardar_int8(ruta, params)` | bool | Guarda cuantizando cada tensor a int8 con su escala |
| `f.guardar_f16(ruta, params)` | bool | Guarda en f16 (2 bytes por valor; layout v3) |
| `f.guardar_int8_canal(ruta, params)` | bool | Int8 con escala por fila en matrices 2D (v3); usable con `optimizers.cuantizar(x, "canal")` |
| `f.guardar_sparse(ruta, params)` | bool | Guardado disperso (huecos de ceros + valores, v3); ideal para pesos podados |
| `f.cargar(ruta)` | lista | Devuelve los tensores; error claro si la magic no es la del formato |
| `f.cargar_modelo(ruta)` | model | Igual que `cargar` pero con los nombres guardados (`t0`, `t1`… si no tenían) |
| `f.cargar_en(ruta, vars)` | bool | Carga **en** las variables dadas (valida cantidad y formas), sin crear tensores nuevos |
| `f.inspeccionar(ruta)` | model | `formato`, `version`, `bytes_archivo`, `con_crc`, `crc_ok`, `tensors` [{nombre, forma, dtype, numel}] sin cargar los datos |
| `f.es_valido(ruta)` | bool | `true` si el archivo empieza con la magic de `f` |
| `f.extension` / `f.nombre` | stringt | Extensión (sin punto) y nombre del formato |
| `formats.reservadas()` | lista | Extensiones que ningún formato puede usar |
| `formats.es_reservada(ext)` | bool | `true` si la extensión está reservada |

`params` acepta una lista de tensores o variables `var(...)`, un solo
tensor/var, o un `model` (las claves se guardan como nombre de cada
tensor). Layout (little-endian): magic de 8 bytes con padding
`\0`, versión `u32`, cantidad de tensores `u32`, y por tensor:
nombre, dimensiones, dtype (`0` = f64, `1` = f32, `2` = f16,
`3` = int8, `4` = int8 por canal, `5` = sparse) y datos
crudos; al final, un CRC32 de todo lo anterior —`cargar` lo verifica
y un archivo corrupto falla con «checksum inválido»—. La v1 (sin CRC)
y la v2 también se leen: la versión 3 solo aparece si el guardado usó
los dtype nuevos, así los archivos clásicos quedan byte a byte igual.

Las extensiones reservadas (error al crear el formato) son las del
SO y ejecutables (`.exe`, `.dll`, `.bat`, `.ps1`…), las de código
fuente de lenguajes (`.py`, `.rs`, `.tlang`…) y las internas (`.tli`):
un formato de pesos nunca debe disfrazarse de otra cosa.

Ejemplo: `examples/formats_demo.tlang`.

```tlang
collect formats

let f = formats.formats("soy_gaY")   // magic + extensión .soygay derivada
let w = var([[1.5, -2.25], [3.0, 0.125]])
let b = var([0.5, -0.5])
f.guardar("red.soygay", [w, b])
let c = f.cargar("red.soygay")
write(c[0])

<end>
```

## `notebooks`

Lee notas `.note` de MathNote (JSON `TENSORLANG-NOTE` con una o varias
celdas) y las ejecuta desde AFT, con `collect notebooks`:

| Llamada | Devuelve |
|---|---|
| `notebooks.file(ruta, "read")` | Modelo con `title`, `formula`, `strokes`, `result`, `procedure`, `numeric`, `engine`, `result_tensor`, `created` y `celdas` (los campos de la primera celda en la raíz; `celdas` es la `List` de todas) |
| `notebooks.run` | Proxy `notebooks.run` (con `collect notebooks` también queda como `run`); de ahí sale `run.math(...)` |
| `run.math(nota)` (miembro `run_math`) | Modelo con `result`, `procedure` (numerado), `numeric`, `engine`, `formula`, `result_tensor`, `result_number` |
| `notebooks.file(ruta, "write", nota)` | `true` al guardar la nota en disco (tiene una celda) |
| `notebooks.file(ruta, "write_split", nota)` | `true` al guardar el formato plano dividido: el `.note` solo con la formula y el `.resh` hermano solo con el resultado plano (`1+1` → `.note` en `1+1`, `.resh` en `2`) |
| `notebooks.file(ruta, "write_note", nota)` / `"write_resh"` | `true` al guardar solo el `.note` plano (formula) o solo el `.resh` hermano (resultado) |
| `notebooks.file(ruta, "append", nota)` | `true` al agregar una celda al final; crea la nota si no existe y conserva `title`/`created` |
| `notebooks.count(ruta)` | `number` con la cantidad de celdas de la nota |
| `notebooks.cell(ruta, indice)` | Modelo de la celda con `title`, `created`, `indice` (0-based; negativos desde el final), `total` y los campos de la celda |
| `notebooks.eval(formula)` | Igual que `run.math` sobre una nota ad hoc con `formula`, sin tocar el disco |

Cada celda es un `Model` con `formula`, `strokes`, `result`,
`procedure`, `numeric`, `engine` y `result_tensor` (`numeric`/`engine`
solo se escriben en el archivo si no están vacíos; la GUI de MathNote
los ignora al leer). En `"append"`, si la nota ya existe se
mantienen su `title` y `created` (solo se completa `title` si estaba
vacío, y `created` si faltaba); si no existe se crea con el `title` de
la nota entrante y la fecha actual. Un índice fuera de rango en
`notebooks.cell` falla con error claro.

El `.note` tambien puede ser **plano dividido**: un archivo de
solo texto con la formula (sin JSON) y un `.resh` hermano con solo
el resultado plano. Al leer un `.note` plano, `formula` es su
contenido y `result` el del `.resh` si existe (`count`/`cell`
valen 1/0, una celda); el JSON de siempre se sigue leyendo igual.
En ese formato no viajan procedimiento, trazos ni tensor (para eso
estan los modos JSON `"write"`/`"append"`).

Compatibilidad con la GUI de MathNote, en los dos sentidos: al leer
se acepta `format` `"TENSORLANG-NOTE"` (el que escribe la GUI) o
`"mathnote"` (el que documentaba su README viejo), `strokes` y
`procedure` como arreglos JSON (se conservan: los trazos
serializados y el procedimiento numerado por líneas) y las salidas
de versiones viejas de la GUI que guardaban todo formateado en
`result` (`Resultado: ...`, `Procedimiento:`, `Numerico:`, `Motor:`)
con `procedure` vacío — al leerlas se separan en
`result`/`procedure`/`numeric`/`engine`. Al escribir siempre sale
`TENSORLANG-NOTE` con esos campos como strings, que es lo que la
GUI lee (ella usa la primera celda).

Validaciones al leer: si el JSON trae `version`, debe ser el entero `1`
(un `"1"` o `1.5` da error `'version' debe ser el número entero 1`); un
`result_tensor` irregular, mixto o no numérico falla con error en
`notebooks.file`/`notebooks.cell`/`notebooks.append` en vez de quedar en
`nil` silenciosamente. Al escribir, los números no finitos se guardan
como `null` para no generar JSON inválido.

**Compatibilidad con tensores:**

- Si la nota trae `result_tensor` (JSON numérico anidado), al leerla
  vuelve como tensor de AFT operable (`nb.result_tensor + 1`, `@`, etc.);
  si no lo trae, el campo es `nil`.
- Si la fórmula de la nota es tensorial (empieza con `` o usa `@`),
  `run.math` la evalúa **en AFT** y devuelve ese tensor en
  `result_tensor` (y en `result_number` si es un escalar). Las demás
  fórmulas van al engine de MathNote, como siempre.
- Al guardar con `"write"` o `"append"`, un campo `result_tensor`
  tensorial de la celda se persiste dentro del `.note`.

```tlang
collect paths
collect notebooks

let archivo = relative.path(__here__) + "demo.note"
let nb = notebooks.file(archivo, "read")

let resultado = run.math(nb)
let guardar_resultado = resultado

write(nb.formula)
write(guardar_resultado.result)
write(guardar_resultado.procedure)
write(relative.path(__out__))
write(notebooks.count(archivo))
let ultima = notebooks.cell(archivo, -1)
write(ultima.indice, ultima.total)
let evaluada = notebooks.eval("x^2 - 4 = 0")
write(evaluada.result)

<end>
```

Ejemplo completo: [`../examples/notebooks.tlang`
con su `../examples/demo.note`:

```sh
tensorlang examples/notebooks.tlang
```

`run.math` usa el engine Python de MathNote (`MATHNOTE_ENGINE` o
`E:\mathnote\engine\math_engine.py` por defecto): el resultado y el
procedimiento salen de SymPy/NumPy/JAX, no de este intérprete. El
ejecutable Python se elige con `MATHNOTE_PYTHON`, luego `AFT_PYTHON`, y
si no con los candidatos del sistema (`C:\Python314..311\python.exe` en
Windows o `python3`/`python` en el `PATH` en Unix). `MATHNOTE_TIMEOUT`
fija el límite en segundos para el engine (por defecto `60`; `0` lo
desactiva); si vence, se mata el proceso y `run.math` falla con error
claro `superó el tiempo límite`.

## `python` (Python embebido)

Ejecuta Python real desde AFT, en un subprocess con el Python del
sistema, sin sintaxis nueva que aprender:

```tlang
python.exect = (
    Print("hola mundo")
)
```

Imprime lo que el snippet imprime en stdout (igual que un `write`).
Las variables visibles de AFT (escalares/texto/tensores) entran al
namespace de Python. `Print` y `Write` son alias de `print`.

Con `.save`, las variables que define Python vuelven a AFT:

```tlang
python.exect.save = (
    a = 5
)
write(a)   // 5
```

Los valores que regresan pueden ser `number`, `decimal`, `stringt`,
`bool`, `nil` o tensores (listas numéricas anidadas). También vale la
forma llamada tras `collect python`: `python.exect("print(1)")`
(sin guardar variables). Sin entrada interactiva: un `input()` en el
snippet falla como cualquier error de Python, que sale como error de
AFT (`Error en python.exect: ...`).

Además, con `collect python`:

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `python.version()` | `stringt` | Versión real del Python configurado (se consulta ejecutándolo) |
| `python.path()` | `stringt` | Ruta del ejecutable real de Python (`sys.executable`, con `/`) |
| `python.file(ruta)` | `nil` | Ejecuta el script `.py` de `ruta` con ese Python e imprime su stdout; si falla, da error con el código de salida y el stderr |

El ejecutable se elige con `MATHNOTE_PYTHON` o `AFT_PYTHON` (si están
definidos y no vacíos) y el resto se resuelve como en `notebooks`; un
`AFT_PYTHON` inexistente se reporta nombrando esa ruta. `python.exect`
tiene un límite de tiempo configurable con `AFT_PYTHON_TIMEOUT` en
segundos (por defecto `600`; `0` lo desactiva): al vencer se mata el
proceso y se devuelve error `superó el tiempo límite`. Si falla la
escritura del código hacia `stdin`, se mata el proceso y se informa el
error en vez de dejarlo colgado.

```tlang
collect python

write(python.version())
write(python.path())
python.file("script.py")

<end>
```

Ejemplo completo: `../examples/python_embebido.tlang`

```sh
tensorlang examples/python_embebido.tlang
# hola mundo / 5 / 8
```

## `processing` (procesos externos)

Ejecuta procesos del sistema al estilo de `subprocess` de Python, sin
dependencias externas. Se importa con `collect processing`:

```tlang
collect processing

let r = processing.run("echo hola")
write(r.stdout)       // hola
write(r.returncode)   // 0
write(r.success)      // true

<end>
```

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `processing.run(cmd[, opciones])` | `Model` | Ejecuta y captura `stdout`, `stderr`, `returncode`, `success`, `cmd`, `timed_out` |
| `processing.check(cmd[, opciones])` | `Model` | Como `run`, pero falla con error si el código de salida no es 0 (o vence el `timeout`) |
| `processing.output(cmd[, opciones])` | `Model` | Imprime `stdout`/`stderr` en la salida actual y devuelve el mismo `Model` que `run` |
| `processing.call(cmd[, opciones])` | `number` | Deja que `stdout`/`stderr` salgan directo (heredados) y devuelve el código de salida |
| `processing.which(programa)` | `stringt` | Ruta del ejecutable encontrado en el `PATH` (con `/`; `""` si no está) |
| `processing.argv(programa, arg1, ...)` | `Lista` | Arma la lista de argumentos para `cmd` (los literales `[...]` de AFT son tensores numéricos) |
| `processing.env(clave, valor, ...)` | `Model` | Arma un `Model` de variables de entorno para la opción `env` |

`cmd` puede ser:

- Un `stringt`: se ejecuta con el shell del sistema (`cmd.exe /C` en
  Windows, `sh -c` en Unix), como `subprocess.run(cmd, shell=True)`.
- Una `Lista` de `stringt` (por ejemplo de `processing.argv(...)`):
  `[programa, arg1, ...]`, directo, sin shell ni interpretación de
  comodines.

`opciones` es un `Model` opcional (el bloque `model { campo := valor }`)
con estos campos, todos opcionales:

| Campo | Tipo | Default | Qué hace |
|---|---|---|---|
| `input` | `stringt` | sin entrada | Texto que se envía a `stdin` (se cierra al terminar) |
| `cwd` | `stringt` | carpeta actual | Carpeta de trabajo del proceso |
| `env` | `"CLAVE=VALOR"`, `Lista` de `"CLAVE=VALOR"` o `Model` | entorno actual | Variables que se agregan o sobrescriben sobre el entorno heredado |
| `timeout` | `number`/`decimal` (segundos) | sin límite | Si vence, se mata el proceso y `timed_out` queda `true` |
| `check` | `bool` | `false` (`true` en `processing.check`) | Si el código de salida no es 0, devuelve error |
| `shell` | `bool` | `true` con `stringt`, `false` con `Lista` | `true` solo con `stringt`; `false` solo con `Lista` |

El `Model` resultado de `run`/`check`/`output` tiene:

| Campo | Tipo | Significado |
|---|---|---|
| `stdout` | `stringt` | Salida estándar capturada (UTF-8 con reemplazo) |
| `stderr` | `stringt` | Salida de error capturada (UTF-8 con reemplazo) |
| `returncode` | `number` | Código de salida (`0` = éxito; `-1` si no hay código) |
| `success` | `bool` | `returncode == 0` y no venció el `timeout` |
| `cmd` | `stringt` | El comando tal cual (texto, o lista unida con espacios) |
| `timed_out` | `bool` | `true` si se agotó el `timeout` y se mató el proceso |

Ejemplo con `input`, `env` y `check`:

```tlang
collect processing

model {
    input := "hola\n"
    env := processing.env("MODO", "prueba")
}
let r = processing.run(
    processing.argv("python", "-c", "import os, sys; print(sys.stdin.read().strip().upper(), os.environ['MODO'])"),
    model
)
write(r.stdout)       // HOLA PRUEBA

let ok = processing.check("echo listo")
write(ok.returncode)  // 0
```

Notas:

- La salida se decodifica como UTF-8 con reemplazo; si el proceso usa
  otra codificación (por ejemplo la consola OEM de Windows), los bytes
  inválidos se reemplazan por `�`.
- `input()`/`print()` del proceso hijo no se conectan con los de AFT:
  la entrada se pasa con la opción `input` y la salida se recibe en el
  `Model` (o se hereda con `processing.call`).
- `check` (o `check := true` en `run`/`output`/`call`) devuelve error
  con el código de salida y hasta 1000 caracteres del `stderr` (o del
  `stdout` si no hay `stderr`).
- Con `timeout` en `processing.call` el proceso se mata, pero `call`
  devuelve un `number` (no informa `timed_out`).
- En Windows el proceso se lanza en su propio grupo y el timeout usa
  `taskkill /T /F`; en Unix usa `process_group(0)` y `kill -KILL` al
  grupo. Así se mata también a los procesos hijos (por ejemplo el
  `ping`/`sleep` que lanza el shell) y la captura de `stdout`/`stderr`
  no queda colgada esperando pipes heredados.
- Si falla la escritura de `input` hacia `stdin`, el proceso se mata y
  se devuelve error con el detalle.
- Errores de uso (opción desconocida, `shell` incompatible con el tipo
  de `cmd`, `cwd` inexistente, programa no encontrado, `env` sin `=`)
  salen como errores de AFT con el detalle.

Ejemplo completo: `../examples/processing.tlang`

```sh
tensorlang examples/processing.tlang
```

## `hugging_face`

Cliente de Hugging Face Hub con `collect hugging_face`: usuario y token,
datasets ("databases"), modelos, Spaces, URL directa y descarga de
archivos. Los nombres de asignación los elegís vos (no hay nombres
fijos):

```tlang
collect hugging_face

let Usuario = "stanfordnlp"
let Dataset = Usuario + "/imdb"
let Token = ""                       // "" = acceso anónimo

let datos_cargados = charge.dataset(Dataset, Token)
write(datos_cargados.name)
write(datos_cargados.downloads)
write(datos_cargados.files)

let yo = hugging_face.whoami()       // usa HF_TOKEN si está definido
write(yo.name)
write(yo.orgs)

let perfil = hugging_face.user("julien-c")
write(perfil.fullname)
write(perfil.is_pro)

let modelos = hugging_face.models("gpt2", "", 3)
write(modelos.count)
write(modelos.names)

let modelo = hugging_face.model("gpt2", "")
write(modelo.pipeline_tag)
write(modelo.files)

let spaces = hugging_face.spaces("gradio", "", 3)
write(spaces.count)
let space = hugging_face.space("gradio/hello_world", "")
write(space.name)
write(space.author)
write(hugging_face.url("gpt2", "config.json"))

let descarga = hugging_face.download("gpt2", "config.json", "config.json", "")
write(descarga.bytes)

<end>
```

| Llamada | Devuelve |
|---|---|
| `hugging_face.whoami([token])` | Model con `name`, `fullname`, `email`, `type`, `is_pro`, `orgs` (dueño del token) |
| `hugging_face.user(usuario[, token])` | Model con `name`, `fullname`, `type`, `is_pro`, `orgs` (perfil público) |
| `hugging_face.datasets([consulta[, token[, limite]]])` | Model con `count`, `names` (búsqueda/lista de datasets) |
| `hugging_face.dataset(repo[, token])` | Model con `name`, `author`, `downloads`, `likes`, `tags`, `sha`, `files` |
| `hugging_face.models([consulta[, token[, limite]]])` | Model con `count`, `names` (búsqueda/lista de modelos) |
| `hugging_face.model(repo[, token])` | Model con `name`, `author`, `downloads`, `likes`, `tags`, `sha`, `pipeline_tag`, `library_name`, `files` |
| `hugging_face.spaces([consulta[, token[, limite]]])` | Model con `count`, `names` (búsqueda/lista de Spaces) |
| `hugging_face.space(repo[, token])` | Model con `name`, `author`, `downloads`, `likes`, `tags`, `sha`, `pipeline_tag`, `library_name`, `files` |
| `hugging_face.file(repo, archivo[, token])` | El archivo como stringt |
| `hugging_face.download(repo, archivo, destino[, token])` | Model con `path`, `bytes` (descarga a disco, binarios incluidos) |
| `hugging_face.url(repo, archivo)` | `stringt` con la URL directa `https://huggingface.co/<repo>/resolve/main/<archivo>` (sin tocar la red) |
| `hugging_face.file_rev(repo, archivo, revision[, token])` / `download_rev(repo, archivo, destino, revision[, token])` / `url_rev(repo, archivo, revision)` | como `file`/`download`/`url` pero en otra rama o tag (la revisión se codifica por segmento) |
| `hugging_face.archivos(repo[, token])` | Model con `repo`, `count`, `archivos` ([{`nombre`, `tamano`}]) y `nombres`; busca en modelos y, si no está, en datasets |
| `hugging_face.existe(repo[, token])` | `bool` (existe como modelo o como dataset) |
| `hugging_face.upload(repo, archivo_local, ruta_repo[, token])` | Model con `path`, `repo`, `bytes`: sube un archivo local (PUT, modelos); requiere token y archivo local real |
| `hugging_face.token_configurado([token])` | `bool` si hay token efectivo (sin mostrarlo); con `""` fuerza anónimo y da `false` |

- `repo` es `"usuario/nombre"` (también acepta la URL completa de HF,
  `/datasets/...`, `/tree/...`, `/blob/...`); `usuario` acepta `@nombre`
  o la URL del perfil. `url` normaliza el repo y el archivo (codifica
  espacios y caracteres especiales) y falla si alguno queda vacío.
- `token` es opcional: si se pasa un stringt no vacío se usa ese token;
  `""` fuerza acceso anónimo; si se omite se buscan las variables de
  entorno `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` y
  `HUGGINGFACEHUB_API_TOKEN` (en ese orden).
- `limite` en listados: entero entre 1 y 1000 (por defecto 20).
- Los listados (`datasets`, `models`, `spaces`) devuelven `count`
  (`number`) y `names` (`stringt` con los ids separados por `\n`).
- Alias de namespace: `hf`, `HuggingFace`, `huggingface`, `charge`, `Charge`
  (todos exponen `whoami`, `user`, `datasets`, `dataset`, `models`,
  `model`, `spaces`, `space`, `file`, `download` y `url`).
- Transporte por `curl` del sistema (sin dependencias HTTP nuevas);
  un error de la API (repo inexistente, token inválido) sale como
  error de AFT con el mensaje de HF. `hugging_face.file` solo interpreta
  como error de API un cuerpo que sea exactamente `{"error": "..."}`;
  un JSON de contenido con campo `error` y otras claves se devuelve tal
  cual. Las URL se pasan a `curl` tras `--` para que no se confundan
  con opciones.
- `model` tras un punto es aceptado por el parser (`hugging_face.model`,
  `hugging_face.user`, etc.), aunque sean palabras clave del lenguaje.

Ejemplo completo: `../examples/hugging_face.tlang`

```sh
tensorlang examples/hugging_face.tlang
```

## `zipper`

Archivos `.zip` sin dependencias, con `collect zipper`:

| Llamada | Devuelve | Qué hace |
|---|---|---|
| `zipper.comprimir(origen, destino)` / `compress`, `crear` | `Model` | Empaqueta un archivo o una carpeta recursiva en un `.zip`: `destino`, `entradas`, `bytes_entrada`, `bytes_zip`. Las rutas internas usan `/`; una carpeta se guarda con su contenido como raíz |
| `zipper.descomprimir(zip, carpeta)` / `extract`, `extraer` | `Model` | Extrae todo en `carpeta` (la crea): `carpeta`, `entradas`, `bytes_salida`. Rechaza entradas peligrosas (zip-slip: `..`, rutas absolutas o con unidad) |
| `zipper.listar(zip)` / `list`, `indice` | `Model` | Índice: `entradas` (lista de Model `nombre`, `tamano`, `comprimido`, `es_carpeta`), `total`, `bytes_entrada`, `bytes_zip` |
| `zipper.leer(zip, entrada)` / `read` | `stringt` | Contenido UTF-8 de una entrada puntual, sin descomprimir todo |

Al **escribir** se usa siempre el método *stored* (0, sin comprimir):
el ZIP es válido en cualquier lector (Explorer, `tar`, Python
`zipfile` — verificado) y cada entrada guarda CRC32 propio. Al
**leer** se aceptan *stored* y *deflate* (reusa el inflate de
`vision`, el mismo de PNG); otros métodos y ZIP64 (más de 4 GiB o
65535 entradas) dan error claro. La extracción valida el CRC de
cada entrada antes de escribirla.

```tlang
collect zipper

let c = zipper.comprimir("mi_carpeta", "respaldo.zip")
write(c.entradas, c.bytes_zip)
write(zipper.leer("respaldo.zip", "notas.txt"))
let e = zipper.descomprimir("respaldo.zip", "extraido")
write(e.bytes_salida)

<end>
```

La implementación vive en `src/libraries/zipper.rs`; el inflate
DEFLATE compartido está en `src/libraries/vision.rs`
(`inflate_raw`, crudo sin envoltura zlib). Tests:
`tests/zipper_lote.rs` (incluye un ZIP deflate real y un zip-slip).

## 7. Proyectos completos de ejemplo

Programas enteros y ejecutables tal cual (también están en la carpeta
`examples/` del repo). Sirven como plantilla: cambian datos, tamaño y
salida, no la estructura.

### 7.1. Base del lenguaje (`examples/base.tlang`)

```tlang
// Ejemplo base de TensorLang: determinístico, sin entrada por teclado.
// Si querés leer un nombre desde la terminal, descomentá la línea siguiente:
// let nombre = input("Como te llamas? ")

semilla(42)
let nombre: stringt = "Atom"
let edad: number = 18
let altura: decimal = 1.75

let saludar(x) {
    write("Hola " + x)
}

saludar(nombre)

when edad == 18 {
    write("Mayor de edad")
} these edad == 17 {
    write("Casi mayor")
} didnt {
    write("Menor de edad")
}

write(edad)
write(altura)

model {
    name := "atom"
}

write(model)

<end>
```

### 7.2. `vision_live.tlang`
```tlang
// Vision live: live.on(...) abre un video como stream de frames.
// Acá el "video" es una carpeta de imágenes generada por el propio
// ejemplo (sin ffmpeg de por medio): cada frame es una imagen `vision`
// normal. Con un .mp4 real alcanza `ffmpeg` instalado en el PATH; un
// AVI MJPEG se lee con el decoder propio, sin ffmpeg.

collect vision
collect paths

let base = relative.path(__here__)
let carpeta = paths.join(base, "vision_live_demo")
paths.mkdir(carpeta)

// Tres frames PPM de color sólido: rojo, verde y azul.
let colores = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
for i in 0..3 {
    let img = vision.create(4, 2)
    for y in 0..2 {
        for x in 0..4 {
            img.set_pixel(x, y, colores[i])
        }
    }
    img.save(paths.join(carpeta, i"frame[i].ppm"))
}

// El ejemplo del pedido, tal cual:

let video = carpeta
let entender = live.on(video)
write(entender)
write(entender.total, entender.posicion)

// Frame a frame, a mano:
let primero = entender.siguiente()
write(primero.pixel(0, 0))

// O con for...in, en streaming hasta el final (nil al terminar):
for frame in entender {
    write(frame.pixel(0, 0))
}
write(entender.siguiente() == nil)

// Y de nuevo desde el principio:
entender.reiniciar()
write(entender.siguiente().pixel(0, 0))
entender.cerrar()
write(entender.cerrado)

// Limpieza: el ejemplo no deja archivos creados.
for i in 0..3 {
    paths.remove(paths.join(carpeta, i"frame[i].ppm"))
}
paths.remove(carpeta)
write("listo")

<end>
```

### 7.3. `entrena_mlp_aft.tlang`
```tlang
// Entrenar una red neuronal (MLP) en AFT, más fácil que en PyTorch:
// pesos con linear_var, optimizador Adam como objeto y guardado de
// parámetros. Objetivo: aprender y = x^2 para x en [-2, 2].

collect paths

let X = [[-2.0], [-1.0], [0.0], [1.0], [2.0]]
let Y = [[4.0], [1.0], [0.0], [1.0], [4.0]]

let W1 = linear_var(1, 8)
let b1 = var(zeros(8))
let W2 = linear_var(8, 1)
let b2 = var(0.0)
let opt = adam([W1, b1, W2, b2], 0.05)

for step in 0..800 {
    let h = (X @ W1.T + b1).relu()
    let pred = h @ W2.T + b2
    let loss = mse(pred, Y)
    when step == 0 {
        write("loss inicial:", loss)
    }
    loss.backward()
    opt.step()
    opt.zero_grad()
}

let h = (X @ W1.T + b1).relu()
let pred = h @ W2.T + b2
write("pred:", pred)
write("loss final:", mse(pred, Y))

save_params(relative.path(__here__) + "modelo_mlp.json", [W1, b1, W2, b2])
write("params guardados en modelo_mlp.json")

<end>
```

### 7.4. Patrón de proyecto recomendado

1. `semilla(42)` arriba si hay azar que deba ser reproducible.
2. `collect` solo lo que se usa; rutas junto al script con
   `paths.join(__here__, ...)`; crear carpetas de salida con
   `paths.mkdir` y limpiar artefactos si es un ejemplo/demo.
3. Entrenar con `var`/`linear_var` + `adam`/`sgd_step`, loop
   `backward() -> step() -> zero_grad()`; guardar con `save_params` o
   `formats` y recargar para inferencia.
4. Verificar antes de entregar: `tensorlang check archivo.tlang` y una
   corrida real; bloques `test "..." { assert(...) }` para lo crítico.

---
## 8. Mapa rápido Python/PyTorch -> TensorLang

| En Python/PyTorch | En TensorLang |
|---|---|
| `if / elif / else` | `when / these / didnt` |
| `def f(a): return ...` | `let f(a) { return ... }` · contrato: `tree f(a: tipo) -> tipo { ... }` |
| `print(x)` | `write(x)` (varios args: `write("a:", x)`) |
| `input("¿?")` | `input("¿?")` (mismo nombre) |
| `import os` / `from os import path` | `collect paths` / `of paths collect join, exists` |
| `len(lista)` / `len(texto)` | propiedad `lista.len` / `texto.len` (sin paréntesis) |
| `lista.append(x)` | `lista = lista.push(x)` (los métodos de lista devuelven lista nueva) |
| `for i in range(n)` | `for i in 0..n` (fin exclusivo; `step k` opcional) |
| `for x in iterable` | `for x in iterable` (lista, tensor 1D, stringt o video) |
| `{}` dict / dataclass | `model { campo := valor }` o literal `{ campo := valor }`; acceso `.campo`; fusión `a + b` |
| `lambda x: ...` | una función `let` con nombre |
| `numpy.array([[1,2]])` / `torch.tensor(...)` | el literal `[[1, 2]]` ya es tensor; `tensor(x)`, `zeros`, `ones`, `rand`, `eye`, `arange` |
| `x @ y`, `x.T`, `x.shape` | igual: `@` matmul, `.T`, `.shape` (y `.ndim`, `.numel`, `.dtype`, `.device`) |
| autograd `loss.backward()` | igual, sobre `var(...)`/`linear_var(...)` |
| `torch.optim.Adam(params, lr)` | `let opt = adam([params], lr)` + `opt.step()` / `opt.zero_grad()` |
| `torch.save` / `load` | `save_params(ruta, [params])` / `load_params(ruta, [params])`, o la librería `formats` |
| `open(...)` con modos | `open(ruta[, modo])` global, métodos `read`/`write`/`seek`/... |
| `subprocess.run(...)` | `processing.run(...)` / `processing.argv(...)` |
| tokenizador (tiktoken/transformers) | `collect bpe`: `bpe.train(...)`, `tok.encode/decode(...)` |
| `datasets`/`DataLoader` | `collect data`: `csv`, `dataloader`, `secuencias`, `one_hot` |
| configs YAML/dicts de hiperparámetros | `collect constructors`: `constructors.training({...})` con defaults validados |
| OpenCV/`PIL.Image` + `cv2.VideoCapture` | `collect vision`: `vision.load(...)`, `img.tensor_norm()`, `live.on(ruta).siguiente()` |

---
## 9. Seguridad, límites duros y errores

- Un `.tlang` es código como un `.py`: al ejecutarlo corre en el sistema
  con los permisos del usuario (lee/escribe archivos con `open`/`paths`,
  lanza procesos con `processing`/`python` si el programa lo pide). No
  hay sandbox: no ejecutes `.tlang` de fuentes no confiadas.
- **Límites anti-cuelgues** (error limpio, nunca panic ni cuelgue):
  recursión 25 · pasos de bucle 1.000.000 · texto 1M caracteres ·
  listas 1M ítems (profundidad 100) · tensores 10M elementos ·
  parseo profundidad 128 · JSON de notebooks/python profundidad 128 ·
  timeouts configurables en procesos externos (`AFT_PYTHON_TIMEOUT`,
  `MATHNOTE_TIMEOUT`, `processing` con opción `timeout`).
- Errores por stderr: `Error en línea N: <mensaje>` (exit != 0). El
  mensaje dice qué pasó y qué se esperaba; ante la duda, `tensorlang
  check archivo.tlang` separa errores de chequeo de errores de corrida.
- CUDA es opcional y opt-in: sin binario `--features cuda` el lenguaje
  es 100% CPU igual (`.to("cuda")` da error claro). Detalle en la
  sección CUDA del capítulo core.

**Fin del documento.** Con esto alcanza para escribir cualquier
programa TensorLang: lenguaje completo (cap. 3-5), las 20 librerías
(cap. 6) y proyectos ejecutables (cap. 7).
