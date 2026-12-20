# Aprendizaje de TensorLang

Guía de estudio para empezar con TensorLang: qué es, dónde está la
documentación, cómo se escriben los programas, qué errores produce,
cómo se hacen modelos (tensores, entrenamiento, transformer) y cómo
está todo conectado.

## ¿Qué es TensorLang?

TensorLang es un lenguaje simple orientado a IA/tensores, implementado
en Rust. Su sintaxis es más corta y directa que la de Python/PyTorch.
No necesita instalación de librerías externas para el núcleo: todo se
ejecuta en un intérprete propio.

## Dónde está todo lo que explica

| Documento | Qué explica |
|---|---|
| [`README.md`](README.md) | Visión general, comandos de ejecución, ejemplos cortos, tensores, autograd, tokenizer, transformer, librerías, estado del proyecto. |
| [`BASE.md`](BASE.md) | Especificación de la sintaxis base (tipos, keywords, operaciones, bucles, condicionales, modelo, etc.). |
| [`librerias/README.md`](librerias/README.md) | Detalle de cada librería (`computer`, `time`, `bpe`/`tokenizer`, `transformer`, `data`/`datos`, `constructors`/`constructores`, `paths`, `notebooks`, `python`, `hugging_face`, `processing`). |
| [`docs/`](docs/) | Documentos de desarrollo (visión, roadmap, diagnóstico de GUI, etc.). |
| [`tests/`](tests/) | Tests por librería y suites de integración. |
| [`tests/VERIFICACION.md`](tests/VERIFICACION.md) | Resultado real de todos los tests y ejemplos VMC. |
| [`aprendizaje.md`](aprendizaje.md) | Este archivo: guía de estudio. |
| Ejemplos: [`examples/`](examples/) | Programas de ejemplo por librería (`base.tlang`, `tensores.tlang`, `transformer.tlang`, `notebooks.tlang`, `python_embebido.tlang`, `processing.tlang`, `archivos.tlang`, `vision.tlang`, `vision_lenguaje.tlang`, `geometry.tlang`, `hiperbolica.tlang`, etc.). |

## Errores

Los errores salen por stderr con el formato:

```text
Error en línea N: <mensaje>
```

El número es la línea del token o del statement donde ocurrió el
fallo. Algunos ejemplos comunes:

```text
Error en línea 2: Variable no definida: 'z' (se esperaba que existiera)
Error en línea 2: Índice 5 fuera de rango para la forma [2] (el índice debe ser 0 <= i < 2)
```

También hay errores de sintaxis (por ejemplo, un `[` sin su `]`), de
aridad (una función que espera N argumentos y recibe otro), de tipo
y de uso de librerías (`collect noexiste` o `paths.noexiste` con
mensajes que listan los miembros disponibles).

Límites de estabilidad que dan error limpio (exit 1) en vez de crashear:

- Recursión: máximo 25 llamadas anidadas (`Límite de recursión alcanzado...`).
- Bucles: máximo 1 000 000 de pasos (`Límite de pasos del bucle alcanzado...`).
- `transformer`: máximo 10 000 000 de elementos por tensor que construye
  (`demasiado grandes`); `bpe.load` valida los contadores del archivo antes
  de reservar memoria. El mismo límite global (`MAX_TENSOR_ELEMENTS`)
  aplica a `zeros`, `ones`, `rand`, `randn`, `eye`, `arange` y
  `linear_var`, y a `Tensor::new`.
- Texto y listas: máximo 1 000 000 de caracteres/elementos y 100 niveles
  de anidamiento (`demasiado grande` / `anidada demasiado profundo`);
  `concat`, `push`, `join`, `repeat`, `split`, `replace`, `take`,
  `skip` y `+` de texto validan antes de construir el resultado.
- Parseo: máximo 128 niveles (`demasiado profundo`) y 256 operaciones
  encadenadas (`demasiadas operaciones encadenadas`); el JSON de `.note`
  y de Python acepta hasta 128 niveles.
- Formas de tensor: `reshape`, broadcast, `matmul`, `transformer.embed`,
  `gather`, `data.secuencias` y `data.one_hot` validan la forma antes de
  reservar; las ventanas solapadas de `data.secuencias` también respetan
  el límite de 10 000 000 de elementos.
- Procesos externos (`processing`, `python.exect`, `run.math`): tienen
  timeout configurable y, al vencer, se mata el árbol de procesos y se
  informa `superó el tiempo límite`.
- `data.normalizar` rechaza tensores vacíos y los parámetros enteros de
  `data` rechazan decimales no enteros o fuera del rango de 64 bits.
- `notebooks` valida `version` (entero `1`) y `result_tensor` (numérico y
  rectangular) al leer, en vez de devolver `nil` en silencio.

## Cómo programarlo

Un programa `.tlang` **siempre termina con `<end>`** (a menos que uses
el modo interactivo). Comandos:

```sh
tensorlang hola.tlang   # ejecutar un archivo
tensorlang                # interactivo (líneas, terminar con <end>)
```

Sintaxis base (ver [`BASE.md`](BASE.md) para el detalle):

```tlang
let x: number = 18
let s: stringt = "hola"
let b: bool = x > 0
let t = [[1, 2], [3, 4]]   // tensor

write("x =", x)
when x > 17 {
    write("mayor de edad")
} didnt {
    write("menor")
}

for i in 0..5 {
    write(i)
}

let xs = ["a", "b"]
for x in xs {
    write(x)
}
```

Puntos clave:

- Tipos: `number`, `decimal`, `stringt`, `bool`, `tensor`, `lista`.
- Keywords: `let`, `when`, `these`, `didnt`, `for`, `in`, `while`,
  `break`, `continue`, `return`, `true`, `false`, `model`.
- Operadores: `+ - * / **`, comparaciones (`==`, `!=`, `<`, `>`,
  `<=`, `>=`), lógica (`&&`, `||`, `!`), matmul `@`, `.T`.
- `model { campo := valor }` crea un modelo (bloque de configuración).
- `collect <libreria>` importa una librería (lazy y con formas cortas).
- `for x in ...` recorre listas, tensores 1D y `stringt`;
  `for i in a..b step n` (o `paso n`) avanza de `n` en `n`, con `n > 0`.
- `assert(condicion[, mensaje])` corta con error limpio si la condición
  no es `true`; si es verdadera no evalúa el mensaje.
- Texto y listas tienen métodos integrados (`upper`, `split`, `push`,
  `sort`, `join`, `insert`, `remove`, `flatten`, ...), con alias en
  español; devuelven valores nuevos.

Ejemplos ejecutables: [`examples/base.tlang`](examples/base.tlang),
[`examples/tensores.tlang`](examples/tensores.tlang),
[`examples/transformer.tlang`](examples/transformer.tlang).

## Texto y listas

Los `stringt` y las listas traen métodos integrados (sin `collect`), con
nombres en inglés y alias en español:

```tlang
let s = "  Hola Mundo  "
write(s.trim())                      // Hola Mundo
write(s.upper())                     // "  HOLA MUNDO  "
write("a,b,c".split(","))            // [a, b, c]
write("a,b,c".split(",").join("-"))  // a-b-c

let xs = ["pera", "manzana", "uva"]
write(xs.sort())                     // [manzana, pera, uva]
write(xs.push("kiwi"))               // [pera, manzana, uva, kiwi]
write(xs.join(", "))                 // pera, manzana, uva

for x in xs {
    write(x)
}
```

`xs.push(...)`, `xs.sort()`, etc. devuelven una lista nueva: no modifican
`xs`. Para texto también hay `lower`, `trim_start`, `trim_end`, `lines`,
`contains`, `starts_with`, `ends_with`, `index_of`, `replace`, `repeat`,
`to_number` y `chars`; para listas, `insert`, `remove`, `flatten`,
`concat`, `reverse`, `contains`, `index_of`, `take`, `skip`, `first` y
`last`. Lista completa en [`README.md`](README.md).

## Cómo hacer un modelo

Modelos en TensorLang aparecen en tres niveles:

### 1. Tensores

Un tensor es una lista anidada. Constructores: `tensor(x)`,
`zeros(n[, dims])`, `ones(...)`, `arange(...)`, `eye(n)`.
Propiedades y métodos: `.shape`, `.ndim`, `.numel`, `.T`,
`.reshape`, `.transpose`, `.sum`, `.mean`, `.relu`, `.abs`,
`.sqrt`, `.exp`, `.log`, `.softmax`, `.layernorm` y `.summary()`
(modelo con `shape`, `ndim`, `numel`, `min`, `max` y `mean`).

Ejemplo:

```tlang
let x = [[1, 2], [3, 4]]
write(x.sum())      // 10
write(x.shape)      // [2, 2]
```

### 2. Entrenamiento (autograd)

El intérprete incluye autograd con SGD, Adam y AdamW. El flujo típico:

```tlang
let X = [[1.0], [2.0], [3.0], [4.0]]
let Y = [[5.0], [8.0], [11.0], [14.0]]
let w = var([[0.0]])
let b = var(0.0)
let opt = adam([w, b], 0.05)
for step in 0..800 {
    let pred = X @ w + b
    let loss = mse(pred, Y)
    loss.backward()
    opt.step()
    opt.zero_grad()
}
write(mse(X @ w + b, Y))   // loss final pequeño
```

Alternativa con SGD directo: `sgd_step([w, b], 0.05)` después de
`loss.backward()`, y `zero_grad([w, b])`. Para clasificación también hay
`cross_entropy(logits, targets)` y `binary_cross_entropy(logits, targets)`
(BCE estable desde logits, targets en `[0, 1]`); `grad_norm([w, b])` mide
la norma L2 global del gradiente y `num_params([w, b])` cuenta los
elementos (ambas deduplican variables repetidas).

Detalles completos en [`README.md`](README.md) (sección *Entrenar*) y
[`tests/autograd.rs`](tests/autograd.rs).

### 3. Modelo completo (transformer, constructor)

- **Transformer**: bloques `block(x, wq, wk, wv, wo, w1, w2)`,
  `block_multihead(..., heads[, causal])` y
  `multihead_attention(q, k, v, heads[, causal])`, más
  `causal_mask`, `attention_causal` y `layernorm(x[, eps])`.
  Ejemplos: [`examples/transformer.tlang`](examples/transformer.tlang).
- **Constructors**: configuraciones de `training`, `model`, `data`,
  `optimizer`, `tokenizer`, `chat` con defaults y validación.
  Ejemplos: [`librerias/constructors.tlang`](librerias/constructors.tlang).

También existe el bloque `model { name := ..., steps := ..., ... }`
para describir un modelo (usado por el ejemplo
[`examples/modelo_mini.tlang`](examples/modelo_mini.tlang)).

## Cómo funciona todo

Arquitectura (Rust, sin dependencias del núcleo):

1. **Lexer** tokeniza el texto (strings, números, identificadores,
   keywords, operadores). Los saltos de línea no significan nada;
   la indentación no se requiere.
2. **Parser** construye un AST según la gramática en `BASE.md`.
3. **Interpreter** ejecuta el AST. Valores: `number`, `decimal`,
   `stringt`, `bool`, `tensor`, `lista`, `model`, `nil`, `libreria`,
   `funcion nativa`, `tokenizer`, `archivo`, `imagen`.
4. **Librerías** (`collect <nombre>`) son proxy lazy: `collect`
   solo registra nombres; el código real se carga al acceder a un
   miembro y llamarla. Funciones nativas reciben `Value`s como
   argumentos/retorno.
5. **Procesos externos** (python, subprocesos vía `processing`) usan
   el sistema (`std::process::Command`), no dependencias nuevas.

## Librerías

| Librería | Funciones principales |
|---|---|
| `computer` | `os()`, `arch()`, `cores()`, `hostname()`, `processor()`, `gpu.available/name/count()`, `cuda.available/version()`, `env()`, `cwd()`, `home()`, `temp()`, `user()`, `pid()`, `info()` |
| `time` | `time.time()` (segundos Unix desde 1970, `decimal`) y `time.sleep(segundos)` (acepta enteros y decimales como `0.5`) |
| `bpe` / `tokenizer` | `new()`, `train()`, `encode()`, `decode()`, `vocab`, `tokens`, `token_count`, `merge_rules`, `train_file`, alias `tokenizer` |
| `transformer` | `embedding()`, `positional()`, `embed()`, `linear_layer()`, `block()`, `block_multihead()`, `causal_mask`, `attention_causal`, `multihead_attention`, `layernorm`, autograd |
| `data` / `datos` | `csv()`, `csv_text()`, `shuffle()`, `split()`, `secuencias()`, `one_hot()`, `normalizar()`, `aplicar()`, `dataloader`, alias `datos` |
| `paths` | `relative()`, `normalize()`, `join()`, `dirname()`, `basename()`, `stem()`, `extension()`, `is_absolute()`, `is_relative()`, `with_extension()`, `absolute()`, `exists()`, `is_file()`, `is_dir()`, `list()`, `read()`, `write()`, `mkdir()`, `remove()`, `metadata` |
| `notebooks` | `file()`, `count()`, `cell()`, `append()`, `eval()`, `run.math()` |
| `python` | bloques `python.exect`/`python.exect.save`, `version()`, `path()`, `file(ruta)` |
| `hugging_face` | `whoami()`, `user()`, `datasets()`, `model()`, `spaces()`, `file()`, `download()`, `url()`; alias `hf`, `HuggingFace`, `huggingface`, `charge`, `Charge` |
| `processing` | `run()`, `check()`, `output()`, `call()`, `which()`, `argv()`, `env()` |
| `vision` | `load()`, `create()`, `from_tensor()`, `save()`, `describe()`, `stats()`, `tensor()`, `tensor_norm()`, `histogram()`; métodos `gray()`, `rgb()`, `resize()`, `crop()`, `flip_h()/flip_v()`, `brightness()`, `blur()`, `edges()`, `pixel()`, `set_pixel()`, `mean()` (BMP y PPM/PGM) |
| `geometry` | vectores 1D/2D/3D (`punto`, `punto3`, `suma`, `escala`, `norma`, `distancia`, `angulo_entre`), `intervalo`, figuras (`circulo`, `rectangulo`, `triangulo`, `segmento`, `esfera`, `caja`) con medidas, `dentro_*`, `se_cruzan`, `trasladar`, `rotar`; cuaterniones `[w,x,y,z]` (`cuaternion`, `q_multiplicar`, `q_inverso`, `desde_eje_angulo`, `girar`, `desde_euler`, `a_euler`, `slerp`) |
| `hiperbolic` | geometría hiperbólica: `sinh/cosh/tanh` e inversas, `distancia_disco/semiplano/klein/hiperboloide` con conversiones entre modelos, `geodesica`, `extremos`, `paralelas_asintoticas`, `ultraparalela`, `angulos_triangulo`, `area_triangulo/poligono` (defecto), `angulo_paralelismo`, isometrías de Möbius, `triangulo_lados/angulos` |
| `metrics` | `media`, `promedio_ventana`, `perplejidad`, `bits_por_caracter/byte`, `gap`, `accuracy(_topk)`, `entropia`, `mejor_val`; salud: `grad_norm`, `norma_tras_clip`, `contar_explosiones`, `varianza`, `pendiente`, `lr_cosine`; rendimiento: `tokens_por_segundo`, `eta`, `flops`, `epocas`; generación: `exact_match`, `cer/wer`, `bleu`, `rouge1/rouge_l`, `distinct1/2`, `tasa_repeticion`; datos: `duplicados`, `fuga`, `distribucion_tokens`; tareas: `error_absoluto_medio`, `precision/recall/f1`, `metricas_clasificacion`, `matriz_confusion` |

Archivos sin `collect`: el builtin global `open(ruta[, modo])` abre
archivos con modos `r`/`w`/`a`/`x` y modificadores `t`/`b`/`+` (por
ejemplo `rb+`, con o sin comillas) y devuelve un handle `archivo` con
`read`, `readline`, `readlines`, `write`, `writelines`, `seek`, `tell`,
`flush` y `close`; `write(archivo)` muestra el contenido restante si está
abierto para lectura. Detalle en el README principal y en
[`examples/archivos.tlang`](examples/archivos.tlang).

Detalle completo en [`librerias/README.md`](librerias/README.md).

Variables de entorno útiles:

- `AFT_PYTHON` / `MATHNOTE_PYTHON`: eligen el ejecutable de Python
  (`MATHNOTE_PYTHON` tiene prioridad en `notebooks`/`run.math`).
- `AFT_PYTHON_TIMEOUT`: segundos máximos para `python.exect` (defecto
  `600`; `0` lo desactiva).
- `MATHNOTE_ENGINE`: ruta a `math_engine.py` para `run.math`.
- `MATHNOTE_TIMEOUT`: segundos máximos para el engine de `run.math`
  (defecto `60`; `0` lo desactiva).

## Ruta recomendada para aprender

1. Leer [`README.md`](README.md) (visión general).
2. Leer [`BASE.md`](BASE.md) (sintaxis).
3. Ejecutar [`examples/base.tlang`](examples/base.tlang) y
   [`examples/tensores.tlang`](examples/tensores.tlang).
4. Leer la sección correspondiente en [`librerias/README.md`](librerias/README.md)
   y los tests de esa librería en [`tests/`](tests/).
5. Correr los tests con `cargo test` desde `E:\tensorlang`.
6. Usar el instalador `.iss` (si lo compilás) o `cargo install --path . --force`.
