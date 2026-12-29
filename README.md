# TensorLang

TensorLang es un lenguaje simple orientado a IA/tensores, implementado en Rust.
Su sintaxis es más corta y directa que la de Python/PyTorch.

> **¿Sos una IA (Claude, ChatGPT, etc.) o querés darle todo el lenguaje
> a una IA en un solo archivo?** [`TENSORLANG.md`](TENSORLANG.md) es el
> documento único y autocontenido: sintaxis completa, las 19 librerías
> con su API, ejemplos ejecutables y errores típicos. Subilo tal cual,
> sin ningún otro archivo. **Pensado para IAs primero**: la sección 0
> es una spec compacta en YAML + gramática + contrato de respuesta;
> el resto es la referencia completa.

![La GUI de TensorLang](docs/gui.png)

Plan de estabilidad (fases ordenadas: límites de recursión, límites de
bucles, fuzzing, auditoría de panics, script de verificación, tests de
regresión): [`plan.md`](MDS/plan.md).

## Seguridad y límites (leé esto primero)

- **Los binarios no van en el repo.** GitHub guarda solo el código fuente;
  `tensorlang.exe`, `tensorlang-gui.exe` y las DLLs de GTK van en el
  **Release más reciente** (o los compilás vos: ver `requirements.txt`). No
  tienen firma digital, así que algún antivirus puede marcarlos:
  descargalos solo de la página oficial del proyecto o compilá desde
  el código.
- **Un `.tlang` es código, igual que un `.py`.** Ejecutarlo corre en tu
  sistema con tus permisos: puede leer/escribir archivos
  (`open`/`paths`), lanzar procesos (`processing`, `python`) y usar red
  solo si el programa lo pide. No hay sandbox — no ejecutes `.tlang` de
  fuentes que no confiés.
- **Límites duros anti-cuelgues:** recursión (25), pasos de bucle
  (1.000.000), texto (1M caracteres), listas (1M ítems), tensores
  (10M elementos) y timeouts en procesos externos. Los errores salen por
  stderr con línea y mensaje, sin panics.
- **Alcance actual:** CPU en f64 (con CUDA opcional vía
  `--features cuda`, ver la sección CUDA); `vision` lee BMP, PPM/PGM,
  PNG y JPEG baseline (el progresivo todavía no); los ejemplos de
  entrenamiento reentrenan en cada corrida.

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

En [`gui/`](gui/README.md) hay una ventana GTK4 escrita en C (editor +
salida) para no depender de la consola: `.\gui\run.ps1` la compila y
abre (usa el MSYS2 UCRT64 de `E:\msys64-gtk` en esta máquina).

## Instalación

Desde el repositorio, instalación de la CLI (queda en
`%USERPROFILE%\.cargo\bin\tensorlang.exe`):

```sh
cd E:\tensorlang
cargo install --path . --force
```

Instalador .iss (requiere [Inno Setup](https://jrsoftware.org/isinfo.php)):
[`installer/tensorlang.iss`](installer/tensorlang.iss) instala la CLI
(`tensorlang.exe`) y la GUI (`tensorlang-gui.exe`) en el directorio de
instalación que el wizard elige (por defecto `{pf}\TensorLang`). Ver
[`installer/README.md`](installer/README.md) para compilarlo.

El notebook math (`run.math`) usa el engine Python de MathNote
(SymPy/NumPy/JAX) y es opcional; no se incluye en el instalador.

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
[`examples/archivos.tlang`](examples/archivos.tlang).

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
[`librerias/`](librerias/README.md)) expone `os()`, `arch()`, `cores()`,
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
[`librerias/README.md`](librerias/README.md):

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

Ejemplos completos y ejecutables: [`examples/tensores.tlang`](examples/tensores.tlang)
(`tensorlang examples/tensores.tlang`) y
[`examples/transformer.tlang`](examples/transformer.tlang)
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
[`examples/entrena_aft.tlang`](examples/entrena_aft.tlang)):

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
[`examples/entrena_mlp_aft.tlang`](examples/entrena_mlp_aft.tlang).

- **Limitaciones honestas:** por defecto CPU/f64 (GPU y f32 son
  opt-in con `--features cuda`, ver **CUDA**; `min`/`max` no son
  diferenciables). El bloque nativo `transformer.block(...)` (y
  `attention`, `linear`, `embed`, más `multihead_attention` y
  `block_multihead`) ya es **diferenciable** cuando sus pesos son
  `var(...)` — se entrena de punta a punta, también con
  lotes (matmul batched ND), ver
  [`examples/entrena_transformer_aft.tlang`](examples/entrena_transformer_aft.tlang) y
  [`examples/entrena_batch_aft.tlang`](examples/entrena_batch_aft.tlang) —
  pero todavía no hay autograd sobre `min`/`max`.

## Tokenizer BPE (librería `bpe`)

La librería BPE se importa con `collect bpe` (también como proxy lazy:
solo se crea/carga lo que se usa). `bpe.new()` crea un tokenizer vacío,
`bpe.load(ruta)` carga uno guardado y `bpe.train(texto, vocab)` crea y
entrena en un solo paso:

```tlang
collect bpe

let tok = bpe.train("hola hola chau hola", 20)
let ids = tok.encode("hola")
write(tok.decode(ids))
write(tok.vocab_size())
write(tok.merges())

<end>
```

`collect tokenizer` sigue valiendo como alias de compatibilidad:
`tokenizer.bpe()` (forma corta `bpe()`), `tokenizer.load(ruta)`,
`tokenizer.new()`, `tokenizer.train(texto, vocab)` y
`tokenizer.train_file(ruta, vocab)` devuelven el mismo tokenizer.

Métodos del tokenizer:

- `tok.train(texto, vocab)` (`texto: stringt`, `vocab: number >= 1`):
  entrena el BPE; arranca con los caracteres y fusiona por frecuencia.
- `tok.train_file(ruta, vocab)` (y `bpe.train_file(ruta, vocab)`): igual
  que `train`, leyendo el corpus de texto desde `ruta`; falla con error
  claro si el archivo no se puede leer.
- `tok.encode(texto)`: devuelve un tensor 1D de ids (omite símbolos
  desconocidos). `tok.encode_strict(texto)` falla si hay alguno.
- `tok.decode(ids)`: devuelve el `stringt` correspondiente (omite ids
  fuera de rango). `tok.decode_strict(ids)` falla si un id no existe.
- `tok.vocab_size()`: tamaño del vocabulario (`number`).
- `tok.vocab` / `tok.tokens` (propiedades) y `tok.tokens()`: `List` de
  tokens en orden de id, indexable (`tok.vocab[0]`, `tok.vocab[-1]`,
  `.len`, `.vacia`).
- `tok.token_count(texto)`: cantidad de ids que produce `encode(texto)`
  (`number`), sin construir el tensor.
- `tok.token(id)`: `stringt` del token `id`; `tok.id(token)` hace lo
  inverso y `tok.contains(token)` dice si existe.
- `tok.merges()`: cantidad de merges aprendidos (`number`).
- `tok.merge_rules()`: `List` de reglas de merge en orden; cada regla es
  un `Model` con `orden`, `izquierda`, `derecha` y `resultado`.
- `tok.save(ruta)`: guarda el tokenizer en `ruta`; el formato de texto
  se conserva entre `save`/`load`.

Las `List` (por ejemplo `tok.vocab`, `tok.merge_rules()`,
`paths.list(...).archivos` o `nb.celdas`) se indexan con `[i]` (también
índices negativos), `[inicio:fin]` (fin exclusivo) y
`[inicio:fin:paso]` (el paso saltea elementos; con paso negativo
cuenta para atrás, p. ej. `[::-1]` invierte, y paso `0` es error).
El paso también aplica a slices de `stringt` y de tensores
(incluido el gradiente en autograd), y tienen
propiedades `.len` (`.length`/`.size`) y `.vacia`/`.empty`.

Las ids y el tamaño del vocabulario dependen del corpus de entrenamiento:
no hay números exactos para afirmar sin saber el corpus. Ejemplo completo:
[`librerias/bpe.tlang`](librerias/bpe.tlang); detalle de comandos en
[`librerias/README.md`](librerias/README.md).

## Transformer

Con `collect transformer` se importan bloques de transformer para
**forward/inferencia** (todo tensor → tensor), entrenables con autograd
cuando los pesos son `var(...)`, también como proxy lazy.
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

Funciones principales: `embedding`, `positional`, `embed`,
`linear_layer`, `linear` (con o sin bias), `softmax`, `layernorm`
(con `eps` opcional positivo; por defecto `1e-5`), `gelu`, `relu`,
`attention`, `attention_causal`, `causal_mask(n)` (0 en la diagonal y
abajo, `-1e9` arriba), `multihead_attention(q, k, v, heads[, causal])`,
`block`, `block_causal` y `block_multihead(x, wq, wk, wv, wo, w1, w2,
heads[, causal])`. En multi-cabeza `q`, `k` y `v` son 2D y `d_model`
debe ser divisible por `heads` (`>= 1`); `causal` es bool opcional (por
defecto `false`). Los tensores también tienen los métodos `.relu()` y
`.softmax()`. La tabla completa está en
[`librerias/README.md`](librerias/README.md), y el ejemplo completo y
ejecutable es [`examples/transformer.tlang`](examples/transformer.tlang)
(`tensorlang examples/transformer.tlang`): sus salidas deterministas son
las formas y que el softmax de `[[1, 1], [0, 0]]` sumado por fila da
`[1, 1]`.

**Con honestidad:** además del forward, `block`, `block_causal`,
`attention`, `attention_causal`, `linear`, `embed`,
`multihead_attention` y `block_multihead` son **diferenciables** cuando
sus pesos son `var(...)`/`linear_var` y se entrenan con el autograd de la
sección **Entrenar** (incluidos `layernorm`, `softmax` y `gelu`). La
atención es 2D (single-head y multi-cabeza) y todavía no hay GPU; ver
[`examples/entrena_transformer_aft.tlang`](examples/entrena_transformer_aft.tlang)
y [docs/ROADMAP_IA.md](docs/ROADMAP_IA.md).

## Otras librerías

Todas se importan con `collect` (proxy lazy) y su detalle está en
[`librerias/README.md`](librerias/README.md):

- `paths`: funciones puras de rutas (`normalize`, `join`, `dirname`,
  `basename`, `stem`, `extension`, `is_absolute`, `is_relative`,
  `with_extension`, `absolute(ruta[, base])`) y operaciones de disco
  (`exists`, `is_file`, `is_dir`, `list`, `read`, `write`, `mkdir`,
  `remove(ruta[, recursivo])`, `metadata`) y de mejora: `append`,
  `copy`/`move` con reporte, `walk` recursivo, `glob`, `canonical`
  y `tamano_total`. `paths.list` devuelve
  `archivos`, `carpetas`, totales y `nombres` como `List` indexables;
  `metadata` devuelve `existe`, `tipo`, `tamano`, `es_archivo`,
  `es_carpeta`, `modificado`, `solo_lectura` y `ruta`. En rutas con
  unidad, `C:foo` es relativa (solo `C:/...` es absoluta) y
  `with_extension` no toca carpetas terminadas en `/`.
- `vision`: imágenes simples, sin dependencias: `load(ruta)` (BMP sin
  comprimir, PPM/PGM de 8 y 16 bits, PNG 8 bits con y sin entrelazar
  Adam7, y JPEG baseline; el progresivo todavía no y guardar JPG
  tampoco), `create(ancho, alto)`,
  `from_tensor(t, ancho, alto[, canales])`, `save(img, ruta)` (según la
  extensión `.bmp`/`.ppm`/`.pgm`/`.png`), `describe(img)` (frase con tamaño,
  brillo, color predominante y bordes), `stats(img)`,
  `tensor(img)`/`tensor_norm(img)` (forma `[alto, ancho, canales]`, en
  0..255 o normalizado 0..1 para un modelo) e `histogram(img)`; métodos
  `gray`, `rgb`, `resize`, `crop`, `flip_h`/`flip_v`, `brightness`,
  `blur`, `edges`, `pixel`, `set_pixel` y `mean`, con propiedades
  `ancho`, `alto`, `canales` y `ruta`. Ejemplo:
  [`examples/vision.tlang`](examples/vision.tlang). El demo multimodal
  [`examples/vision_lenguaje.tlang`](examples/vision_lenguaje.tlang)
  entrena un transformer con dibujos sintéticos convertidos a tokens
  de píxeles y acierta 9/9 en imágenes no vistas (también corrido en
  la VMC como `17_vision_lm.tlang`).
- `geometry`: vectores y figuras en 1D, 2D y 3D, y cuaterniones, simple
  y sin tipos nuevos: puntos como listas (`punto`, `punto3`, `suma`,
  `resta`, `escala`, `norma`, `normalizar`, `producto_punto`,
  `distancia`, `punto_medio`, `angulo_entre`), intervalo 1D
  (`intervalo`, `dentro_intervalo`, `interseccion`), figuras 2D
  (`circulo`, `rectangulo`, `triangulo`, `segmento`) y 3D (`esfera`,
  `caja`) con `area`, `perimetro` y `volumen` ya calculados,
  `dentro_circulo`/`dentro_rectangulo`/`dentro_triangulo`/
  `dentro_esfera`/`dentro_caja`, `se_cruzan`, `trasladar` y `rotar`;
  cuaterniones como lista `[w, x, y, z]` (`cuaternion`,
  `q_multiplicar`, `q_conjugado`, `q_inverso`, `q_normalizar`,
  `q_norma`, `desde_eje_angulo`, `a_eje_angulo`, `girar`, `girar_eje`,
  `desde_euler`, `a_euler`, `slerp`). Ejemplo:
  [`examples/geometry.tlang`](examples/geometry.tlang).
- `hiperbolic`: geometría hiperbólica (curvatura −1) simple: distancia
  en el disco de Poincaré, semiplano, Beltrami-Klein e hiperboloide con
  conversiones entre modelos que conservan la distancia; geodésicas
  como arcos ortogonales al borde (`geodesica`, `extremos`,
  `punto_medio_disco`, `punto_en_geodesica`), paralelismo no euclidiano
  (`paralelas_asintoticas`, `ultraparalela`, `angulo_paralelismo`),
  ángulos con defecto y área de Gauss-Bonnet (`angulos_triangulo`,
  `area_triangulo`, `area_poligono`), isometrías de Möbius del disco y
  del semiplano (`isometria_disco` e inversa, `trasladar_semiplano`,
  `escalar_semiplano`, `invertir_semiplano`) y trigonometría
  hiperbólica (`sinh`/`cosh`/`tanh` e inversas, `triangulo_lados`,
  `triangulo_angulos`). Alias de `collect`: `hiperbolica`. Ejemplo:
  [`examples/hiperbolica.tlang`](examples/hiperbolica.tlang).
- `metrics`: métricas de entrenamiento y evaluación en funciones puras
  sobre listas/tensores: pérdida con ventana, perplejidad, bits por
  carácter/byte, `gap` val−train, accuracy top-1/top-k, entropía y mejor
  paso; salud del gradiente (norma, clip, explosiones NaN/inf, varianza,
  pendiente) y schedulers (`lr_cosine`, `lr_escalones`,
  `lr_exponencial`, para usar con `opt.set_lr(...)`); `eval(logits,
  targets)` (loss de entropía cruzada, accuracy y perplejidad de un
  dataset) y `split(datos, fracción[, semilla])` (reparto
  train/validación determinista); rendimiento
  (`tokens_por_segundo`, `eta`, `flops`, `epocas`, `tokens_vistos`,
  memoria de parámetros); calidad de generación (`exact_match`, CER/WER,
  BLEU, ROUGE-1/L, distinct-1/2, tasa de repetición, palabras válidas,
  formato correcto); datos/tokenizer (duplicados, fuga train/val,
  distribución de tokens) y tareas (MAE, precision/recall/F1, matriz de
  confusión, F1 por palabras). Alias de `collect`: `metricas`. Ejemplo:
  [`examples/metrics.tlang`](examples/metrics.tlang).
- `cuda` (opcional, requiere `--features cuda`): estado del backend
  GPU — `available()`/`disponible()`, `enabled()`/`activo()`,
  `enable()`/`activar()`, `disable()`/`desactivar()`, `compiled()`,
  `name()`/`nombre()`, `count()`/`dispositivos()`,
  `memory()`/`memoria()` (usada/libre/total), `precision()` e
  `info()`; sin la feature todo
  responde `false`/`""` y el cálculo sigue en CPU. Ver la sección
  «CUDA» más abajo.
- `time`: reloj y esperas al estilo de Python: `time.time()` devuelve
  los segundos Unix (desde 1970) como `decimal`, y `time.sleep(segundos)`
  duerme aceptando enteros o decimales (p. ej. `0.5`).
- `data`/`datos`: `csv(ruta)` y `csv_text(texto)` (comillas, `""`,
  saltos dentro de comillas, BOM y filas vacías), `shuffle`, `split`,
  `secuencias(ids, largo[, paso])`, `one_hot(ids, depth)` (ids en una
  dimensión o lista de enteros `0 <= id < depth`, `depth >= 1`; devuelve
  `[len(ids), depth]`), `normalizar`, `aplicar(x, media,
  desviacion)` y `dataloader` con `lote()`, `reiniciar()`, `len()`,
  `estado()`, `epoch()` y `lotes_restantes()`. `normalizar` rechaza
  tensores vacíos o con filas vacías, y los parámetros enteros rechazan
  decimales no enteros o fuera de rango (sin saturar).
- `notebooks`: notas `.note` con una o varias celdas;
  `notebooks.file(ruta, "read"|"write"|"append", nota)`,
  `notebooks.count(ruta)`, `notebooks.cell(ruta, indice)` (índices
  negativos incluidos), `notebooks.eval(formula)` y `run.math(nota)`.
  Al leer valida `version` (debe ser el entero `1`) y que
  `result_tensor` sea numérico y rectangular (error claro en vez de
  `nil`); al escribir, los números no finitos se guardan como `null`.
  Compatible con la GUI de MathNote en los dos sentidos: lee sus
  notas (incluidas las viejas con la salida formateada en `result`,
  que separa en `result`/`procedure`/`numeric`/`engine`, y el
  formato `"mathnote"` con arreglos) y escribe `TENSORLANG-NOTE`
  que la GUI abre (usa la primera celda). Ademas soporta el
  formato plano dividido: `notebooks.file(ruta, "write_split",
  nota)` guarda el `.note` solo con la formula (`1+1`) y el
  `.resh` hermano solo con el resultado (`2`) —o `"write_note"` /
  `"write_resh"` por separado— y al leer un `.note` plano devuelve
  esa formula y el resultado del `.resh`.
  `run.math` usa `MATHNOTE_ENGINE`, elige Python con `MATHNOTE_PYTHON`
  (o `AFT_PYTHON`) y respeta `MATHNOTE_TIMEOUT` en segundos (defecto
  60; `0` lo desactiva); si vence, mata el proceso y da error.
- `python`: además de los bloques `python.exect`/`python.exect.save`,
  están `python.version()`, `python.path()` y `python.file(ruta)` para
  ejecutar un script `.py` real e imprimir su stdout. El Python se elige
  con `MATHNOTE_PYTHON`/`AFT_PYTHON`; `python.exect` respeta
  `AFT_PYTHON_TIMEOUT` en segundos (defecto 600; `0` lo desactiva) y al
  vencer mata el proceso con error claro.
- `processing`: procesos externos al estilo `subprocess` de Python.
  `run(cmd[, opciones])` acepta un comando de texto (por shell) o una
  lista de argumentos armada con `argv(programa, ...)`, y devuelve un
  `Model` con `stdout`, `stderr`, `returncode`, `success`, `cmd` y
  `timed_out`. Opciones (`model { ... }`): `input`, `cwd`, `env`
  (`"CLAVE=VALOR"`, lista o `processing.env(clave, valor, ...)`),
  `timeout` en segundos, `check` y `shell`. Al vencer el `timeout` se
  mata el árbol de procesos (también los hijos del shell) y la captura
  de stdout/stderr no queda colgada. Además `check` (lanza error
  si el código no es 0), `output` (imprime stdout/stderr y devuelve el
  resultado), `call` (hereda la salida y devuelve el código) y
  `which(programa)` (ruta en el `PATH` o `""`).
- `hugging_face`: `whoami`, `user`, `datasets`/`dataset`,
  `models`/`model`, `spaces`/`space`, `file`, `download` y `url(repo,
  archivo)` (URL directa sin red), más revisiones
  (`file_rev`/`download_rev`/`url_rev`), `archivos` con tamaños,
  `existe`, `upload` y `token_configurado`. Los listados devuelven `count` y
  `names` (ids separados por `\n`). Alias de namespace: `hf`,
  `HuggingFace`, `huggingface`, `charge` y `Charge`. `file` solo trata
  como error de API un cuerpo exactamente `{"error": "..."}` y pasa las
  URL a `curl` tras `--`.
- `constructors`/`constructores`: configuraciones de `training`,
  `model`, `data`, `optimizer`, `tokenizer` y `chat` con defaults,
  sobrescritura parcial, validación y `describe(cfg)`.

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
[`librerias/README.md`](librerias/README.md#cuda) y en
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

## Ejemplo completo

El archivo [`examples/base.tlang`](examples/base.tlang) usa todo lo anterior:
variables con los tres tipos (`number`, `decimal`, `stringt`), una función,
un condicional `when`/`these`/`didnt` y un `model { }`. Es determinístico:
no lee entrada (la línea de `input` está comentada).

Salida esperada de `examples/base.tlang`:

```text
Hola Atom
Mayor de edad
18
1.75
atom
```

## Estado del proyecto

TensorLang está en fase de MVP: intérprete en Rust de la sintaxis base
descrita en [BASE.md](MDS/BASE.md), con tensores CPU, autograd con
SGD/Adam/AdamW, `clip_grad`, guardado/carga de parámetros y el bloque
`transformer` nativo entrenable (incluidos `block_causal` y
`block_multihead`), más las librerías `computer`, `time` (reloj Unix y `sleep`), `bpe` (con alias `tokenizer`), `transformer`,
`paths`, `processing` (procesos externos: `run`, `check`, `output`,
`call`, `which`), `notebooks`, `python`, `hugging_face` (cliente Hub:
usuario y
token, datasets, modelos, spaces y URL directa), `data`/`datos` (CSV
robusto, normalización, secuencias y dataloader con estado) y
`constructors`/`constructores` (configuraciones de entrenamiento,
modelo, datos, optimizador, tokenizer y chat).

Estabilidad y validación: límites de recursión (`MAX_CALL_DEPTH = 25`),
de pasos de bucle (`MAX_LOOP_STEPS = 1000000`), de texto
(`MAX_STRING_CHARS = 1000000`), de listas (`MAX_LIST_ITEMS = 1000000`,
`MAX_LIST_DEPTH = 100`), de parseo (`MAX_PARSE_DEPTH = 128`,
`MAX_EXPR_CHAIN = 256`) y de JSON (`MAX_JSON_DEPTH = 128` en
`notebooks`/`python`); los tensores están limitados a `10000000`
elementos (`MAX_TENSOR_ELEMENTS`) y la forma se valida antes de reservar
memoria (`zeros`, `ones`, `rand`, `randn`, `eye`, `arange`,
`linear_var`, `reshape`, broadcast/matmul, `transformer.embed`,
`gather`, `data.secuencias` y `data.one_hot`); `bpe.load` valida los
contadores del archivo antes de reservar memoria; las librerías que
lanzan procesos (`python.exect`, `run.math`, `processing`) tienen
timeout configurable y matan el proceso ante entradas inválidas o
vencimiento. El lenguaje incluye métodos integrados de texto y listas
(`upper`, `split`, `push`, `sort`, `join`, `insert`, `remove`, `flatten`,
...) y `for x in lista`, además de `for ... step/paso` y `assert`.
La suite actual tiene 452 tests pasados, 0 fallidos y 3 ignorados (los
que requieren red). La fase siguiente es GPU y más piezas de IA; ver
[docs/ROADMAP_IA.md](docs/ROADMAP_IA.md),
[docs/VISION.md](docs/VISION.md) y [BASE.md](MDS/BASE.md).
