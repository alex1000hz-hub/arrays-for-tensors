# TensorLang — Base

Estado: base implementada (CLI interactivo con `<end>`, tensores y librerías
`computer` / `tokenizer` / `transformer`); autograd es la fase siguiente.

Idea: un lenguaje simple orientado a IA/tensores, implementado en Rust, con sintaxis
más corta y directa que Python/PyTorch.

## Palabras clave

| Palabra | Uso |
|---|---|
| `write(...)` | Muestra un mensaje / valor en pantalla |
| `input(...)` | Lee texto ingresado por el usuario |
| `open(ruta[, modo])` | Abre un archivo (sin `collect`) y devuelve un handle `archivo` |
| `let` | Declara variables y funciones |
| `when` | Equivale a `if` |
| `these` | Equivale a `elif` |
| `didnt` | Equivale a `else` |
| `model { }` | Declara un modelo |
| `collect` | Importa una librería como proxy lazy (no carga todo) |
| `for var in inicio..fin { }` | Loop con fin exclusivo |
| `while cond { }` | Loop mientras la condición sea verdadera |
| `break` / `continue` | Sale del loop / saltea el resto de la vuelta actual |

## Tipos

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

## Sintaxis base

### Variables y funciones con `let`

```tlang
let puntos = 10

let saludar(nombre) {
    write("Hola " + nombre)
}

saludar("Atom")

<end>
```

### Funciones con contrato `tree`

`tree` declara lo que la función necesita recibir (tipo de cada
parámetro) y lo que promete devolver (`-> tipo`), todo junto en el
árbol de la declaración. Al llamar se valida cada argumento contra
su tipo; al retornar se valida contra lo prometido. Si no cumple,
el error dice `Contrato roto en 'nombre': ...`. `let f(...)` sigue
igual, sin contratos.

```tlang
tree area(ancho: number, alto: number) -> number {
    return ancho * alto
}

write(area(3, 4))

<end>
```

Tipos válidos: `number`, `decimal`, `stringt`, `bool`, `tensor`,
`model`, `imagen` (los mismos que `let x: tipo`). Un parámetro sin
`: tipo` no se chequea; sin `-> tipo` no se chequea la salida.

Además, `needs <expr>` (repetible) pone condiciones de entrada y
`gives <expr>` la condición de salida, con `out` = lo devuelto:

```tlang
tree capa(x, w)
    needs x.shape[1] == w.shape[0]
    gives out.shape == [x.shape[0], w.shape[1]]
{
    return x @ w
}

<end>
```

### Condicionales con `when` / `these` / `didnt`

```tlang
let edad = input("Edad: ")

when edad == "18" {
    write("Tenes 18")
} these edad == "20" {
    write("Tenes 20")
} didnt {
    write("Otra edad")
}

<end>
```

### Loops con `for` / `while` y asignación

Asignar sin `let` muta una variable existente (y es error si no existe).
El scope del loop dura todo el loop, así que lo asignado en una vuelta
conserva su valor en la siguiente:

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

- `for var in inicio..fin { }`: `fin` exclusivo (`0..5` llega a 4).
- `for var in inicio..fin step n { }` (o `paso n`): avanza de `n` en `n`,
  con `n` entero positivo (`0..10 step 2` → 0, 2, 4, 6, 8). `step`/`paso`
  es contextual: `for step in 0..5` usa `step` como variable.
- `for var in lista { }`: itera una lista, un tensor 1D o un `stringt`
  (un carácter por vuelta).
- `while cond { }`: repite mientras `cond` sea verdadera.
- `break`: sale del loop. `continue`: saltea el resto de la vuelta y sigue.
- `assert(condicion[, mensaje])`: si la condición no es `true`, corta con
  `assert: <mensaje>` (o `assert: la condición es falsa`). Si es `true`,
  el mensaje no se evalúa.

### Texto y listas (métodos integrados)

Los `stringt` y las listas tienen métodos sin `collect`, con nombres en
inglés como principales y alias en español:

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
```

- Texto: `len`, `empty`/`vacia`, `upper`/`mayusculas`,
  `lower`/`minusculas`, `trim`/`sin_espacios`, `trim_start`/`recortar_inicio`,
  `trim_end`/`recortar_fin`, `lines`/`lineas`, `split`/`dividir`,
  `contains`/`contiene`, `starts_with`/`empieza_con`,
  `ends_with`/`termina_con`, `index_of`/`indice` (posición en caracteres o
  `-1`), `replace`/`reemplazar`, `repeat`/`repetir`,
  `to_number`/`a_numero` y `chars`/`a_lista`.
- Listas: `len`, `empty`/`vacia`, `push`/`agregar`, `insert`/`insertar`
  (índice `0..=len`), `remove`/`quitar` (acepta negativos),
  `flatten`/`aplanar` (un nivel), `concat`/`concatenar`,
  `reverse`/`reverso`, `sort`/`ordenar`, `contains`/`contiene`,
  `index_of`/`indice`, `join`/`unir`, `take`/`tomar`, `skip`/`saltar`,
  `first`/`primero` y `last`/`ultimo`. Devuelven una lista nueva (no
  mutan la original).
- `for x in ...` recorre listas, tensores 1D y textos. Un literal de
  array con textos/bools/mezclas es una lista; uno solo de números sigue
  siendo un tensor.

### Modelos con `model { }`

Dentro de un modelo, los campos se asignan con `:=`.

Ejemplo original, con `:=` como asignación:

```tlang
model {
    name := "atom"
}

write(model)

<end>
```

Salida esperada:

```text
atom
```

## Librerías con `collect` (proxy lazy)

`collect` no importa la librería entera: registra un proxy liviano con
los nombres. Nada se carga hasta que el código accede a un miembro, y
la función recién se ejecuta al llamarla. Lo que no se usa, no se carga.

```tlang
collect computer

write(computer.os())
write(computer.processor())
write(computer.gpu.available())
write(computer.cuda.available())

<end>
```

Hay muchas librerías (carpeta `librerias/`, implementación en
`src/libraries/`): `computer`, `time`, `bpe` (alias `tokenizer`),
`transformer`, `paths`, `processing`, `notebooks`, `python`,
`hugging_face`, `data`/`datos`, `constructors`/`constructores`,
`vision`, `geometry`, `hiperbolic` (alias `hiperbolica`) y `metrics`
(alias `metricas`). Tras el
`collect computer` también valen las formas cortas `os()`,
`processor()`, `gpu.available()` y `cuda.available()`; en `tokenizer`
la forma corta es `bpe()`. El detalle completo de comandos está en
[`librerias/README.md`](librerias/README.md).

Además, `open(ruta[, modo])` es un builtin global (sin `collect`):
abre un archivo estilo Python y devuelve un handle `archivo` con
`read`/`write`/`seek`/`close`; modos `r`/`w`/`a`/`x` con `t`/`b`/`+`
(por ejemplo `open(ruta, rb+)`, con el modo sin comillas, como
stringt o en variable). Ejemplo:
[`examples/archivos.tlang`](examples/archivos.tlang).

Con alias corto, estilo Python: `collect time alias tm` (también vale
`as tm`) registra además el nombre corto, así se usa `tm.sleep(...)`
sin pisar el nombre canónico de la librería.

El REPL interactivo (sin argumento) también acepta comandos shell
cuando no hay un programa a medio escribir: `/run <archivo>`,
`/list files [ruta]`, `/cd <ruta>`, `/help` y `/exit`, encadenables
con `&&` (se detienen si uno falla). Tras `/cd`, las rutas relativas
de `/run` y de `open`/`paths` se resuelven desde la carpeta nueva
(por eso alcanza `/run archivo.tlang` después de `/cd <proyecto>`).
La GUI trae lo mismo tras el botón hamburguesa → **Shell**.

### Tokenizer (BPE)

```tlang
collect tokenizer

let tok = tokenizer.bpe()
tok.train("hola hola chau hola", 20)
let ids = tok.encode("hola")
write(tok.decode(ids))

<end>
```

`tok.encode(texto)` devuelve un tensor 1D de ids y `tok.decode(ids)` un
`stringt`; además están `tok.vocab_size()`, `tok.token(id)`,
`tok.save(ruta)` y `tokenizer.load(ruta)`. Los valores dependen del
corpus entrenado. Ejemplo completo: [`librerias/bpe.tlang`](librerias/bpe.tlang).

### Transformer (forward)

```tlang
collect transformer

let x = ones(2, 4)
let a = transformer.attention(x, x, x)
write(a.shape)

let s = transformer.softmax([[1, 1], [0, 0]])
write(s.sum(1))

<end>
```

Salida:

```text
[2, 4]
[1, 1]
```

Todas las funciones son tensor → tensor: `embedding`, `positional`,
`embed`, `linear_layer`, `linear` (con o sin bias), `softmax`,
`layernorm`, `gelu`, `relu`, `attention`, `attention_causal`,
`causal_mask`, `multihead_attention(q, k, v, heads[, causal])`,
`block(x, wq, wk, wv, wo, w1, w2)`, `block_causal` y
`block_multihead(x, wq, wk, wv, wo, w1, w2, heads[, causal])`; en
multi-cabeza `q`, `k`, `v` son 2D `[seq, d_model]`, `heads >= 1` divide a
`d_model` y `causal` es bool opcional (por defecto `false`). Los tensores
suman `.relu()`, `.softmax()` y `.summary()`. El autograd/entrenamiento
está disponible cuando los pesos son `var(...)`/`linear_var` (ver
`README.md`); sigue sin haber GPU (ver
[`docs/ROADMAP_IA.md`](docs/ROADMAP_IA.md)). Ejemplo completo:
[`examples/transformer.tlang`](examples/transformer.tlang).

## Tensores

Un tensor se escribe como una lista anidada; el tipo se infiere solo
(son `decimal`/f64 en CPU, sin declarar nada):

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

- Operaciones: `+ - * / **` elemento a elemento con broadcasting
  (como PyTorch, pero sin conversiones ni dispositivos que declarar) y
  `@` para multiplicación de matrices 2D.
- Propiedades: `.shape`, `.ndim`, `.numel`, `.dtype`, `.T`.
- Métodos: `.reshape(...)`, `.transpose()`, `.sum()`, `.mean()`,
  `.min()`, `.max()` (totales o por eje: `.sum(0)`), `.abs()`,
  `.sqrt()`, `.clone()`, `.relu()`, `.softmax()` y `.summary()`
  (modelo con `shape`, `ndim`, `numel`, `min`, `max`, `mean`).
- Constructores: `tensor(x)`, `zeros(...)`, `ones(...)`, `rand(...)`,
  `eye(n)`, `arange(...)`. La forma se escribe `zeros(2, 3)` o
  `zeros([2, 3])`, como más cómodo.
- Indexación y slicing: `a[1]`, `a[0, 1]`, `a[:, 1]`, `a[1:]`
  (sin paso todavía). Ejemplo completo: `examples/tensores.tlang`.
- Todavía no: GPU ni asignación `a[i] = ...`. El autograd
  (`var`/`backward`/optimizadores) está descrito en `README.md`.

## Ejemplo completo de la base

```tlang
let nombre = input("Como te llamas? ")
let edad: number = 18
let altura: decimal = 1.75

let saludar(x) {
    write("Hola " + x)
}

saludar(nombre)

when edad == 18 {
    write("Mayor de edad")
} these edad == 17 {
    write("Casi")
} didnt {
    write("Menor")
}

let pesos = [[0.5, 1.5], [2.0, 1.0]]
write(pesos.sum())

model {
    name := "atom"
}

write(model)

<end>
```

## Gramática informal

```text
programa   := sentencia* "<end>"
sentencia  := declaracion | asignacion | condicional | loop | modelo
              | "collect" nombre | llamada | write | input
              | "break" | "continue"
declaracion:= "let" nombre [ "(" parametros ")" ] [ ":" tipo ] "=" expresion
asignacion := nombre "=" expresion
condicional:= "when" condicion bloque
              ("these" condicion bloque)*
              ("didnt" bloque)?
loop       := "for" nombre "in" (rango | expresion) bloque
              | "while" condicion bloque
rango      := expresion ".." expresion [ ("step" | "paso") expresion ]
modelo     := "model" "{" campo* "}"
campo      := nombre ":=" expresion
bloque     := "{" sentencia* "}"
```

`break` y `continue` solo tienen sentido dentro de un `loop`; en `for`,
el fin del rango es exclusivo. `for nombre in expresion` recorre listas,
tensores 1D y `stringt`. `step`/`paso` tras un rango solo se reconoce
como paso del `for` (no es palabra reservada: `for step in 0..5` vale).
`assert(condicion[, mensaje])` es un builtin global.
`open(ruta[, modo])` también es un builtin global (archivos, sin `collect`).

## Pendiente de definir

- GPU y backend acelerado: fase siguiente (ver `docs/ROADMAP_IA.md`).
- PNG/JPG en la librería `vision` (hoy BMP sin comprimir y PPM/PGM).

## Implementación prevista (Rust)

1. Lexer: convierte el texto en tokens, reconociendo las palabras clave de arriba.
2. Parser: construye el AST (árbol del programa).
3. Intérprete: ejecuta el AST (primera versión).
4. Backend tensorial sobre Candle para las fases siguientes.

Estructura tentativa del proyecto:

```text
tensorlang/
  BASE.md
  Cargo.toml
  src/
    main.rs      # entrada / CLI
    lexer.rs     # tokens
    parser.rs    # AST
    interpreter.rs
```

## Supuestos de este borrador

- En el ejemplo "name ;= "atom"" se interpretó `;=` como `:=` (asignación).
- Se respeta la palabra `stringt` tal como fue propuesta.
- Las sentencias se separan por salto de línea, no por `;`.
- Todo programa termina siempre con `<end>` (sin eso, el parser da error
  y no se ejecuta nada). En el CLI interactivo, esa línea es la que
  dispara la compilación/ejecución del programa escrito.
