# Hasami (鋏)

[English](README.md) | **Español**

## Descripción

Toolkit open source, local-first y multiplataforma (primero Linux, luego Windows y macOS) para procesar assets gráficos:

- Quitafondos con IA, con descontaminación del borde, auto-recorte, hoja de vista previa y fondos de color sólido opcionales
- Upscaling (SPAN x4, 2x o 4x) con RGB y alfa procesados por separado, por teselas para que las imágenes grandes quepan en memoria
- `process` en un paso: recorte, luego upscaling, luego recorte al sujeto y exportación
- Análisis de imagen (`analyze`): si es una foto, un logotipo, arte plano, line art, pixel art o una ilustración, y qué flujo le conviene
- Vectorización SVG limpia pensada para Figma (`vectorize`), para logotipos, ilustraciones planas, line art, pixel art e ilustraciones digitales
- Exportación optimizada a PNG / WebP / AVIF y SVG

Incluye una CLI, un servidor MCP nativo (stdio) y, en una fase posterior, una app de escritorio hecha con Tauri v2. Todo se ejecuta en tu máquina: ninguna imagen se sube a ningún sitio.

### Estado

| Fase | Alcance                                                                      | Estado        |
|------|------------------------------------------------------------------------------|---------------|
| 0    | Workspace, contratos, `models.json`, CI                                      | hecha         |
| 1    | Quitafondos (ONNX + WebGPU/CPU), descarga de modelos, export PNG/WebP        | **hecha**     |
| 2    | Calidad de borde, upscaling (SPAN x4), `process`, export AVIF                | **hecha**\*   |
| 3    | Análisis de imagen, vectorización (VTracer), export SVG                      | **hecha**\*\*  |
| 4    | App de escritorio: Tauri v2 + React + Vite                                   | planificada   |

\* El modelo de upscaling aún no está publicado como archivo ONNX, así que `hasami upscale` no puede descargarlo: ejecútalo con `--model-path` y un archivo que hayas convertido tú ([docs/CONVERT_MODELS.md](docs/CONVERT_MODELS.md)). Todo lo demás de la Fase 2 funciona sin pasos extra.

\*\* La importación en Figma aún no la ha verificado el autor: sigue [docs/FIGMA_CHECKLIST.md](docs/FIGMA_CHECKLIST.md) y cuenta lo que veas. Los umbrales del análisis son provisionales: se fijaron con imágenes sintéticas y unas pocas reales, menos de 5 por clase ([docs/ANALYZE.md](docs/ANALYZE.md)). El trazador, VTracer 1.0.0, es una versión estable pero con apenas unos días de vida al escribir esto; está fijado a esa versión exacta.

Las tools MCP `list_images` y `analyze_image` funcionan hoy; `cut_background`, `upscale`, `vectorize` y `export_assets` conservan su firma final pero aún no están conectadas al motor (el servidor MCP se dejó intacto a propósito en las Fases 2 y 3). Para vectorizar usa la CLI.

## Instalación

Hasami se compila desde el código fuente. Requiere Rust 1.92 o superior.

```bash
cargo build --release -p hasami-cli
./target/release/hasami --help
```

### Requisitos de compilación

- Una toolchain de Rust (edition 2024, Rust 1.92 o superior).
- Un **compilador de C** (`gcc`/`clang`, o MSVC en Windows). La exportación WebP usa [libwebp](https://developers.google.com/speed/webp) a través del crate `webp`, que compila en el build las fuentes C incluidas; no hace falta `libwebp` del sistema. El codificador WebP en Rust puro del crate `image` solo admite compresión sin pérdida, así que no podría respetar `--quality`.
  - Ubuntu/Debian: `sudo apt install build-essential` (ya viene en los runners `ubuntu-latest` de GitHub, que es lo que usa la CI).
  - Fedora: `sudo dnf install gcc`.
- `nasm` es **opcional**. Por defecto AVIF se compila sin los kernels en ensamblador del codificador, así que solo hace falta un toolchain de Rust. Instalar [nasm](https://www.nasm.us/) y compilar con `--features avif-asm` hace más rápida la codificación AVIF (medido aquí: unas 2x con `--speed 10` y 1,4x con `--speed 6` en una imagen de 9 megapíxeles, con salida idéntica byte a byte).
  - Fedora: `sudo dnf install nasm`; Ubuntu/Debian: `sudo apt install nasm`; macOS: `brew install nasm`; Windows: `winget install nasm` (o el instalador de nasm.us), y comprueba que `nasm` esté en el `PATH`.
  - Compilación: `cargo build --release -p hasami-cli --features avif-asm`.
- Acceso a red durante la compilación: `ort` descarga una vez los binarios de ONNX Runtime y Dawn (WebGPU) y los cachea.

## Uso

```bash
# Lista el catálogo de modelos y cuáles están descargados
hasami models list

# Descarga un modelo (unos 213 MiB; se verifica el SHA-256 contra models.json)
hasami models download ben2-base

# Quita el fondo de una foto, recorta al sujeto y fuerza la GPU
hasami cut foto.jpg --trim --device gpu

# Igual, y además una hoja para revisar el borde sobre blanco, negro y ajedrezado
hasami cut foto.jpg --trim --preview

# Escala 2x con un modelo que hayas convertido tú (ver docs/CONVERT_MODELS.md)
hasami upscale foto.png --scale 2 --model-path 4xNomosUni_span_multijpg.onnx

# Recorta, escala 4x, recorta al sujeto y escribe un AVIF pequeño, todo de una vez
hasami process foto.jpg --cut --upscale 4 --trim --format avif --model-path 4xNomosUni_span_multijpg.onnx

# Pregunta qué es una imagen y si se puede trazar, y trázala a un SVG para Figma
hasami analyze logo.png
hasami vectorize logo.png --colors 6
```

El primer `cut` descarga automáticamente el modelo por defecto si falta.

### `hasami cut`

```text
hasami cut <INPUT> [--out <ARCHIVO> | --out-dir <CARPETA>] [--format png|webp|avif] [--quality 90] [--speed 6]
                   [--decontaminate on|off] [--max-memory 1.5GiB] [--shrink 0] [--feather 0] [--preview]
                   [--trim] [--padding 0] [--bg transparent|#ffffff]
                   [--model ben2-base | --compare <id1,id2,...>]
                   [--prep none|shadow-lift|auto] [--prep-strength 0.5]
                   [--method ai|key|auto] [--key-color auto|#000000] [--key-tolerance 0.03] [--key-softness 0.03]
                   [--device auto|gpu|cpu] [--lang en|es]
```

| Opción        | Significado                                                                                  |
|---------------|----------------------------------------------------------------------------------------------|
| `INPUT`       | Una imagen, o una carpeta (todos los `jpg`, `jpeg`, `png`, `webp` que contenga; sin recursión) |
| `--out`       | **Archivo** de salida (solo con una imagen). No se combina con `--out-dir`                   |
| `--out-dir`   | **Carpeta** de salida, se crea si hace falta. Sirve para una imagen o para una carpeta entera |
| `--format`    | `png` (por defecto), `webp` o `avif`. Si se omite, se deduce de la extensión de `--out`      |
| `--quality`   | 1-100. WebP: 90 por defecto, `100` es sin pérdida. AVIF: 80 por defecto, siempre con pérdida. PNG la ignora |
| `--speed`     | 1-10, solo AVIF, 6 por defecto: 1 es lo más lento y pequeño, 10 lo más rápido y grande. Con otros formatos avisa de que se ignora (`--quality` con PNG también) |
| `--decontaminate` | `on` (por defecto) u `off`: repara los colores del borde semitransparente ([detalles](#calidad-de-borde)) |
| `--max-memory`| Presupuesto de memoria de la reparación del borde (`1.5GiB` por defecto); las imágenes mayores se procesan por bandas |
| `--shrink`    | Erosiona la máscara este número de píxeles (0 por defecto), antes de `--feather`             |
| `--feather`   | Suaviza el borde de la máscara en unos píxeles (0 por defecto)                               |
| `--preview`   | Escribe además `<nombre>_preview.png`: el recorte sobre blanco, negro y ajedrezado           |
| `--trim`      | Recorta el lienzo al rectángulo que contiene los píxeles no transparentes                    |
| `--padding`   | Margen extra en píxeles alrededor del sujeto (requiere `--trim`)                             |
| `--bg`        | `transparent` (por defecto) o un color hex (`#ffffff`, `fff`) sobre el que componer          |
| `--model`     | Id del modelo del catálogo (`ben2-base`, `birefnet-lite`, `isnet-anime`). Por defecto, el modelo `background_removal` por defecto |
| `--compare`   | Lista de ids separados por comas para compararlos en una hoja `<nombre>_compare.png` (columnas blanco, negro y ajedrezado con modelo, dispositivo y tiempo por fila) |
| `--prep`      | `none` (por defecto), `shadow-lift` o `auto`: aclara zonas oscuras **solo para la entrada del modelo** (`auto` actúa si domina lo oscuro); el recorte conserva los colores RGB originales |
| `--prep-strength` | Intensidad en `0..1` (0.5 por defecto) para `--prep shadow-lift` / `auto`                |
| `--method`    | `auto` (por defecto), `ai` o `key`: segmentación por IA, recorte por color de borde en fondos lisos o selección automática según uniformidad del borde (siempre registrada) |
| `--key-color` | Color de fondo en modo `key`: `auto` (por defecto, mediana robusta del borde) o hex (`#000000`) |
| `--key-tolerance` | Tolerancia de distancia en `0..1` (0.03 por defecto) para el flood fill desde los bordes en `key` |
| `--key-softness`  | Anchura de transición suave en `0..1` (0.03 por defecto) para los bordes en `key`         |
| `--device`    | `auto` (por defecto), `gpu` o `cpu`. También se lee de la variable `HASAMI_DEVICE`           |
| `--lang`      | Idioma de la interfaz, `en` o `es` (ver [Language / Idioma](#language--idioma))              |

Reglas de salida:

- **Nunca se sobrescribe nada**, ni el original ni un resultado anterior. Sin `--out`/`--out-dir`, los resultados se escriben junto al original como `<nombre>_cut.<ext>`; si ese archivo existe se usa el siguiente nombre libre (`<nombre>_cut_1.<ext>`, `_2`, ...). Lo mismo vale para `--out`.
- Al recorrer una carpeta (sin recursión) se omiten los archivos cuyo nombre termina en `_cut`, `_preview`, `_compare`, `_vector` o `_upscaled` (incluidas variantes numeradas), para no reprocesar resultados anteriores, y nada de lo que haya dentro de la carpeta `--out-dir` se toma como entrada. Se informa de cuántos resultados se omitieron.

#### Cuando el recorte sale mal

Consulta [docs/CUT_TIPS.md](docs/CUT_TIPS.md) para ver la guía completa de resolución de problemas:

```bash
hasami analyze personaje.png
hasami cut personaje.png --compare ben2-base,birefnet-lite,isnet-anime --out-dir ./out
hasami cut sujeto-oscuro.jpg --model isnet-anime --prep shadow-lift --preview --out-dir ./out
hasami cut sprite.png --method key --key-tolerance 0.05 --preview --out-dir ./out
```
- El modo carpeta muestra el progreso como `[n/total]`. Una imagen que falla no detiene el lote: los errores se listan en un resumen final y el código de salida es distinto de cero.
- Los formatos se detectan por el contenido del archivo, así que un `.jpg` que en realidad es un PNG se carga igualmente.
- **La orientación EXIF se aplica al cargar**, antes de cualquier proceso, de modo que las fotos que móviles y cámaras guardan de lado se segmentan (y se exportan) como las ves. Soportado para JPEG, PNG (`eXIf`) y WebP.
- WebP conserva el canal alfa (comprimido sin pérdida) con cualquier `--quality`. AVIF también lo conserva (ver [Exportación AVIF](#exportación-avif)).
- **Los colores se convierten a sRGB al cargar.** Si la entrada trae un perfil ICC distinto de sRGB (Display P3, Adobe RGB, un perfil de grises...), sus píxeles se convierten a sRGB con [moxcms](https://crates.io/crates/moxcms) (Rust puro) antes de procesar. Un perfil equivalente a sRGB deja los píxeles intactos, y una imagen sin perfil se asume sRGB. Se soportan perfiles RGB y de grises. Si el perfil no se puede leer o es de un tipo no soportado (CMYK, Lab, datos corruptos), Hasami muestra un aviso y continúa asumiendo sRGB. Las imágenes convertidas se procesan a 8 bits por canal.
- **No se escriben metadatos en la salida.** Los archivos se codifican a partir de los píxeles, así que el EXIF, la ubicación GPS, el XMP y los perfiles ICC del original nunca se copian. Junto con el punto anterior, el resultado es siempre sRGB sin perfil incrustado.

### Calidad de borde

Los píxeles del borde de un recorte mezclan sujeto y fondo antiguo, `a*F + (1-a)*B`, y el RGB guardado en el archivo aún contiene ese fondo. En la foto original no se ve; sobre un fondo nuevo aparece como un halo (un borde verde en un sujeto fotografiado sobre césped).

- **`--decontaminate`** (activo por defecto) sustituye el color de los píxeles semitransparentes por una estimación del color real del primer plano `F`. El método es Blur-Fusion (Marco Forte, ["Approximate Fast Foreground Colour Estimation"](https://doi.org/10.1109/ICIP42928.2021.9506164), ICIP 2021): Rust puro, lineal en el número de píxeles y sin resolver sistemas lineales. Aproxima el estimador multinivel de Germer et al. (ICPR 2020), que es más exacto pero mucho más pesado. El alfa nunca cambia, los píxeles totalmente opacos quedan idénticos bit a bit y el archivo siempre guarda alfa recto (no premultiplicado). Trabaja en sRGB, no en luz lineal. El coste principal es la memoria de trabajo: el pico medido es de unos 28 planos `f32` del tamaño de la imagen (unos 2,9 GiB con 24 megapíxeles), por eso existe `--max-memory`, abajo.
- **`--max-memory <TAMAÑO>`** (por defecto `1.5GiB`, acepta `512MiB`, `2GiB` o bytes) limita esa memoria. Cuando la estimación (imagen más 32 planos) la supera, la imagen se repara en bandas horizontales que se solapan lo que alcanzan los filtros, y el resultado es igual al de la imagen entera (como mucho 1 nivel de diferencia en los tests). Una imagen de 24 MP con el límite por defecto llegó a unos 1,4 GiB en los tests. Un límite demasiado pequeño incluso para una banda de 16 filas se supera con un aviso en el log en lugar de fallar.
- Medido en un disco rojo sintético con borde suave de 4 px fotografiado sobre verde (`cargo test -p hasami-core --release decontaminate_removes -- --nocapture`): el error medio de los píxeles del borde, ya compuestos sobre blanco, pasó de **28,8 niveles a 1,7** (sobre 255).
- **`--shrink <px>`** erosiona la máscara, lo que elimina un borde fino claro u oscuro que forma parte de la propia máscara; **`--feather <px>`** suaviza el borde después. Ambos valen 0 (desactivados) por defecto.

La hoja de `--preview` pone el recorte final sobre blanco, negro y ajedrezado (etiquetas en el idioma de la interfaz, paneles reducidos a 480 px como máximo). Los halos y los agujeros que se esconden sobre un fondo se ven sobre otro. Se escribe junto al resultado principal como `<nombre>_preview.png`, nunca sobrescribe, y los archivos `*_preview.*` nunca se toman como entrada al procesar una carpeta.

### `hasami upscale`

```text
hasami upscale <ENTRADA> [--scale 2|4] [--out <ARCHIVO> | --out-dir <CARPETA>] [--format png|webp|avif]
                         [--tile 256] [--overlap 16] [--alpha-mode lanczos|model]
                         [--model span-4x-nomos | --model-path <ARCHIVO>] [--device auto|gpu|cpu]
```

| Opción         | Significado                                                                              |
|----------------|------------------------------------------------------------------------------------------|
| `--scale`      | `4` (por defecto, el factor nativo del modelo) o `2`                                     |
| `--tile`       | Lado en píxeles de las ventanas que entran al modelo (256 por defecto). Menos, menos memoria |
| `--overlap`    | Solape entre ventanas vecinas (16 por defecto, menor que la mitad de `--tile`)           |
| `--alpha-mode` | `lanczos` (por defecto) o `model`, ver abajo                                             |
| `--model`      | Id del modelo de upscaling del catálogo (por defecto `span-4x-nomos`)                    |
| `--model-path` | Usa este archivo ONNX local en lugar de la descarga del catálogo                         |

`--out`, `--out-dir`, `--format`, `--quality`, `--speed` y las reglas de lote son las de `cut`. Los resultados se escriben como `<nombre>_x4.<ext>` o `<nombre>_x2.<ext>`, y nunca se toman como entrada `*_x2.*`, `*_x4.*`, `*_cut.*`, `*_preview.*` ni `*_processed.*`. La salida puede tener como máximo 400 megapíxeles.

Cómo funciona:

- **Inferencia por teselas.** La imagen se corta en ventanas (256 px, 16 px de solape) y la salida del modelo de cada ventana se mezcla con una rampa lineal a lo largo del solape, de modo que no se ven costuras. El resultado se ensambla banda de filas a banda de filas, así que la memoria crece con la ventana, no con la imagen. Con el modelo real, la división por defecto difiere de procesar la imagen entera como mucho 0 niveles en la imagen de prueba; teselas de 64 con solape 16 difieren 7 niveles, y de 64 sin solape 48, que es la razón del solape.
- **Si la GPU se queda sin espacio de buffers,** la tesela se reduce a la mitad (hasta 64 px) con un aviso. Con `--device auto`, si no basta, Hasami termina en la CPU. Esta ruta está cubierta con tests unitarios con fallos inyectados; no se ha provocado con un límite real de GPU en el hardware del autor.
- **`--scale 2` ejecuta el modelo a 4x y reduce el resultado con Lanczos3 en luz lineal**, de modo que la reducción promedia la luz como lo hace una cámara en lugar de oscurecer el detalle fino.
- **RGB y alfa van por separado.** El RGB siempre pasa por el modelo. Para el alfa, el valor por defecto es **`lanczos`**. `model` pasa el alfa por la red como imagen gris. Se compararon en máscaras sintéticas con verdad conocida (`cargo test -p hasami-core --release --test real_upscale -- --ignored --nocapture`):

  | Máscara      | Modo      | PSNR frente a la verdad | Píxeles opacos que siguen en 255 | Fuga al fondo |
  |--------------|-----------|-------------------------|----------------------------------|---------------|
  | Formas duras | `model`   | 32,7 dB                 | 29,3 %                           | 1,9 %         |
  | Formas duras | `lanczos` | 27,0 dB                 | 83,1 %                           | 4,8 %         |
  | Disco suave  | `model`   | 45,4 dB                 | 19,5 %                           | 0,15 %        |
  | Disco suave  | `lanczos` | 59,0 dB                 | 98,8 %                           | 0,35 %        |

  El modelo afila los bordes duros (+5,7 dB) pero vuelve algo translúcida la mayor parte del interior sólido, y pierde en máscaras suaves (-13,6 dB). En máscaras reales de BEN2 solo fue un 1 dB mejor y aun así dejó del 74 al 90 % de los píxeles interiores en 229-254 en lugar de 255. Una máscara que ya no es totalmente opaca por dentro es un defecto visible, y `model` cuesta una segunda pasada por la red, así que `lanczos` es el valor por defecto. Usa `--alpha-mode model` para gráficos con bordes nítidos y duros.
- **Tiempos.** En un portátil con Intel Iris Xe, de 1000x1000 a 4000x4000: la CPU tardó 9,6 s (primera ejecución) y 9,8 s (segunda), WebGPU 17,4 s y 11,5 s (la primera incluye la compilación de shaders); las salidas difieren como mucho 1 nivel. La GPU integrada no es más rápida que la CPU aquí, así que `--device cpu` es una elección razonable en equipos así. Son tiempos del modelo; codificar en PNG un resultado de 16 megapíxeles añade varios segundos más.

### Exportación AVIF

`--format avif` (o la extensión `.avif` en `--out`) funciona en `cut`, `upscale` y `process`. Se codifica en Rust puro con [ravif](https://crates.io/crates/ravif) (rav1e), con alfa recto, color a resolución completa (4:4:4) y sin metadatos. Una imagen totalmente opaca se escribe sin plano alfa. El archivo declara sRGB y no lleva perfil ICC.

En qué se diferencia de WebP:

- **Es lento.** Por defecto el codificador se compila sin ensamblador escrito a mano (eso exige `nasm` al compilar, ver [Requisitos de compilación](#requisitos-de-compilación); con `--features avif-asm` es entre 1,4x y 2x más rápido) y AV1 es un códec pesado. Los tiempos de abajo son del build por defecto. En una imagen de 16 megapíxeles (4000x4000, 16 hilos) el `--speed 6` por defecto tardó unos 8 s, `--speed 3` unos 42 s y `--speed 10` unos 2,4 s, frente a 2,8 s de WebP y 5,9 s de PNG. El tiempo crece con los píxeles: para la salida de un escalado usa `--speed 8` a `10` mientras pruebas y una velocidad menor para el archivo final.
- **Es más pequeño con el mismo aspecto.** El mismo recorte de 1024x1024 salió en 720 KiB como PNG, 112 KiB como WebP (`--quality 90`) y 49 KiB como AVIF (`--quality 80`). En degradados sintéticos limpios PNG ya funciona bien, así que la ganancia allí es pequeña.
- **Siempre es con pérdida.** Aquí no hay modo AVIF sin pérdida, y `--quality 100` es casi sin pérdida, no exacto. Usa PNG o `--format webp --quality 100` si necesitas píxeles exactos. El plano alfa se codifica con `max(--quality, 90)`, porque un borde de máscara tosco se nota mucho y el alfa cuesta pocos bytes.
- **El soporte es más reciente.** Los navegadores actuales y la mayoría de herramientas de imagen abren AVIF, pero algunas herramientas de diseño y programas antiguos no; WebP y PNG siguen siendo la opción segura para intercambiar.
- Los archivos AVIF no se aceptan como entrada.

### `hasami process`

```text
hasami process <ENTRADA> [--cut] [--upscale 2|4] [--trim] [--bg ...] [--format png|webp] ...
```

Encadena varios pasos de una vez: la imagen se decodifica una sola vez y no se escribe ningún archivo intermedio. Se necesita al menos `--cut`, `--upscale` o `--vectorize` (ver [`hasami vectorize`](#hasami-vectorize) para este último). Acepta las opciones de `cut` (`--decontaminate`, `--shrink`, `--feather`, `--trim`, `--padding`, `--bg`, `--model`) y de `upscale` (`--upscale-model`, `--tile`, `--overlap`, `--alpha-mode`, `--model-path`); las opciones de un paso que no se pide se rechazan en lugar de ignorarse. Los resultados se escriben como `<nombre>_processed.<ext>`. Las reglas de lote son las de `cut`: no se sobrescribe nada, nunca se toman como entrada `*_cut.*`, `*_preview.*`, `*_x2.*`, `*_x4.*` ni `*_processed.*`, y los fallos se listan en un resumen.

El orden es fijo, y es el único que da buenos resultados:

1. **Recorte a la resolución original.** Los modelos de segmentación trabajan sobre una copia reducida de todos modos, así que una entrada más grande solo cuesta tiempo, y recortar primero evita que el escalador gaste esfuerzo en píxeles que se descartan.
2. **Descontaminar antes de escalar.** Los colores del borde se reparan cuando el halo mide uno o dos píxeles; tras un escalado 4x serían 4-8 píxeles que la red afilaría fielmente en el resultado.
3. **Escalar RGB y alfa, y después recortar y exportar.** La máscara se escala junto con los colores para que sigan alineados, el recorte (`--trim`) va al final sobre los píxeles definitivos para que el margen sea exacto, y `--bg` se compone después del escalado para que la red nunca vea un color plano que pueda confundir con contenido.

### `hasami analyze`

```text
hasami analyze <ENTRADA> [--json] [--thresholds JSON]
hasami analyze <CARPETA> --labels CSV [--json] [--thresholds JSON]
```

Mide la imagen y dice qué es, con una confianza, si merece vectorizarse, el preset recomendado y los motivos en lenguaje llano. Distingue siete veredictos, cada uno con su flujo:

| Tipo | Flujo |
| --- | --- |
| foto | `hasami cut` y exportar a WebP o AVIF |
| logotipo | `hasami vectorize --preset logo` |
| ilustración plana | `hasami vectorize --preset flat` |
| line art | `hasami vectorize --preset lineart` |
| pixel art | `hasami vectorize --preset pixelart` |
| ilustración (arte digital, anime, cel shading, pintura, arte de videojuegos) | `hasami cut` (WebP o AVIF), o `hasami vectorize --preset illustration` (el SVG es grande) |
| incierto | se listan las dos lecturas más cercanas con el flujo de cada una; elige tú el preset |

```text
logo.png (512x512 px)
Tipo: logotipo (confianza 75 %)
Vectorizable: sí (preset recomendado: logo)

Por qué:
  - Solo 4 colores planos significativos; el 92.7 % de la imagen es perfectamente plano.
  - Un fondo liso (67.5 % de un solo color, 0 % transparente) alrededor de formas compactas.
```

`--json` imprime el mismo resultado con claves en inglés, para scripts. Las mediciones, los umbrales y sus límites están en [docs/ANALYZE.md](docs/ANALYZE.md). La clasificación es una heurística con umbrales provisionales (las imágenes reales con que se fijaron son menos de 5 por clase): una confianza baja, o un veredicto `uncertain`, significa "míralo tú".

Con `--labels` el argumento es una carpeta y el comando compara el análisis con **tus** etiquetas (un CSV con líneas `file,kind`): exactitud, matriz de confusión, número de imágenes por clase (con un aviso por debajo de 5 por clase) y cada imagen mal clasificada con sus puntuaciones y medidas. Los archivos sin etiqueta se listan, nunca se adivinan. `--thresholds` carga un JSON de `AnalyzeThresholds` (cualquier subconjunto de campos) para probar otros umbrales sin recompilar. El formato de calibración por carpetas y la política de licencias están en [docs/ANALYZE.md](docs/ANALYZE.md#calibrating-on-your-images).

### `hasami calibrate` y política de imágenes

```bash
hasami calibrate <CARPETA> [--thresholds JSON] [--write JSON] [--json]
hasami calibrate <CARPETA> --check-sources [--publish-fixtures tests/fixtures/real]
```

Evalúa y calibra `analyze` sobre una estructura `<carpeta>/<clase>/` (`logo`, `flat`, `lineart`, `pixelart`, `illustration`, `photo`) sin necesidad de CSV:

- **Partición honesta 70 % / 30 %**: reparte cada clase de forma determinista por `SHA-256` del archivo en ajuste (70 %) y prueba (30 %). La búsqueda de umbrales ocurre **solo** sobre ajuste; precisión/recall, matriz de confusión, caída de robustez (JPEG 60/80/95, escala 50 %, recorte 70 %) y aceptación de medidas candidatas se miden **solo** en prueba. Las clases con menos de 5 imágenes no se calibran (`< 8` avisa de partición poco fiable), y las métricas en ajuste nunca deben tomarse como generalización. No escribe nada salvo con `--write <json>`.
- **Política de imágenes**: las imágenes de prueba de terceros permanecen solo en local (`hasami-test/`, `hasami-tests/`, `samples/` y `calibration/` están en `.gitignore`). `--check-sources` audita los `SOURCES.md` y rechaza cualquier archivo sin licencia declarada; `--publish-fixtures` copia **únicamente archivos verificados CC0 o de dominio público** a `tests/fixtures/real/` junto con `LICENSES.md`.

### `hasami vectorize`

```text
hasami vectorize <ENTRADA> [--preset logo|flat|lineart|pixelart|illustration|photo-poster] [--colors N]
                 [--precision DECIMALES] [--smooth] [--despeckle PX] [--max-size-kb KB] [--force]
```

Traza una imagen, o todas las `jpg`/`jpeg`/`png`/`webp` de una carpeta, a `<nombre>_vector.svg`. Primero se analiza la imagen: sin `--preset` se usa el recomendado (y se avisa), y una imagen que el análisis rechaza (una foto) **no se traza**; el mensaje explica el motivo y sugiere el flujo alternativo. Una imagen `uncertain` tampoco se traza salvo que pases `--preset`; el mensaje lista entonces las dos lecturas y el flujo de cada una. Las reglas de lote son las de `cut`: no se sobrescribe nada, nunca se toman como entrada `*_cut.*`, `*_preview.*` ni `*_vector.*`, y los fallos se listan en un resumen.

| Preset | Para | Notas |
| --- | --- | --- |
| `logo` | pocos colores planos | 8 colores, curvas limpias |
| `flat` | ilustración plana | 24 colores |
| `lineart` | trazos finos | blanco y negro con umbral adaptativo, sin rectángulo de papel; `--colors` no se aplica |
| `pixelart` | sprites | píxeles cuadrados exactos, sin curvas, colores originales; `--smooth` no se aplica |
| `illustration` | arte digital con sombreado | 32 colores (entre 16 y 48 va mejor), filtro de motas, curvas suaves; el SVG es grande (cientos de KiB); lo recomienda `analyze` para ilustraciones |
| `photo-poster` | solo si lo eliges | 16 colores; avisa siempre de que el SVG será grande; con una foto necesita `--force` |

`--colors N` (2-256) limita la paleta, `--precision` fija los decimales de las coordenadas (0-4; menos decimales, archivo más pequeño), `--smooth` simplifica más las curvas, `--despeckle PX` descarta manchas menores de PX x PX píxeles, `--max-size-kb` avisa si el SVG es mayor (el archivo se escribe igualmente) y `--force` traza una imagen que el análisis rechaza, lo que además exige un `--preset` explícito. Las opciones que un preset no puede usar se avisan, no se ignoran en silencio.

El SVG está pensado para Figma: lleva `viewBox`, un grupo `<g id="layer-N-rrggbb">` por capa de color, el relleno como atributo en cada trazado, y no tiene `<style>`, clases, comentarios, `<metadata>`, filtros ni transformaciones. Una imagen con transparencia (por ejemplo la salida de `cut`) da un SVG con fondo transparente y sin rectángulo de fondo. El alfa se endurece antes, así que los bordes semitransparentes suaves pasan a ser bordes duros en el SVG. Cómo funciona y por qué VTracer 1.0.0 y no oxvg: [docs/VECTORIZE.md](docs/VECTORIZE.md).

`hasami process <ENTRADA> [--cut] [--upscale 2|4] --vectorize <PRESET>` hace antes el recorte y el escalado, y luego analiza y traza el resultado (`<nombre>_vector.svg`). `--format`, `--quality` y `--speed` se rechazan con `--vectorize`, y las opciones de trazado de arriba se rechazan sin él.

**Limitaciones.** Las fotos dan SVG pesados que rara vez se parecen a la foto (en las pruebas, una foto sintética de 256 px trazada con `photo-poster` pesó más de 100 veces lo que un logotipo del mismo tamaño), por eso se rechazan por defecto. Los degradados se convierten en bandas de color plano. No se ha verificado que Figma importe el resultado como se espera; ver [docs/FIGMA_CHECKLIST.md](docs/FIGMA_CHECKLIST.md).

#### Qué flujo usar

| Tienes | Haz esto | Resultado |
| --- | --- | --- |
| Una foto de un producto o de una persona | `hasami process foto.jpg --cut --trim --format webp` (o `avif`) | Un archivo raster transparente, pequeño y exacto |
| Un logotipo, un icono o una ilustración plana | `hasami vectorize logo.png` y luego importa el SVG en Figma | Formas editables, una capa por color |
| Una ilustración digital (anime, cel shading, pintura, arte de videojuegos) | `hasami process arte.png --cut --format webp`, o `hasami vectorize arte.png --preset illustration` | Un raster pequeño, o un SVG grande con el sombreado en capas planas |
| Un logotipo con un fondo que quitar antes | `hasami process logo.png --cut --vectorize logo` | Un SVG con fondo transparente |
| No estás seguro | `hasami analyze imagen.png` | El tipo y los motivos |

### Otros comandos

```bash
hasami models list [--task background_removal|upscale]
hasami models download <id> [--force]     # alias: pull
hasami models verify <id>
hasami models path <id>
hasami mcp                                # servidor MCP por stdio
```

Añade `-v` para ver los logs de Hasami y `-vv` para ver además los detalles de ONNX Runtime/WebGPU. Con `-v`, los errores muestran también su detalle técnico en inglés.

## Language / Idioma

Los mensajes de la línea de comandos (progreso, resúmenes, avisos, errores y la salida de `hasami doctor` y `hasami models`) están disponibles en inglés y en español. El inglés es el idioma base.

El idioma se elige en este orden, gana la primera coincidencia:

1. La variable de entorno `HASAMI_LANG` (`en` o `es`).
2. El flag global `--lang en|es`.
3. El idioma del sistema: `LC_ALL` y después `LANG` (por ejemplo `es_ES.UTF-8` elige español).
4. Inglés, si ninguna de las anteriores indica un idioma soportado.

```bash
hasami models list                    # idioma del sistema
hasami --lang es doctor               # español
HASAMI_LANG=en hasami --lang es cut foto.jpg    # inglés: la variable gana al flag
```

`HASAMI_LANG` tiene precedencia sobre `--lang` a propósito, para que un script o un job de CI pueda fijar el idioma de toda una sesión. Un valor que no sea `en` ni `es` se ignora y se prueba la siguiente fuente.

Lo que **no** se traduce:

- La salida de `--help`. La genera clap en tiempo de compilación a partir del código y solo existe en inglés; traducirla de forma razonable exigiría una segunda capa de ayuda, que no compensa. Todo lo demás de la línea de comandos está localizado.
- Los logs (`-v`), las claves JSON, los nombres y descripciones de las tools MCP y `models.json`.
- El detalle técnico de los errores: Hasami muestra un mensaje localizado y, solo con `-v`, el error original en inglés para depuración.

Los mensajes viven en dos catálogos, [`crates/hasami-cli/locales/en.json`](crates/hasami-cli/locales/en.json) y [`es.json`](crates/hasami-cli/locales/es.json). Un test falla si una clave existe en un idioma y no en el otro, si una clave no se usa, o si hay un mensaje de cara al usuario escrito a mano en el código.

## Aceleración por GPU y `hasami doctor`

`hasami-core` compila `ort` v2 con la feature `webgpu`. WebGPU funciona sobre Dawn, que usa Vulkan en Linux, Direct3D 12 en Windows y Metal en macOS.

| `--device` | Comportamiento                                                                                  |
|------------|-------------------------------------------------------------------------------------------------|
| `auto`     | Intenta WebGPU. Si no se puede registrar, o falla durante la inferencia, cae a CPU. El motivo se registra (`-v`) y la caída a CPU se avisa |
| `gpu`      | Exige WebGPU. Falla con un error claro en lugar de caer a CPU                                   |
| `cpu`      | Solo CPU                                                                                        |

Cada ejecución de `cut` muestra el proveedor de ejecución que quedó activo:

```text
Modelo: ben2-base | proveedor de ejecución: webgpu (--device gpu)
```

Notas:

- Algunas GPU tienen límites inferiores a lo que necesitan ciertos modelos. Por ejemplo, BiRefNet Lite falla en WebGPU en una Intel Iris Xe (un shader necesita 17 storage buffers y el límite es 16). Con `--device auto` Hasami detecta el fallo y termina en CPU; con `--device gpu` informa del error. BEN2 funciona bien en la misma GPU.
- En Linux el binario carga `libwebgpu_dawn.so` en tiempo de ejecución. El build añade `$ORIGIN` y `$ORIGIN/../lib` al rpath, así que mantén esa librería junto al ejecutable `hasami` (Cargo ya la deja en `target/<perfil>/`) o en `../lib` si instalas el binario en otro sitio. En Windows pon la DLL junto al `.exe`.
- La ruta de GPU necesita un driver de Vulkan funcional (ver más abajo).

### Comprobar Vulkan y forzar CPU

```bash
# Linux: la GPU debe aparecer aquí (paquete vulkan-tools / vulkan-utils)
vulkaninfo --summary

# Fuerza CPU en una ejecución, o en toda la sesión de la shell
hasami cut foto.jpg --device cpu
export HASAMI_DEVICE=cpu
```

Si `--device gpu` falla, el error explica qué revisar (driver de Vulkan, acceso a `/dev/dri`) y sugiere `--device cpu`. Con `--device auto` nunca ves ese error: Hasami usa la CPU y registra el motivo (ejecuta con `-v`).

### `hasami doctor`

```bash
hasami doctor [--model ben2-base] [--upscale-model-path <archivo>] [--save]
```

Muestra la versión de ONNX Runtime, las features compiladas, si los proveedores WebGPU y CPU se registran correctamente y (si el modelo está descargado) un benchmark sobre una imagen sintética. Para cada backend informa del tiempo de carga de la sesión, de la **primera ejecución** (en WebGPU incluye la compilación de shaders) y del **tiempo estable** (media de las 3 ejecuciones siguientes), para distinguir el coste puntual de arranque de la velocidad en régimen estable. Mide el quitafondos y, si hay un modelo de upscaling descargado (o indicado con `--upscale-model-path`), también el escalado.

**`--save`** guarda el dispositivo más rápido de cada tarea medida (tiempo estable; la GPU debe ganar por más de un 10 %, si no se guarda la CPU) en `preferences.json`, dentro del directorio de configuración (`~/.config/hasami/` en Linux, ver [Caché y configuración](#caché-y-configuración)). A partir de ahí `--device auto` lo sigue para esa tarea e imprime un aviso: un `cpu` guardado corre en la CPU, un `gpu` guardado mantiene el comportamiento habitual de WebGPU primero con respaldo en la CPU. Un `--device gpu` o `--device cpu` explícito (o `HASAMI_DEVICE=gpu|cpu`) nunca se sobrescribe, y sin preferencia guardada nada cambia. Borra el archivo, o ejecuta `--save` de nuevo tras un cambio de driver o de hardware, para reiniciarlo. Un archivo ilegible se ignora con un aviso.

## Modelos y licencias

El código fuente de Hasami es MIT. Los modelos son obras independientes con sus propios autores y licencias; consulta [NOTICE](NOTICE) para los créditos completos.

| Modelo (`id`)            | Tarea                | Licencia  | Uso comercial         | Origen |
|--------------------------|----------------------|-----------|-----------------------|--------|
| BEN2 Base (`ben2-base`)  | `background_removal` | MIT       | Sí                    | [PramaLLC/BEN2](https://huggingface.co/PramaLLC/BEN2) de Prama LLC ([GitHub](https://github.com/PramaLLC/BEN2)) |
| BiRefNet Lite (`birefnet-lite`) | `background_removal` | MIT | Sí                   | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) de ZhengPeng7; exportación ONNX de [onnx-community/BiRefNet_lite-ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) |
| IS-Net Anime (`isnet-anime`) | `background_removal` | Apache-2.0* | Sí*            | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) de SkyTNT ([GitHub](https://github.com/SkyTNT/anime-segmentation)). *Ver matiz abajo (licencia de pesos y procedencia de datos) |
| 4xNomosUni SPAN (`span-4x-nomos`) | `upscale`          | CC-BY-4.0 | Sí, con atribución    | [Phips/4xNomosUni_span_multijpg](https://huggingface.co/Phips/4xNomosUni_span_multijpg) de Philip Hofmann ([OpenModelDB](https://openmodeldb.info/models/4x-NomosUni-span-multijpg)). **Crédito obligatorio; convertido a ONNX, sin cambios en los pesos** |

Ten en cuenta:

- **Solo se usa BEN2 Base, y solo la versión open source MIT.** Prama LLC ofrece además un modelo BEN2 mayor y comercial (BEN2 completo, mediante su API y su demo web); es un producto distinto y propietario y **no** está incluido ni soportado por Hasami.
- **Matiz de licencia de `isnet-anime` y procedencia de los datos de entrenamiento.** Tanto el repositorio de código (`SkyTNT/anime-segmentation`) como la ficha de Hugging Face (`skytnt/anime-seg`) declaran `Apache-2.0`. En la discusión comunitaria #4 de HF pidiendo confirmar explícitamente la licencia de los pesos `isnetis.onnx`, el autor respondió *"The model is also licensed under Apache-2.0."* y actualizó los metadatos de la ficha, aunque el hilo sigue abierto y no hay archivo `LICENSE` separado en el repo de HF. Además, la procedencia y derechos de autor de las imágenes de anime del dataset de entrenamiento (`AniSeg` + `character_bg_seg_data`) no están aclarados. Revisa estos puntos si vas a redistribuir los pesos o darles uso comercial.
- **Los pesos de los modelos no forman parte de este repositorio.** Se descargan bajo demanda, desde sus servidores originales, a tu propia caché (ver [Comportamiento de las descargas](#comportamiento-de-las-descargas)). Hasami no los redistribuye.
- **Cada modelo conserva su propia licencia.** La licencia MIT del código de Hasami no se aplica a los pesos. Si redistribuyes un modelo, o construyes algo sobre él, debes cumplir la licencia de ese modelo (para CC-BY-4.0: dar crédito al autor, enlazar la licencia e indicar los cambios).
- **4xNomosUni exige atribución.** CC-BY-4.0 obliga a dar crédito a Philip Hofmann, enlazar la licencia e indicar qué se cambió: aquí, *convertido a ONNX, sin cambios en los pesos*. [NOTICE](NOTICE) y el campo `attribution` de la entrada del catálogo llevan ese texto; consérvalo si redistribuyes el archivo o publicas resultados.
- **El archivo ONNX de 4xNomosUni aún no está publicado.** La entrada del catálogo existe, pero su `sha256`, `download_url` y `revision` son placeholders `TODO_VERIFY_*` explícitos, así que `hasami models download span-4x-nomos` se niega a ejecutarse y explica por qué. Reproduce el archivo con [docs/CONVERT_MODELS.md](docs/CONVERT_MODELS.md) y usa `--model-path`.
- Comprueba siempre la licencia vigente de un modelo antes de redistribuirlo o redistribuir sus resultados.

### Comportamiento de las descargas

- Los bytes se escriben en `<archivo>.part`; solo cuando se verifica el SHA-256 del archivo completo se renombra de forma atómica a su nombre final. Un `.part` nunca se trata como un modelo instalado (`hasami models list` lo muestra como `parcial (reanudable)`).
- Una descarga interrumpida se reanuda con una petición HTTP `Range` si el servidor lo admite (y el catálogo tiene un SHA-256 real con el que validar el resultado). Si no, se reinicia desde cero.
- Se aplican timeouts de conexión y de lectura, y los fallos transitorios (errores de red, `408`, `429`, `5xx`) se reintentan hasta 3 veces con backoff exponencial (1 s, 2 s). Otros errores HTTP como `404` fallan de inmediato.
- Un SHA-256 real que no coincide borra el archivo parcial y falla; el modelo nunca queda instalado. Si una entrada aún tiene el placeholder `TODO_VERIFY_SHA256`, el archivo se conserva, se imprime el SHA-256 calculado y un aviso indica que el modelo está **sin verificar**.
- `hasami models download <id>` siempre imprime el SHA-256 calculado.
- Las URL de Hugging Face deben tener la forma `/resolve/<commit>/<archivo>` y coincidir con la `revision` de la entrada (un commit completo de 40 caracteres, nunca `main`). En caso contrario `models.json` se rechaza.
- La CI también corre en los tags `v*`. En un tag (`GITHUB_REF=refs/tags/*`) un test falla si alguna entrada del catálogo conserva un placeholder `TODO_VERIFY_*`, de modo que no se puede publicar una release con modelos sin fijar.

### Contrato de E/S del modelo (`schema_version` 2)

Cada modelo se entrena con su propia normalización de entrada y sus propios tipos de tensor, así que el contrato vive en el catálogo y no en el código. Cada entrada `background_removal` declara:

| Campo          | Significado                                                          |
|----------------|----------------------------------------------------------------------|
| `input_size`   | `[alto, ancho]` de la entrada del modelo                             |
| `mean`, `std`  | Normalización RGB por canal, aplicada tras escalar a `[0, 1]`        |
| `output`       | `logits` (se aplica sigmoide) o `probability` (se usa tal cual)      |
| `dtype`        | `{ "input": "fp32"\|"fp16", "output": "fp32"\|"fp16" }` del grafo ONNX |
| `revision`     | Revisión inmutable del origen (commit de Hugging Face)               |
| `file_name`    | Nombre de archivo local dentro de la caché de modelos                |

Las entradas `upscale` declaran `scale` (el factor nativo, 4 para SPAN) y `dtype` en lugar de los campos de normalización, y Hasami comprueba en el ONNX real una entrada float `[N, 3, H, W]` con `H` y `W` dinámicos y una salida `scale` veces mayor.

Al abrir un modelo, Hasami lee del archivo ONNX los tipos y la forma reales de entrada y salida y los compara con el catálogo. Una discrepancia (archivo equivocado, catálogo desactualizado, otra precisión) se notifica como error antes de ejecutar ninguna inferencia. Los tensores fp16 se admiten en ambos lados.

| Modelo          | Entrada       | Normalización                              | Salida                                   |
|-----------------|---------------|--------------------------------------------|------------------------------------------|
| `ben2-base`     | RGB 1024x1024 | ninguna (valores en `[0, 1]`)              | probabilidad fp16, normalizada min-max   |
| `birefnet-lite` | RGB 1024x1024 | media ImageNet `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | logits fp32 |
| `isnet-anime`   | RGB 1024x1024 | ninguna (valores en `[0, 1]`)              | probabilidad fp32 (Sigmoid en el ONNX)   |
| `span-4x-nomos` | cualquier tamaño (por teselas), RGB en `[0, 1]` | ninguna        | RGB fp32, 4x el tamaño de entrada        |

BEN2 es la excepción a la normalización ImageNet: su script ONNX oficial de referencia usa píxeles `[0, 1]` sin normalizar, así que aplicar media/std degradaría la máscara.

### Caché y configuración

| SO      | Caché de modelos                              | Override opcional del catálogo                  |
|---------|-----------------------------------------------|-------------------------------------------------|
| Linux   | `~/.local/share/hasami/models`                | `~/.config/hasami/models.json`                  |
| macOS   | `~/Library/Application Support/hasami/models` | `~/Library/Application Support/hasami/models.json` |
| Windows | `%APPDATA%\hasami\data\models`                | `%APPDATA%\hasami\config\models.json`           |

Se usa el catálogo embebido en el binario salvo que exista el archivo de override, en cuyo caso lo sustituye por completo (un override inválido es un error, nunca se ignora en silencio). Un override escrito para un `schema_version` anterior (por ejemplo la versión 1 de la Fase 1) se ignora con un aviso y se usa el catálogo embebido. Definir `HASAMI_HOME` mueve datos y configuración a ese directorio.

## Arquitectura

```text
hasami/
├── models.json               # Catálogo oficial de modelos (sin pesos)
├── tools/convert_nomos_to_onnx.py  # Solo desarrollo: conversor PyTorch -> ONNX (no forma parte del build)
├── docs/CONVERT_MODELS.md    # Cómo se reproduce y se publica el ONNX de upscaling
├── docs/ANALYZE.md, CUT_TIPS.md, VECTORIZE.md, FIGMA_CHECKLIST.md  # Heurísticas, guía de recortes, trazado, prueba en Figma
├── crates/
│   ├── hasami-core/          # Motor puro (sin dependencia de CLI ni UI)
│   │   ├── config.rs         #   Rutas de caché por SO, Device (auto/gpu/cpu)
│   │   ├── error.rs          #   Errores tipados (thiserror, en inglés)
│   │   ├── models.rs         #   Catálogo + ModelManager (descarga en streaming, SHA-256)
│   │   ├── runtime.rs        #   Sesiones de ONNX Runtime: WebGPU con fallback a CPU
│   │   └── pipeline/
│   │       ├── cut.rs        #   Preproceso, realce de sombras, inferencia, máscara, descontaminación, recorte, fondo
│   │       ├── key.rs        #   Recorte por color de borde y selección automática de método
│   │       ├── preview.rs    #   Hojas de vista previa y comparación blanco / negro / ajedrezado
│   │       ├── export.rs     #   Export PNG/WebP/AVIF, reglas de rutas de salida
│   │       ├── upscale.rs    #   Super-resolución por teselas, modos de alfa, escala 2/4
│   │       ├── analyze.rs    #   Estadísticas, zona ambigua honesta, teselas mixtas 3x3 y clasificación
│   │       ├── calibration.rs #  Auditoría SOURCES.md, split 70/30, búsqueda, ablación y robustez en prueba
│   │       └── vectorize.rs  #   Trazado con VTracer, presets, SVG para Figma (+ vectorize/)
│   ├── hasami-mcp/           # Servidor MCP por stdio (rmcp)
│   └── hasami-cli/           # Binario `hasami` (clap)
│       ├── src/upscale_cmd.rs, process_cmd.rs  #   `hasami upscale` y `hasami process`
│       ├── src/analyze_cmd.rs, calibrate_cmd.rs, vectorize_cmd.rs  #   `hasami analyze`, `calibrate` y `vectorize`
│       ├── src/i18n.rs       #   Detección de idioma y búsqueda de mensajes
│       ├── src/errors.rs     #   Error tipado -> mensaje localizado
│       └── locales/          #   en.json, es.json
└── apps/desktop/             # Fase 4: Tauri v2 + React + Vite
```

`hasami-cli`, `hasami-mcp` y la futura app Tauri dependen de `hasami-core`; `hasami-core` no depende de ninguno de ellos.

El pipeline de quitafondos (`pipeline::cut::cut_background`):

1. Reescala a la entrada del modelo (Lanczos3), normaliza y construye un tensor `f32` NCHW `[1, 3, H, W]`.
2. Ejecuta la sesión ONNX. Se aceptan salidas FP32 y FP16.
3. Aplica sigmoide cuando la salida son logits, normaliza min-max si procede y reescala la máscara al tamaño original con filtro bilineal.
4. Usa la máscara como canal alfa (multiplicada por el alfa existente).
5. Opcionalmente erosiona y difumina la máscara, repara los colores del borde (descontaminación), recorta a la caja del sujeto más el margen y compone sobre un color sólido.

`CutSession` envuelve una sesión e implementa el fallback `auto`: si WebGPU falla durante la inferencia, reconstruye la sesión en CPU y reintenta la misma imagen.

## Desarrollo

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

La suite de tests por defecto no necesita red ni archivos de modelo. La inferencia de extremo a extremo se cubre con un grafo ONNX diminuto generado en memoria (variantes FP32 y FP16), y el descargador se prueba contra un servidor HTTP local.

Los tests que ejecutan los **modelos reales** están marcados con `#[ignore]` y no forman parte de la CI. Ejecútalos a mano (descargan los modelos a tu caché si faltan, ~200 MiB cada uno, y tardan un minuto):

```bash
cargo test -p hasami-core --release --test real_model -- --ignored --nocapture
# o: cargo test --workspace --release -- --ignored
```

Comprueban que cada ONNX real cumple su contrato de `models.json` y que la máscara alfa es suave (contiene valores intermedios, no solo 0 y 255). Los tests de upscaling (`--test real_upscale`) necesitan `HASAMI_UPSCALE_MODEL=/ruta/al/modelo.onnx` y comprueban las teselas frente a la imagen entera, comparan los dos modos de alfa y miden la GPU frente a la CPU. Define `HASAMI_TEST_IMAGE=/ruta/foto.jpg` para usar una foto real en lugar de la escena sintética incluida, y `HASAMI_HOME` para usar otra caché de modelos.

La CI (`.github/workflows/ci.yml`) corre en los push a `main`, los pull requests y los tags `v*`, con dos jobs en `ubuntu-latest`:

- `check`: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, un paso dedicado a los tests de traducciones EN/ES (`cargo test -p hasami-cli i18n`, que falla si falta o sobra una clave o hay un mensaje escrito a mano) y `cargo test --workspace`.
- `webp`: instala los paquetes de sistema que necesita libwebp (`build-essential`, es decir, un compilador de C; no hace falta `libwebp` del sistema ni `pkg-config`), compila la libwebp incluida, comprueba que el binario no enlaza una libwebp del sistema y ejecuta los tests de exportación WebP y de metadatos. Es el mismo requisito indicado en [Requisitos de compilación](#requisitos-de-compilación).

En los tags `v*`, tests adicionales hacen fallar la ejecución mientras `models.json` tenga placeholders `TODO_VERIFY_*` o no se hayan sustituido los placeholders `<NOMBRE_TITULAR>` / `<REPO_URL>`.

## Créditos y licencia

Código fuente: [MIT](LICENSE), Copyright 2026 `<NOMBRE_TITULAR>` (TODO: el nombre del titular del copyright está pendiente de confirmar). La URL del repositorio en `Cargo.toml` también está pendiente (`<REPO_URL>`). Los mismos placeholders aparecen en `LICENSE`, `NOTICE`, ambos README y `Cargo.toml`, un test los mantiene coherentes y un tag `v*` hace fallar la CI mientras quede alguno.

Los modelos conservan sus licencias originales y están acreditados en [NOTICE](NOTICE):

- BEN2 Base de Prama LLC (MIT).
- BiRefNet Lite de ZhengPeng7 (MIT), exportación ONNX de onnx-community.
- IS-Net Anime (`isnet-anime`) de SkyTNT (Apache-2.0; procedencia/copyright de los datos de entrenamiento sin aclarar — ver [NOTICE](NOTICE)).
- 4xNomosUni_span_multijpg de Philip Hofmann (CC-BY-4.0), usado para el upscaling. Convertido a ONNX, sin cambios en los pesos.

Hasami se apoya en librerías open source como ONNX Runtime y Dawn, libwebp, el crate `image` de Rust, `rav1e` y `ravif` (AVIF), `moxcms` y [VTracer](https://github.com/visioncortex/vtracer) (vectorización, MIT OR Apache-2.0); consulta `Cargo.lock` para la lista completa.
