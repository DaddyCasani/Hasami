# Hasami (鋏)

Toolkit **open-source, local-first y multiplataforma** (Linux primero; Windows y macOS después) para procesar assets gráficos:

- ✂️ **Recorte de fondo con IA** (auto-trim + decontaminación de bordes)
- 🔍 **Escalado (upscaling)** con RGB y alfa tratados por separado
- 🧵 **Vectorización limpia a SVG** para Figma (VTracer + oxvg)
- 📦 **Exportación optimizada** PNG / WebP / AVIF / SVG

Incluye **CLI**, **servidor MCP nativo** (stdio) y, en la Fase 4, una app de escritorio con **Tauri v2**.

> **Estado: Fase 0 (scaffolding).** Compila y pasa tests, pero la inferencia real aún no está implementada: `cut`, `upscale` y `vectorize` devuelven "no implementado".

## Arquitectura

```text
hasami/
├── models.json               # Catálogo oficial de modelos (sin pesos)
├── crates/
│   ├── hasami-core/          # Motor puro (sin CLI ni UI)
│   │   ├── config.rs         #   Rutas de caché por SO + Device (auto/gpu/cpu)
│   │   ├── error.rs          #   Errores tipados (thiserror)
│   │   ├── models.rs         #   models.json + ModelManager (descarga + SHA-256)
│   │   ├── runtime.rs        #   Sesiones ort con [WebGPU, CPU]
│   │   └── pipeline/         #   Contratos: cut · upscale · vectorize · export
│   ├── hasami-mcp/           # Servidor MCP por stdio (rmcp)
│   └── hasami-cli/           # Binario `hasami` (clap v4)
└── apps/desktop/             # Fase 4: Tauri v2 + React + Vite
```

`hasami-cli`, `hasami-mcp` y la futura app Tauri dependen de `hasami-core`; `hasami-core` no depende de ninguno de ellos.

### Aceleración GPU

`hasami-core` compila `ort` v2 con el feature `webgpu` (Dawn): **Vulkan** en Linux, **D3D12** en Windows y **Metal** en macOS. La selección se controla con `--device` (o `HASAMI_DEVICE`):

| `--device` | Proveedores de ejecución | Comportamiento                          |
|------------|--------------------------|------------------------------------------|
| `auto`     | WebGPU → CPU             | Fallback silencioso a CPU (por defecto)  |
| `gpu`      | WebGPU → CPU             | Fallback a CPU con aviso en el log       |
| `cpu`      | CPU                      | Nunca usa la GPU                         |

### Rutas de caché de modelos

| SO      | Ruta                                          |
|---------|-----------------------------------------------|
| Linux   | `~/.local/share/hasami/models`                |
| macOS   | `~/Library/Application Support/hasami/models` |
| Windows | `%APPDATA%\hasami\data\models`                |

Sobrescribible con `HASAMI_HOME` (directorio base; los modelos van en `$HASAMI_HOME/models`).

## Licencias: código vs. modelos

| Componente              | Licencia                                     |
|-------------------------|----------------------------------------------|
| Código fuente de Hasami | **MIT** (ver [`LICENSE`](LICENSE))           |
| Pesos de modelos IA     | **Licencia propia de cada modelo** (abajo)   |

**Los pesos de los modelos nunca se guardan en este repositorio** (`*.onnx` está en `.gitignore`). Se descargan bajo demanda desde las URLs de [`models.json`](models.json) y se verifican con **SHA-256** antes de usarse; un modelo con hash `TODO_VERIFY_SHA256` se rechaza.

| ID              | Tarea              | Licencia  | Uso comercial | Por defecto | Origen                                   |
|-----------------|--------------------|-----------|---------------|-------------|------------------------------------------|
| `ben2-base`     | `background_removal` | MIT       | Sí            | Sí          | `PramaLLC/BEN2`                          |
| `birefnet-lite` | `background_removal` | MIT       | Sí            | No          | `ZhengPeng7/BiRefNet`                    |
| `span-4x-nomos` | `upscale`          | CC-BY-4.0 | Sí (con atribución) | Sí    | `OpenModelDB/4xNomosUni_span_multijpg`   |

> ⚠️ Los campos `sha256` y `download_url` de `models.json` son **placeholders** (`TODO_VERIFY_SHA256` / `TODO_VERIFY_URL`) hasta fijar los artefactos ONNX exactos. Revisa siempre la licencia vigente de cada modelo antes de redistribuirlo.

## Uso (Fase 0)

```bash
cargo run -p hasami-cli -- --help
cargo run -p hasami-cli -- models list
cargo run -p hasami-cli -- --device cpu cut foto.jpg      # -> "no implementado" (Fase 1)
cargo run -p hasami-cli -- mcp                            # servidor MCP por stdio
```

### Servidor MCP

Tools expuestas: `list_images`, `analyze_image` (funcionales) y `cut_background`, `upscale`, `vectorize`, `export_assets` (firmas definitivas, implementación pendiente). Ejemplo de configuración de cliente:

```json
{
  "mcpServers": {
    "hasami": { "command": "hasami", "args": ["mcp"] }
  }
}
```

## Hoja de ruta

| Fase | Contenido                                                          |
|------|--------------------------------------------------------------------|
| 0    | Scaffolding, contratos, `models.json`, CI (**esta fase**)          |
| 1    | Inferencia de quitafondos (BEN2 / BiRefNet), auto-trim, decontaminación |
| 2    | Upscaling (SPAN x4) con RGB y alfa separados                       |
| 3    | Vectorización (VTracer + oxvg) y exportación PNG/WebP/AVIF/SVG     |
| 4    | App de escritorio Tauri v2 + React + Vite                          |

## Desarrollo

Requiere Rust ≥ 1.92.

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Licencia

Código bajo [MIT](LICENSE) © 2026 Dylan Casani. Los modelos mantienen sus licencias originales.
