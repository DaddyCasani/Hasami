//! # hasami-mcp
//!
//! Servidor [MCP](https://modelcontextprotocol.io) nativo de Hasami sobre **stdio**.
//! Expone las herramientas `list_images`, `analyze_image`, `cut_background`, `upscale`,
//! `vectorize` y `export_assets` a agentes de IA (Cursor, Claude Desktop, etc.).
//!
//! **Importante:** en transporte stdio, `stdout` es el canal del protocolo. Todo log debe ir
//! a `stderr`.

pub mod server;

pub use server::HasamiServer;

use hasami_core::Config;
use rmcp::{ServiceExt, transport::stdio};

/// Arranca el servidor MCP por stdio y espera hasta que el cliente cierre la conexión.
pub async fn serve_stdio(config: Config) -> anyhow::Result<()> {
    tracing::info!(device = %config.device, "iniciando servidor MCP de Hasami (stdio)");
    let service = HasamiServer::new(config).serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
