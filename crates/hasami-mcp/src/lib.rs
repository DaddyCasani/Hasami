//! # hasami-mcp
//!
//! Native [MCP](https://modelcontextprotocol.io) server of Hasami over **stdio**.
//! It exposes the tools `list_images`, `analyze_image`, `cut_background`, `upscale`,
//! `vectorize` and `export_assets` to AI agents (Cursor, Claude Desktop, etc.).
//!
//! **Important:** on the stdio transport, `stdout` is the protocol channel. Every log must go
//! to `stderr`.

pub mod server;

pub use server::HasamiServer;

use hasami_core::Config;
use rmcp::{ServiceExt, transport::stdio};

/// Starts the MCP server over stdio and waits until the client closes the connection.
pub async fn serve_stdio(config: Config) -> anyhow::Result<()> {
    tracing::info!(device = %config.device, "iniciando servidor MCP de Hasami (stdio)");
    let service = HasamiServer::new(config).serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
