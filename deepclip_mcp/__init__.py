"""MCP server of DeepClip (`deepclip-mcp`): exposes deepfake detection as tools for AI agents.

Kept outside the deepclip package so the server starts without loading torch.

    deepclip_mcp/
    ├── __init__.py    main(): entry point of the `deepclip-mcp` command
    ├── __main__.py    python -m deepclip_mcp
    ├── server.py      MCPServer instance and the tools
    ├── schemas.py     tool input types and the ForgeryResult output schema
    ├── checks.py      run_image_check / run_video_check, shared by the local and remote servers
    ├── guards.py      input checks (file type, size, length, num_frames); no mcp import
    └── predictors.py  DeepClip models, loaded lazily and cached
"""

__all__ = ["main"]


def main() -> None:
    """Run the deepclip MCP server over stdio."""
    from deepclip_mcp.server import (
        main as _main,
    )  # imported here so `import deepclip_mcp` stays cheap

    _main()
