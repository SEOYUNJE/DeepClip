# DeepClip Remote MCP Server: Privacy Policy

Last updated: 2026-12-31

This policy covers the DeepClip remote MCP server and web demo hosted at
`https://koreapeter-deepclip.hf.space`, operated by the maintainer of
[SEOYUNJE/DeepClip](https://github.com/SEOYUNJE/DeepClip). It does not cover the local `deepclip-mcp` server, which
runs on your own machine.

## Data the server receives

- The URL you pass to a tool (or the file you upload to the web demo).
- The image or video at that URL. It usually shows a person's face.
- The options of the request: `mode`, `num_frames` and `agg_mode`.

The server asks for no account, name or email address, and it receives only what is sent in the request. It does not
read your conversation history or other files.

## How the data is used

The server downloads the media, finds the face, runs the DeepClip model on the server's own CPU and returns the
result. The media is not used to train models, is not used to identify the person in it, and is not sold.

## Storage and retention

- The downloaded or uploaded file is kept in a temporary cache on the server and deleted automatically once it is more
  than 5 minutes old (the cache is checked every minute).
- The application does not save results or keep a database of requests.
- Until a cached file is deleted, it can be fetched from the server by anyone who knows its full cache path.

## Third parties

- **Hugging Face** hosts the server. It processes requests and may keep its own technical logs, under the
  [Hugging Face Privacy Policy](https://huggingface.co/privacy).
- **The site that hosts your URL** receives a download request from the server.
- **Gradio**, the web framework used here, may send anonymous usage statistics about the application.
- The **MCP client** you use (for example Claude) handles your conversation under its own privacy policy.

## Your choices

Do not send media you have no right to share, or sensitive media. If you need media to stay on your own machine, use
the [local server](https://github.com/SEOYUNJE/DeepClip#-claude-code-plugin) instead.

## Contact

Questions and requests: [GitHub Issues](https://github.com/SEOYUNJE/DeepClip/issues). Issues are public, so do not
post personal data or media there.

## Changes

Changes to this policy are published in this file, with a new date at the top.
