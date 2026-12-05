# qwen4-chat

A local terminal chat for [Unsloth's Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). The default `UD-Q4_K_XL` model takes about 36 GB on disk. The server reads the embedding table (engram) on demand from the SSD.

## Start the server

Use a [Qwen4-capable llama.cpp build](https://unsloth.ai/docs/models/qwen4#run-qwen4-in-llama-cpp). On Apple Silicon, Homebrew's llama.cpp 1.1.1 (build 12977) supports Qwen4. On an RTX 5090, use the CUDA build from [Unsloth's llama.cpp releases](https://github.com/unslothai/llama.cpp/releases) and add `--moe-cache-mib auto` to size the GPU expert cache when model weights spill into system memory.

```sh
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
  --host 127.0.0.1 --port 8080 --no-mmproj --parallel 1 --ctx-size 32768 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2
```

The first run downloads both GGUF shards. For an existing download, replace `-hf …` with `--model PATH` pointing to the first shard. To use a different engram precision, follow [Unsloth's download instructions](https://unsloth.ai/docs/models/qwen4#switch-the-engram-with-ple) and pass `--ple PATH` to the server.

## Chat

From this directory, open a second terminal and run:

```sh
uv run qwen4-chat
```

Type `/think on` or `/think off` to toggle thinking, `/effort low|high|xhigh` to pick reasoning effort, `/reset` to clear the conversation, and `/quit` to exit. Ctrl-C stops the current reply. The chat dims thinking and prints the server's token speeds after each reply.

Use `--no-think`, `--effort`, `--system "…"`, or `--max-tokens N` at startup. The default effort is `high` and the default reply cap is 16384 tokens. If you change the server port, pass the same `--port N` to the chat.
