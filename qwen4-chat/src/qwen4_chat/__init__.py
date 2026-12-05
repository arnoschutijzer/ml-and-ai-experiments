"""Chat with Qwen4 GGUF locally through llama-server."""

import argparse
import json
import sys
from contextlib import closing
from http.client import HTTPConnection, HTTPException

EFFORTS = ("low", "high", "xhigh")
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

HELP_TEXT = """Commands:
  /think on|off           turn thinking on or off
  /effort low|high|xhigh  set reasoning effort
  /reset                  clear the conversation
  /help                   show this help
  /quit                   exit (Ctrl-D works too)
Press Ctrl-C while the model is answering to stop it."""


def stream_reply(port: int, messages: list[dict[str, str]], effort: str, max_tokens: int) -> str:
    thinking = effort != "off"
    request = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "reasoning_format": "deepseek",
        "chat_template_kwargs": {"enable_thinking": thinking, "reasoning_effort": effort},
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0 if thinking else 1.5,
    }
    answer = []
    timings = None

    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=600)) as connection:
            connection.request(
                "POST", "/v1/chat/completions",
                body=json.dumps(request),
                headers={"Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                if response.status != 200:
                    error = json.loads(response.read())
                    raise RuntimeError(error.get("error", {}).get("message", response.reason))

                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise RuntimeError(chunk["error"]["message"])
                    timings = chunk.get("timings", timings)
                    choices = chunk.get("choices")
                    if not choices:
                        continue
                    delta = choices[0]["delta"]
                    if thought := delta.get("reasoning_content"):
                        print(f"{DIM}{thought}{RESET}", end="", flush=True)
                    if content := delta.get("content"):
                        print(content, end="", flush=True)
                        answer.append(content)
                else:
                    raise RuntimeError("The server closed the reply before it finished.")
    except KeyboardInterrupt:
        print("\n[stopped]", end="")
    finally:
        print()

    if timings:
        print(
            f"{DIM}[prompt: {timings['prompt_n']} tokens at {timings['prompt_per_second']:.0f} tok/s, "
            f"reply: {timings['predicted_n']} tokens at {timings['predicted_per_second']:.1f} tok/s]{RESET}"
        )
    return "".join(answer).strip()


def parse_args():
    parser = argparse.ArgumentParser(description="Chat with Qwen4 GGUF (llama.cpp).")
    parser.add_argument("--port", type=int, default=8080, help="local llama-server port")
    parser.add_argument("--no-think", action="store_true", help="start with thinking turned off")
    parser.add_argument("--effort", choices=EFFORTS, default="high")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--system", default="You are a helpful assistant", help="system prompt")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return args


def main():
    args = parse_args()
    thinking = not args.no_think
    effort = args.effort
    system_message = {"role": "system", "content": args.system}
    messages = [system_message]

    mode = "on" if thinking else "off"
    print(f"Chat on port {args.port}. Thinking: {mode}. Type /help for commands.\n")

    while True:
        try:
            user_input = input(f"{BOLD}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input == "/reset":
            messages = [system_message]
            print("Conversation cleared.")
            continue

        command, _, value = user_input.partition(" ")
        if command == "/think":
            if value not in ("on", "off"):
                print("Use /think on or /think off.")
                continue
            thinking = value == "on"
            print(f"Thinking {value}.")
            continue
        if command == "/effort":
            if value not in EFFORTS:
                print("Use /effort low, /effort high, or /effort xhigh.")
                continue
            effort = value
            print(f"Reasoning effort: {effort}.")
            continue

        user_message = {"role": "user", "content": user_input}
        print(f"{BOLD}qwen>{RESET} ", end="", flush=True)
        try:
            answer = stream_reply(
                args.port, [*messages, user_message], effort if thinking else "off", args.max_tokens,
            )
        except ConnectionRefusedError:
            print(f"Start llama-server on port {args.port}. See README.md.", file=sys.stderr)
            continue
        except (HTTPException, OSError, RuntimeError, ValueError) as error:
            print(f"Reply failed: {error}", file=sys.stderr)
            continue

        if answer:
            messages.extend([user_message, {"role": "assistant", "content": answer}])
