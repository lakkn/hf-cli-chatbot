#!/usr/bin/env python3
import sys
import os
from pathlib import Path
from llama_cpp import Llama

# ==== MODEL PATH ====
MODEL_PATH = Path("models/qwen2.5-0.5b/qwen2.5b-q4_k_m.gguf")

# ==== RUNTIME HYPERPARAMETERS ====
# Use number of available CPU cores if possible
try:
    N_THREADS = os.cpu_count() or 4
except Exception:
    N_THREADS = 4

N_CTX = 4096      # context window (lower to 2048 if RAM is tight)
N_BATCH = 256     # batch size (lower to 128 if you see OOM)

SYSTEM_PROMPT = (
    "You are a helpful teaching assistant. "
    "Keep answers concise and explain your reasoning step by step when helpful."
)

print(f"Loading model from: {MODEL_PATH}", file=sys.stderr)
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Check your MODEL_PATH.")

llm = Llama(
    model_path=str(MODEL_PATH),
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    n_batch=N_BATCH,
    verbose=False,
)

history = [
    {"role": "system", "content": SYSTEM_PROMPT},
]

print("\nCLI chatbot ready. Type 'exit' or 'quit' to leave.\n")

while True:
    try:
        user = input("you › ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nbye! 👋")
        break

    if user.lower() in {"exit", "quit"}:
        print("bye! 👋")
        break

    if not user:
        continue

    history.append({"role": "user", "content": user})

    # Stream tokens as they’re generated
    stream = llm.create_chat_completion(
        messages=history,
        stream=True,
        temperature=0.7,
        top_p=0.95,
        max_tokens=512,
    )

    print("bot › ", end="", flush=True)
    assistant_reply_parts = []
    for chunk in stream:
        token = chunk["choices"][0]["delta"].get("content", "")
        if token:
            assistant_reply_parts.append(token)
            print(token, end="", flush=True)
    print()  # newline

    assistant_reply = "".join(assistant_reply_parts)
    history.append({"role": "assistant", "content": assistant_reply})
