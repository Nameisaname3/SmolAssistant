import json
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
MEMORY_PATH = ROOT / "memory.json"

DEFAULT_CONFIG = {
    "model": "smol-assistant",
    "ollama_url": "http://localhost:11434/api/chat",
    "keep_alive": "1m",
    "max_history_messages": 12
}

SYSTEM_PROMPT = """You are SmolAssistant, a helpful and concise AI assistant.
Answer the user's actual question.
Use the conversation history when it is relevant.
If you are unsure, say so rather than inventing details.
Keep answers reasonably short unless asked for detail.
"""


def load_json(path, default):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ask_ollama(config, messages):
    payload = {
        "model": config["model"],
        "messages": messages,
        "stream": False,
        "keep_alive": config.get("keep_alive", "1m")
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        config["ollama_url"],
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["message"]["content"].strip()


def main():
    config = load_json(CONFIG_PATH, DEFAULT_CONFIG)
    memory = load_json(MEMORY_PATH, [])

    if not isinstance(memory, list):
        memory = []

    print("SmolAssistant starter/1.0")
    print("Type /exit to quit, /clear to clear saved conversation.")
    print("The model may take a little while to respond on potato PCs.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_text:
            continue
        if user_text.lower() in ("/exit", "/quit"):
            print("SmolAssistant: Goodbye!")
            break
        if user_text.lower() == "/clear":
            memory = []
            save_json(MEMORY_PATH, memory)
            print("SmolAssistant: Conversation memory cleared.")
            continue

        history_limit = max(2, int(config.get("max_history_messages", 12)))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(memory[-history_limit:])
        messages.append({"role": "user", "content": user_text})

        try:
            answer = ask_ollama(config, messages)
            print(f"\nSmolAssistant: {answer}\n")
            memory.extend([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": answer}
            ])
            memory = memory[-history_limit:]
            save_json(MEMORY_PATH, memory)
        except urllib.error.URLError as exc:
            print("\nSmolAssistant: I couldn't reach Ollama.")
            print("Make sure Ollama is running, then try again.")
            print(f"Details: {exc}\n")
        except (KeyError, json.JSONDecodeError) as exc:
            print(f"\nSmolAssistant: Ollama returned an unexpected response: {exc}\n")
        except TimeoutError:
            print("\nSmolAssistant: That took too long. Try again.\n")


if __name__ == "__main__":
    main()
