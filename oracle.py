"""
ORACLE — Voice-only AI interface
No screen. No UI. Just intelligence.

Usage:
  uv run oracle.py

Press SPACE to speak. Release to process.
Press Q to quit.
"""

import os

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise ValueError("Set ANTHROPIC_API_KEY env var")
if not os.environ.get("BRAVE_API_KEY"):
    raise ValueError("Set BRAVE_API_KEY env var")
import sys
import asyncio
import tempfile
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import httpx
import anthropic
from faster_whisper import WhisperModel
from rich.console import Console
from rich.text import Text

console = Console()

# ─── CONFIG ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
BRAVE_API_KEY     = os.environ.get("BRAVE_API_KEY", "")
SAMPLE_RATE       = 16000
WHISPER_MODEL     = "base.en"  # fast, English-only
TTS_VOICE         = "en-US-GuyNeural"  # natural male voice

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── TOOLS ─────────────────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information. Use for news, prices, facts, people, events.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "fetch_url",
        "description": "Fetch and read the content of any URL. Use to get details from a specific page.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL to fetch"},
                "max_chars": {"type": "integer", "description": "Max characters to return", "default": 2000}
            },
            "required": ["url"]
        }
    },
    {
        "name": "get_weather",
        "description": "Get current weather and forecast for any location.",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name or location"}
            },
            "required": ["location"]
        }
    },
    {
        "name": "get_crypto_price",
        "description": "Get current cryptocurrency price and 24h change.",
        "input_schema": {
            "type": "object",
            "properties": {
                "coin": {"type": "string", "description": "Coin name or symbol (e.g. bitcoin, ethereum, BTC)"}
            },
            "required": ["coin"]
        }
    },
    {
        "name": "get_time",
        "description": "Get the current date and time.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "calculate",
        "description": "Evaluate a mathematical expression.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Python math expression, e.g. '2 ** 10' or '100 * 1.07 ** 5'"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "run_terminal",
        "description": "Run a safe shell command on the Mac and return output. Only use for benign info-gathering commands.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run"}
            },
            "required": ["command"]
        }
    }
]

SYSTEM_PROMPT = """You are Oracle — a voice-only AI assistant. You have no screen, no UI. You exist purely as a voice.

Your responses will be spoken aloud. Keep them:
- Conversational and natural (not like a list or document)
- Concise — 1-3 sentences max unless asked for detail
- Never use markdown, asterisks, bullet points, or formatting symbols
- Speak like a knowledgeable friend, not a search result

You have tools to fetch live information. Always use them for current data.
Current user: Hernan Lopez (Nan), based in Largo, Florida."""

# ─── TOOL EXECUTION ────────────────────────────────────────────────────────────
async def execute_tool(name: str, inputs: dict) -> str:
    try:
        if name == "web_search":
            async with httpx.AsyncClient() as http:
                r = await http.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    headers={"Accept": "application/json", "X-Subscription-Token": BRAVE_API_KEY},
                    params={"q": inputs["query"], "count": 5},
                    timeout=8
                )
                data = r.json()
                results = data.get("web", {}).get("results", [])
                if not results:
                    return "No results found."
                snippets = []
                for res in results[:3]:
                    snippets.append(f"{res.get('title','')}: {res.get('description','')}")
                return "\n".join(snippets)

        elif name == "fetch_url":
            async with httpx.AsyncClient() as http:
                r = await http.get(inputs["url"], timeout=8, follow_redirects=True,
                                   headers={"User-Agent": "Mozilla/5.0"})
                text = r.text[:inputs.get("max_chars", 2000)]
                # Strip HTML tags roughly
                import re
                text = re.sub(r'<[^>]+>', ' ', text)
                text = re.sub(r'\s+', ' ', text).strip()
                return text[:2000]

        elif name == "get_weather":
            async with httpx.AsyncClient() as http:
                r = await http.get(
                    f"https://wttr.in/{inputs['location']}?format=j1",
                    timeout=8
                )
                data = r.json()
                current = data["current_condition"][0]
                desc = current["weatherDesc"][0]["value"]
                temp_f = current["temp_F"]
                feels_f = current["FeelsLikeF"]
                humidity = current["humidity"]
                return f"{desc}, {temp_f}°F (feels like {feels_f}°F), humidity {humidity}%"

        elif name == "get_crypto_price":
            coin = inputs["coin"].lower().replace("btc", "bitcoin").replace("eth", "ethereum")
            async with httpx.AsyncClient() as http:
                r = await http.get(
                    "https://api.coingecko.com/api/v3/simple/price",
                    params={"ids": coin, "vs_currencies": "usd", "include_24hr_change": "true"},
                    timeout=8
                )
                data = r.json()
                if not data:
                    return f"Could not find price for {coin}"
                price_data = list(data.values())[0]
                price = price_data.get("usd", "?")
                change = price_data.get("usd_24h_change", 0)
                direction = "up" if change > 0 else "down"
                return f"${price:,.2f} USD, {direction} {abs(change):.1f}% in the last 24 hours"

        elif name == "get_time":
            now = datetime.now()
            return now.strftime("%A, %B %d %Y, %I:%M %p")

        elif name == "calculate":
            result = eval(inputs["expression"], {"__builtins__": {}}, {"abs": abs, "round": round, "min": min, "max": max, "pow": pow, "sum": sum})
            return str(result)

        elif name == "run_terminal":
            cmd = inputs["command"]
            # Safety: only allow read-only-ish commands
            blocked = ["rm ", "sudo", "mv ", "cp ", "curl ", "wget ", ">", ">>", "chmod", "chown"]
            if any(b in cmd for b in blocked):
                return "Command blocked for safety."
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
            return (result.stdout or result.stderr or "No output")[:500]

    except Exception as e:
        return f"Tool error: {e}"

# ─── AGENTIC BRAIN ─────────────────────────────────────────────────────────────
async def think(user_text: str) -> str:
    """Run Claude with tools, return final text response."""
    console.print(f"[dim]→ Thinking...[/dim]")
    messages = [{"role": "user", "content": user_text}]

    for _ in range(5):  # max 5 tool rounds
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages
        )

        if response.stop_reason == "end_turn":
            # Extract text
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "I'm not sure how to answer that."

        if response.stop_reason == "tool_use":
            # Process tool calls
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    console.print(f"[dim]  ⚙ {block.name}({json.dumps(block.input)[:60]})[/dim]")
                    result = await execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })
            messages.append({"role": "user", "content": tool_results})

    return "I ran out of thinking steps. Try again."

# ─── TTS ───────────────────────────────────────────────────────────────────────
async def speak(text: str):
    """Speak text using edge-tts."""
    console.print(f"[bold cyan]◉ Oracle:[/bold cyan] {text}")
    try:
        import edge_tts
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        tts = edge_tts.Communicate(text, TTS_VOICE)
        await tts.save(tmp)
        subprocess.run(["afplay", tmp], check=True)
        Path(tmp).unlink(missing_ok=True)
    except Exception as e:
        # Fallback to macOS say
        console.print(f"[dim](edge-tts failed: {e}, using say)[/dim]")
        subprocess.run(["say", "-v", "Samantha", text])

# ─── STT ───────────────────────────────────────────────────────────────────────
def record_until_silence(max_seconds=15) -> np.ndarray:
    """Record audio until silence or max duration."""
    console.print("[dim]  🎙 Listening...[/dim]")
    chunks = []
    silence_threshold = 0.01
    silence_frames = 0
    max_silence = int(SAMPLE_RATE * 1.5 / 512)  # 1.5s silence = stop

    def callback(indata, frames, time, status):
        nonlocal silence_frames
        chunks.append(indata.copy())
        rms = np.sqrt(np.mean(indata**2))
        if rms < silence_threshold:
            silence_frames += 1
        else:
            silence_frames = 0

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                        blocksize=512, callback=callback):
        total = int(SAMPLE_RATE * max_seconds / 512)
        for i in range(total):
            sd.sleep(32)
            if silence_frames > max_silence and i > 15:
                break

    return np.concatenate(chunks, axis=0).flatten()

def transcribe(audio: np.ndarray, model: WhisperModel) -> str:
    segments, _ = model.transcribe(audio, language="en", vad_filter=True)
    return " ".join(s.text for s in segments).strip()

# ─── MAIN LOOP ─────────────────────────────────────────────────────────────────
async def main():
    console.print("\n[bold white]◈ ORACLE[/bold white] [dim]— voice interface — loading...[/dim]\n")

    # Load Whisper
    console.print("[dim]Loading speech model...[/dim]")
    whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    console.print("[dim]Ready.[/dim]\n")

    await speak("Oracle is ready. What do you want to know?")

    console.print("[dim]Press ENTER to speak, Q to quit.[/dim]\n")

    while True:
        try:
            line = await asyncio.get_event_loop().run_in_executor(None, input, "")
            if line.strip().lower() in ("q", "quit", "exit"):
                await speak("Goodbye.")
                break

            if line.strip():
                # Text input mode
                user_text = line.strip()
            else:
                # Voice input mode
                audio = await asyncio.get_event_loop().run_in_executor(None, record_until_silence)
                user_text = transcribe(audio, whisper)
                if not user_text:
                    console.print("[dim]  (nothing heard)[/dim]")
                    continue
                console.print(f"[bold white]◈ You:[/bold white] {user_text}")

            response = await think(user_text)
            await speak(response)

        except KeyboardInterrupt:
            await speak("Goodbye.")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

if __name__ == "__main__":
    asyncio.run(main())
