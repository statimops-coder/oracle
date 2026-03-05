# Oracle

Voice-only AI interface. No screen. No UI. Just intelligence.

## Run

```bash
uv run oracle.py
```

## Usage

- Press **ENTER** → speak → Oracle listens and responds by voice
- Type text and press **ENTER** → Oracle answers by voice
- Type **q** → quit

## Tools Oracle has

- Web search (Brave)
- Fetch any URL
- Weather (any city)
- Crypto prices (Bitcoin, Ethereum, etc.)
- Time / date
- Calculator
- Terminal (read-only commands)

## First run on a new Mac

```bash
# Install uv if not installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone / copy this folder, then:
cd oracle
uv sync
uv run oracle.py
```

## Notes

- Whisper runs locally — first run downloads ~150MB model
- macOS will ask for microphone permission on first use — allow it
- Voice: Microsoft Edge neural TTS (no API key needed)
