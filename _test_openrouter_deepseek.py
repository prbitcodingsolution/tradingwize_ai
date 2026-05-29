"""Quick check: is OpenRouter's deepseek/deepseek-v4-flash:free model responding?

Run:
    python _test_openrouter_deepseek.py
"""
import os
import sys
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = "nvidia/nemotron-3-super-120b-a12b:free"

if not API_KEY:
    print("ERROR: OPENROUTER_API_KEY is not set in .env")
    sys.exit(1)

print(f"Base URL : {BASE_URL}")
print(f"Model    : {MODEL}")
print(f"API key  : {API_KEY[:12]}...{API_KEY[-4:]}")
print("-" * 60)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

try:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Reply briefly."},
            {"role": "user", "content": "Say 'Tarun' and nothing else."},
        ],
        max_tokens=50,
        temperature=0.0,
    )
except Exception as e:
    print(f"REQUEST FAILED: {type(e).__name__}: {e}")
    sys.exit(2)

# Dump the raw response for inspection 
try:
    raw = resp.model_dump()
except Exception:
    raw = None

print("Raw response (truncated):")
print(json.dumps(raw, indent=2, default=str)[:1500] if raw else resp)
print("-" * 60)

choice = resp.choices[0] if resp.choices else None
if choice is None:
    print("RESULT: No choices returned — model did NOT respond.")
    sys.exit(3)

content = (choice.message.content or "").strip()
if content:
    print(f"RESULT: Model responded.\nContent: {content!r}")
    sys.exit(0)
else:
    print("RESULT: Empty content — model returned a choice but no text.")
    sys.exit(4)
