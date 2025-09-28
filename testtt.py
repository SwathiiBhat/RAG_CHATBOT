import requests, os

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.ai/v1"

headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

try:
    r = requests.get(GROQ_API_URL, headers=headers, timeout=10)
    print("Connected:", r.status_code)
except Exception as e:
    print("Connection failed:", e)
