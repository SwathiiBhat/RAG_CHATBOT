import requests

r = requests.get("https://api.groq.ai")
print(r.status_code)
