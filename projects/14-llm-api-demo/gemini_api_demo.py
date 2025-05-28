import requests

# NOTE: Insert your Gemini API key below
API_KEY = "YOUR_GEMINI_API_KEY"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"

headers = {
    "Content-Type": "application/json",
}

def ask_gemini(prompt):
    data = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    response = requests.post(
        f"{ENDPOINT}?key={API_KEY}", json=data, headers=headers
    )
    if response.ok:
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return f"Error: {response.text}"

if __name__ == "__main__":
    prompt = "Explain the difference between supervised and unsupervised learning in simple terms."
    print(ask_gemini(prompt))
