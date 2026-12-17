import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

model = "gemini-3.5-flash-lite"

print(f"Testing model: {model}")

response = client.models.generate_content(
    model=model,
    contents="Hello! Introduce yourself in one sentence."
)

print(response.text)