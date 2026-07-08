from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=openai_api_key,
)
days = 5
childrens = 2
activity = "aventura ao ar livre"

prompt = f"Crie um roteiro de viagem de {days} dias para uma familia com {childrens} crianças, que gosta de {activity}"

response = client.chat.completions.create(
  model="openrouter/free",
  messages=[
        {
            "role": "system",
            "content": "Você é um assistente de roteiro de viagens"
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
)

# Extract the assistant message with reasoning_details
response = response.choices[0].message

print(response.content)
