import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")
days = 5
childrens = 2
activity = "Psicinas e parques aquáticos"

prompt_model = PromptTemplate.from_template(
    """
    Crie um roteiro de viagem para um periodo de {days} dias
    para uma familia com {childrens} crianças,
    que gosta de {activity}
    """
)
prompt = f"Crie um roteiro de viagem para um periodo de {days} dias para uma familia com {childrens} crianças, que gosta de {activity}"

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=openai_api_key,
)

response = model.invoke(prompt)
print(response.content)
