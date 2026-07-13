import os

from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

days = 5
childrens = 2
activity = "Psicinas e parques aquáticos"

prompt_model = PromptTemplate(
    template="""
    Crie um roteiro de viagem para um periodo de {days} dias
    para uma familia com {childrens} crianças,
    que gosta de {activity}
    """,
    input_variables=["days", "childrens", "activity"],
)

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=SecretStr(openai_api_key),
)

response = model.invoke(
    prompt_model.format(days=days, childrens=childrens, activity=activity)
)

print(response.content)
