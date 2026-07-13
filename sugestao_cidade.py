import os

from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from pydantic import SecretStr

load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

prompt_cidade = PromptTemplate(
    template="""
    Faça a sugestao de uma cidade de acordo com o meu interesse, {interest}
    """,
    input_variables=["interest"],
)

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=SecretStr(openai_api_key),
)

chain = prompt_cidade | model | StrOutputParser()

response = chain.invoke({"interest": "Psicinas e parques aquáticos"})

print(response)