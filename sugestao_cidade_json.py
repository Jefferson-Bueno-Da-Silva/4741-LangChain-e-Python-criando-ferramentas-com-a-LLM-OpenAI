import os

from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from pydantic import Field, BaseModel
from pydantic import SecretStr
from langchain.globals import set_debug

set_debug(True)  # Enable debug mode for LangChain
load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")


class CitySuggestion(BaseModel):
    city: str = Field(..., description="Nome da cidade sugerida")
    reason: str = Field(..., description="Razão para a sugestão da cidade")

parser = JsonOutputParser(pydantic_object=CitySuggestion)

prompt_cidade = PromptTemplate(
    template="""
    Faça a sugestao de uma cidade de acordo com o meu interesse, {interest}.
    {response_format_instructions}
    """,
    input_variables=["interest"],
    partial_variables={"response_format_instructions": parser.get_format_instructions()}
)

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=SecretStr(openai_api_key),
)

chain = prompt_cidade | model | parser

response = chain.invoke({"interest": "praias"})

print(response)
