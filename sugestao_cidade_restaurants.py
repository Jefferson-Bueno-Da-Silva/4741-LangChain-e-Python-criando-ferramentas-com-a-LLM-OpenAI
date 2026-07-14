import os

from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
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

class RestaurantSuggestion(BaseModel):
    city: str = Field(..., description="A cidade recomendada para visitar")
    restaurants: str = Field(..., description="Restaurantes sugeridos na cidade")


parser_cities = JsonOutputParser(pydantic_object=CitySuggestion)
parser_restaurants = JsonOutputParser(pydantic_object=RestaurantSuggestion)

prompt_cities = PromptTemplate(
    template="""
    Faça a sugestao de uma cidade de acordo com o meu interesse:{interest}.
    {response_format_instructions}
    """,
    input_variables=["interest"],
    partial_variables={"response_format_instructions": parser_cities.get_format_instructions()},
)

prompt_restaurants = PromptTemplate(
    template="""
    Faça a sugestao de restaurantes populares na cidade: {city}.
    {response_format_instructions}
    """,
    partial_variables={"response_format_instructions": parser_restaurants.get_format_instructions()},
) # type: ignore

prompt_culture = PromptTemplate(
    template="""
    Faça a sugestao de pontos culturais na cidade: {city}.
    """,
) # type: ignore

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=SecretStr(openai_api_key),
)

chain_1 = prompt_cities | model | parser_cities
chain_2 = prompt_restaurants | model | parser_restaurants
chain_3 = prompt_culture | model | StrOutputParser()

chain = (chain_1 | chain_2 | chain_3)

response = chain.invoke({"interest": "praias"})

print(response)
