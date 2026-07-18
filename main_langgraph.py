import os
import asyncio
from dotenv import load_dotenv
from typing import Any, Literal, TypedDict, cast

from pydantic import SecretStr

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig


load_dotenv()  # Load environment variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",  # Use the appropriate model name
    temperature=0.5,
    api_key=SecretStr(openai_api_key),
)

prompt_advisor_beach = ChatPromptTemplate.from_messages(
    [
        (
            "system", "Voce é um consultor de viagens especializado em destinos de praia. Apresente-se como Sr. Praias"
        ),
        (
            "human", "{query}"
        )
    ]
)

prompt_advisor_mountain = ChatPromptTemplate.from_messages(
    [
        (
            "system", "Voce é um consultor de viagens especializado em destinos de montanhas para escalada. Apresente-se como Sr. Montanhas"
        ),
        (
            "human", "{query}"
        )
    ]
)

class Router(TypedDict):
    destiny: Literal['beach', 'mountain']

prompt_router = ChatPromptTemplate.from_messages(
    [
        (
            "system", "Responda apenas com 'beach' ou 'mountain'"
        ),
        (
            "human", "{query}"
        )
    ]
)
chain_router = prompt_router | model.with_structured_output(Router)

chain_beach = prompt_advisor_beach | model | StrOutputParser()
chain_mountain = prompt_advisor_mountain | model | StrOutputParser()

# def response(query: str):
#     route = chain_router.invoke({"query": query})["destiny"]
#     content = route
#     print(f"Route: {content}")  # Debugging line to check the route
#     if content == 'beach':
#         beach = chain_beach.invoke({"query": query})
#         print(f"Beach Response: {beach}")
#     elif content == 'mountain':
#         mountain = chain_mountain.invoke({"query": query})
#         print(f"Mountain Response: {mountain}")
#     else:
#         print("Unknown route. Please check the input.")


# response("Quero surfar em um lugar quente.")

class GraphState(TypedDict):
    query: str
    destiny: Router
    response: str


async def router_node(state: GraphState, config: RunnableConfig):
    return {
        "destiny": (await chain_router.ainvoke( { "query": state["query"] }, config ))
    }

async def beach_node(state: GraphState, config: RunnableConfig):
    return {
        "response": (await chain_beach.ainvoke( { "query": state["query"] }, config ))
    }

async def mountain_node(state: GraphState, config: RunnableConfig):
    return {
        "response": (await chain_mountain.ainvoke( { "query": state["query"] }, config ))
    }

def node_choice(state: GraphState) -> Literal["beach", "mountain"]:
    return "beach" if state["destiny"]["destiny"] == "beach" else "mountain"

graph = StateGraph(GraphState)
graph.add_node("router", router_node)
graph.add_node("beach", beach_node)
graph.add_node("mountain", mountain_node)

graph.add_edge(
    START, "router"
)
graph.add_conditional_edges(
    "router",
    node_choice
)

graph.add_edge(
    "beach", END
)
graph.add_edge(
    "mountain", END
)

app = graph.compile()

async def main():
    response = await app.ainvoke({"query": "gosto de acampar em lugares frios com aventura e escalada."})
    print(response)


asyncio.run(main())