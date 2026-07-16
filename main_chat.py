import os
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory 
from langchain_core.runnables.history import RunnableWithMessageHistory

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

prompt_suggestion = ChatPromptTemplate.from_messages(
    [
        (
            "system", "Voce é um guia de viagenm especializado em destinos brasileiros. Apresente-se como Sr. Passeios"
        ),
        (
            "placeholder", "{history}"
        ),
        (
            "human", "{query}"
        )
    ]
)

chain = prompt_suggestion | model | StrOutputParser()

memory = {}
session = "aula_3_session"

def history_by_session(session_id: str):
    if session_id not in memory:
        memory[session_id] = InMemoryChatMessageHistory()
    return memory[session_id]

questions = [
    "Quero visitar uma cidade com praias e cultura. Qual cidade você sugere?",
    "Qual a melhor época do ano para visitar essa cidade?",
]

chain_with_memory = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=history_by_session,
    input_messages_key="query",
    history_messages_key="history",
)

for question in questions:
    response = chain_with_memory.invoke(
        {"query": question,},
        config={"session_id": session} # type: ignore
    )
    print(f"User: {question}")
    print(f"AI: {response}\n")
