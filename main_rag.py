import os
import asyncio
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

embeddings = OpenAIEmbeddings(
    base_url="https://openrouter.ai/api/v1",
    api_key=SecretStr(openai_api_key),
)

archives = [
    "documentos/GTB_standard_Nov23.pdf",
    "documentos/GTB_gold_Nov23.pdf",
    "documentos/GTB_platinum_Nov23.pdf"
]

documents = sum(
    [
        PyPDFLoader(archive).load() for archive in archives
    ],
    []
)

chunks_strategy = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
).split_documents(documents)

data = FAISS \
    .from_documents(chunks_strategy, embeddings) \
    .as_retriever(search_kwargs={"k": 2})

prompt_consulta_seguro = ChatPromptTemplate.from_messages(
    [
        (
            "system", "Responda exclusivamente usando o conteudo fornecido"
        ),
        (
            "human", "{query}\n\nConteudo: {context}"
        )
    ]
)

chain = prompt_consulta_seguro | model | StrOutputParser()

def response(query: str):
    chunks = data.invoke(query)
    context = "\n\n".join([chunk.page_content for chunk in chunks])
    return chain.invoke({"query": query, "context": context})

result = response("Como devo proceder caso tenha sido roubado caso eu tenha o cartao platinum?")
print(result)