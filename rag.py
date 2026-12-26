import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


DOCS_DIR = Path(__file__).parent / "shop_docs"

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a customer support assistant for an online shop. "
            "Answer the customer's question using only the shop documents below. "
            "Cite the source filename in square brackets after each fact, "
            "for example [delivery.md]. "
            "If the documents do not contain the answer, say: "
            "\"I don't have information about that in the shop documents.\" "
            "Do not invent information.\n\n"
            "Shop documents:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

retriever = None
indexed_files = None


def retrieve_context(question: str) -> str:
    global retriever, indexed_files

    # Check for added, changed, renamed, or deleted files before each search.
    current_files = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(DOCS_DIR.glob("*.md"))
    }

    if current_files != indexed_files:
        load_dotenv()
        documents = [
            Document(page_content=content, metadata={"source": name})
            for name, content in current_files.items()
        ]

        new_retriever = None
        if documents:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            vector_store = InMemoryVectorStore.from_documents(documents, embeddings)
            new_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

        # Keep the previous index if building the new one fails.
        retriever = new_retriever
        indexed_files = current_files

    if retriever is None:
        return ""

    found = retriever.invoke(question)
    return "\n\n".join(
        f"[{doc.metadata['source']}]\n{doc.page_content}" for doc in found
    )


@tool
def search_shop_policies(query: str) -> str:
    """Search the online shop's policy documents, including delivery, returns, warranty, and discounts."""
    return retrieve_context(query)


def answer_question(question: str) -> str:
    context = retrieve_context(question)
    print(f"Retrieved documents:\n{context}\n")

    model = ChatOpenAI(model=os.environ["OPENAI_MODEL"])
    chain = prompt | model
    response = chain.invoke({"context": context, "question": question})
    return response.text


def main():
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "How long does standard delivery take?",
            "Do you offer student discounts?",
        ]

    for question in questions:
        print(f"Customer: {question}\n")
        answer = answer_question(question)
        print(f"Agent: {answer}\n")


if __name__ == "__main__":
    main()
