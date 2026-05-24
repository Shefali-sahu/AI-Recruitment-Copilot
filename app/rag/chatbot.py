from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

from app.rag.vector_store import load_vector_store

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

def ask_question(query: str):

    vectorstore = load_vector_store()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    response = qa_chain.invoke({
        "query": query
    })

    return response["result"]