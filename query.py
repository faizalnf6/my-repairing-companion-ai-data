"""
query.py — Query the dialog KB built from current-directory .docx files.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

PERSIST_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_chain(llm=None):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )


def ask(chain, question: str):
    result = chain.invoke({"query": question})
    print("\n❓ Question:", question)
    print("\n💬 Answer:", result["result"])
    print("\n📚 Sources:")
    for doc in result["source_documents"]:
        md = doc.metadata
        print(f"  • {md.get('source')} [chunk {md.get('chunk_id')}]: {doc.page_content[:120]}...")
    return result


if __name__ == "__main__":
    chain = build_chain()
    import sys

    if len(sys.argv) > 1:
        ask(chain, " ".join(sys.argv[1:]))
    else:
        print("💡 Interactive mode. Type 'exit' to quit.\n")
        while True:
            q = input("👉 ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                ask(chain, q)
