import os
from dotenv import load_dotenv
from pinecone import Pinecone

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains import RetrievalQA


load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "ai-agent"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def create_vectorstore():
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing. Add it to your .env file.")

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )

    vectorstore = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        text_key="context"
    )

    return vectorstore


def similarity_search(vectorstore, query, k=2):
    results = vectorstore.similarity_search(query, k=k)

    print("\nSimilarity Search Results:")
    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print(f"Title: {doc.metadata.get('title')}")
        print(f"Context: {doc.page_content[:500]}...")


def ask_question(vectorstore, query):
    llm = ChatOllama(
        model="llama2",
        temperature=0.0
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 3}
        ),
        return_source_documents=True
    )

    result = qa.invoke({"query": query})

    print("\nQuestion:")
    print(query)

    print("\nAnswer:")
    print(result["result"])

    print("\nSources:")
    for i, doc in enumerate(result["source_documents"], start=1):
        print(f"\nSource {i}")
        print(f"Title: {doc.metadata.get('title')}")
        print(f"Context: {doc.page_content[:300]}...")


# def main():
#     vectorstore = create_vectorstore()
#
#     search_query = "destruction of US fifth fleet"
#     similarity_search(vectorstore, search_query, k=2)
#
#     question = "Which year was the University of Notre Dame established?"
#     ask_question(vectorstore, question)

def main():
    vectorstore = create_vectorstore()

    while True:
        print("\nChoose an option:")
        print("1. Similarity search")
        print("2. Ask a question using RAG")
        print("3. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            query = input("\nEnter your search query: ")

            if query.strip() == "":
                print("Search query cannot be empty.")
                continue

            similarity_search(vectorstore, query, k=2)

        elif choice == "2":
            question = input("\nEnter your question: ")

            if question.strip() == "":
                print("Question cannot be empty.")
                continue

            ask_question(vectorstore, question)

        elif choice == "3":
            print("Exiting program.")
            break

        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()