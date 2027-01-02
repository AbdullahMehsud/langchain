from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

VIDEO_ID = "Pj70LdIwEpo"


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():
    # 1. Load
    fetched = YouTubeTranscriptApi().fetch(VIDEO_ID, languages=["en"])
    transcript = " ".join(snippet.text for snippet in fetched)

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # 3. Embed and store (in memory)
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    vector_store = Chroma.from_documents(chunks, embeddings)

    # 4. Retrieve
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # 5. Answer
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2, max_retries=5)
    prompt = PromptTemplate.from_template(
        "Answer ONLY from the context below. "
        "If it is not enough, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    for i, doc in enumerate(retriever.invoke("What is ChatGPT?"), 1):
        print(f"--- Chunk {i} ---\n{doc.page_content[:300]}")
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    chain = build_chain()

    while True:
        question = input("\nAsk a question (or 'exit'): ").strip()
        if question.lower() == "exit":
            break
        if question:
            print(chain.invoke(question))