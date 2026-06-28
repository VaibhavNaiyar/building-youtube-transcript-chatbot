
import os
from dotenv import load_dotenv

#  Load API key from .env 
load_dotenv()

# Sanity check
if not os.getenv("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY not found. Add it to your .env file.")

#  STEP 1: Load the YouTube Transcript 
from youtube_transcript_api import YouTubeTranscriptApi

VIDEO_ID = "b-m2DntVdQU"   # Change this to any YouTube video ID

print(f"[1/5] Fetching transcript for video: {VIDEO_ID} ...")
# v1.x new API: instantiate the class, then call fetch()
ytt = YouTubeTranscriptApi()
transcript = ytt.fetch(VIDEO_ID, languages=["en"])

# Merge all subtitle chunks into one big string
full_transcript = " ".join([chunk.text for chunk in transcript])

print(f"      Transcript length: {len(full_transcript)} characters")
print(f"      Preview: {full_transcript[:200]}\n")

#  STEP 2: Split into smaller chunks 
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("[2/5] Splitting transcript into chunks ...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_text(full_transcript)

print(f"      Total chunks: {len(chunks)}\n")

#  STEP 3: Embed chunks & store in FAISS 
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

print("[3/5] Creating embeddings and building FAISS vector store ...")
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(chunks, embeddings)

print("      Vector store ready.\n")

#  STEP 4: Retriever + Prompt Template 
from langchain_core.prompts import PromptTemplate

print("[4/5] Setting up retriever and prompt ...")

# Fetch the top 4 most relevant chunks for each question
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

template = """You are a helpful assistant. Answer ONLY from the provided transcript context.
If the context does not contain enough information, say "I don't know based on this video."

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

#  STEP 5: Build the RAG chain (LCEL) 
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

print("[5/5] Building the RAG chain ...\n")


def format_docs(docs):
    """Merge retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


llm = ChatOpenAI(model="gpt-3.5-turbo")

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

#  Interactive Chat Loop 
print("=" * 60)
print("  YouTube Chatbot is ready! Ask anything about the video.")
print("  Type 'exit' or 'quit' to stop.")
print("=" * 60)

while True:
    question = input("\nYou: ").strip()

    if not question:
        continue

    if question.lower() in ("exit", "quit"):
        print("Goodbye!")
        break

    print("Bot: ", end="", flush=True)
    response = rag_chain.invoke(question)
    print(response)
