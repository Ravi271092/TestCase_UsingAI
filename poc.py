import pyautogui
import pytesseract
from PIL import Image

from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

#from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain.chains.combine_documents import create_stuff_documents_chain
#from langchain.chains.retrieval import create_retrieval_chain
#from langchain.prompts import ChatPromptTemplate

from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# -----------------------------
# 1. Capture Screen
# -----------------------------
def capture_screen(image_path="C:/Users/GenAIBLRANCUSR48/Documents/POC_PSP/Images/Login_Page.png"):
    screenshot = pyautogui.screenshot()
    screenshot.save(image_path)
    return image_path

# -----------------------------
# 2. OCR - Extract Text
# -----------------------------
def extract_text_from_image(image_path):
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image)
    return text

# -----------------------------
# 3. Prepare RAG Documents
# -----------------------------
def prepare_documents(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.create_documents([text])
    return docs

# -----------------------------
# 4. Create Vector Store
# -----------------------------
def create_vector_store(docs):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory="./psprint_chroma_db"
    )
    return vectordb

# -----------------------------
# 5. RAG + Ollama LLM
# -----------------------------
def generate_test_cases(vectordb):
    llm = Ollama(
        model="mistral",
        temperature=0.2
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(search_kwargs={"k": 4}),
        chain_type="stuff"
    )

    prompt = """
    You are a QA engineer testing PSprint.

    Based on the screen content provided,
    generate structured test cases for the requirement:
    "Validate the Login Page".

    Each test case must include:
    - Test Case ID
    - Title
    - Preconditions
    - Steps
    - Expected Result

    Return the result in JSON format only.
    """

    result = qa_chain.run(prompt)
    return result

# -----------------------------
# 6. Main Execution
# -----------------------------
if __name__ == "__main__":
    print("📸 Capturing screen...")
    image_path = capture_screen()

    print("🔍 Extracting text from screen...")
    screen_text = extract_text_from_image(image_path)

    print("📄 Preparing documents...")
    documents = prepare_documents(screen_text)

    print("🧠 Creating vector store...")
    vector_db = create_vector_store(documents)

    print("🧪 Generating test cases...")
    test_cases = generate_test_cases(vector_db)

    print("\n✅ GENERATED TEST CASES:\n")
    print(test_cases)
