import pyautogui
import easyocr
from PIL import Image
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
image_path="C:/Users/GenAIBLRANCUSR48/Documents/POC_PSP/Images/Login_Page.png"
# -----------------------------
# 2. EasyOCR Text Extraction
# -----------------------------
def extract_text_easyocr(image_path):
    reader = easyocr.Reader(['en'], gpu=False)  # gpu=True if CUDA available
    results = reader.readtext(image_path)
    # Concatenate all detected text
    text = " ".join([res[1] for res in results])
    print(" easy ocr output --------")
    print(text)
    return text
print(extract_text_easyocr(image_path))



# -----------------------------
# 3. Chunk Text for RAG
# -----------------------------
def prepare_documents(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.create_documents([text])
    return docs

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
    llm = Ollama(model="mistral", temperature=0.2)

    # Retrieve top 4 most similar chunks
    retrieved_docs = vectordb.similarity_search(
        query="Validate Username & Password",
        k=4
    )
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
You are a QA engineer testing PSprint.

Based on the screen content below:
{context}

Requirement:
To validate login page by entering wrong username and password".

Generate test cases in JSON format including:
- Test Case ID
- Title
- Preconditions
- Steps
- Expected Result
Return JSON only.
"""
    

    return llm.invoke(prompt)

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    print("Capturing screen...")
    img_path = capture_screen()

    print("Extracting text with EasyOCR...")
    text = extract_text_easyocr(img_path)

    print("Chunking text...")
    docs = prepare_documents(text)

    print("Creating vector store...")
    vectordb = create_vector_store(docs)

    print("Generating test cases with Ollama...")
    test_cases = generate_test_cases(vectordb)

    print("\nGENERATED TEST CASES:\n")
    print(test_cases)

    
