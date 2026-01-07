import os
import json
import pdfplumber
import pandas as pd
from docx import Document
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "C:/Users/Pravin Mishra/LLM-temp/policy_chatbot/chroma_for_policychatbot"
COLLECTION_NAME = "hr_policies"
UPLOADS_DIR = "C:/Users/Pravin Mishra/LLM-temp/policy_chatbot/uploads"
DOCS_REGISTRY = "C:/Users/Pravin Mishra/LLM-temp/policy_chatbot/documents_registry.json"

os.makedirs(UPLOADS_DIR, exist_ok=True)

def detect_section(text):
    """Detect the section category of the text"""
    SECTION_KEYWORDS = [
        "Annual Leave",
        "Sick Leave",
        "Work From Home",
        "Code of Conduct",
        "Internship Policy",
        "Termination",
        "Notice Period",
        "Holiday",
        "Benefits",
        "Compensation"
    ]
    for keyword in SECTION_KEYWORDS:
        if keyword.lower() in text.lower():
            return keyword
    return "General"

def load_documents_registry() -> Dict:
    if os.path.exists(DOCS_REGISTRY):
        try:
            with open(DOCS_REGISTRY, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading registry: {e}")
            return {"documents": []}
    return {"documents": []}

def save_documents_registry(registry: Dict):
    try:
        with open(DOCS_REGISTRY, 'w', encoding='utf-8') as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving registry: {e}")

def get_active_document_names() -> List[str]:
    registry = load_documents_registry()
    return [doc["name"] for doc in registry["documents"] if doc.get("active", True)]

def add_document_to_registry(filename: str, file_path: str, active: bool = True):
    registry = load_documents_registry()
    
    for doc in registry["documents"]:
        if doc["name"] == filename:
            doc["active"] = active
            doc["file_path"] = file_path
            save_documents_registry(registry)
            return
    
    registry["documents"].append({
        "name": filename,
        "file_path": file_path,
        "active": active
    })
    save_documents_registry(registry)

def remove_document_from_registry(filename: str):
    registry = load_documents_registry()
    registry["documents"] = [doc for doc in registry["documents"] if doc["name"] != filename]
    save_documents_registry(registry)

def toggle_document_status(filename: str, active: bool):
    registry = load_documents_registry()
    for doc in registry["documents"]:
        if doc["name"] == filename:
            doc["active"] = active
            break
    save_documents_registry(registry)

def load_pdf(file_path: str, filename: str) -> List[Dict]:
    docs = []
    with pdfplumber.open(file_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                docs.append({
                    "text": text,
                    "metadata": {
                        "source": filename,
                        "page": page_number
                    }
                })
    return docs

def load_docx(file_path: str, filename: str) -> List[Dict]:
    docs = []
    doc = Document(file_path)
    full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    
    if full_text.strip():
        docs.append({
            "text": full_text,
            "metadata": {
                "source": filename,
                "page": None
            }
        })
    return docs

def load_txt(file_path: str, filename: str) -> List[Dict]:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    
    if text.strip():
        return [{
            "text": text,
            "metadata": {
                "source": filename,
                "page": None
            }
        }]
    return []

def load_excel(file_path: str, filename: str) -> List[Dict]:
    docs = []
    xls = pd.ExcelFile(file_path)
    
    for sheet_name in xls.sheet_names:
        df = xls.parse(sheet_name)
        text = df.astype(str).fillna("").to_string(index=False)
        
        if text.strip():
            docs.append({
                "text": text,
                "metadata": {
                    "source": filename,
                    "sheet": sheet_name
                }
            })
    return docs

def ingest_single_pdf(uploaded_file, filename: str) -> bool:
    try:
        file_path = os.path.join(UPLOADS_DIR, filename)
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        file_ext = filename.lower().split('.')[-1]
        
        if file_ext == 'pdf':
            documents = load_pdf(file_path, filename)
        elif file_ext in ['doc', 'docx']:
            documents = load_docx(file_path, filename)
        elif file_ext == 'txt':
            documents = load_txt(file_path, filename)
        elif file_ext in ['xls', 'xlsx']:
            documents = load_excel(file_path, filename)
        else:
            print(f"Unsupported file type: {file_ext}")
            return False
        
        if not documents:
            print(f"No content found in {filename}")
            return False
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        
        texts = []
        metadatas = []
        
        for doc in documents:
            chunks = splitter.split_text(doc["text"])
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({
                    **doc["metadata"],
                    "section": detect_section(chunk)
                })

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectordb = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        
        vectordb.add_texts(texts=texts, metadatas=metadatas)
        
        add_document_to_registry(filename, file_path, active=True)
        
        print(f"Successfully ingested {filename}")
        return True
        
    except Exception as e:
        print(f"Error ingesting {filename}: {e}")
        return False

def remove_document_from_vectordb(filename: str) -> bool:
 
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        vectordb = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        
        results = vectordb.get(where={"source": filename})
        
        if results and results['ids']:
            vectordb.delete(ids=results['ids'])
            print(f"Removed {len(results['ids'])} chunks from {filename}")
        
        remove_document_from_registry(filename)

        registry = load_documents_registry()
        for doc in registry["documents"]:
            if doc["name"] == filename and os.path.exists(doc["file_path"]):
                os.remove(doc["file_path"])
                break
        
        return True
        
    except Exception as e:
        print(f"Error removing {filename}: {e}")
        return False
