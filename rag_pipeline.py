import requests
import re
import json
import os
import numpy as np
from typing import Optional, Tuple, List, Dict
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from safety import validate_answer
from document_manager import get_active_document_names
from llama_cpp import Llama
import config  

CHROMA_DIR = config.CHROMA_DIR
COLLECTION_NAME = config.COLLECTION_NAME
MODEL_PATH = config.MODEL_PATH
CACHE_FILE = config.CACHE_FILE
SIMILARITY_THRESHOLD = config.SIMILARITY_THRESHOLD
TOP_K = config.TOP_K
_retriever = None
_embeddings = None
_qa_cache = None
_llama_model = None

def is_valid_query(query: str) -> tuple[bool, str]:
   
    query = query.strip().lower()

    if len(query) < 3:
        return False, "Please enter a more detailed question (at least 3 characters)."
    
    common_acronyms = [
        'wfh', 'hr', 'ceo', 'cto', 'cfo'
        
    ]
    
    words = query.split()
    if all(word in common_acronyms for word in words):
        return True, ""
    
    if not re.search(r'[aeiou]', query):
        if not any(word in common_acronyms for word in words):
            return False, "Please enter a valid question with actual words."
        
    if len(words) == 1 and len(query) > 15:
        return False, "Please enter a proper question with meaningful words."
    
    
    if re.search(r'(.)\1{4,}', query): 
        return False, "Please enter a meaningful question instead of repeated characters."
    
    gibberish_patterns = [
        r'asdf',
        r'qwert',
        r'zxcv',
        r'hjkl',
        r'jklm'
    ]
    
    pattern_count = sum(1 for pattern in gibberish_patterns if re.search(pattern, query))
    if pattern_count >= 2:
        return False, "Please enter a proper question about HR policies."
    
    if len(words) < 2:
        common_hr_terms = ['leave', 'holiday', 'vacation', 'policy', 'salary', 'benefits', 
                          'insurance', 'resignation', 'notice', 'probation', 'overtime',
                          'attendance', 'remote', 'work', 'hours', 'dress', 'code'] + common_acronyms
        if query not in common_hr_terms:
            return False, "Please ask a complete question (e.g., 'What is the leave policy?')."
    
    consonants = len(re.findall(r'[bcdfghjklmnpqrstvwxyz]', query))
    vowels = len(re.findall(r'[aeiou]', query))
    
    if vowels > 0 and consonants / vowels > 5:
        if not any(word in common_acronyms for word in words):
            return False, "Please enter a valid question with proper words."
    
    if not re.search(r'[a-z]', query):
        return False, "Please enter a question with words."
    
    return True, ""

def load_embeddings():
    """Load and cache the embeddings model"""
    global _embeddings
    if _embeddings is not None:
        return _embeddings
    _embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return _embeddings

def load_qa_cache():
    global _qa_cache
    if _qa_cache is not None:
        return _qa_cache
    
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                _qa_cache = json.load(f)
        except Exception as e:
            print(f"Error loading cache: {e}")
            _qa_cache = {"questions": [], "answers": [], "embeddings": [], "sources": [], "confidences": []}
    else:
        _qa_cache = {"questions": [], "answers": [], "embeddings": [], "sources": [], "confidences": []}
    
    return _qa_cache

def save_qa_cache():
    global _qa_cache
    if _qa_cache is None:
        return
    
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(_qa_cache, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving cache: {e}")

def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_similar_question(question: str) -> Optional[Tuple[str, float, List[Dict], float]]:
    cache = load_qa_cache()
    
    if not cache["questions"]:
        return None
    
    embeddings_model = load_embeddings()
    question_embedding = embeddings_model.embed_query(question.lower().strip())
    
    max_similarity = 0.0
    best_match_idx = -1
    
    for idx, cached_embedding in enumerate(cache["embeddings"]):
        similarity = cosine_similarity(question_embedding, cached_embedding)
        if similarity > max_similarity:
            max_similarity = similarity
            best_match_idx = idx
    
    if max_similarity >= SIMILARITY_THRESHOLD and best_match_idx >= 0:
        return (
            cache["answers"][best_match_idx],
            cache["confidences"][best_match_idx],
            cache["sources"][best_match_idx],
            max_similarity
        )
    
    return None

def cache_qa(question: str, answer: str, confidence: float, sources: List[Dict]):

    if "could not find" in answer.lower() or "please enter" in answer.lower():
        return

    if confidence < 0.3:
        return
    
    cache = load_qa_cache()
    embeddings_model = load_embeddings()
    
    question_normalized = question.lower().strip()
    question_embedding = embeddings_model.embed_query(question_normalized)
    
    for idx, cached_q in enumerate(cache["questions"]):
        if cached_q.lower().strip() == question_normalized:
            cache["answers"][idx] = answer
            cache["confidences"][idx] = confidence
            cache["sources"][idx] = sources
            cache["embeddings"][idx] = question_embedding
            save_qa_cache()
            return
    
    cache["questions"].append(question)
    cache["answers"].append(answer)
    cache["confidences"].append(confidence)
    cache["sources"].append(sources)
    cache["embeddings"].append(question_embedding)
    
    save_qa_cache()

def load_retriever():

    global _retriever
    if _retriever is not None:
        return _retriever
    embeddings = load_embeddings()
    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    _retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})
    return _retriever


def load_llama_model():
    global _llama_model
    if _llama_model is not None:
        return _llama_model
    
    print(f"Loading model from {MODEL_PATH}...")
    print(f"GPU Layers: {config.N_GPU_LAYERS} (0 = CPU only, >0 = GPU enabled)")
    
    _llama_model = Llama(
        model_path=MODEL_PATH,
        n_ctx=config.N_CTX,
        n_threads=config.N_THREADS,
        n_gpu_layers=config.N_GPU_LAYERS, 
        verbose=False
    )
    print("Model loaded successfully!")
    return _llama_model


def generate_answer(context: str, question: str) -> str:
    
    is_list_question = any(word in question.lower() for word in ["list", "all", "what are the", "show me all", "tell me all", "how many"])
    
    max_tokens = config.MAX_TOKENS_LONG if is_list_question else config.MAX_TOKENS_SHORT

    prompt = f"""<|system|>You are a helpful HR assistant. Answer questions based only on the provided context. Be direct and concise.<|end|>
<|user|>Context: {context}

Question: {question}<|end|>
<|assistant|>"""

    try:
        llm = load_llama_model()
        
        output = llm(
            prompt,
            max_tokens=max_tokens,
            temperature=config.TEMPERATURE,  
            top_k=10,
            top_p=0.9,
            repeat_penalty=1.2,
            stop=["<|end|>", "<|user|>", "Question:"],  
            echo=False
        )
        
        answer = output['choices'][0]['text'].strip()
        return answer
        
    except Exception as e:
        print(f"Error generating answer with llama.cpp: {e}")
        return ""


def answer_question(question: str):
    
    is_valid, error_msg = is_valid_query(question)
    if not is_valid:
        return (
            error_msg,
            0.0,
            []
        )
    
    cached_result = find_similar_question(question)
    if cached_result is not None:
        answer, confidence, sources, similarity = cached_result
        print(f"✓ Cache hit! Similarity: {similarity:.2f}")
        return answer, confidence, sources
    
    retriever = load_retriever()
    docs = retriever.invoke(question)
    
    active_docs_names = get_active_document_names()
    
    docs = [doc for doc in docs if doc.metadata.get("source") in active_docs_names]
    
    if not docs or len(active_docs_names) == 0:
        return (
            "No active documents selected. Please enable at least one document from the sidebar.",
            0.0,
            []
        )

    if not docs:
        return (
            "I could not find this information in the HR policy documents.",
            0.0,
            []
        )
    context = "\n\n".join(doc.page_content for doc in docs)
    
    is_list_question = any(word in question.lower() for word in ["list", "all", "what are the", "show me all", "tell me all"])
    max_context_length = 4000 if is_list_question else 2000
    context = context[:max_context_length] 

    sources = []
    for doc in docs:
        sources.append({
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "section": doc.metadata.get("section")
        })
    
    months = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december']
    target_month = None
    
    for month in months:
        if month in question.lower():
            target_month = month
            break
    
    if target_month and any(word in question.lower() for word in ["how many", "count", "number"]) and "holiday" in question.lower():
        month_holidays = []
        lines = context.split('\n')
        days_of_week = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        
        for line in lines:
            if target_month in line.lower() and any(day in line.lower() for day in days_of_week):
                month_holidays.append(line.strip())
        
        if month_holidays:
            unique_holidays = list(set(month_holidays))
            count = len(unique_holidays)
            
            answer = f"There are {count} public holiday{'s' if count != 1 else ''} in {target_month.capitalize()}:\n"
            for holiday in sorted(unique_holidays):
                answer += f"- {holiday}\n"
            
            is_valid, confidence = validate_answer(answer, context)
            cache_qa(question, answer, confidence, sources)
            return answer, confidence, sources
    
    answer = generate_answer(context, question)

    is_valid, confidence = validate_answer(answer, context)

    print(f"Generated answer: {answer[:100]}...")
    print(f"Confidence: {confidence:.2f}")
    print(f"Is valid: {is_valid}")

    if not is_valid:
        answer = "I could not find this information in the HR policy documents."
    else:
        cache_qa(question, answer, confidence, sources)
    
    return answer, confidence, sources