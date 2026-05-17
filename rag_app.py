import os
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# 1. Setup OpenAI Client
# Replace "YOUR_OPENAI_API_KEY" with your actual key
client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# 2. Function to load and chunk documents (Sliding Window)
def prepare_data(folder_path):
    all_chunks = []
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found!")
        return []

    for filename in os.listdir(folder_path):
        path = os.path.join(folder_path, filename)
        text = ""
        
        # Extract text from PDF files
        if filename.endswith(".pdf"):
            reader = PdfReader(path)
            for page in reader.pages:
                text += page.extract_text() or ""
        # Extract text from TXT or Markdown files
        elif filename.endswith((".txt", ".md")):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        
        # Sliding window chunking (800 chars size, 80 chars overlap)
        for i in range(0, len(text), 720):
            chunk = text[i:i + 800]
            all_chunks.append(chunk)
            
    print(f"Successfully processed files into {len(all_chunks)} chunks.")
    return all_chunks

# 3. Build FAISS Vector Index
def build_vector_store(chunks):
    # Using the required model from the challenge
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks).astype('float32')
    
    # Normalize embeddings for Cosine Similarity
    faiss.normalize_L2(embeddings)
    
    # Create the FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index, model

# 4. Retrieval and Generation (RAG Pipeline)
def ask_question(query, index, model, chunks):
    # Convert query to embedding
    query_vec = model.encode([query]).astype('float32')
    faiss.normalize_L2(query_vec)
    
    # Retrieve top 3 relevant chunks
    distances, indices = index.search(query_vec, k=3)
    context = "\n---\n".join([chunks[i] for i in indices[0]])
    
    # System prompt for the LLM
    prompt = f"""
    You are an expert assistant. Use the following context to answer the user's question accurately.
    Context:
    {context}
    
    User Question: {query}
    """
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content, context

# --- Execution ---
if __name__ == "__main__":
    DATA_PATH = "data"
    
    # Step 1: Process Documents
    chunks = prepare_data(DATA_PATH)
    
    if chunks:
        # Step 2: Build Index
        print("Creating Vector Index...")
        index, model = build_vector_store(chunks)
        
        # Step 3: Run a test query
        test_query = "What are the responsibilities of the Reporting Agent?"
        print(f"\nQuerying: {test_query}")
        
        answer, sources = ask_question(test_query, index, model, chunks)
        
        print("\n--- RAG Response ---")
        print(answer)
    else:
        print("Please make sure you have your CRM files in the 'data' folder.")