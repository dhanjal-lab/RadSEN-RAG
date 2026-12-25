import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline
from huggingface_hub import login
from tqdm import tqdm
import re
import gc

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path, bge_model_name="BAAI/bge-base-en-v1.5"):
        self.config = load_config(config_path)
        self.chunks_file = self.config['paths']['chunks_file']
        
        print("Loading chunks...")
        self.chunks_df = pd.read_parquet(self.chunks_file)
        
        print("Loading BM25 index...")
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
            
        print(f"Loading FAISS index from {bge_index_path}...")
        self.faiss_index = faiss.read_index(bge_index_path)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(bge_model_name)
        self.model = AutoModel.from_pretrained(bge_model_name).to(self.device)
        self.model.eval()

    def get_query_embedding(self, query):
        instruction = "Represent this sentence for searching relevant passages: "
        text = instruction + query
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            sentence_embeddings = outputs[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.cpu().numpy()

    def normalize_scores(self, scores):
        if len(scores) == 0:
            return []
        scores = np.array(scores)
        if np.max(scores) == np.min(scores):
            return np.zeros_like(scores)
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

    def retrieve(self, query, top_k=30, alpha=0.6):
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]
        
        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]
        
        cand_bm25 = np.array([bm25_scores[i] for i in candidate_indices])
        
        dense_map = dict(zip(dense_indices, dense_scores))
        min_dense = np.min(dense_scores) if len(dense_scores) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])
        
        norm_bm25 = self.normalize_scores(cand_bm25)
        norm_dense = self.normalize_scores(cand_dense)
        
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        
        results = []
        for i in sorted_indices:
            original_idx = candidate_indices[i]
            chunk = self.chunks_df.iloc[original_idx]
            results.append({
                'chunk_id': chunk['chunk_id'],
                'text': chunk['text'],
                'source': chunk['source'],
                'score': float(final_scores[i])
            })
            
        return results

def format_prompt(model_name, query, context_str, tokenizer):
    """
    Handles prompt formatting for various model families.
    """
    model_lower = model_name.lower()
    
    # 1. Llama 3 / 3.2 Instruct
    if "llama-3" in model_lower and "instruct" in model_lower:
        messages = [
            {"role": "system", "content": "You are a scientific assistant. Answer the question using the provided context."},
            {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}"}
        ]
        # Use tokenizer's chat template if available, otherwise manual fallback
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            return f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a scientific assistant. Answer the question using the provided context.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context_str}\n\nQuestion: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    # 2. BioMistral / Mistral
    elif "biomistral" in model_lower or "mistral" in model_lower:
        return f"<s>[INST] You are a scientific assistant. Read the context below and answer the question.\n\nContext:\n{context_str}\n\nQuestion: {query} [/INST]"

    # 3. BioGPT-Large-PubMedQA (Specific Format)
    elif "biogpt-large-pubmedqa" in model_lower:
        # Based on typical usage for this specific fine-tune
        return f"question: {query} context: {context_str} answer:"

    # 4. BioGPT / BioMedLM (Base Models)
    else:
        # Simple few-shot style or direct completion
        return f"Context information is below.\n---------------------\n{context_str}\n---------------------\nGiven the context information and not prior knowledge, answer the question.\nQuestion: {query}\nAnswer:"

def generate_with_hf_model(model_name, qa_pairs, retriever):
    print(f"\nLoading Model: {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            device_map="auto", 
            torch_dtype=torch.float16, 
            trust_remote_code=True
        )
        
        # Ensure pad token is set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.3,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
        
        results = []
        for item in tqdm(qa_pairs, desc=f"Generating with {model_name}"):
            query = item['question']
            
            # Retrieve
            context_chunks = retriever.retrieve(query, top_k=10) # Reduced to 10 to fit smaller context windows of older models
            
            context_str = ""
            for i, chunk in enumerate(context_chunks):
                # Truncate chunk text if needed to avoid massive overflow
                context_str += f"{chunk['text'][:1000]}\n" 
            
            # Format Prompt
            prompt = format_prompt(model_name, query, context_str, tokenizer)
            
            # Generate
            # Handle max length carefully
            output = pipe(prompt, return_full_text=False)[0]['generated_text']
            
            generated_answer = output.strip()
            
            results.append({
                "question": query,
                "golden_answer": item['answer'],
                "generated_answer": generated_answer,
                "model": model_name
            })
            
        # Cleanup to free VRAM
        del pipe
        del model
        del tokenizer
        torch.cuda.empty_cache()
        gc.collect()
        
        return results
        
    except Exception as e:
        print(f"Error loading or running {model_name}: {e}")
        return []

def main():
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    output_dir = "rerf_rag/04_generation/hf_benchmarks"
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize Retriever (Shared)
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    
    # Load Questions
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json"
    with open(benchmark_file, 'r') as f:
        qa_data = json.load(f)
        
    models_to_test = [
        "microsoft/biogpt",
        "stanford-crfm/BioMedLM",
        "microsoft/BioGPT-Large",
        "BioMistral/BioMistral-7B",
        "microsoft/BioGPT-Large-PubMedQA",
        "ContactDoctor/Bio-Medical-Llama-3-8B",
        "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Meta-Llama-3-8B-Instruct"
    ]
    
    for model_name in models_to_test:
        results = generate_with_hf_model(model_name, qa_data, retriever)
        if results:
            safe_name = model_name.replace("/", "_")
            out_file = os.path.join(output_dir, f"answers_{safe_name}.json")
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Saved results for {model_name} to {out_file}")

if __name__ == "__main__":
    main()