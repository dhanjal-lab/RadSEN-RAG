import os
# HF_HOME configured via environment variable if desired
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from tqdm import tqdm
import re
import gc
from huggingface_hub import login

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path, bge_model_name="BAAI/bge-base-en-v1.5"):
        self.config = load_config(config_path)
        self.chunks_file = self.config['paths']['chunks_file']
        self.chunks_df = pd.read_parquet(self.chunks_file)
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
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
        if len(scores) == 0: return []
        scores = np.array(scores)
        if np.max(scores) == np.min(scores): return np.zeros_like(scores)
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

    def retrieve(self, query, top_k=15):
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        query_emb = self.get_query_embedding(query)
        _, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_indices = dense_indices[0]
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        
        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]
        
        # Simple selection for speed in benchmark
        return candidate_indices[:top_k]

def generate_with_model(model_name, qa_pairs, retriever, token, top_k=15):
    print(f"\n🚀 Loading Model: {model_name}...")
    try:
        # Special handling for BioGPT which can be quirky with 'Auto'
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # BioGPT does not support device_map='auto'
        if "biogpt" in model_name.lower():
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token=token,
                torch_dtype=torch.float16,
                trust_remote_code=True
            ).to("cuda")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token=token,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
        
        results = []
        for item in tqdm(qa_pairs, desc=f"Generating with {model_name}"):
            query = item['question']
            indices = retriever.retrieve(query, top_k=top_k)
            context_str = ""
            for i, idx in enumerate(indices):
                context_str += f"Source {i+1}:\n{retriever.chunks_df.iloc[idx]['text']}\n\n"
            
            # Context-aware prompting
            if "biogpt" in model_name.lower():
                # BioGPT is a completion model, not instruct.
                prompt = f"Question: {query}\nContext: {context_str}\nAnswer:"
            else:
                prompt = f"### System:\nYou are a medical scientific assistant. Use the context to answer the question. Cite sources.\n\n### Context:\n{context_str}\n### User:\n{query}\n\n### Assistant:\n"
            
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            # Limit input to context window if necessary (BioGPT has 1024 limit!)
            if "biogpt" in model_name.lower() or "biomedlm" in model_name.lower():
                inputs = {k: v[:, -800:] for k, v in inputs.items()}

            with torch.no_grad():
                output_tokens = model.generate(
                    **inputs, 
                    max_new_tokens=400, 
                    temperature=0.2, 
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id
                )
            
            output_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
            # Try to strip prompt
            if output_text.startswith(prompt):
                generated_answer = output_text[len(prompt):].strip()
            else:
                # Fallback for models that might rewrite prompt
                generated_answer = output_text.split("Assistant:")[-1].strip() if "Assistant:" in output_text else output_text
            
            results.append({
                "question": query,
                "golden_answer": item['answer'],
                "generated_answer": generated_answer,
                "model": model_name
            })
            
        del model
        del tokenizer
        torch.cuda.empty_cache()
        gc.collect()
        return results
        
    except Exception as e:
        print(f"Error processing {model_name}: {e}")
        return []

def main():
    token_file = "rerf_rag/06_configs/hf_token.md"
    token = None
    if os.path.exists(token_file):
        with open(token_file, "r") as f:
            for line in f:
                if line.strip().startswith("hf_"):
                    token = line.strip()
                    break
    
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    output_dir = "rerf_rag/04_generation/comprehensive_benchmarks"
    os.makedirs(output_dir, exist_ok=True)
    
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json"
    with open(benchmark_file, 'r') as f:
        qa_data = json.load(f)
        
    models_to_test = [
        "microsoft/BioGPT-Large",
        "microsoft/BioGPT-Large-PubMedQA"
    ]
    
    for model_name in models_to_test:
        safe_name = model_name.replace("/", "_")
        out_file = os.path.join(output_dir, f"answers_{safe_name}.json")
        
        # Reduced top_k for models with small context windows
        current_top_k = 15
        if "biogpt" in model_name.lower() or "biomedlm" in model_name.lower():
            current_top_k = 5
            
        results = generate_with_model(model_name, qa_data, retriever, token, top_k=current_top_k)
        if results:
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"✅ Saved results for {model_name}")

if __name__ == "__main__":
    main()
