import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig
import requests
from tqdm import tqdm
import re
import gc
import time

# Set HF Home
# HF_HOME configured via environment variable if desired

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
        if len(scores) == 0: return []
        scores = np.array(scores)
        if np.max(scores) == np.min(scores): return np.zeros_like(scores)
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

    def retrieve(self, query, top_k=10, alpha=0.5):
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_indices = dense_indices[0]
        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]
        cand_bm25 = np.array([bm25_scores[i] for i in candidate_indices])
        dense_map = dict(zip(dense_indices, dense_scores[0]))
        min_dense = np.min(dense_scores[0]) if len(dense_scores[0]) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])
        norm_bm25 = self.normalize_scores(cand_bm25)
        norm_dense = self.normalize_scores(cand_dense)
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        results = []
        for i in sorted_indices:
            idx = candidate_indices[i]
            chunk = self.chunks_df.iloc[idx]
            results.append({'text': chunk['text'], 'source': chunk['source']})
        return results

def get_few_shot_prompt(query, context_str, shot_type="zeroshot"):
    system_prompt = (
        "You are an expert scientific assistant specializing in immunology and radiation effects. "
        "Use the provided context to answer the user's question accurately and comprehensively. "
        "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate. "
        "If the context does not contain enough information to answer the question, state that you don't know."
    )
    
    few_shot_content = ""
    if shot_type == "fewshot":
        few_shot_content = (
            "\n### Examples:\n"
            "Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?\n"
            "Answer: Aging in humans is associated with a decline in the overall number of circulating hematopoietic stem and progenitor cells (cHSPCs). Studies of peripheral blood have shown that the total cHSPC count drops with age, while the remaining cells become enriched for primitive, lymphoid- and erythroid-biased subpopulations. Source: Source 1.\n\n"
            "Question: Are peripheral blood dendritic cell frequencies altered with age in humans?\n"
            "Answer: Peripheral blood dendritic cell (DC) frequencies are not static throughout life; they vary with age. Several studies report that the proportion of plasmacytoid and myeloid DC subsets changes from early childhood to adulthood, with noticeable declines as individuals age. Source: Source 2.\n\n"
        )
    
    prompt = f"### System:\n{system_prompt}\n\n### User:\n{few_shot_content}Context:\n{context_str}\n\nQuestion: {query}\n\n### Assistant:\n"
    return prompt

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
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset_refined.json"
    with open(benchmark_file, 'r') as f:
        qa_data = json.load(f)
    
    qa_subset = qa_data[:147] 
    
    # HF Models only (Ollama skipped as per instructions)
    hf_models = [
        "microsoft/BioGPT-Large",
        "microsoft/BioGPT-Large-PubMedQA",
        "stanford-crfm/BioMedLM",
        "ContactDoctor/Bio-Medical-Llama-3-8B"
    ]
    
    for model_name in hf_models:
        safe_name = model_name.replace("/", "_")
        all_done = True
        for shot in ["zeroshot", "fewshot"]:
            if not os.path.exists(os.path.join(f"rerf_rag/04_generation/{shot.capitalize()}", f"answers_{safe_name}.csv")):
                all_done = False; break
        if all_done: 
            print(f"✅ Skipping {model_name} as all results exist.")
            continue

        print(f"🚀 Loading HF Model: {model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
            if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
            
            quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(model_name, token=token, quantization_config=quant_config, device_map="auto", trust_remote_code=True)
            
            for shot in ["zeroshot", "fewshot"]:
                out_dir = f"rerf_rag/04_generation/{shot.capitalize()}"
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, f"answers_{safe_name}.csv")
                if os.path.exists(out_file): continue
                
                print(f"Generating {shot} for {model_name}...")
                results = []
                for item in tqdm(qa_subset):
                    # BioGPT and BioMedLM have very small context windows (1024 tokens)
                    top_k = 5 if ("biogpt" in model_name.lower() or "biomedlm" in model_name.lower()) else 10
                    context = retriever.retrieve(item['question'], top_k=top_k)
                    c_str = "\n".join([f"Source {i+1}: {c['text']}" for i, c in enumerate(context)])
                    prompt = get_few_shot_prompt(item['question'], c_str, shot_type=shot)
                    
                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                    # Force truncation for small context models
                    if "biogpt" in model_name.lower() or "biomedlm" in model_name.lower():
                        inputs = {k: v[:, -800:] for k, v in inputs.items()}
                        
                    with torch.no_grad():
                        outputs = model.generate(**inputs, max_new_tokens=300, temperature=0.1, do_sample=True, pad_token_id=tokenizer.pad_token_id)
                    
                    gen_ans = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
                    results.append({"question": item['question'], "golden_answer": item['answer'], "generated_answer": gen_ans, "model": model_name})
                pd.DataFrame(results).to_csv(out_file, index=False)
            
            del model; del tokenizer; torch.cuda.empty_cache(); gc.collect()
        except Exception as e:
            print(f"Error with {model_name}: {e}")

if __name__ == "__main__":
    main()