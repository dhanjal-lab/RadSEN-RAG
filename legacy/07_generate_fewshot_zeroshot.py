import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm
import re
import gc

# Set HF Home to avoid space issues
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
    
    prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    if shot_type == "fewshot":
        prompt += f"<|im_start|>user\n{few_shot_content}Context:\n{context_str}\n\nQuestion: {query}<|im_end|>\n<|im_start|>assistant\n"
    else:
        prompt += f"<|im_start|>user\nContext:\n{context_str}\n\nQuestion: {query}<|im_end|>\n<|im_start|>assistant\n"
    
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
    
    # Use full set for publication plots
    qa_subset = qa_data[:147] 
    
    # List of models to benchmark
    models_to_test = [
        "Qwen/Qwen2.5-7B-Instruct",
        "deepseek-ai/deepseek-llm-7b-chat",
        "BioMistral/BioMistral-7B-DARE",
        "meta-llama/Llama-3.2-3B-Instruct"
    ]
    
    for model_name in models_to_test:
        safe_model_name = model_name.replace("/", "_")
        
        # Determine if we should skip even before loading model
        all_done = True
        for shot in ["zeroshot", "fewshot"]:
            output_dir = f"rerf_rag/04_generation/{shot.capitalize()}"
            output_file = os.path.join(output_dir, f"answers_{safe_model_name}.csv")
            if not os.path.exists(output_file):
                all_done = False
                break
        
        if all_done:
            print(f"✅ Skipping {model_name} as all results exist.")
            continue

        print(f"🚀 Loading Model: {model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
            quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                token=token,
                quantization_config=quantization_config,
                device_map="auto", 
                trust_remote_code=True
            )
        except Exception as e:
            print(f"Error loading {model_name}: {e}")
            continue
        
        for shot in ["zeroshot", "fewshot"]:
            results = []
            output_dir = f"rerf_rag/04_generation/{shot.capitalize()}"
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, f"answers_{safe_model_name}.csv")
            
            if os.path.exists(output_file):
                print(f"Skipping {shot} as {output_file} already exists.")
                continue

            print(f"Generating {shot} for {model_name}...")
            for item in tqdm(qa_subset):
                query = item['question']
                context_chunks = retriever.retrieve(query, top_k=10)
                
                context_str = ""
                for i, chunk in enumerate(context_chunks):
                    context_str += f"Source {i+1} ({chunk['source']}):\n{chunk['text']}\n\n"
                
                prompt = get_few_shot_prompt(query, context_str, shot_type=shot)
                
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.1,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                generated_answer = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
                
                results.append({
                    "question": query,
                    "golden_answer": item['answer'],
                    "generated_answer": generated_answer,
                    "model": model_name
                })
            
            pd.DataFrame(results).to_csv(output_file, index=False)
            print(f"Saved {output_file}")
    
    # Cleanup
    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()