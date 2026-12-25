import os
import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm
import yaml
import pickle
import faiss
import re
import gc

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
        self.chunks_df = pd.read_parquet(self.chunks_file)
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(bge_index_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(bge_model_name)
        self.model = AutoModel.from_pretrained(bge_model_name).to(self.device)
        self.model.eval()

    def get_query_embedding(self, query):
        text = "Represent this sentence for searching relevant passages: " + query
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

    def retrieve(self, query, top_k=10, alpha=0.2):
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_indices = dense_indices[0]
        candidate_indices = list(set(dense_indices) | set(np.argsort(bm25_scores)[::-1][:top_k*2]))
        candidate_indices = [i for i in candidate_indices if i != -1]
        norm_bm25 = (np.array([bm25_scores[i] for i in candidate_indices]) - 0) / (np.max(bm25_scores) + 1e-6)
        dense_map = dict(zip(dense_indices, dense_scores[0]))
        norm_dense = (np.array([dense_map.get(i, 0) for i in candidate_indices]) - 0) / (np.max(dense_scores[0]) + 1e-6)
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
    
    prompt = f"""<|im_start|>system
{system_prompt}<|im_end|>
"""
    if shot_type == "fewshot":
        prompt += f"""<|im_start|>user
{few_shot_content}Context:
{context_str}

Question: {query}<|im_end|>
<|im_start|>assistant
"""
    else:
        prompt += f"""<|im_start|>user
Context:
{context_str}

Question: {query}<|im_end|>
<|im_start|>assistant
"""
    
    return prompt

import numpy as np
from transformers import AutoModel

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
    
    with open("rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset_refined.json", 'r') as f:
        qa_data = json.load(f)[:147]
    
    # Updated model list with requested sizes
    models_to_test = [
        "google/gemma-3-4b-it",
        "google/gemma-3-12b-it",
        "google/gemma-3-27b-it",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "deepseek-ai/deepseek-llm-7b-chat",
        "deepseek-ai/deepseek-coder-6.7b-instruct",
        "meta-llama/Llama-3.1-8B-Instruct"
    ]
    
    for model_id in models_to_test:
        safe_name = model_id.replace("/", "_")
        print(f"\n--- Loading Model: {model_id} ---")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=True)
            # Use 4-bit for all to ensure 27B fits on 48GB VRAM easily
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
                device_map="auto",
                trust_remote_code=True
            )
        except Exception as e:
            print(f"Error loading {model_id}: {e}")
            continue

        for shot in ["zeroshot", "fewshot"]:
            output_file = f"rerf_rag/04_generation/{shot.capitalize()}/answers_{safe_name}.csv"
            if os.path.exists(output_file):
                print(f"Skipping {shot} for {model_id} (Already exists)")
                continue
                
            print(f"Generating {shot}...")
            results = []
            for item in tqdm(qa_data):
                ctx_chunks = retriever.retrieve(item['question'])
                ctx_str = ""
                for i, c in enumerate(ctx_chunks):
                    ctx_str += f"Source {i+1} ({c['source']}):\n{c['text']}\n\n"
                
                prompt = get_few_shot_prompt(item['question'], ctx_str, shot_type=shot)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    # Handle models with small context windows
                    max_len = tokenizer.model_max_length if tokenizer.model_max_length < 100000 else 4096
                    if inputs['input_ids'].shape[1] > max_len - 512:
                        # Truncate prompt from middle/start if too long
                        prompt = get_few_shot_prompt(item['question'], ctx_str[:3000], shot_type=shot)
                        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

                    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1, do_sample=True, pad_token_id=tokenizer.eos_token_id)
                
                gen = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
                results.append({"question": item['question'], "golden_answer": item['answer'], "generated_answer": gen, "model": model_id})
            
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            pd.DataFrame(results).to_csv(output_file, index=False)

        del model
        del tokenizer
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    main()
