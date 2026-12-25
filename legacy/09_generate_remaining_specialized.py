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

# Set HF Home
os.environ["HF_HOME"] = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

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

    def retrieve(self, query, top_k=5, alpha=0.5):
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

def get_simple_prompt(query, context_str, shot_type="zeroshot"):
    few_shot_content = ""
    if shot_type == "fewshot":
        few_shot_content = """Example 1:
Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?
Answer: Aging in humans is associated with a decline in cHSPC counts. Studies show total count drops with age. Source: Source 1.

Example 2:
Question: Are peripheral blood dendritic cell frequencies altered with age in humans?
Answer: DC frequencies vary with age. Several studies report changes from early childhood to adulthood. Source: Source 2.

"""
    
    prompt = f"""Context:
{context_str}

{few_shot_content}Question: {query}
Answer:"""
    return prompt

def get_llama_prompt(query, context_str, shot_type="zeroshot"):
    system_prompt = "You are a scientific assistant. Use context to answer. Cite sources."
    few_shot_content = ""
    if shot_type == "fewshot":
        few_shot_content = """Example 1:
Question: Are circulating cHSPC frequencies altered in aged humans?
Answer: Aging is associated with a decline in cHSPC counts. Source: Source 1.

"""
    return f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context_str}\n\n{few_shot_content}Question: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

def main():
    token_file = "rerf_rag/06_configs/hf_token.md"
    token = None
    if os.path.exists(token_file):
        with open(token_file, "r") as f:
            for line in f:
                if line.strip().startswith("hf_"):
                    token = line.strip(); break
    
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    
    with open("rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset_refined.json", 'r') as f:
        qa_data = json.load(f)
    
    qa_subset = qa_data[:147] 
    
    models_to_test = [
        {"name": "microsoft/BioGPT-Large", "type": "completion"},
        {"name": "microsoft/BioGPT-Large-PubMedQA", "type": "completion"},
        {"name": "stanford-crfm/BioMedLM", "type": "completion"},
        {"name": "ContactDoctor/Bio-Medical-Llama-3-8B", "type": "chat"}
    ]
    
    for model_info in models_to_test:
        model_name = model_info["name"]
        safe_model_name = model_name.replace("/", "_")
        
        print(f"🚀 Loading Model: {model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
            if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
            
            # Use 4-bit only for the Llama model
            if "Llama" in model_name:
                quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
                model = AutoModelForCausalLM.from_pretrained(model_name, token=token, quantization_config=quant_config, device_map="auto", trust_remote_code=True)
            else:
                # Use float16 for smaller models to avoid quantization issues
                model = AutoModelForCausalLM.from_pretrained(model_name, token=token, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
            
            for shot in ["zeroshot", "fewshot"]:
                out_dir = f"rerf_rag/04_generation/{shot.capitalize()}"
                os.makedirs(out_dir, exist_ok=True)
                output_file = os.path.join(out_dir, f"answers_{safe_model_name}.csv")
                
                print(f"Generating {shot} for {model_name}...")
                results = []
                for item in tqdm(qa_subset):
                    query = item['question']
                    # Use smaller top_k for BioGPT/BioMedLM
                    top_k = 3 if model_info["type"] == "completion" else 10
                    context_chunks = retriever.retrieve(query, top_k=top_k)
                    
                    context_str = ""
                    for i, chunk in enumerate(context_chunks):
                        context_str += f"Source {i+1}:\n{chunk['text']}\n\n"
                    
                    if model_info["type"] == "chat":
                        prompt = get_llama_prompt(query, context_str, shot_type=shot)
                    else:
                        prompt = get_simple_prompt(query, context_str, shot_type=shot)
                    
                    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                    # Truncate if too long for small models
                    if model_info["type"] == "completion":
                        inputs = {k: v[:, -700:] for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=256,
                            temperature=0.1,
                            do_sample=True,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id
                        )
                    
                    generated_answer = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
                    # Stop at common repetition patterns for small models
                    generated_answer = generated_answer.split("Question:")[0].split("Context:")[0].split("\n\n\n")[0].strip()
                    
                    results.append({
                        "question": query,
                        "golden_answer": item['answer'],
                        "generated_answer": generated_answer,
                        "model": model_name
                    })
                
                pd.DataFrame(results).to_csv(output_file, index=False)
                print(f"Saved {output_file}")
            
            del model; del tokenizer; torch.cuda.empty_cache(); gc.collect()
        except Exception as e:
            print(f"Error with {model_name}: {e}")

if __name__ == "__main__":
    main()