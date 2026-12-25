import os
import yaml
import glob
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pandas as pd
import json

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def chunk_text_file(args):
    file_path, config = args
    chunk_size = config['chunking']['chunk_size']
    chunk_overlap = config['chunking']['chunk_overlap']
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception as e:
        return []

    if not text:
        return []

    # Using RecursiveCharacterTextSplitter as it is good for general text
    # We can customize separators if needed, e.g. ["\n## ", "\n\n", ". "]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        keep_separator=True
    )
    
    chunks = text_splitter.split_text(text)
    
    # Create metadata for each chunk
    filename = os.path.basename(file_path)
    pmid = os.path.splitext(filename)[0] # Assuming filename is PMID.txt or PMC....txt
    
    chunk_data = []
    for i, chunk_content in enumerate(chunks):
        chunk_id = f"{pmid}_{i:04d}"
        chunk_entry = {
            "chunk_id": chunk_id,
            "pmid": pmid,
            "text": chunk_content,
            "source": filename
        }
        chunk_data.append(chunk_entry)
        
    return chunk_data

def main():
    config_path = "rerf_rag/06_configs/01_preprocess_config.yaml"
    config = load_config(config_path)
    
    cleaned_text_dir = config['paths']['cleaned_text_dir']
    chunks_dir = config['paths']['chunks_dir']
    
    os.makedirs(chunks_dir, exist_ok=True)
    
    files = glob.glob(os.path.join(cleaned_text_dir, "*.txt"))
    print(f"Chunking {len(files)} files using {min(30, cpu_count())} cores...")
    
    args = [(f, config) for f in files]
    
    all_chunks = []
    with Pool(processes=min(30, cpu_count())) as pool:
        # process_single_file returns a list of chunks for that file
        results = list(tqdm(pool.imap(chunk_text_file, args), total=len(files)))
        
    for res in results:
        all_chunks.extend(res)
        
    print(f"Generated {len(all_chunks)} total chunks.")
    
    # Save chunks to a single JSONL file or Parquet for efficiency
    # Parquet is much faster and smaller
    output_path = os.path.join(chunks_dir, "all_chunks.parquet")
    
    df = pd.DataFrame(all_chunks)
    if not df.empty:
        df.to_parquet(output_path, index=False)
        print(f"Saved chunks to {output_path}")
        
        # Also save a sample for inspection
        sample_path = os.path.join(chunks_dir, "chunks_sample.json")
        df.head(5).to_json(sample_path, orient="records", indent=2)
    else:
        print("No chunks generated!")

if __name__ == "__main__":
    main()
