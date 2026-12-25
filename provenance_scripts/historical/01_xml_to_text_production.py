import os
import yaml
import glob
from multiprocessing import Pool, cpu_count
from bs4 import BeautifulSoup, NavigableString, Tag
import re
from tqdm import tqdm

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def extract_text_from_element(element, ignore_tags):
    """Recursively extracts text from an element, ignoring specified tags."""
    if isinstance(element, NavigableString):
        return str(element).strip()

    if getattr(element, 'name', None) in ignore_tags:
        return ""
    
    parts = []
    if hasattr(element, 'contents'):
        for content in element.contents:
            if isinstance(content, NavigableString):
                parts.append(str(content).strip())
            else:
                parts.append(extract_text_from_element(content, ignore_tags))
    
    return " ".join(filter(None, parts)).strip()

def clean_xml_file(xml_path, config):
    try:
        with open(xml_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f, 'xml')
    except Exception as e:
        print(f"Error reading {xml_path}: {e}")
        return None

    cleaned_text_parts = []
    
    # Extract Title
    title = ""
    title_tag = soup.find('article-title')
    if title_tag:
        title = title_tag.get_text(separator=' ', strip=True)
        cleaned_text_parts.append(f"TITLE: {title}\n")

    # Extract Abstract
    abstract_tag = soup.find('abstract')
    if abstract_tag:
        abstract_content = extract_text_from_element(abstract_tag, config['parsing']['ignore_tags'])
        if abstract_content:
            if abstract_content.startswith(title) and len(abstract_content) > len(title):
                 abstract_content = abstract_content[len(title):].strip()
            cleaned_text_parts.append(f"ABSTRACT:\n{abstract_content}\n")

    # Extract Body Sections
    body = soup.find('body')
    if body:
        # We will iterate through top-level sections
        for sec in body.find_all('sec', recursive=False):
            title_node = sec.find('title', recursive=False)
            if title_node:
                sec_title = title_node.get_text(strip=True)
                cleaned_text_parts.append(f"\n## {sec_title}\n")
            else:
                cleaned_text_parts.append(f"\n## Unnamed Section\n")

            # Extract text from paragraphs in this section
            for child in sec.children:
                if child.name == 'title':
                    continue
                text = extract_text_from_element(child, config['parsing']['ignore_tags'])
                if text:
                    cleaned_text_parts.append(f"{text}\n")

    return "\n".join(cleaned_text_parts).strip()

def process_single_file(args):
    filename, config = args
    raw_xml_dir = config['paths']['raw_xml_dir']
    cleaned_text_dir = config['paths']['cleaned_text_dir']
    
    if not filename.endswith('.xml'):
        filename += '.xml'
        
    xml_path = os.path.join(raw_xml_dir, filename)
    if not os.path.exists(xml_path):
        return 0

    cleaned_text = clean_xml_file(xml_path, config)
    
    if cleaned_text:
        output_filename = os.path.splitext(filename)[0] + ".txt"
        output_path = os.path.join(cleaned_text_dir, output_filename)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(cleaned_text)
        return 1
    return 0

def main():
    config_path = "rerf_rag/06_configs/01_preprocess_config.yaml"
    config = load_config(config_path)
    
    raw_xml_dir = config['paths']['raw_xml_dir']
    cleaned_text_dir = config['paths']['cleaned_text_dir']
    full_text_list_file = config['paths']['full_text_list']
    
    os.makedirs(cleaned_text_dir, exist_ok=True)
    
    # Get list of files
    if os.path.exists(full_text_list_file):
        with open(full_text_list_file, 'r') as f:
             files = [line.strip() for line in f if line.strip()]
    else:
        print(f"List file {full_text_list_file} not found. Scanning directory...")
        files = [os.path.basename(p) for p in glob.glob(os.path.join(raw_xml_dir, "*.xml"))]
    
    print(f"Processing {len(files)} files using {min(30, cpu_count())} cores...")
    
    # Prepare arguments for multiprocessing
    # We pass config to each worker. Config is small, so it's fine.
    args = [(f, config) for f in files]
    
    with Pool(processes=min(30, cpu_count())) as pool:
        results = list(tqdm(pool.imap(process_single_file, args), total=len(files)))
    
    success_count = sum(results)
    print(f"Successfully cleaned {success_count} files. Saved to {cleaned_text_dir}")
if __name__ == "__main__":
    main()
