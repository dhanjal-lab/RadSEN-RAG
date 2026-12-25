import os
import json
import logging
import random
import re
import time
import uuid
from datetime import datetime, timezone
import pandas as pd

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

# --- CONFIGURATION ---

# --- Service Endpoints ---
GOOGLE_PSE_API_KEY = os.getenv('GOOGLE_PSE_API_KEY', 'SANITIZED_KEY')
GOOGLE_PSE_ENGINE_ID = '1699b69f405074873'
GOOGLE_PSE_URL = "https://www.googleapis.com/customsearch/v1"

OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:120b")

# --- File Inputs & Outputs ---
INPUT_FILE = "Founding__010426.csv"
OUTPUT_FILE = "generated_answers_abomb_PSE.jsonl"
LOG_FILE = "answer_generation_abomb.log"

# --- Generation Parameters ---
MULTI_HOP_RATIO = 0.3
RANDOM_SEED = 42

# --- Thresholds and Retries ---
VERIFY_SCORE_THRESHOLD = 0.75
OLLAMA_TIMEOUT_SECONDS = 600
MAX_OLLAMA_RETRIES = 3
MAX_HTTP_RETRIES = 3

# --- LOGGING SETUP ---
if os.path.exists(LOG_FILE):
    os.remove(LOG_FILE)
    
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# --- RANDOMNESS ---
random.seed(RANDOM_SEED)

# --- PROMPT DEFINITIONS ---
SEARCH_QUERY_PROMPT_TEMPLATE = """
SYSTEM: You are an expert at converting complex biomedical questions into effective search engine queries.
Extract the most relevant keywords from the user's question.
Focus on specific terms, excluding conversational fillers.
Return ONLY a concise, space-separated keyword query. Do not add any explanation.

QUESTION:
{question}
"""

GENERATION_PROMPT_TEMPLATE = """
SYSTEM: You are a biomedical QA generator. Use ONLY the following CONTEXTS (numbered).
If insufficient data, reply EXACTLY: "INSUFFICIENT INFORMATION".

CONTEXTS:
{contexts}

USER:
Answer the question below in 2 short paragraphs (60–180 words).
Then include:

Evidence:
- [index] URL

Do NOT hallucinate.

QUESTION:
{question}
"""

VERIFIER_PROMPT_TEMPLATE = """
SYSTEM: You are a factual verifier. You check if an answer is supported by the provided contexts.

CONTEXTS:
{contexts}

QUESTION:
{question}

ANSWER:
{answer}

Return ONLY a JSON object:
{{
 "verify_score": float,
 "unsupported_claims": [...],
 "notes": "..."
}}
"""

# --- HTTP SESSION WITH RETRY ---
def requests_session_with_retry(
    retries=MAX_HTTP_RETRIES,
    backoff_factor=0.5,
    status_forcelist=(500, 502, 503, 504),
):
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(['GET', 'POST'])
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

# --- API CLIENTS ---

def check_service_status(session):
    """Checks the status of Google PSE and Ollama services."""
    logging.info("--- Checking Service Status ---")
    
    # Check Google PSE
    try:
        test_query = "health"
        params = {'key': GOOGLE_PSE_API_KEY, 'cx': GOOGLE_PSE_ENGINE_ID, 'q': test_query, 'num': 1}
        response = session.get(GOOGLE_PSE_URL, params=params, timeout=10)
        if response.status_code == 200:
            logging.info("✅ Google PSE is ONLINE.")
        else:
            logging.error(f"❌ Google PSE is OFFLINE or returned status {response.status_code}: {response.text}")
    except requests.exceptions.RequestException as e:
        logging.error(f"❌ Google PSE is OFFLINE. Request failed: {e}")

    # Check Ollama
    try:
        # OLLAMA_API_URL includes /api/generate, so we need the base URL
        ollama_base_url = OLLAMA_API_URL.rsplit('/api/', 1)[0]
        response = session.get(ollama_base_url, timeout=10)
        if response.status_code == 200 and "Ollama is running" in response.text:
            logging.info(f"✅ Ollama is ONLINE at {ollama_base_url}.")
        else:
            logging.error(f"❌ Ollama is OFFLINE or not responding correctly at {ollama_base_url}. Status: {response.status_code}")
    except requests.exceptions.RequestException as e:
        logging.error(f"❌ Ollama is OFFLINE at {OLLAMA_API_URL}. Request failed: {e}")
    
    logging.info("-----------------------------")


def query_google_pse(session, query):
    """Sends a query to the Google PSE API and returns the results."""
    time.sleep(1) 
    params = {
        'key': GOOGLE_PSE_API_KEY,
        'cx': GOOGLE_PSE_ENGINE_ID,
        'q': query,
        'num': 10
    }
    try:
        response = session.get(GOOGLE_PSE_URL, params=params, timeout=30)
        response.raise_for_status()
        return response.json().get("items", [])
    except requests.exceptions.RequestException as e:
        logging.error(f"Google PSE request failed: {e}")
    except (json.JSONDecodeError, KeyError) as e:
        logging.error(f"Failed to parse Google PSE response: {e}")
    return []

def query_ollama(session, prompt, model=OLLAMA_MODEL):
    """Sends a request to the Ollama API and returns the generated text."""
    for attempt in range(MAX_OLLAMA_RETRIES):
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"seed": random.randint(0, 2**32 - 1)}
            }
            response = session.post(
                OLLAMA_API_URL,
                json=payload,
                timeout=OLLAMA_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            response.encoding = 'utf-8'
            response_data = response.json()
            return response_data.get("response", "").strip()
        except requests.exceptions.Timeout:
            logging.warning(f"Ollama request timed out. Attempt {attempt + 1}/{MAX_OLLAMA_RETRIES}.")
        except requests.exceptions.RequestException as e:
            logging.error(f"Ollama request failed: {e}. Attempt {attempt + 1}/{MAX_OLLAMA_RETRIES}.")
        except json.JSONDecodeError:
            logging.error(f"Failed to decode Ollama JSON response. Attempt {attempt + 1}/{MAX_OLLAMA_RETRIES}.")
        
        time.sleep(5 * (attempt + 1)) # Exponential backoff
    
    logging.error("Ollama request failed after all retries.")
    return None

# --- CORE QA GENERATION LOGIC ---

def generate_qa_pair(session, qa_id, question, section):
    """Generates a single, verified Answer for a given Question."""
    try:
        # 1. Generate a targeted search query using an LLM
        logging.info(f"[{qa_id}] Generating search query for question: '{question}'")
        search_query_prompt = SEARCH_QUERY_PROMPT_TEMPLATE.format(question=question)
        search_query = query_ollama(session, search_query_prompt)

        if not search_query:
            logging.warning(f"[{qa_id}] Failed to generate a search query. Falling back to the original question.")
            search_query = question
        
        logging.info(f"[{qa_id}] Processing Question: '{question}'")

        is_multi_hop = random.random() < MULTI_HOP_RATIO

        # 2. Retrieve Context with Google PSE
        logging.info(f"[{qa_id}] Initial search: '{search_query}'")
        retrieved_docs = query_google_pse(session, search_query)

        if is_multi_hop and retrieved_docs:
            top_hit_title = retrieved_docs[0].get("title", "")
            if top_hit_title:
                multi_hop_query = f'related mechanisms to "{top_hit_title}"'
                logging.info(f"[{qa_id}] Multi-hop search: '{multi_hop_query}'")
                multi_hop_docs = query_google_pse(session, multi_hop_query)
                retrieved_docs.extend(multi_hop_docs)

        if not retrieved_docs:
            logging.warning(f"[{qa_id}] No documents found for query: '{search_query}'. Skipping.")
            return None

        context_chunks = []
        provenance = []
        for doc in retrieved_docs[:10]: # Using top 10 docs
            url = doc.get("link")
            snippet = doc.get("snippet")
            if url and snippet:
                context_chunks.append({
                    "index": len(context_chunks) + 1,
                    "title": doc.get("title", "No Title"),
                    "url": url,
                    "passage_text": snippet,
                    "score": 0.0 # Google PSE API doesn't provide a score
                })
                provenance.append(url)
        
        if not context_chunks:
            logging.warning(f"[{qa_id}] No usable context chunks found. Skipping.")
            return None

        contexts_str = "\n\n".join(
            f"CONTEXT {c['index']}:\nURL: {c['url']}\nCONTENT: {c['passage_text']}" for c in context_chunks
        )

        # 3. Grounded Answer Generation
        generation_prompt = GENERATION_PROMPT_TEMPLATE.format(contexts=contexts_str, question=question)
        generated_answer = query_ollama(session, generation_prompt)

        if not generated_answer or "INSUFFICIENT INFORMATION" in generated_answer:
            logging.warning(f"[{qa_id}] Model returned insufficient information. Skipping.")
            return None

        # 4. Verification (Critic Model)
        verifier_prompt = VERIFIER_PROMPT_TEMPLATE.format(
            contexts=contexts_str, question=question, answer=generated_answer
        )
        verifier_response_str = query_ollama(session, verifier_prompt)
        
        verifier_report = {}
        verify_score = 0.0
        if verifier_response_str:
            try:
                start_index = verifier_response_str.find('{')
                end_index = verifier_response_str.rfind('}') + 1
                if start_index != -1 and end_index != -1:
                    json_str = verifier_response_str[start_index:end_index]
                    verifier_report = json.loads(json_str)
                    verify_score = float(verifier_report.get("verify_score", 0.0))
                else:
                    logging.error(f"[{qa_id}] Verifier response did not contain a JSON object.")
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                logging.error(f"[{qa_id}] Failed to parse verifier JSON response: {e}\nResponse: '{verifier_response_str}'")

        # 5. Assemble Final QA Item
        qa_item = {
            "id": f"google-pse-ollama-{qa_id}",
            "question": question,
            "answer": generated_answer,
            "category": section, # Use the section from the input file
            "difficulty": "hard" if is_multi_hop else "medium",
            "multi_hop": is_multi_hop,
            "context_chunks": context_chunks,
            "provenance": list(set(provenance)),
            "verify_score": verify_score,
            "verifier_report": verifier_report,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if verify_score < VERIFY_SCORE_THRESHOLD:
            logging.warning(f"[{qa_id}] Low verification score ({verify_score:.2f}). This item may be of low quality.")

        logging.info(f"[{qa_id}] Successfully generated QA pair with score {verify_score:.2f}.")
        return qa_item

    except Exception as e:
        logging.critical(f"[{qa_id}] An unexpected error occurred in generate_qa_pair: {e}", exc_info=True)
        return None

# --- MAIN ORCHESTRATION ---

def main():
    """Main function to orchestrate the QA dataset generation."""
    logging.info(f"Starting Answer Generation from {INPUT_FILE}...")

    http_session = requests_session_with_retry()
    
    # Check if services are online
    check_service_status(http_session)

    # Read questions from input file
    try:
        questions_df = pd.read_csv(INPUT_FILE)
        questions_to_process = [
            (row['Questions'], row['Tags']) for index, row in questions_df.iterrows()
        ]
        total_questions = len(questions_to_process)
        logging.info(f"Loaded {total_questions} questions from {INPUT_FILE}.")
    except FileNotFoundError:
        logging.error(f"Input file not found: {INPUT_FILE}. Exiting.")
        return
    except Exception as e:
        logging.error(f"Failed to read or parse {INPUT_FILE}: {e}. Exiting.")
        return

    # Resume from existing output file
    processed_questions = set()
    if os.path.exists(OUTPUT_FILE):
        logging.info(f"Resuming from existing file: {OUTPUT_FILE}")
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "question" in data:
                        processed_questions.add(data["question"])
                except (json.JSONDecodeError, KeyError):
                    logging.warning(f"Skipping malformed line in {OUTPUT_FILE}: {line.strip()}")
    
    unprocessed_questions = [
        (q, s) for q, s in questions_to_process if q not in processed_questions
    ]
    
    logging.info(f"Found {len(processed_questions)} already processed questions.")
    logging.info(f"{len(unprocessed_questions)} questions remaining to be processed.")

    logging.info(f"Ollama URL: {OLLAMA_API_URL}")
    logging.info(f"Ollama Model: {OLLAMA_MODEL}")

    if not unprocessed_questions:
        logging.info("All questions have already been processed. Exiting.")
        return

    with tqdm(total=len(unprocessed_questions), desc="Generating Answers") as pbar:
        for question, section in unprocessed_questions:
            try:
                qa_id = str(uuid.uuid4())
                result = generate_qa_pair(http_session, qa_id, question, section)
                
                if result:
                    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                
                pbar.update(1)
                time.sleep(2)  # Sleep to avoid overwhelming services

            except KeyboardInterrupt:
                logging.info("Process in an terrupted by user. Shutting down...")
                break
            except Exception as e:
                logging.critical(f"A critical error occurred in the main loop: {e}", exc_info=True)
                time.sleep(10)

    logging.info(f"Generation complete. Total questions processed in this run: {pbar.n}.")
    logging.info(f"Dataset saved to {OUTPUT_FILE}")
    logging.info(f"Logs saved to {LOG_FILE}")


if __name__ == "__main__":
    main()