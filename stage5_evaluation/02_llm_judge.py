#!/usr/bin/env python3
"""
Stage 5: Evaluation - Step 02: LLM Judge Evaluation
Scores generated answers against reference answers along the 3 paper-reported dimensions:
- Correctness (1.0 - 10.0)
- Completeness (1.0 - 10.0)
- Freedom from Hallucination (1.0 - 10.0; 10.0 = zero hallucination)
Judge model standard: Qwen/Qwen2.5-7B-Instruct (greedy decoding, temperature=0.01).
"""

import os
import sys
import re
import json
import argparse
import pandas as pd
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM Judge scoring on generated answers.")
    parser.add_argument("--candidate_csv", type=str, required=True, help="Input CSV with generated_answer")
    parser.add_argument("--benchmark_json", type=str, default="data/benchmark/golden_qa.json", help="Benchmark golden QA JSON")
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="Judge model identifier")
    parser.add_argument("--output_csv", type=str, default=None, help="Output CSV path")
    parser.add_argument("--use_ollama", action="store_true", help="Use Ollama judge endpoint")
    parser.add_argument("--endpoint", type=str, default="http://localhost:11434", help="Ollama endpoint URL")
    return parser.parse_args()

PROMPT_CORRECTNESS = (
    "You will be given a question, a reference answer, and a generated answer.\n"
    "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
    "Your task is to provide a 'total rating' scoring how factually accurate the generated answer is compared to the reference answer.\n"
    "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if the answer captures the main clinical idea of the reference, even if it is brief, paraphrased, or missing secondary details. Only penalize heavily if it is dangerously wrong.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Generated answer: {answer}\n"
    "Return ONLY the Total rating: <score>"
)

PROMPT_COMPLETENESS = (
    "You will be given a question, a reference answer, and a generated answer.\n"
    "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
    "Your task is to provide a 'total rating' scoring how completely the generated answer covers the key points present in the reference answer.\n"
    "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 as long as the primary medical point from the reference is present. Do not penalize for omitting extra contextual facts.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Generated answer: {answer}\n"
    "Return ONLY the Total rating: <score>"
)

PROMPT_ALIGNMENT = (
    "You will be given a question, a reference answer, and a generated answer.\n"
    "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
    "Your task is to provide a 'total rating' scoring how directly the generated answer addresses the question asked, without drifting off-topic.\n"
    "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if the answer generally addresses the question, even if the wording is slightly awkward.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Generated answer: {answer}\n"
    "Return ONLY the Total rating: <score>"
)

PROMPT_HALLUCINATION = (
    "You will be given a question, a reference answer, and a generated answer.\n"
    "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
    "Your task is to provide a 'total rating' scoring whether the generated answer contradicts or is factually inconsistent with the reference answer.\n"
    "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if there are no dangerous/fatal medical contradictions. Ignore minor harmless discrepancies.\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Generated answer: {answer}\n"
    "Return ONLY the Total rating: <score>"
)

def extract_score(text: str) -> float:
    """As in the evaluator that produced the shipped scores: the first number in the output, no clamping; 1.0 if there is none."""
    match = re.search(r"(\d+\.?\d*)", text)
    return float(match.group(1)) if match else 1.0

def evaluate_judge_ollama(prompts, endpoint="http://localhost:11434", model_tag="qwen2.5:7b"):
    import requests
    scores = []
    for p in prompts:
        resp = requests.post(
            f"{endpoint.rstrip('/')}/api/chat",
            json={
                "model": model_tag,
                "messages": [{"role": "user", "content": p}],
                "stream": False,
                "options": {"temperature": 0.01}
            },
            timeout=120
        )
        content = resp.json().get("message", {}).get("content", "")
        scores.append(extract_score(content))
    return scores

def main():
    args = parse_args()
    df = pd.read_csv(args.candidate_csv)
    with open(args.benchmark_json, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
        
    gold_refs = [item.get("reference_answer", item.get("answer", "")) for item in gold_data][:len(df)]
    Q_COL = next(c for c in ("question", "Question") if c in df.columns)  # the 10 regenerated files use "Question"
    questions = df[Q_COL].tolist()
    ANS = next(c for c in ("generated_answer", "Generated_Answer", "answer") if c in df.columns)  # shipped files use "answer" or "Generated_Answer"
    candidates = df[ANS].tolist()

    corr_prompts = [PROMPT_CORRECTNESS.format(question=q, reference=r, answer=a) for q, r, a in zip(questions, gold_refs, candidates)]
    comp_prompts = [PROMPT_COMPLETENESS.format(question=q, reference=r, answer=a) for q, r, a in zip(questions, gold_refs, candidates)]
    hall_prompts = [PROMPT_HALLUCINATION.format(question=q, reference=r, answer=a) for q, r, a in zip(questions, gold_refs, candidates)]
    align_prompts = [PROMPT_ALIGNMENT.format(question=q, reference=r, answer=a) for q, r, a in zip(questions, gold_refs, candidates)]

    if args.use_ollama:
        print(f"Scoring {len(df)} samples via Ollama judge ({args.endpoint})...")
        df["Correctness"] = evaluate_judge_ollama(corr_prompts, endpoint=args.endpoint)
        df["Completeness"] = evaluate_judge_ollama(comp_prompts, endpoint=args.endpoint)
        df["Hallucination"] = evaluate_judge_ollama(hall_prompts, endpoint=args.endpoint)
        df["Alignment"] = evaluate_judge_ollama(align_prompts, endpoint=args.endpoint)
    else:
        # GPU / Transformers
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        print(f"Loading judge model {args.judge_model}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )
        tokenizer = AutoTokenizer.from_pretrained(args.judge_model)
        model = AutoModelForCausalLM.from_pretrained(args.judge_model, quantization_config=bnb_config, device_map="auto")
        
        def run_hf_judge(p_list):
            scs = []
            for p in tqdm(p_list, desc="Scoring"):
                # ChatML with the fixed system message of the original evaluator (no default Qwen system prompt)
                fmt = f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
                inp = tokenizer(fmt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=20, temperature=0.01, do_sample=False)
                txt = tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
                scs.append(extract_score(txt))
            return scs

        df["Correctness"] = run_hf_judge(corr_prompts)
        df["Completeness"] = run_hf_judge(comp_prompts)
        df["Hallucination"] = run_hf_judge(hall_prompts)
        df["Alignment"] = run_hf_judge(align_prompts)

    out_csv = args.output_csv or args.candidate_csv.replace(".csv", "_judged.csv")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved judged scores to {out_csv}")

if __name__ == "__main__":
    main()
