#!/usr/bin/env python3
"""
RadSEN-RAG: Stage 4 Generation - Round 19 Instruction-Preserving Re-Run Harness
=============================================================================
Re-runs the 10 affected prompt sets per Section 1 of documentation/server_doubts19.md:
1. Models:
   - deepseek-ai_deepseek-llm-7b-chat
   - ContactDoctor_Bio-Medical-Llama-3-8B
   - stanford-crfm_BioMedLM
   - microsoft_BioGPT-Large
   - microsoft_BioGPT-Large-PubMedQA
2. Conditions: zero_shot, few_shot (147 questions each = 1,470 answers total).
3. Prompt policy strictly enforced:
   (1) instructions, (2) few-shot examples (few-shot only), (3) whole retrieved passages in rank order,
   (4) question, (5) answer cue.
4. Token budget = context_window - max_new_tokens.
5. Lowest-ranked whole passages dropped until prompt fits; fallback slice top passage if 0 fit.
6. Every row saves: chunk_ids_included, num_passages, prompt_tokens, fits_context=1.
7. Resumable; saves outputs in documentation/pull/round19/generation/.
"""

import os
import sys
import gc
import time
import argparse
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

# Environment settings
HF_CACHE = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

WORKSPACE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
CHUNKS_FILE = os.path.join(WORKSPACE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
OUT_GEN_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round19/generation")
LOG_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round19/command_outputs")
os.makedirs(OUT_GEN_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

MODEL_CONFIGS = {
    "deepseek-ai_deepseek-llm-7b-chat": {
        "repo_path": HF_CACHE + "/hub/models--deepseek-ai--deepseek-llm-7b-chat/snapshots/afbda8b347ec881666061fa67447046fc5164ec8",
        "model_type": "instruct",
        "context_window": 4096,
        "max_new_tokens": 512,
        "token_budget": 3584,
        "quantization": "4bit",
        "max_top_k": {"zero_shot": 10, "few_shot": 10},
        "temperature": {"zero_shot": 0.1, "few_shot": 0.1}
    },
    "ContactDoctor_Bio-Medical-Llama-3-8B": {
        "repo_path": HF_CACHE + "/hub/models--ContactDoctor--Bio-Medical-Llama-3-8B/snapshots/d71486ab8c920f34afe37ec8a21c2035b83d7b2d",
        "model_type": "instruct",
        "context_window": 8192,
        "max_new_tokens": 512,
        "token_budget": 7680,
        "quantization": "4bit",
        "max_top_k": {"zero_shot": 10, "few_shot": 10},
        "temperature": {"zero_shot": 0.1, "few_shot": 0.1}
    },
    "stanford-crfm_BioMedLM": {
        "repo_path": HF_CACHE + "/hub/models--stanford-crfm--BioMedLM/snapshots/3e1a0abb814b8398bc34b4b6680ecf2c26d6a66f",
        "model_type": "completion",
        "context_window": 1024,
        "max_new_tokens": 300,
        "token_budget": 724,
        "quantization": "float16",
        "max_top_k": {"zero_shot": 3, "few_shot": 3},
        "temperature": {"zero_shot": 0.2, "few_shot": 0.1}
    },
    "microsoft_BioGPT-Large": {
        "repo_path": HF_CACHE + "/hub/models--microsoft--BioGPT-Large/snapshots/c6a5136a91c5e3150d9f05ab9d33927a3210a22e",
        "model_type": "completion",
        "context_window": 2048,
        "max_new_tokens": 300,
        "token_budget": 1748,
        "quantization": "float16",
        "max_top_k": {"zero_shot": 10, "few_shot": 3},
        "temperature": {"zero_shot": 0.2, "few_shot": 0.1}
    },
    "microsoft_BioGPT-Large-PubMedQA": {
        "repo_path": HF_CACHE + "/hub/models--microsoft--BioGPT-Large-PubMedQA/snapshots/39c04fb31dfc8094b0f04c7bb7973cf612606c0c",
        "model_type": "completion",
        "context_window": 2048,
        "max_new_tokens": 300,
        "token_budget": 1748,
        "quantization": "float16",
        "max_top_k": {"zero_shot": 10, "few_shot": 10},
        "temperature": {"zero_shot": 0.2, "few_shot": 0.1}
    }
}

INSTRUCT_SYSTEM_PROMPT = (
    "You are an expert scientific assistant specializing in immunology and radiation effects. "
    "Use the provided context to answer the user's question accurately and comprehensively. "
    "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate. "
    "If the context does not contain enough information to answer the question, state that you don't know."
)

INSTRUCT_FEWSHOT_EXEMPLARS = (
    "### Examples:\n"
    "Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?\n"
    "Answer: Aging in humans is associated with a decline in the overall number of circulating hematopoietic stem and progenitor cells (cHSPCs). Studies of peripheral blood have shown that the total cHSPC count drops with age, while the remaining cells become enriched for primitive, lymphoid- and erythroid-biased subpopulations. Source: Source 1.\n\n"
    "Question: Are peripheral blood dendritic cell frequencies altered with age in humans?\n"
    "Answer: Peripheral blood dendritic cell (DC) frequencies are not static throughout life; they vary with age. Several studies report that the proportion of plasmacytoid and myeloid DC subsets changes from early childhood to adulthood, with noticeable declines as individuals age. Source: Source 2.\n\n"
)

COMPLETION_INSTRUCTION = (
    "Given the context information below and not prior knowledge, answer the question accurately and comprehensively. "
    "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate."
)

COMPLETION_FEWSHOT_EXEMPLARS = (
    "Example 1:\n"
    "Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?\n"
    "Answer: Aging in humans is associated with a decline in cHSPC counts. Studies show total count drops with age. Source: Source 1.\n\n"
    "Example 2:\n"
    "Question: Are peripheral blood dendritic cell frequencies altered with age in humans?\n"
    "Answer: DC frequencies vary with age. Several studies report changes from early childhood to adulthood. Source: Source 2.\n\n"
)


class InstructionPreservingPromptBuilder:
    def __init__(self, model_key, tokenizer):
        self.spec = MODEL_CONFIGS[model_key]
        self.model_type = self.spec["model_type"]
        self.context_window = self.spec["context_window"]
        self.max_new_tokens = self.spec["max_new_tokens"]
        self.token_budget = self.spec["token_budget"]
        self.tokenizer = tokenizer

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def assemble(self, question, passages_list, condition="zero_shot"):
        is_fewshot = (condition.lower() == "few_shot" or condition.lower() == "fewshot")
        if self.model_type == "instruct":
            sys_block = f"<|im_start|>system\n{INSTRUCT_SYSTEM_PROMPT}<|im_end|>\n"
            user_start = "<|im_start|>user\n"
            fs_block = INSTRUCT_FEWSHOT_EXEMPLARS if is_fewshot else ""
            if passages_list:
                ctx_block = "Context:\n" + "\n\n".join([f"Source {i+1} ({p.get('source', '')}):\n{p.get('text', '')}" for i, p in enumerate(passages_list)])
            else:
                ctx_block = "Context:\n"
            q_block = f"\n\nQuestion: {question}<|im_end|>\n"
            cue_block = "<|im_start|>assistant\n"
            return f"{sys_block}{user_start}{fs_block}{ctx_block}{q_block}{cue_block}"
        else:
            instr_block = COMPLETION_INSTRUCTION + "\n\n"
            fs_block = COMPLETION_FEWSHOT_EXEMPLARS if is_fewshot else ""
            if passages_list:
                ctx_block = "Context:\n" + "\n\n".join([f"Source {i+1} ({p.get('source', '')}):\n{p.get('text', '')}" for i, p in enumerate(passages_list)])
            else:
                ctx_block = "Context:\n"
            q_block = f"\n\nQuestion: {question}\n"
            cue_block = "Answer:"
            return f"{instr_block}{fs_block}{ctx_block}{q_block}{cue_block}"

    def build_prompt_with_budget(self, question, passages, chunk_ids, condition="zero_shot"):
        m = len(passages)
        # Phase 1: Whole passage dropping from lowest rank
        while m > 0:
            prompt = self.assemble(question, passages[:m], condition=condition)
            n_tokens = self.count_tokens(prompt)
            if n_tokens <= self.token_budget:
                return {
                    "prompt": prompt,
                    "prompt_tokens": n_tokens,
                    "chunk_ids_included": chunk_ids[:m],
                    "num_passages": m,
                    "fits_context": 1,
                    "fallback_used": 0
                }
            m -= 1

        # Phase 2: If 0 whole passages fit, include first N tokens of top-ranked passage
        top_passage = passages[0] if passages else {"text": "", "source": ""}
        top_id = chunk_ids[0] if chunk_ids else "none"

        base_prompt = self.assemble(question, [{"text": "", "source": top_passage.get("source", "")}], condition=condition)
        base_tokens = self.count_tokens(base_prompt)
        allowed_tokens = max(10, self.token_budget - base_tokens)

        p1_ids = self.tokenizer.encode(top_passage.get("text", ""), add_special_tokens=False)[:allowed_tokens]
        truncated_text = self.tokenizer.decode(p1_ids, skip_special_tokens=True)

        prompt = self.assemble(question, [{"text": truncated_text, "source": top_passage.get("source", "")}], condition=condition)
        n_tokens = self.count_tokens(prompt)
        while n_tokens > self.token_budget and len(truncated_text) > 20:
            truncated_text = truncated_text[:-20]
            prompt = self.assemble(question, [{"text": truncated_text, "source": top_passage.get("source", "")}], condition=condition)
            n_tokens = self.count_tokens(prompt)

        fits = int((n_tokens + self.max_new_tokens) <= self.context_window)
        assert fits == 1, f"Context overflow on fallback: {n_tokens} + {self.max_new_tokens} > {self.context_window}"

        return {
            "prompt": prompt,
            "prompt_tokens": n_tokens,
            "chunk_ids_included": [top_id],
            "num_passages": 1,
            "fits_context": 1,
            "fallback_used": 1
        }


def load_model_and_tokenizer(model_key, device="cuda:0"):
    spec = MODEL_CONFIGS[model_key]
    repo_path = spec["repo_path"]
    print(f"\n[Model Loader] Loading tokenizer for {model_key}...")
    tokenizer = AutoTokenizer.from_pretrained(repo_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[Model Loader] Loading model weights for {model_key} on {device} ({spec['quantization']})...")
    t0 = time.time()
    if spec["quantization"] == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo_path,
            quantization_config=bnb_config,
            device_map={"": 0} if "cuda" in device else None,
            local_files_only=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            repo_path,
            torch_dtype=torch.float16,
            local_files_only=True
        ).to(device)

    model.eval()
    print(f"[Model Loader] {model_key} loaded in {time.time()-t0:.2f}s.")
    return model, tokenizer


def run_generation_set(model_key, condition, model, tokenizer, chunks_dict, device="cuda:0"):
    spec = MODEL_CONFIGS[model_key]
    out_csv = os.path.join(OUT_GEN_DIR, f"answers_{model_key}_{condition}.csv")

    # Load existing results if resuming
    existing_q_nums = set()
    rows = []
    if os.path.exists(out_csv):
        try:
            prev_df = pd.read_csv(out_csv)
            if len(prev_df) == 147:
                print(f"Set {model_key} [{condition}] already 100% complete ({len(prev_df)} rows). Skipping.")
                return prev_df
            rows = prev_df.to_dict("records")
            existing_q_nums = set(int(r["Question_Number"]) for r in rows)
            print(f"Resuming {model_key} [{condition}]: {len(existing_q_nums)} questions already done.")
        except Exception as e:
            print(f"Could not read existing file: {e}")

    shot_folder = "Zeroshot" if condition == "zero_shot" else "Fewshot"
    ann_file = f"analysis/08_final_results/model_outputs_annotated/{shot_folder}/answers_{model_key}.csv"
    df_ann = pd.read_csv(ann_file)

    builder = InstructionPreservingPromptBuilder(model_key, tokenizer)
    max_top_k = spec["max_top_k"][condition]
    temp = spec["temperature"][condition]
    max_new_tokens = spec["max_new_tokens"]

    print(f"\n>>> Running Generation: {model_key} | Condition: {condition} | N={len(df_ann)} questions")
    print(f"    Temperature: {temp} | Max New Tokens: {max_new_tokens} | Token Budget: {spec['token_budget']}")

    pbar = tqdm(total=len(df_ann), desc=f"{model_key} [{condition}]")
    pbar.update(len(existing_q_nums))

    for idx, row in df_ann.iterrows():
        q_num = idx + 1
        if q_num in existing_q_nums:
            continue

        q = row["question"]
        golden = row.get("golden_answer", "")
        raw_cids = str(row.get("Retrieved_Chunk_IDs", "")).split("|")
        cand_cids = raw_cids[:max_top_k]
        cand_passages = [chunks_dict.get(cid, {"text": "", "source": ""}) for cid in cand_cids]

        # Build prompt under instruction-preserving policy
        prompt_res = builder.build_prompt_with_budget(q, cand_passages, cand_cids, condition=condition)
        full_prompt = prompt_res["prompt"]

        # Tokenize and generate
        inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        gen_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

        # Build row
        rec = {
            "Model": model_key,
            "Condition": condition,
            "Question_Number": q_num,
            "Question": q,
            "Golden_Answer": golden,
            "Generated_Answer": gen_text,
            "chunk_ids_included": "|".join(prompt_res["chunk_ids_included"]),
            "num_passages": prompt_res["num_passages"],
            "prompt_tokens": prompt_res["prompt_tokens"],
            "fits_context": prompt_res["fits_context"],
            "fallback_used": prompt_res["fallback_used"]
        }
        rows.append(rec)
        pbar.update(1)

        # Periodic checkpoint
        if len(rows) % 10 == 0 or len(rows) == len(df_ann):
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    pbar.close()
    final_df = pd.DataFrame(rows)
    final_df.to_csv(out_csv, index=False)
    print(f"Completed and saved: {out_csv} ({len(final_df)} rows).")
    return final_df


def main():
    parser = argparse.ArgumentParser(description="RadSEN-RAG Round 19 Instruction-Preserving Generation")
    parser.add_argument("--model", type=str, default=None, help="Target model key (default: all 5 models)")
    parser.add_argument("--condition", type=str, default=None, choices=["zero_shot", "few_shot"], help="Target condition")
    parser.add_argument("--device", type=str, default="cuda:0", help="Compute device (cuda:0 or cpu)")
    args = parser.parse_args()

    print("=" * 80)
    print("RadSEN-RAG ROUND 19: RE-RUN OF TRUNCATED / OVER-LENGTH PROMPT SETS")
    print(f"Device: {args.device}")
    print("=" * 80)

    if "cpu" in args.device:
        torch.set_num_threads(16)
        print("Configured PyTorch CPU threads: 16")

    print("Loading all_chunks.parquet...")
    chunks_df = pd.read_parquet(CHUNKS_FILE)
    chunks_dict = {str(row["chunk_id"]): {"text": str(row["text"]), "source": str(row.get("source", ""))}
                   for _, row in chunks_df.iterrows()}
    print(f"Loaded {len(chunks_dict)} chunks.")

    models_to_run = [args.model] if args.model else list(MODEL_CONFIGS.keys())
    conditions_to_run = [args.condition] if args.condition else ["zero_shot", "few_shot"]

    for m_key in models_to_run:
        print(f"\n{'#'*80}\nPROCESSING MODEL: {m_key}\n{'#'*80}")
        model, tokenizer = load_model_and_tokenizer(m_key, device=args.device)

        for cond in conditions_to_run:
            run_generation_set(m_key, cond, model, tokenizer, chunks_dict, device=args.device)

        # Free memory between models
        print(f"Unloading {m_key} and clearing VRAM...")
        del model
        del tokenizer
        gc.collect()
        if "cuda" in args.device:
            torch.cuda.empty_cache()
            print(f"Free VRAM: {torch.cuda.mem_get_info()[0]/(1024**3):.2f} GB")

    print("\n" + "=" * 80)
    print("ALL 10 GENERATION SETS SUCCESSFULLY COMPLETED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
