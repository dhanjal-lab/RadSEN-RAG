import os
import re
import nltk
import torch
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import matplotlib.pyplot as plt
from rouge_score import rouge_scorer
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score_calc

# AUTHORITATIVE MODEL LIST AND ORDER
MODEL_LIST_DF = pd.read_csv('publication_ready_assets/tables/final_model_list.csv')
ORDERED_MODELS = MODEL_LIST_DF['Model Name'].tolist()

def clean_text(text):
    """Clean text for metric alignment."""
    if pd.isna(text): return ""
    text = str(text)
    # Strip split-header evidence blocks
    if "**Evidence**" in text:
        text = text.split("**Evidence**")[0]
    # Strip citation patterns
    text = re.sub(r'\(?Source\s*\d+\)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Source\s*\d+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'PMID:\s*\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calculate_row_metrics(args):
    """Worker function for parallel traditional metric calculation."""
    idx, golden, generated = args
    if not generated or str(generated).strip() == "":
        return idx, 0.0, 0.0, 0.0
    
    # ROUGE
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rl = scorer.score(golden, generated)['rougeL'].fmeasure
    
    # BLEU
    ref_tokens = word_tokenize(golden.lower())
    gen_tokens = word_tokenize(generated.lower())
    cc = SmoothingFunction()
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=cc.method1)
    
    # METEOR
    met = meteor_score([ref_tokens], gen_tokens)
    
    return idx, rl, bleu, met

def process_file(file_path):
    """Process a single model CSV and calculate all metrics."""
    filename = os.path.basename(file_path)
    if "Fewshot" in file_path: shot_type = "Fewshot"
    elif "Zeroshot" in file_path: shot_type = "Zeroshot"
    elif "Baselines" in file_path: shot_type = "Baseline"
    else: shot_type = "Unknown"

    model_name = filename.replace("answers_", "").replace(".csv", "")
    
    if model_name not in ORDERED_MODELS:
        return []

    df = pd.read_csv(file_path)
    df['golden_clean'] = df['golden_answer'].apply(clean_text)
    df['gen_clean'] = df['generated_answer'].apply(clean_text)
    
    # Traditional Metrics (Parallel)
    tasks = [(i, row['golden_clean'], row['gen_clean']) for i, row in df.iterrows()]
    with Pool(processes=max(1, cpu_count()-1)) as pool:
        results = list(tqdm(pool.imap(calculate_row_metrics, tasks), total=len(tasks), desc=f"Traditional: {model_name} ({shot_type})", leave=False))
    
    results.sort(key=lambda x: x[0])
    df['rouge_l'] = [r[1] for r in results]
    df['bleu'] = [r[2] for r in results]
    df['meteor'] = [r[3] for r in results]
    
    # BERTScore (GPU)
    print(f"Calculating BERTScore for {model_name} ({shot_type}) on GPU...")
    P, R, F1 = bert_score_calc(df['gen_clean'].tolist(), df['golden_clean'].tolist(), 
                               lang="en", device='cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
    df['bert_score'] = F1.tolist()
    
    # Save individual metric file for consolidation
    individual_metrics_dir = "rerf/analysis/05_evaluation/generation_plots/individual_metrics"
    os.makedirs(individual_metrics_dir, exist_ok=True)
    df.to_csv(os.path.join(individual_metrics_dir, f"{model_name}_{shot_type.lower()}_individual_metrics.csv"), index=False)

    plot_data = []
    for i, row in df.iterrows():
        plot_data.append({
            'model_name': model_name,
            'shot_type': shot_type,
            'question_idx': i,
            'rouge_l': row['rouge_l'],
            'bleu': row['bleu'],
            'meteor': row['meteor'],
            'bert_score': row['bert_score']
        })
    return plot_data

def main():
    base_dir = "rerf/analysis/08_final_results/model_outputs_annotated"
    output_dir = "rerf/analysis/05_evaluation/generation_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    import glob
    csv_files = glob.glob(os.path.join(base_dir, "**/*.csv"), recursive=True)
    all_data = []
    
    print(f"Starting Final Evaluation for {len(csv_files)} authorized configurations...")
    for f in tqdm(csv_files, desc="Models"):
        all_data.extend(process_file(f))
        
    all_df = pd.DataFrame(all_data)
    
    # Save RAW plotting results
    master_points_file = os.path.join(output_dir, "consolidated_individual_metrics_all_points.csv")
    all_df.to_csv(master_points_file, index=False)
    print(f"Archived raw metrics for all 48 configs: {master_points_file}")

    # Plotting
    sns.set_theme(style="ticks")
    sns.set_palette("deep")
    plt.rcParams.update({"font.family": "serif", "figure.dpi": 600})

    # Custom colors as requested: Blue for Fewshot, Green for Zeroshot, and Orange for Baseline
    palette = {
        'Fewshot': '#4C72B0', 
        'Zeroshot': '#55A868', 
        'Baseline': '#DD8452' 
    }

    metrics = [
        ('bert_score', 'BERTScore', 0.65, 0.95, 0.05),
        ('rouge_l', 'ROUGE-L', 0.0, 0.50, 0.05),
        ('bleu', 'BLEU', 0.0, 0.20, 0.02),
        ('meteor', 'METEOR', 0.0, 0.45, 0.05)
    ]

    for metric, label, ymin, ymax, step in metrics:
        plt.figure(figsize=(18, 11))

        sns.boxplot(data=all_df, x='model_name', y=metric, hue='shot_type', 
                    order=ORDERED_MODELS, showfliers=False, linewidth=1.5, palette=palette,
                    showmeans=True, meanprops={"marker":"d","markerfacecolor":"red", "markeredgecolor":"white", "markersize":"5"})

        
        sns.stripplot(data=all_df, x='model_name', y=metric, hue='shot_type',
                      order=ORDERED_MODELS, dodge=True, jitter=0.2, color='black', size=2.0, alpha=0.6, legend=False)

        plt.title(f'Comparative Performance: {label}', fontsize=20, fontweight='bold', pad=30)
        plt.xlabel('Model Architecture', fontsize=14, fontweight='semibold')
        plt.ylabel(f'{label} Score', fontsize=14, fontweight='semibold')
        plt.xticks(rotation=90, ha='center', fontsize=10, fontweight='bold')
        
        plt.ylim(ymin, ymax)
        plt.yticks(np.arange(ymin, ymax + 0.01, step), fontsize=10)

        plt.grid(True, axis='y', linestyle='--', alpha=0.3)
        plt.legend(title='Benchmarking Condition', loc='upper right', frameon=True, shadow=True, fontsize=11)
        plt.tight_layout()
        
        save_path = f"{output_dir}/{metric}_boxplot_individual_points.png"
        plt.savefig(save_path, dpi=600)
        print(f"Generated high-res plot (600 DPI): {save_path}")
        plt.close()

if __name__ == "__main__":
    main()
