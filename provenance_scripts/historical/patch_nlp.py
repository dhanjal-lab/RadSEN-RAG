import re

eval_new = "<HOME>"
with open(eval_new, 'r') as f: code = f.read()

# Add penalty to NLP metrics loop in evaluate_new_data.py
patch = """
                    import re
                    refusal_regex = re.compile(r"(as an ai|i am an ai|i cannot|i am sorry|i'm sorry|don't have the capability|do not have the capability|language model)", re.IGNORECASE)
                    if refusal_regex.search(str(ans)):
                        rouge_l, bleu, meteor, b_score = 0.0, 0.0, 0.0, 0.0
                    else:
"""
# Replace the assignment block with the patch
code = code.replace('rouge_l = rouge.compute(predictions=[ans], references=[ref])["rougeL"]', patch + '                        rouge_l = rouge.compute(predictions=[ans], references=[ref])["rougeL"]')
# Also indent the rest of the block
code = code.replace('bleu = sacrebleu.corpus_bleu([ans], [[ref]]).score / 100', '                        bleu = sacrebleu.corpus_bleu([ans], [[ref]]).score / 100')
code = code.replace('meteor = meteor_scorer.compute(predictions=[ans], references=[ref])["meteor"]', '                        meteor = meteor_scorer.compute(predictions=[ans], references=[ref])["meteor"]')
code = code.replace('b_score = score([ans], [ref], lang="en", verbose=False)[2].item()', '                        b_score = score([ans], [ref], lang="en", verbose=False)[2].item()')
with open(eval_new, 'w') as f: f.write(code)
