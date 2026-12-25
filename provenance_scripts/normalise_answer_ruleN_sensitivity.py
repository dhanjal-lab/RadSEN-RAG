#!/usr/bin/env python3
"""
Stand-alone Answer Normalisation Module
=======================================
Implements Rule N text normalisation as specified in Section 2 of server_doubts30.md:
1. Removes URLs (http://, https://)
2. Removes citation markers: [Source n], Source n, [n], [PMC...], [PMID...]
3. Removes Author-Year patterns: (Author et al., year), Author et al. (year)
4. Removes chat-template special tokens: <|im_start|>, <|im_end|>, [INST], etc.
5. Removes anything after the first invented turn ("User:", "Human:", "Question:")
6. Collapses multiple whitespace characters and trims leading/trailing spaces.

Includes:
- Stand-alone function: normalise_answer(text)
- Step-by-step function: normalise_answer_steps(text)
- 10 unit tests executed on test run.
"""

import re
import sys

def remove_urls(t):
    """Removes URLs while preserving trailing punctuation."""
    def repl(m):
        u = m.group(0)
        trail = ''
        while u and u[-1] in '.,;:)]\'"':
            trail = u[-1] + trail
            u = u[:-1]
        return trail
    return re.sub(r'https?://\S+', repl, t)

REGEX_SOURCE_VERBAL = re.compile(r'\bSources?\s*(?::|\b)\s*[0-9,\s\-]+|\b(?:Source|Context|Document|Passage|Chunk)\s*\d+\b', re.IGNORECASE)
REGEX_BRACKET_CITES = re.compile(r'\[(?:Source\s*)?[0-9,\s\-PMCpmcPMIDpmid:]+\]')
REGEX_PMID = re.compile(r'\bPMID:?\s*\d+\b', re.IGNORECASE)

# Author-year patterns with unicode word character support
REGEX_AUTHOR_YEAR = re.compile(
    r'\([^\)]*?(?:et\s+al\.?|and|&)[^\)]*?,\s*(?:19|20)\d{2}[a-z]?\)'
    r'|\b[\w\-]+(?:\s+(?:et\s+al\.?|and\s+[\w\-]+|&\s+[\w\-]+))?\s*[\(\[]?(?:19|20)\d{2}[a-z]?[\)\]]?'
)

# Chat-template special tokens including header tags and role labels
REGEX_CHAT_TOKENS = re.compile(
    r'(?:<\|im_start\|>(?:assistant|system|user)?\s*|<\|im_end\|>|<s>|</s>|\[INST\]|\[/INST\]|<\|eot_id\|>|<\|start_header_id\|>(?:assistant|system|user)?<\|end_header_id\|>)',
    re.IGNORECASE
)

# Invented turns
REGEX_INVENTED_TURNS = re.compile(r'(?:\n|^)\s*(?:User:|Human:|Question:)', re.IGNORECASE)

def normalise_answer(text):
    """Normalize answer text by removing citations, URLs, chat tokens, and invented turns."""
    if text is None:
        return ""
    t = str(text)
    if not t.strip() or t.lower() == "nan":
        return ""

    # Step 1: Remove chat template tokens
    t = REGEX_CHAT_TOKENS.sub('', t)

    # Step 2: Cut after first invented turn
    parts = REGEX_INVENTED_TURNS.split(t)
    if parts:
        t = parts[0]

    # Step 3: Remove URLs
    t = remove_urls(t)

    # Step 4: Remove bracket citations [n], [Source n], [PMC...], [PMID...]
    t = REGEX_BRACKET_CITES.sub('', t)

    # Step 5: Remove verbal citation markers (Source n, PMID n)
    t = REGEX_SOURCE_VERBAL.sub('', t)
    t = REGEX_PMID.sub('', t)

    # Step 6: Remove Author-Year patterns
    t = REGEX_AUTHOR_YEAR.sub('', t)

    # Step 7: Collapse whitespace
    t = " ".join(t.split()).strip()
    return t

def normalise_answer_steps(text):
    """Applies normalisation step by step and returns flags for which steps modified the text."""
    if text is None:
        return "", {}
    t = str(text)
    if not t.strip() or t.lower() == "nan":
        return "", {"empty": True}

    steps_changed = {}

    # Step 1: Chat tokens
    t1 = REGEX_CHAT_TOKENS.sub('', t)
    steps_changed['chat_tokens_removed'] = (t1 != t)

    # Step 2: Invented turns
    parts = REGEX_INVENTED_TURNS.split(t1)
    t2 = parts[0] if parts else t1
    steps_changed['invented_turns_cut'] = (t2 != t1)

    # Step 3: URLs
    t3 = remove_urls(t2)
    steps_changed['url_removed'] = (t3 != t2)

    # Step 4: Bracket citations
    t4 = REGEX_BRACKET_CITES.sub('', t3)
    steps_changed['bracket_cites_removed'] = (t4 != t3)

    # Step 5: Verbal citations
    t5 = REGEX_SOURCE_VERBAL.sub('', t4)
    t5 = REGEX_PMID.sub('', t5)
    steps_changed['verbal_cites_removed'] = (t5 != t4)

    # Step 6: Author-Year
    t6 = REGEX_AUTHOR_YEAR.sub('', t5)
    steps_changed['author_year_removed'] = (t6 != t5)

    # Step 7: Whitespace collapse
    t7 = " ".join(t6.split()).strip()
    steps_changed['whitespace_collapsed'] = (t7 != t6)

    steps_changed['any_change'] = (t7 != t)
    return t7, steps_changed

# 10 Unit Tests
def run_unit_tests():
    print("Running 10 Unit Tests for normalise_answer.py...")
    tests = [
        # Test 1: Bracket citations [1], [2, 3]
        (
            "Aging impairs hematopoietic stem cell regeneration [1]. Further decline occurs in lymphoid bias [2, 3].",
            "Aging impairs hematopoietic stem cell regeneration . Further decline occurs in lymphoid bias ."
        ),
        # Test 2: Source n and [Source n]
        (
            "Radiation causes DNA double strand breaks. Source: Source 1. See also [Source 2].",
            "Radiation causes DNA double strand breaks. . See also ."
        ),
        # Test 3: URLs
        (
            "Evidence can be found at https://www.aging-us.com/article/206226/text and http://ncbi.nlm.nih.gov.",
            "Evidence can be found at and ."
        ),
        # Test 4: Author-Year citations (Smith et al., 2020)
        (
            "Telomere attrition limits cellular lifespan (Lopez-Otin et al., 2013). As shown by Rossi et al. (2008), stem cells decline.",
            "Telomere attrition limits cellular lifespan . As shown by , stem cells decline."
        ),
        # Test 5: Chat template tokens
        (
            "<|im_start|>assistant\nClonal hematopoiesis increases with age.<|im_end|>",
            "Clonal hematopoiesis increases with age."
        ),
        # Test 6: Invented turns cut-off
        (
            "Hematopoietic stem cells reside in the bone marrow niche.\n\nUser: How does radiation affect this?\nAssistant: Radiation causes DNA damage.",
            "Hematopoietic stem cells reside in the bone marrow niche."
        ),
        # Test 7: Combined citations, URLs, and tokens
        (
            "<|im_start|>assistant\nNKG2D expression increases with aging [4]. Source 1. URL: https://pubmed.gov/12345.<|im_end|>",
            "NKG2D expression increases with aging . . URL: ."
        ),
        # Test 8: Multiple whitespace collapse
        (
            "Word1     Word2 \n\n   Word3\t\tWord4.",
            "Word1 Word2 Word3 Word4."
        ),
        # Test 9: Empty and NaN strings
        (
            "",
            ""
        ),
        # Test 10: Clean answer without citations remains unchanged
        (
            "Peripheral blood dendritic cell frequencies vary across the human lifespan.",
            "Peripheral blood dendritic cell frequencies vary across the human lifespan."
        )
    ]

    passed = 0
    for idx, (inp, expected) in enumerate(tests, 1):
        actual = normalise_answer(inp)
        if actual == expected:
            print(f"  Test {idx:2d}: PASS")
            passed += 1
        else:
            print(f"  Test {idx:2d}: FAIL")
            print(f"    Input:    {repr(inp)}")
            print(f"    Expected: {repr(expected)}")
            print(f"    Actual:   {repr(actual)}")

    print(f"\nUnit Tests Summary: {passed} / {len(tests)} passed.")
    assert passed == len(tests), f"Failed {len(tests) - passed} unit tests!"
    return passed == len(tests)

if __name__ == "__main__":
    success = run_unit_tests()
    if not success:
        sys.exit(1)
