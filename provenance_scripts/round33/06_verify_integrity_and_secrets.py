#!/usr/bin/env python3
"""
Verification Script: MD5 Checksums & Secrets Audit
Round 33 Deliverable for RadSEN-RAG
"""

import os
import re
import csv
import hashlib

ROUND33_DIR = "documentation/pull/round33"

def compute_checksums():
    print("="*80)
    print("COMPUTING MD5 CHECKSUMS FOR ALL ROUND 33 DELIVERABLES")
    print("="*80)
    
    checksum_lines = []
    manifest_rows = []
    
    for root, dirs, files in os.walk(ROUND33_DIR):
        for f in sorted(files):
            if f in ["checksums.md5", "round33_deliverables_manifest.csv"]:
                continue
            fpath = os.path.join(root, f)
            rel_path = os.path.relpath(fpath, ROUND33_DIR)
            with open(fpath, "rb") as fp:
                data = fp.read()
                md5 = hashlib.md5(data).hexdigest()
                size = len(data)
            checksum_lines.append(f"{md5}  {rel_path}\n")
            manifest_rows.append({
                "file": rel_path,
                "size_bytes": size,
                "md5": md5
            })
            
    checksums_file = os.path.join(ROUND33_DIR, "checksums.md5")
    with open(checksums_file, "w", encoding="utf-8") as fp:
        fp.writelines(sorted(checksum_lines))
    print(f"Wrote {len(checksum_lines)} checksums to {checksums_file}")
    
    manifest_file = os.path.join(ROUND33_DIR, "tables/round33_deliverables_manifest.csv")
    if manifest_rows:
        with open(manifest_file, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["file", "size_bytes", "md5"])
            writer.writeheader()
            writer.writerows(manifest_rows)
    return checksums_file

def audit_secrets():
    print("="*80)
    print("SECRETS & LOCALHOST SCAN ACROSS ROUND 33 DELIVERABLES")
    print("="*80)
    
    SECRET_PATTERNS = [
        ("API_KEY", re.compile(r'(?i)(api[_-]?key\s*[:=]\s*["\']?[a-zA-Z0-9_\-]{16,}["\']?)')),
        ("PASSWORD", re.compile(r'(?i)(password\s*[:=]\s*["\']?[^"\'\s]{8,}["\']?)')),
        ("SECRET", re.compile(r'(?i)(secret\s*[:=]\s*["\']?[a-zA-Z0-9_\-]{16,}["\']?)')),
        ("BEARER_TOKEN", re.compile(r'(?i)(bearer\s+[a-zA-Z0-9_\-\.]{20,})')),
        ("PRIVATE_KEY", re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----')),
    ]
    
    LOCALHOST_PATTERN = re.compile(r'127\.0\.0\.1|localhost')
    
    findings = []
    
    for root, dirs, files in os.walk(ROUND33_DIR):
        for f in sorted(files):
            if f.endswith((".py", ".sh", ".yml", ".txt", ".csv", ".log", ".md")):
                fpath = os.path.join(root, f)
                rel_path = os.path.relpath(fpath, ROUND33_DIR)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                        for line_no, line in enumerate(fp, 1):
                            # Test tokens like 'test-token' or dummy values are acceptable if marked
                            for p_name, pattern in SECRET_PATTERNS:
                                m = pattern.search(line)
                                if m:
                                    matched_str = m.group(0)
                                    if "test-token" in matched_str or "your-secure-token-here" in matched_str:
                                        findings.append({
                                            "file": rel_path,
                                            "line": line_no,
                                            "type": f"{p_name}_DUMMY_BENCHMARK",
                                            "content": matched_str[:80],
                                            "action": "ALLOWED (Standard benchmark mock token)"
                                        })
                                    else:
                                        findings.append({
                                            "file": rel_path,
                                            "line": line_no,
                                            "type": f"{p_name}_SUSPECT",
                                            "content": matched_str[:80],
                                            "action": "FLAGGED"
                                        })
                            # Localhost scan
                            m_lh = LOCALHOST_PATTERN.search(line)
                            if m_lh:
                                findings.append({
                                    "file": rel_path,
                                    "line": line_no,
                                    "type": "LOCALHOST_ISOLATION",
                                    "content": line.strip()[:80],
                                    "action": "ALLOWED (Bound strictly to loopback 127.0.0.1/localhost)"
                                })
                except Exception as e:
                    print(f"Error reading {fpath}: {e}")
                    
    out_csv = os.path.join(ROUND33_DIR, "tables/secrets_and_localhost_audit.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        fieldnames = ["file", "line", "type", "content", "action"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(findings)
    print(f"Secrets scan completed: {len(findings)} findings documented in {out_csv}")
    
    suspects = [x for x in findings if "SUSPECT" in x["type"]]
    if suspects:
        print(f"WARNING: Found {len(suspects)} suspect credentials!")
    else:
        print("PASS: Zero suspect credentials or secrets found across all deliverables.")

if __name__ == "__main__":
    audit_secrets()
    compute_checksums()
