import os
import re
from typing import Dict, List
from pypdf import PdfReader
from datasets import Dataset, DatasetDict

def _valid_paragraph(p: str) -> bool:
    p = p.strip()
    if len(p) < 40:
        return False
    if re.fullmatch(r'[\W_]+', p):
        return False
    return True

def _normalize(text: str) -> str:
    t = text.replace("\r\n", "\n")
    t = re.sub(r'(\w)-\n(\w)', r'\1\2', t)            # de-hyphenate at line breaks
    t = re.sub(r'[ \t]+\n', '\n', t)                  # trim trailing spaces
    t = re.sub(r'(?<!\n)\n(?!\n)', ' ', t)            # single \n -> space
    t = re.sub(r'\n{3,}', '\n\n', t)                  # collapse 3+ \n
    return t

def extract_paragraphs_from_pdf(pdf_path: str) -> List[Dict[str, str]]:
    reader = PdfReader(pdf_path)
    pages = [(page.extract_text() or "") for page in reader.pages]
    cleaned = _normalize("\n".join(pages))
    paras = re.split(r'\n{2,}', cleaned)
    rows = []
    for i, para in enumerate(paras):
        if _valid_paragraph(para):
            rows.append({"text": para.strip()})
    return rows

def pdfs_to_hf_dataset(folder_path: str, out_dir: str):
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"The folder '{folder_path}' does not exist.")
    rows: List[Dict[str, str]] = []
    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(folder_path, filename)
        try:
            for r in extract_paragraphs_from_pdf(pdf_path):
                r["source"] = filename
                rows.append(r)
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    if not rows:
        raise ValueError("No paragraphs found.")
    ds = Dataset.from_list(rows).shuffle(seed=42)
    DatasetDict({"train": ds}).save_to_disk(out_dir)

if __name__ == "__main__":
    pdf_folder_path = "./pdfs"  # Change this to your PDF folder path
    output_dataset_path = "buffet_dataset"
    pdfs_to_hf_dataset(pdf_folder_path, output_dataset_path)