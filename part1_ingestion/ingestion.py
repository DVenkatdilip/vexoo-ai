# ingestion.py

from utils import sliding_window, summarize, classify, extract_keywords

def load_document(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def build_pyramid(chunks):
    pyramid = []
    for chunk in chunks:
        pyramid.append({
            "raw": chunk,
            "summary": summarize(chunk),
            "category": classify(chunk),
            "keywords": extract_keywords(chunk)
        })
    return pyramid


# MAIN
text = load_document("data.txt")
chunks = sliding_window(text)
pyramid = build_pyramid(chunks)

query = input("Enter query: ")