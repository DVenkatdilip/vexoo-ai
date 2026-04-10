from difflib import SequenceMatcher

def sliding_window(text, window_size=2000, overlap=500):
    chunks = []
    for i in range(0, len(text), window_size - overlap):
        chunks.append(text[i:i+window_size])
    return chunks

def summarize(chunk):
    return " ".join(chunk.split(".")[:2])

def classify(chunk):
    if "AI" in chunk or "model" in chunk:
        return "AI"
    elif "data" in chunk:
        return "Data"
    else:
        return "General"

def extract_keywords(chunk):
    words = chunk.split()
    return list(set(words[:10]))

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()