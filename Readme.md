# Vexoo Labs AI Engineer Assignment

## Project Structure

part1_ingestion/
- ingestion.py
- utils.py

part2_training/
- train.py

README.md
report.pdf

---

## Setup

Install dependencies:

pip install transformers datasets peft accelerate

---

## Part 1: Document Ingestion

1. Add a text file named `data.txt`
2. Run:

cd part1_ingestion
python ingestion.py

3. Enter a query to retrieve results

---

## Part 2: Model Training

Run:

cd part2_training
python train.py

---

## Features

- Sliding window ingestion
- Knowledge pyramid (4 layers)
- Query retrieval using similarity
- GSM8K training with LoRA

---

## Bonus

Simple routing system:

- Math → reasoning
- Legal → retrieval
- General → semantic search