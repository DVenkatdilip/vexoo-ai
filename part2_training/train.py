from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# Load dataset
dataset = load_dataset("gsm8k", "main")
train_data = dataset["train"].select(range(3000))
test_data = dataset["test"].select(range(1000))

# Load model
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Tokenization
def tokenize(example):
    return tokenizer(
        example["question"] + " " + example["answer"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_data = train_data.map(tokenize, batched=True)

# LoRA config
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.1
)

model = get_peft_model(model, config)

# Training
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data
)

trainer.train()

# Evaluation
def evaluate():
    correct = 0
    total = 0

    for sample in test_data:
        inputs = tokenizer(sample["question"], return_tensors="pt")
        outputs = model.generate(**inputs, max_length=50)

        pred = tokenizer.decode(outputs[0])
        if sample["answer"] in pred:
            correct += 1
        total += 1

    print("Accuracy:", correct / total)

evaluate()