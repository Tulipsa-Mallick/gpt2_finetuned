import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, pipeline

# Set path to the fine-tuned model directory
model_dir = os.path.dirname(os.path.abspath(__file__))

# Load the tokenizer and model
tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
model = GPT2LMHeadModel.from_pretrained(model_dir)

# Set padding token to avoid warning
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Create the text generation pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)

# CLI loop
print("🔁 GPT-2 CLI Text Generator (type 'exit' to quit)\n")

while True:
    prompt = input("Enter a prompt: ")
    if prompt.lower() == "exit":
        print("👋 Exiting. Goodbye!")
        break

    output = generator(prompt, max_new_tokens=100)[0]["generated_text"]
    print("\n📝 Generated Text:\n" + output + "\n" + "-" * 60)
