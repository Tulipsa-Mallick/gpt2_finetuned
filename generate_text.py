import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers import pipeline

# ✅ Absolute path
model_dir = os.path.dirname(os.path.abspath(__file__))

# ✅ Load tokenizer and model
tokenizer = GPT2Tokenizer.from_pretrained(model_dir, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True)
model.eval()

# ✅ Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("✅ Model and tokenizer loaded successfully from:", model_dir)

# Create a text generation pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Provide a custom prompt
prompt = "Once upon a time"
output = generator(prompt, max_new_tokens=100, num_return_sequences=1)

# Print the generated text
print("Generated Text:\n", output[0]['generated_text'])