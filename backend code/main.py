from transformers import pipeline

# Load a small text generation model
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

result = generator(
    "Hello, my name is",
    max_new_tokens=20
)

print(result[0]["generated_text"])


