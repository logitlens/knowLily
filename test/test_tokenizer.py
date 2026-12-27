from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")

tokenizer = model.tokenizer

text = (
    "The Agent Gateway validates OAuth2 "
    "access tokens before processing requests."
)

tokens = tokenizer.tokenize(text)

token_ids = tokenizer.encode(
    text,
    add_special_tokens=False
)

print("Original text:", text)
print("Words:", len(text.split()))
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Token count:", len(token_ids))
print("Model limit:", model.max_seq_length)
print(
    "Special tokens:",
    tokenizer.num_special_tokens_to_add(pair=False)
)
