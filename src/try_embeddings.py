from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

sentences = [
    "How many DON!! cards are in the DON!! deck?",      # a question
    "The DON!! deck is made up of 10 DON!! cards.",     # the answer
    "Each turn you channel 2 runes from your rune deck.",  # unrelated rule
]
embeddings = model.encode(sentences, normalize_embeddings=True)

print(embeddings.shape)        # how many vectors, and how long each is
print(embeddings @ embeddings.T)  # similarity of every sentence to every othe