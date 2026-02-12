import numpy as np

# Define a small vocabulary
vocab = ["king", "queen", "man", "woman", "apple", "orange", "cat", "dog"]
vocab_size = len(vocab)
embedding_dim = 50

# Initialize random embeddings
np.random.seed(42)
embeddings = np.random.randn(vocab_size, embedding_dim)

def get_embedding(word):
    index = vocab.index(word)
    return embeddings[index]

# Similarity functions
def dot_similarity(a, b):
    return np.dot(a, b)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Pairwise similarity evaluation
pairs = [
    ("king", "queen"),
    ("king", "king"),
    ("king", "woman"),
    ("cat", "dog")
]

print("Pairwise dot-product similarities:\n")
for w1, w2 in pairs:
    sim = dot_similarity(get_embedding(w1), get_embedding(w2))
    print(f"{w1:>6} vs {w2:<6} → {sim:.3f}")

# Nearest-neighbor query
query_word = "king"
query_vector = get_embedding(query_word)

similarities = [
    (word, cosine_similarity(query_vector, get_embedding(word)))
    for word in vocab
]
similarities.sort(key=lambda x: -x[1])

print("\nTop cosine similarities to 'king':\n")
for word, score in similarities[:8]:
    print(f"{word:<6} → {score:.3f}")

# Embedding arithmetic
king = get_embedding("king")
man = get_embedding("man")
woman = get_embedding("woman")

result = king - man + woman

scores = [
    (word, cosine_similarity(result, get_embedding(word)))
    for word in vocab
]
scores.sort(key=lambda x: -x[1])

print("\nClosest tokens to (king - man + woman):\n")
for word, score in scores[:3]:
    print(f"{word:<6} → {score:.3f}")

