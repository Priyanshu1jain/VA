# ==========================================
# EXPERIMENT 1: DATA CLEANING USING NLTK
# ==========================================

# AIM:
# To perform data cleaning using the NLTK toolkit.

# THEORY:
# Data cleaning is the process of removing unwanted elements
# from raw text. NLTK provides tools for tokenization,
# stopword removal, stemming and text preprocessing.

import nltk
import string
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

text = "The cat is playing in the garden. The dogs are running!"

# Sentence and word tokenization
print("Sentences:", sent_tokenize(text))
tokens = word_tokenize(text)
print("Words:", tokens)

# Remove punctuation
words = [w for w in tokens if w not in string.punctuation]

# Convert to lowercase
words = [w.lower() for w in words]

# Remove stopwords
stop_words = stopwords.words('english')
filtered = [w for w in words if w not in stop_words]
print("Cleaned text:", filtered)

# Stemming
ps = PorterStemmer()
stemmed = [ps.stem(w) for w in filtered]
print("Stemmed words:", stemmed)


# ==========================================
# EXPERIMENT 4: CBOW MODEL
# ==========================================

# AIM:
# To implement the Continuous Bag of Words (CBOW) Model.

# THEORY:
# CBOW is a Word2Vec model that predicts a target word
# using its surrounding context words. It averages the
# context word embeddings and predicts the target word.

import torch
import torch.nn as nn
import torch.optim as optim

text = "the quick brown fox jumps over the lazy dog"
words = text.split()

# Create vocabulary
vocab = list(set(words))
word_to_ix = {w: i for i, w in enumerate(vocab)}

# Create context and target pairs
data = []
for i in range(2, len(words)-2):
    context = [words[i-2], words[i-1], words[i+1], words[i+2]]
    target = word_to_ix[words[i]]
    data.append(([word_to_ix[w] for w in context], target))

# CBOW model
class CBOW(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(vocab), 10)
        self.linear = nn.Linear(10, len(vocab))

    def forward(self, x):
        return self.linear(self.embed(x).mean(dim=0))

model = CBOW()
optimizer = optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# Training
for epoch in range(100):
    for context, target in data:
        x = torch.tensor(context)
        y = torch.tensor([target])

        optimizer.zero_grad()
        loss = loss_fn(model(x).unsqueeze(0), y)
        loss.backward()
        optimizer.step()

# Display embedding
print("Embedding:", model.embed(
    torch.tensor([word_to_ix["fox"]])
).detach().numpy())


# ==========================================
# EXPERIMENT 7: DATA VISUALIZATION USING t-SNE
# ==========================================

# AIM:
# To perform data visualization using t-SNE.

# THEORY:
# t-SNE is a dimensionality reduction technique that
# converts high-dimensional data into 2D or 3D data
# while preserving relationships between data points.

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.feature_extraction.text import TfidfVectorizer

texts = [
    "the movie was great and wonderful",
    "i loved this brilliant movie",
    "amazing and enjoyable film",
    "fantastic movie and great acting",
    "the movie was terrible and boring",
    "i hated this awful film",
    "dull and disappointing movie",
    "poor acting and weak story",
    "the team won the football match",
    "the player scored a goal",
    "the cricket match ended in a draw",
    "the coach praised the team"
]

labels = ['positive']*4 + ['negative']*4 + ['sports']*4

# Convert text into TF-IDF vectors
X = TfidfVectorizer(stop_words='english').fit_transform(texts).toarray()

# Apply t-SNE
X_2d = TSNE(n_components=2, perplexity=5,
            random_state=42, init='random').fit_transform(X)

# Plot the results
for label in set(labels):
    i = [j for j in range(len(labels)) if labels[j] == label]
    plt.scatter(X_2d[i, 0], X_2d[i, 1], label=label)

plt.legend()
plt.title("t-SNE Visualization")
plt.show()


# ==========================================
# EXPERIMENT 8: BIGRAM PREDICTION MODEL
# ==========================================

# AIM:
# To implement a Bigram Prediction Model.

# THEORY:
# A Bigram Model predicts the next word based on the
# previous word. It uses the frequency of consecutive
# word pairs to calculate probabilities.

import nltk
from nltk.tokenize import word_tokenize
from nltk import bigrams
from collections import defaultdict, Counter

nltk.download('punkt_tab')

# Corpus
text = """Natural language processing is fun.
Natural language understanding is important.
Language processing helps computers learn."""

# Preprocessing
words = [w for w in word_tokenize(text.lower()) if w.isalpha()]

# Build bigram model
model = defaultdict(Counter)

for w1, w2 in bigrams(words):
    model[w1][w2] += 1

# Predict next words
def predict_next(word):
    if word not in model:
        return []
    return [w for w, count in model[word].most_common(2)]

# Test
for word in ['natural', 'language']:
    print(word, ":", predict_next(word))


# ==========================================
# EXPERIMENT 11: GloVe
# ==========================================

# AIM:
# To implement GloVe (Global Vectors for Word Representation).

# THEORY:
# GloVe is an unsupervised word embedding technique.
# It uses a co-occurrence matrix to learn dense word vectors
# based on how frequently words appear together.

import re
import numpy as np

# Preprocessing
text = """Natural language processing is a subfield of linguistics,
computer science and artificial intelligence."""

words = re.sub(r'[^a-z\s]', '', text.lower()).split()

# Create vocabulary
vocab = list(set(words))
word_id = {w: i for i, w in enumerate(vocab)}

# Create co-occurrence matrix
matrix = np.zeros((len(vocab), len(vocab)))

for i, word in enumerate(words):
    for j in range(max(0, i-2), min(len(words), i+3)):
        if i != j:
            matrix[word_id[word], word_id[words[j]]] += 1

# Initialize word vectors
vectors = np.random.uniform(-0.1, 0.1, (len(vocab), 50))

# Train simplified GloVe
for epoch in range(100):
    for i in range(len(vocab)):
        for j in range(len(vocab)):
            if matrix[i, j] > 0:
                target = np.log(matrix[i, j] + 1)
                error = np.dot(vectors[i], vectors[j]) - target
                grad = error * vectors[j]
                vectors[i] -= 0.01 * grad

# Display word vectors
for i in range(min(5, len(vocab))):
    print(vocab[i], vectors[i])
