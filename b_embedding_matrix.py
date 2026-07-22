import numpy as np

vocab_size = 100277
embedding_dim = 768

def embed(ids):
    embedding_matrix = np.random.normal(loc=0, scale=1, size=(vocab_size, embedding_dim))
    vectors = embedding_matrix[ids]

    return vectors
