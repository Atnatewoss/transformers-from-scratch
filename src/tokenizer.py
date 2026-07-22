import tiktoken

def tokenize(texts):
    enc = tiktoken.get_encoding("cl100k_base")
    ids = enc.encode(texts)

    return ids