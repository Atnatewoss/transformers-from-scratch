from a_tokenizer import tokenize
from b_embedding_matrix import embed
import c_attention
import d_feed_forward
import e_layer_norm
import f_lm_head

from load_dataset import load_data

def main():
    print("Hello from transformers-from-scratch!")
    
    print(f"--- Step-1: Get Data/text ---")
    texts = load_data()
    print(f"Text content in the dataset: {texts}")

    print(f"--- Step-2 ---")
    ids = tokenize(texts)
    print(f"the id's for the tokens in the text the tokenizer gave: {ids}")

    print(f"--- Step-3 ---")
    vectors = embed(ids)
    print(f"The vector values of those ids (from the randomly initialized vector matrix): {vectors}")

    print(vectors)

    # c_attention()
    # d_feed_forward()
    # e_layer_norm()
    # f_lm_head()


if __name__ == "__main__":
    main()
