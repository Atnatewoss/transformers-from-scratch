from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

training_dataset = dataset["train"]

print(training_dataset)