# Transformers from Scratch

A from-scratch implementation of the Transformer architecture for learning purposes.

## Project Structure

```
transformers-from-scratch/
├── src/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── embedding.py
│   ├── attention.py
│   ├── feed_forward.py
│   ├── layer_norm.py
│   └── lm_head.py
├── data/
│   └── tiny_corpus.csv
├── main.py
├── load_dataset.py
├── pyproject.toml
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/transformers-from-scratch.git
cd transformers-from-scratch

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Usage

```bash
python main.py
```

## Modules

- **tokenizer.py** - Tokenizes input text using tiktoken
- **embedding.py** - Converts token IDs to embedding vectors
- **attention.py** - Self-attention mechanism
- **feed_forward.py** - Feed-forward network
- **layer_norm.py** - Layer normalization
- **lm_head.py** - Language model head for output predictions

## License

See [LICENSE](LICENSE) for details.