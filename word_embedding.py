# vector_embeddings.py
import re
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken
import pandas as pd


# -------------------------
# Step 1: Simple Tokenizer (optional, educational)
# -------------------------
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text

# -------------------------
# Step 2: GPT-like Dataset with Sliding Window
# -------------------------
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenize using tiktoken (supports any language)
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Sliding window for context-target pairs
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

# -------------------------
# Step 3: Dataloader creator
# -------------------------
def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader, tokenizer

# -------------------------
# Step 4: Embedding Layer Creation
# -------------------------
def create_embeddings(vocab_size, context_length, embedding_dim=256):
    token_embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
    pos_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)
    return token_embedding_layer, pos_embedding_layer

# -------------------------
# Step 5: Compute vector embeddings for input text
# -------------------------
def get_input_embeddings(input_ids, token_embedding_layer, pos_embedding_layer):
    """
    input_ids: tensor of shape (batch_size, seq_len)
    returns: embeddings of shape (batch_size, seq_len, embedding_dim)
    """
    token_embeddings = token_embedding_layer(input_ids)
    seq_len = input_ids.shape[1]
    pos_embeddings = pos_embedding_layer(torch.arange(seq_len))
    input_embeddings = token_embeddings + pos_embeddings
    return input_embeddings

# -------------------------
# Step 6: Example usage
# -------------------------
if __name__ == "__main__":
    # Load any text file
    # -------------------------
    # Load CSV file instead of TXT
    # -------------------------
    file_path = "train.csv"
    df = pd.read_csv(file_path,encoding='utf-8')
    print(df.columns)
    # Assume the text column is named 'text'
    raw_text = " ".join(df['inputs'].astype(str).tolist())

    # Create dataloader and tokenizer
    dataloader, tokenizer = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)

    # Take one batch
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    # Create embeddings
    vocab_size = 50257  # GPT-2 vocab size
    embedding_dim = 256
    context_length = inputs.shape[1]

    token_embedding_layer, pos_embedding_layer = create_embeddings(vocab_size, context_length, embedding_dim)
    input_embeddings = get_input_embeddings(inputs, token_embedding_layer, pos_embedding_layer)

    # Print shapes
    print("Inputs:\n", inputs)
    print("Input Embeddings Shape:", input_embeddings.shape)