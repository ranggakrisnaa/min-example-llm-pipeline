import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)
np.random.seed(42)


# Dataset kecil untuk demonstrasi training language model
corpus = [
    "saya suka makan nasi",
    "saya suka makan bakso",
    "saya suka minum air",
    "dia suka makan roti",
    "kita suka belajar ai",
]


def build_vocab(texts):
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    words = sorted({word for text in texts for word in text.split()})
    vocab = special_tokens + words
    stoi = {token: idx for idx, token in enumerate(vocab)}
    itos = {idx: token for token, idx in stoi.items()}
    return stoi, itos


stoi, itos = build_vocab(corpus)
pad_id = stoi["<pad>"]
bos_id = stoi["<bos>"]
eos_id = stoi["<eos>"]
unk_id = stoi["<unk>"]


def encode(text):
    return [stoi.get(word, unk_id) for word in text.split()]


def decode(token_ids):
    words = []
    for token_id in token_ids:
        token = itos[token_id]
        if token in {"<pad>", "<bos>", "<eos>"}:
            continue
        words.append(token)
    return " ".join(words)


def encode_with_special_tokens(text):
    return [bos_id] + encode(text) + [eos_id]


def format_word_id_pairs(text):
    words = text.split()
    ids = encode(text)
    pairs = [f"{word}:{token_id}" for word, token_id in zip(words, ids)]
    return ", ".join(pairs)


def build_batch(texts):
    input_seqs = []
    target_seqs = []
    for text in texts:
        seq = [bos_id] + encode(text) + [eos_id]
        input_seqs.append(torch.tensor(seq[:-1], dtype=torch.long))
        target_seqs.append(torch.tensor(seq[1:], dtype=torch.long))

    max_len = max(seq.size(0) for seq in input_seqs)
    batch_size = len(input_seqs)

    x = torch.full((max_len, batch_size), pad_id, dtype=torch.long)
    y = torch.full((max_len, batch_size), pad_id, dtype=torch.long)

    for i, (inp, tgt) in enumerate(zip(input_seqs, target_seqs)):
        x[: inp.size(0), i] = inp
        y[: tgt.size(0), i] = tgt
    return x, y


# Hyperparameters
embedding_dim = 32
vocab_size = len(stoi)
num_heads = 4
hidden_dim = 64
epochs = 500
learning_rate = 0.01


# Step 1: Input Embedding
class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(EmbeddingLayer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        return self.embedding(x)


# Step 2: Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.encoding = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float()
            * (-np.log(10000.0) / embedding_dim)
        )
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0).transpose(0, 1)

    def forward(self, x):
        return x + self.encoding[: x.size(0), :]


# Step 3: Masked Self-Attention
class MaskedSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super(MaskedSelfAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embedding_dim, num_heads)

    def forward(self, x):
        attn_mask = torch.triu(
            torch.ones(x.size(0), x.size(0)) * float("-inf"), diagonal=1
        )
        attn_output, _ = self.multihead_attn(x, x, x, attn_mask=attn_mask)
        return attn_output


# Step 4: Feed-Forward Network
class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


# Step 5: Model Decoder
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, hidden_dim):
        super(DecoderOnlyTransformer, self).__init__()
        self.embedding_layer = EmbeddingLayer(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim)
        self.self_attention = MaskedSelfAttention(embedding_dim, num_heads)
        self.feed_forward = FeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        x = self.embedding_layer(x)
        x = self.positional_encoding(x)
        attn_out = self.self_attention(x)
        x = self.norm1(x + attn_out)
        ff_out = self.feed_forward(x)
        x = self.norm2(x + ff_out)
        return self.output_layer(x)


# Membuat model
model = DecoderOnlyTransformer(vocab_size, embedding_dim, num_heads, hidden_dim)
criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
x_batch, y_batch = build_batch(corpus)

# Training
for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()
    logits = model(x_batch)  # [seq_len, batch_size, vocab_size]
    loss = criterion(logits.view(-1, vocab_size), y_batch.view(-1))
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch}/{epochs} - Loss: {loss.item():.4f}")


def predict_next_token(text):
    model.eval()
    ids = [bos_id] + encode(text)
    input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(1)
    with torch.no_grad():
        logits = model(input_ids)
        next_id = torch.argmax(logits[-1, 0, :]).item()
    return itos[next_id]


def sample_top_k(next_token_logits, top_k=3):
    # Hindari token spesial yang tidak ingin digenerate.
    next_token_logits[pad_id] = float("-inf")
    next_token_logits[bos_id] = float("-inf")

    k = min(top_k, next_token_logits.size(0))
    topk_values, topk_indices = torch.topk(next_token_logits, k=k)
    probs = torch.softmax(topk_values, dim=-1)
    sampled_index = torch.multinomial(probs, num_samples=1).item()
    return topk_indices[sampled_index].item()


def generate_text_top_k(prompt, max_new_tokens=5, top_k=3):
    model.eval()
    ids = [bos_id] + encode(prompt)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(1)
            logits = model(input_ids)
            next_id = sample_top_k(logits[-1, 0, :].clone(), top_k=top_k)
            if next_id == eos_id:
                break
            ids.append(next_id)
    return decode(ids)


input_text = "saya suka minum"
input_ids_demo = encode_with_special_tokens(input_text)
print("\nInput:", input_text)
print("Mapping kata->id:", format_word_id_pairs(input_text))
print("Input token IDs:", input_ids_demo)
print("Prediksi 1 token berikutnya:", predict_next_token(input_text))
generated_text = generate_text_top_k(input_text, max_new_tokens=5, top_k=3)
print("Hasil generate top-k:", generated_text)
print("Generated token IDs:", encode_with_special_tokens(generated_text))
