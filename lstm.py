"""
LSTM language model for Penn Treebank.
Structurally identical to deep_rnn_model.py (same embed_dim, hidden_dim,
seq_len, optimizer, clipping) so results are directly comparable --
only the recurrent cell type differs.

Usage:
    python lstm_model.py --data_dir ./data --epochs 10
"""

import os
import time
import pickle
import argparse
import math

import torch
import torch.nn as nn

from data_preprocess import get_batch , Vocab # reuse the same batching function


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=200, hidden_dim=200,
                 num_layers=2, dropout=0.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.drop = nn.Dropout(dropout)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.decoder = nn.Linear(hidden_dim, vocab_size)

        self.init_weights()

    def init_weights(self):
        init_range = 0.1
        nn.init.uniform_(self.embedding.weight, -init_range, init_range)
        nn.init.zeros_(self.decoder.bias)
        nn.init.uniform_(self.decoder.weight, -init_range, init_range)

    def forward(self, x, hidden):
        emb = self.drop(self.embedding(x))          # [batch, seq_len, embed_dim]
        output, hidden = self.rnn(emb, hidden)       # [batch, seq_len, hidden_dim]
        output = self.drop(output)
        decoded = self.decoder(output)               # [batch, seq_len, vocab_size]
        return decoded, hidden

    def init_hidden(self, batch_size, device):
        # LSTM needs a tuple (h0, c0), unlike vanilla RNN's single hidden state
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)


def repackage_hidden(h):
    """Detach hidden state from history. Handles LSTM's (h, c) tuple."""
    if isinstance(h, tuple):
        return tuple(repackage_hidden(v) for v in h)
    return h.detach()


def evaluate(model, data, criterion, seq_len, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    hidden = model.init_hidden(data.size(0), device)

    with torch.no_grad():
        for i in range(0, data.size(1) - 1, seq_len):
            x, y = get_batch(data, i, seq_len)
            x, y = x.to(device), y.to(device)

            output, hidden = model(x, hidden)
            hidden = repackage_hidden(hidden)

            loss = criterion(output.reshape(-1, output.size(-1)), y.reshape(-1))
            total_loss += loss.item() * x.size(1)
            total_count += x.size(1)

    return total_loss / total_count


def train_one_epoch(model, data, criterion, optimizer, seq_len, device,
                     clip=0.25, log_interval=200):
    model.train()
    total_loss = 0.0
    start_time = time.time()
    hidden = model.init_hidden(data.size(0), device)

    num_batches = data.size(1) // seq_len

    for batch_idx, i in enumerate(range(0, data.size(1) - 1, seq_len)):
        x, y = get_batch(data, i, seq_len)
        x, y = x.to(device), y.to(device)

        hidden = repackage_hidden(hidden)
        optimizer.zero_grad()

        output, hidden = model(x, hidden)
        loss = criterion(output.reshape(-1, output.size(-1)), y.reshape(-1))
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % log_interval == 0 and batch_idx > 0:
            cur_loss = total_loss / log_interval
            elapsed = time.time() - start_time
            print(f"  batch {batch_idx:5d}/{num_batches:5d} | "
                  f"loss {cur_loss:5.2f} | ppl {math.exp(cur_loss):8.2f} | "
                  f"{elapsed:5.1f}s")
            total_loss = 0.0
            start_time = time.time()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--embed_dim", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=200)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seq_len", type=int, default=35)
    parser.add_argument("--lr", type=float, default=4.0)
    parser.add_argument("--clip", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--save", type=str, default="lstm_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    proc_dir = os.path.join(args.data_dir, "processed")
    vocab = pickle.load(open(os.path.join(proc_dir, "vocab.pkl"), "rb"))
    train_data = torch.load(os.path.join(proc_dir, "train_ids.pt"))
    valid_data = torch.load(os.path.join(proc_dir, "valid_ids.pt"))
    test_data = torch.load(os.path.join(proc_dir, "test_ids.pt"))

    vocab_size = len(vocab)
    print(f"Vocab size: {vocab_size}")

    model = LSTMModel(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        epoch_start = time.time()

        train_one_epoch(model, train_data, criterion, optimizer,
                         args.seq_len, device, clip=args.clip)

        val_loss = evaluate(model, valid_data, criterion, args.seq_len, device)
        val_ppl = math.exp(val_loss)

        print(f"Epoch {epoch} done in {time.time() - epoch_start:.1f}s | "
              f"val loss {val_loss:.2f} | val ppl {val_ppl:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.save)
            print(f"  -> new best model saved to {args.save}")
        else:
            scheduler.step()

    model.load_state_dict(torch.load(args.save))
    test_loss = evaluate(model, test_data, criterion, args.seq_len, device)
    print(f"\n=== Final Test Results ===")
    print(f"Test loss: {test_loss:.2f} | Test perplexity: {math.exp(test_loss):.2f}")


if __name__ == "__main__":
    main()