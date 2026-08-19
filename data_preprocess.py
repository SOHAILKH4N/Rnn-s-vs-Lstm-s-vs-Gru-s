"""
Penn Treebank (PTB) preprocessing pipeline.
Prepares train/valid/test splits so LSTM, GRU, and Deep RNN
models can all train/evaluate on identical data.

Usage:
    python ptb_preprocess.py --data_dir ./data --seq_len 35 --batch_size 20
 
    
    Expected input files in --data_dir:
    ptb.train.txt
    ptb.valid.txt
    ptb.test.tx

    Outputs (saved to --data_dir/processed/):
    vocab.pkl        -> word2idx, idx2word
    train_ids.pt
    valid_ids.pt
    test_ids.pt

"""

import os
import pickle
import argparse
import collections
from collections import Counter
import torch
print('imports done')


class Vocab:
    def __init__(self ):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1    
        return self.word2idx[word]

    def __len__(self):
        return len (self.idx2word)


def read_tokens(path):
    """Read tokens from a file."""
    tokens = []
    with open(path, 'r') as f:
        for line in f:
            words = line.split() + ['<eos>']
            tokens.extend(words)
    return tokens


def build_vocab(tokens):
    '''build vocabulary strictly from the training split'''
    vocab = Vocab()
    tokens = read_tokens(tokens)
    counts = Counter(tokens)
    for word, _ in counts.most_common():
        vocab.add_word(word)
    return vocab

def tokens_to_ids(tokens , vocab , unk_token = '<unk>'):
    unk_idx = vocab.word2idx.get(unk_token)
    ids = [vocab.word2idx.get(tok , unk_idx) for tok in tokens] 
    return torch.tensor(ids , dtype = torch.long)


def batchify(data , batch_size):
    '''reshape a 1D tensor into a 2D tensor of
    token ids into [batch_size , num_batches]  
    for contiguous sequential batching ( standard ptb lm setup )'''

    n_batch = data.size(0)  // batch_size
    data = data[: n_batch * batch_size]
    data = data.view(batch_size , -1)
    return data


def get_batch(source, i, seq_len):
    """
    Grab a chunk of length seq_len starting at position i.
    Returns (input, target) where target is input shifted by 1.
    """
    seq_len = min(seq_len, source.size(1) - 1 - i)
    x = source[:, i : i + seq_len]
    y = source[:, i + 1 : i + 1 + seq_len]
    return x, y
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--seq_len", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=20)
    args = parser.parse_args()
 
    train_path = os.path.join(args.data_dir, "ptb.train.txt")
    valid_path = os.path.join(args.data_dir, "ptb.valid.txt")
    test_path = os.path.join(args.data_dir, "ptb.test.txt")
 
    out_dir = os.path.join(args.data_dir, "processed")
    os.makedirs(out_dir, exist_ok=True)
 
    print("Building vocab from train split...")
    vocab = build_vocab(train_path)
    print(f"Vocab size: {len(vocab)}")
 
    with open(os.path.join(out_dir, "vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)
 
    for name, path in [("train", train_path), ("valid", valid_path), ("test", test_path)]:
        print(f"Processing {name} split...")
        tokens = read_tokens(path)
        ids = tokens_to_ids(tokens, vocab)
        batched = batchify(ids, args.batch_size)
        torch.save(batched, os.path.join(out_dir, f"{name}_ids.pt"))
        print(f"  {name}: {ids.size(0)} tokens -> shape {tuple(batched.shape)}")
 
    print(f"\nDone. Processed files saved to: {out_dir}")
    print("Load them in any model script with:")
    print("  vocab = pickle.load(open('processed/vocab.pkl', 'rb'))")
    print("  train_data = torch.load('processed/train_ids.pt')")
    print("  x, y = get_batch(train_data, i, seq_len)")
 
 
if __name__ == "__main__":
    main()