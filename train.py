"""Minimal training script demonstrating the classical Transformer.

This script trains the model on a tiny synthetic "copy"/next-token task so
you can verify the model, training loop and dependencies quickly.
"""
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

from models.transformer import SimpleTransformerModel, generate_square_subsequent_mask


def synthetic_batch(batch_size, seq_len, vocab_size, device):
    # generate random integer sequences in [1, vocab_size-1]
    data = torch.randint(1, vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
    return data


def make_masks(tgt_len, device):
    return generate_square_subsequent_mask(tgt_len).to(device)


def train_epoch(model, optimizer, criterion, device, batch_size=32, seq_len=16, vocab_size=100):
    model.train()
    total_loss = 0.0
    iters = 50
    for _ in range(iters):
        src = synthetic_batch(batch_size, seq_len, vocab_size, device)
        # training objective: next-token prediction using autoregressive decoder
        src_input = src[:, :-1]
        tgt_input = src[:, :-1]
        tgt_output = src[:, 1:]

        tgt_mask = make_masks(tgt_input.size(1), device)

        optimizer.zero_grad()
        logits = model(src_input, tgt_input, tgt_mask=tgt_mask)
        # logits: (batch, tgt_len, vocab)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_output.reshape(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab-size', type=int, default=100)
    parser.add_argument('--d-model', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seq-len', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    model = SimpleTransformerModel(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(
            model,
            optimizer,
            criterion,
            device,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
        )
        print(f"Epoch {epoch} loss: {loss:.4f}")


if __name__ == '__main__':
    main()
