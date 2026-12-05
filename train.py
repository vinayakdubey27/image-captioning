"""Step 2 of the pipeline: train the LSTM decoder on the saved image features + captions."""

import random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

import config
from encoder import get_device
from model import CaptionDecoder
from vocabulary import Vocabulary, clean_caption


def load_captions():
    """Read captions.txt into {image_name: [caption_as_word_list, ...]} (5 captions per image)."""
    captions = {}
    with open(config.CAPTIONS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "," not in line:
                continue
            name, text = line.split(",", 1)   # split on the FIRST comma only
            if name == "image":               # skip the header line
                continue
            captions.setdefault(name, []).append(clean_caption(text))
    return captions


class CaptionDataset(Dataset):
    """Each item is (image features, caption as word numbers)."""

    def __init__(self, names, captions, features, vocab):
        self.items = []
        for name in names:
            for tokens in captions[name]:
                ids = vocab.encode(tokens[:config.MAX_CAPTION_LEN])
                self.items.append((features[name], torch.tensor(ids)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_collate(pad_idx):
    """Groups items into a batch and pads short captions with <pad> to equal length."""
    def collate(batch):
        feats = torch.stack([item[0] for item in batch])
        caps = pad_sequence([item[1] for item in batch], batch_first=True, padding_value=pad_idx)
        return feats, caps
    return collate


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only measures loss."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for feats, caps in loader:
        feats, caps = feats.to(device), caps.to(device)
        with torch.set_grad_enabled(training):
            scores = model(feats, caps)
            loss = loss_fn(scores.reshape(-1, scores.size(-1)), caps.reshape(-1))
        if training:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # stops exploding gradients
            optimizer.step()
        total += loss.item()
        count += 1
    return total / count


def save_checkpoint(model, vocab):
    config.MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "vocab": vocab.itos,
        "embed_size": config.EMBED_SIZE,
        "hidden_size": config.HIDDEN_SIZE,
        "dropout": config.DROPOUT,
    }, config.MODEL_FILE)


def main():
    torch.manual_seed(config.SEED)
    device = get_device()
    print("Using device:", device)

    if not config.FEATURES_FILE.exists():
        print("features.pt not found. Run extract_features.py first.")
        return

    # 1. Load captions and image features
    captions = load_captions()
    features = torch.load(config.FEATURES_FILE)
    names = sorted(n for n in captions if n in features)
    print(f"{len(names)} images with captions and features")

    # 2. Split by IMAGE so the same picture is never in both train and validation
    random.Random(config.SEED).shuffle(names)
    n_val = int(len(names) * config.VAL_FRACTION)
    val_names, train_names = names[:n_val], names[n_val:]

    # 3. Build the vocabulary from TRAINING captions only
    vocab = Vocabulary.build([c for n in train_names for c in captions[n]],
                             config.MIN_WORD_FREQ)
    print(f"Vocabulary size: {len(vocab)} words")

    train_set = CaptionDataset(train_names, captions, features, vocab)
    val_set = CaptionDataset(val_names, captions, features, vocab)
    collate = make_collate(vocab.pad_idx)
    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True,
                              collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, collate_fn=collate)

    # 4. Create the model, loss and optimizer
    model = CaptionDecoder(len(vocab), embed_size=config.EMBED_SIZE,
                           hidden_size=config.HIDDEN_SIZE, dropout=config.DROPOUT).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)   # ignore <pad> positions
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 5. Train, keeping the version that does best on the validation images
    best_val = float("inf")
    for epoch in range(1, config.EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch:2d}/{config.EPOCHS}  train loss {train_loss:.3f}  "
              f"val loss {val_loss:.3f}")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, vocab)
            print("   saved (best so far)")

    # 6. Quick sanity check: caption three validation images with the best model
    best = torch.load(config.MODEL_FILE, map_location=device)
    model.load_state_dict(best["model_state"])
    print("\nSample captions from validation images:")
    for name in val_names[:3]:
        ids = model.generate(features[name].to(device), vocab.start_idx,
                             vocab.end_idx, config.MAX_CAPTION_LEN)
        print(f"  {name}")
        print(f"    model:     {vocab.decode(ids)}")
        print(f"    reference: {' '.join(captions[name][0])}")


if __name__ == "__main__":
    main()