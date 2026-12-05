"""The demo: type the path of an image and see it displayed with a generated caption."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image, UnidentifiedImageError

import config
from encoder import encode_images, get_device, load_encoder
from model import CaptionDecoder
from vocabulary import Vocabulary


def load_decoder(device):
    """Load the trained decoder and its vocabulary from models/caption_model.pt."""
    if not config.MODEL_FILE.exists():
        raise FileNotFoundError(
            f"{config.MODEL_FILE} not found. Run train.py first to create it.")
    checkpoint = torch.load(config.MODEL_FILE, map_location=device)
    vocab = Vocabulary(checkpoint["vocab"])
    model = CaptionDecoder(len(vocab), embed_size=checkpoint["embed_size"],
                           hidden_size=checkpoint["hidden_size"],
                           dropout=checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), vocab


def ask_for_image():
    """Keep asking until the user gives a valid image path. Returns None if they quit."""
    while True:
        text = input("\nImage path (or q to quit): ").strip().strip('"').strip("'")
        if text.lower() in ("q", "quit", "exit"):
            return None
        if not text:
            print("Please type a path.")
            continue
        path = Path(text)
        if not path.is_file():
            print(f"File not found: {path}")
            continue
        try:
            return Image.open(path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            print("That file is not a valid image. Try a .jpg or .png file.")


def show(image, caption):
    """Display the image with its caption as the title."""
    plt.figure(figsize=(7, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.title(caption, fontsize=14, wrap=True)
    plt.tight_layout()
    plt.show()   # the program waits here until you close the window


def main():
    device = get_device()
    print("Loading models (the first run downloads ResNet50, about 100 MB)...")
    decoder, vocab = load_decoder(device)
    encoder, transform = load_encoder(device)
    print("Ready.")

    while True:
        image = ask_for_image()
        if image is None:
            print("Goodbye!")
            break
        feature = encode_images(encoder, transform, [image], device)[0].to(device)
        word_ids = decoder.generate(feature, vocab.start_idx, vocab.end_idx,
                                    config.MAX_CAPTION_LEN)
        text = vocab.decode(word_ids)
        caption = text.capitalize() + "." if text else "(no caption generated)"
        print("Caption:", caption)
        show(image, caption)


if __name__ == "__main__":
    main()