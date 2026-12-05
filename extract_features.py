"""Step 1 of the pipeline: run ResNet50 over every Flickr8k image once and save the results.
Training the LSTM then only needs these saved numbers, not the images,
which makes training much faster on a normal laptop."""

import time

import torch
from PIL import Image

import config
from encoder import encode_images, get_device, load_encoder

BATCH = 32   # images processed together


def main():
    image_paths = sorted(config.IMAGES_DIR.glob("*.jpg"))
    if not image_paths:
        print(f"No .jpg files found in {config.IMAGES_DIR}")
        print("Check that the dataset is extracted to data/flickr8k/Images")
        return

    device = get_device()
    print(f"Found {len(image_paths)} images. Using device: {device}")
    print("The first run also downloads the ResNet50 weights (about 100 MB).")
    encoder, transform = load_encoder(device)

    features = {}   # image file name -> tensor of 2048 numbers
    start = time.time()
    for i in range(0, len(image_paths), BATCH):
        batch_paths = image_paths[i:i + BATCH]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        batch_features = encode_images(encoder, transform, images, device)
        for path, feature in zip(batch_paths, batch_features):
            features[path.name] = feature

        done = min(i + BATCH, len(image_paths))
        if (i // BATCH) % 10 == 0 or done == len(image_paths):
            minutes = (time.time() - start) / 60
            print(f"  {done}/{len(image_paths)} images done ({minutes:.1f} min)")

    config.FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, config.FEATURES_FILE)
    print(f"Saved features to {config.FEATURES_FILE}")


if __name__ == "__main__":
    main()