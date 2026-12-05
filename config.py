"""Settings for the image captioning project.
Everything you might want to change lives here."""

from pathlib import Path

# ---------- Paths ----------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "flickr8k"
IMAGES_DIR = DATA_DIR / "Images"
CAPTIONS_FILE = DATA_DIR / "captions.txt"
FEATURES_FILE = PROJECT_DIR / "data" / "features.pt"   # saved ResNet features
MODEL_FILE = PROJECT_DIR / "models" / "caption_model.pt"  # trained decoder

# ---------- Vocabulary ----------
MIN_WORD_FREQ = 5       # words seen fewer times than this become <unk>
MAX_CAPTION_LEN = 30    # longest caption (in words) we train on or generate

# ---------- Model ----------
EMBED_SIZE = 256        # size of each word vector
HIDDEN_SIZE = 512       # size of the LSTM memory
DROPOUT = 0.5           # randomly switches off 50% of values while training to reduce overfitting

# ---------- Training ----------
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.1      # 10% of images are held back to check the model
SEED = 42               # makes the train/validation split repeatable