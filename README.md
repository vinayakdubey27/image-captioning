# Image Captioning (CNN + LSTM)

A deep learning project that writes a short English caption for any image and shows the image together with the caption. It follows the "Show and Tell" idea: a pre-trained CNN reads the image, and an LSTM writes the sentence one word at a time.

![Demo](screenshots/demo.jpeg)

## Features

- Uses a pre-trained **ResNet50** (ImageNet weights) to extract visual features from images
- Uses an **LSTM decoder**, trained by me on the **Flickr8k** dataset, to generate captions word by word
- Shows the input image with its generated caption as the title (matplotlib)
- Handles bad input: missing file, a file that is not an image, empty input
- Runs on a normal laptop CPU, no GPU needed
- A trained model is included in `models/`, so the demo can be run without training

## Project structure

| File | What it does |
|---|---|
| `config.py` | All settings and file paths in one place |
| `encoder.py` | Loads the frozen ResNet50 and turns images into 2048 numbers |
| `vocabulary.py` | Cleans captions and converts words to numbers and back |
| `extract_features.py` | Runs ResNet50 once over all images and saves the features |
| `model.py` | The LSTM decoder that writes the caption |
| `train.py` | Trains the decoder and saves the best model |
| `caption.py` | The demo: asks for an image path, then shows the image with its caption |

## How to run

Tested with Python 3.13 on Windows. PyTorch does not support very new Python versions, so use 3.10 to 3.13.

1. Install the libraries:

```
pip install -r requirements.txt
```

2. **Just try the demo** (uses the included trained model):

```
python caption.py
```

Paste the path of any `.jpg` or `.png` image when asked. A window shows the image with its caption. Close it to try another image, or type `q` to quit. The first run downloads the ResNet50 weights (about 100 MB), so it needs internet.

3. **Train it yourself** (optional):
   - Download the Flickr8k dataset from Kaggle (`adityajn105/flickr8k`) and put it in `data/flickr8k/` so you have `data/flickr8k/Images/` and `data/flickr8k/captions.txt`. The dataset is not included in this repository.
   - Extract the image features (about 15 to 20 minutes on CPU):

```
python extract_features.py
```

   - Train the decoder (about 30 to 60 minutes on CPU):

```
python train.py
```

## How it works

1. **Encoder.** ResNet50 is pre-trained on ImageNet. I remove its last classification layer, so each image becomes a vector of 2048 numbers that describes what is in it. The encoder is frozen and never trained.
2. **Feature caching.** Running ResNet on 8,091 images takes a while, so `extract_features.py` does it once and saves the results. Training then only works with the saved numbers, which is much faster.
3. **Vocabulary.** Captions are lowercased and cleaned. Words that appear fewer than 5 times become `<unk>`, which gives a vocabulary of 2,815 words. Special tokens `<start>`, `<end>` and `<pad>` mark the sentence start, end and padding.
4. **Decoder.** The image vector is shrunk to the size of a word vector and given to the LSTM as its first input. After that the LSTM receives `<start>` and predicts word 1, receives word 1 and predicts word 2, and so on until it predicts `<end>`.
5. **Training.** Cross-entropy loss with Adam, 15 epochs, batch size 64. The data is split by image (90% train, 10% validation), so the same picture is never in both sets. The model with the lowest validation loss is saved.
6. **Generating a caption.** At prediction time the model picks the most likely next word at each step (greedy decoding).

**Result:** after 15 epochs the final training loss was 1.73 and the validation loss was 2.56.

## Limitations and future improvements

Limitations:

- Captions are sometimes wrong. The model can give a believable sentence that does not match the image, for example calling a girl in a kiddie pool "a child holding a yellow toy".
- It only learned from 8,000 images, so it works best on everyday scenes such as people, dogs and outdoor activities, and poorly on unusual objects.
- There is no attention mechanism, so the LSTM only sees one summary vector of the whole image.
- Greedy decoding gives plain, safe sentences.
- The CNN is frozen, so it is never adapted to captioning.
- I only measured the loss. I did not calculate standard caption scores such as BLEU.
- The demo is command-line based and handles one image at a time.

Future improvements:

- Beam search for better sentences
- An attention mechanism or a Transformer decoder
- Fine-tune the last layers of ResNet
- Train on a bigger dataset such as Flickr30k or MS COCO
- Evaluate with BLEU and CIDEr scores
- A simple web interface or a file picker instead of typing a path

## Reference

Vinyals et al., *Show and Tell: A Neural Image Caption Generator* (2015): https://arxiv.org/abs/1411.4555