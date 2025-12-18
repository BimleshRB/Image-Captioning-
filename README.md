# Image Captioning on Flickr8k (TensorFlow + Xception)

A lightweight image captioning pipeline for the Flickr8k dataset using an Xception-based visual encoder and an LSTM decoder built with TensorFlow/Keras. The repo includes training, feature extraction, and a simple caption generation script.

## Project Structure
- `main.py` – end-to-end training script (feature extraction, tokenizer creation, model training, checkpointing).
- `test.py` – load a trained model to generate a caption for a single image.
- `requirements.txt` – Python dependencies (tuned for macOS with Metal acceleration).
- `descriptions.txt` – cleaned Flickr8k captions (auto-built if absent).
- `features.p` – cached CNN features per image (created by `main.py --extract-features`).
- `tokenizer.p` – fitted tokenizer saved during training.
- `models/` – trained weights (e.g., `model_0.h5`).
- `Flicker8k_Dataset/` – image directory (JPEGs).
- `Flickr8k_text/` – caption metadata (e.g., `Flickr_8k.trainImages.txt`, `Flickr8k.token.txt`).

## Setup
1) Create/activate a Python environment (e.g., `python -m venv .venv && source .venv/bin/activate`).
2) Install deps:
```bash
pip install -r requirements.txt
```
3) Download Flickr8k assets:
   - Images → place JPEGs under `Flicker8k_Dataset/`.
   - Text files → place under `Flickr8k_text/` (`Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt`, `Flickr_8k.testImages.txt`, `Flickr8k.token.txt`).

## Workflow
### 1) Extract CNN features (once)
```bash
python main.py --extract-features --limit 2000   # remove --limit to process all
```
- Outputs `features.p` mapping filename → 2048-dim feature vector.
- Uses Xception (ImageNet weights) via TensorFlow; may download weights on first run.

### 2) Train the caption model
```bash
python main.py --epochs 5 --batch-size 32
```
- If `descriptions.txt` is missing, it is built from `Flickr8k.token.txt` with basic cleaning.
- Training uses only images listed in `Flickr_8k.trainImages.txt` and caps `steps_per_epoch` by default (`DEFAULT_STEPS_CAP=800`) to keep runs short on personal machines. Override with `--steps-per-epoch` if desired.
- Saves models to `models/model_<epoch>.h5`, tokenizer to `tokenizer.p`.
- Consider saving the computed max caption length for inference:
```bash
python - <<'PY'
from pickle import load
from main import load_clean_descriptions, load_photos_list, max_length, dataset_text
train_imgs = load_photos_list(f"{dataset_text}/Flickr_8k.trainImages.txt")
descs = load_clean_descriptions('descriptions.txt', train_imgs)
print(max_length(descs))
PY
# example: echo 34 > max_length.txt
```

### 3) Generate a caption for an image
```bash
python test.py --image path/to/photo.jpg --model models/model_0.h5
```
- Requires `tokenizer.p`, the chosen `model_*.h5`, and either `max_length.txt` or the fallback (default 34).
- Outputs a caption prefixed with `Generated caption:`.

## Tips
- Ensure macOS TensorFlow packages match your Python version; the pinned versions target TF 2.12 on Apple Silicon with Metal acceleration.
- If you change the dataset directories, update `dataset_images` / `dataset_text` in `main.py`.
- Training time scales with `steps_per_epoch` and caption length; adjust `--limit` during feature extraction for quick smoke tests.

## Attribution
Flickr8k dataset: Hodosh, Young, and Hockenmaier (2013). Use according to the dataset license.
