

import os
import string
import argparse
from pickle import dump, load
from tqdm.auto import tqdm
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout
from tensorflow.keras.layers import add
from tensorflow.keras.models import Model

# ====== CONFIG ======
dataset_text = "Flickr8k_text"
dataset_images = "Flicker8k_Dataset"

# Default training limits to keep runtime reasonable on personal machines
DEFAULT_BATCH_SIZE = 32
DEFAULT_STEPS_CAP = 800   # cap steps_per_epoch to this by default (controls training time)
# ====================


def load_doc(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return f.read()


def save_descriptions(descriptions, filename):
    lines = []
    for key, desc_list in descriptions.items():
        for d in desc_list:
            lines.append(key + '\t' + d)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def extract_features_tfdata(image_dir, model=None, limit=None, batch_size=32):
    """
    Fast extraction using tf.data pipeline and model.predict on batches.
    Returns a dict mapping filename -> feature vector (shape (2048,))
    """
    if model is None:
        model = Xception(include_top=False, pooling="avg", weights="imagenet")

    valid_ext = {'.jpg', '.jpeg', '.png'}
    all_files = [f for f in sorted(os.listdir(image_dir)) if os.path.splitext(f)[1].lower() in valid_ext]
    if limit is not None:
        all_files = all_files[:limit]

    if len(all_files) == 0:
        return {}

    filepaths = [os.path.join(image_dir, f) for f in all_files]

    # tf.data loader
    def _load_and_preprocess(path):
        img_raw = tf.io.read_file(path)
        img = tf.image.decode_image(img_raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [299, 299])
        # xception preprocess_input expects float inputs in range [-1, 1]
        img = tf.cast(img, tf.float32)
        img = preprocess_input(img)  # from tf.keras.applications.xception
        return img

    ds = tf.data.Dataset.from_tensor_slices(filepaths)
    ds = ds.map(lambda p: _load_and_preprocess(p), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    features_all = model.predict(ds, verbose=1)
    # features_all shape (N, 2048)
    features = {}
    for fname, feat in zip(all_files, features_all):
        features[fname] = feat.astype(np.float32)  # store as 1D array (2048,)
    return features


def load_photos_list(filename):
    txt = load_doc(filename)
    photos = [line.strip() for line in txt.splitlines() if line.strip()]
    # only keep ones that actually exist
    photos_present = [p for p in photos if os.path.exists(os.path.join(dataset_images, p))]
    return photos_present


def load_clean_descriptions(desc_file, photos):
    txt = load_doc(desc_file)
    descriptions = {}
    for line in txt.splitlines():
        if not line.strip(): continue
        parts = line.split()
        image = parts[0]
        caption_words = parts[1:]
        if image in photos:
            descriptions.setdefault(image, []).append('<start> ' + " ".join(caption_words) + ' <end>')
    return descriptions


def dict_to_list(descriptions):
    all_desc = []
    for v in descriptions.values():
        all_desc.extend(v)
    return all_desc


def create_tokenizer(descriptions):
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(desc_list)
    return tokenizer


def max_length(descriptions):
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)


def create_sequences(tokenizer, max_len, desc_list, feature, vocab_size_local):
    X1, X2, y = [], [], []
    for desc in desc_list:
        seq = tokenizer.texts_to_sequences([desc])[0]
        for i in range(1, len(seq)):
            in_seq, out_seq = seq[:i], seq[i]
            in_seq = pad_sequences([in_seq], maxlen=max_len)[0]
            out_seq = to_categorical([out_seq], num_classes=vocab_size_local)[0]
            X1.append(feature)   # feature is a 1D array (2048,)
            X2.append(in_seq)
            y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)


def data_generator(descriptions, features_dict, tokenizer, max_len, vocab_size_local, batch_size=32):
    """
    Returns a tf.data.Dataset that yields batches: ({'input_1':..., 'input_2':...}, y)
    """
    image_keys = list(descriptions.keys())

    def gen():
        while True:
            for key in image_keys:
                if key not in features_dict:  # skip missing features
                    continue
                feature = features_dict[key]
                # if feature stored as (1,2048), flatten
                feature_vec = np.array(feature).reshape(-1)
                input_image, input_sequence, output_word = create_sequences(tokenizer, max_len, descriptions[key], feature_vec, vocab_size_local)
                for i in range(len(input_image)):
                    yield ({'input_1': input_image[i], 'input_2': input_sequence[i]}, output_word[i])

    output_signature = (
        {
            'input_1': tf.TensorSpec(shape=(2048,), dtype=tf.float32),
            'input_2': tf.TensorSpec(shape=(max_len,), dtype=tf.int32)
        },
        tf.TensorSpec(shape=(vocab_size_local,), dtype=tf.float32)
    )

    ds = tf.data.Dataset.from_generator(lambda: gen(), output_signature=output_signature)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def define_model(vocab_size_local, max_len_local):
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_len_local,), name='input_2')
    se1 = Embedding(vocab_size_local, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size_local, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    model.summary()
    return model


def get_steps_per_epoch(descriptions, batch_size=32, cap=DEFAULT_STEPS_CAP):
    total_sequences = 0
    for caps in descriptions.values():
        for c in caps:
            total_sequences += max(0, len(c.split()) - 1)
    raw_steps = max(1, total_sequences // batch_size)
    # cap the number of steps to avoid extremely long epochs
    return min(raw_steps, cap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract-features', action='store_true', help='Extract features and save features.p')
    parser.add_argument('--limit', type=int, default=None, help='Limit images processed (for testing)')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs to train')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--steps-per-epoch', type=int, default=None, help='Optional override for steps_per_epoch')
    args = parser.parse_args()

    # 1) Ensure images/text exist
    images_list_file = os.path.join(dataset_text, "Flickr_8k.trainImages.txt")
    if not os.path.exists(images_list_file):
        print(f"ERROR: missing images list file: {images_list_file}")
        return

    # 2) Load / compute features.p
    if os.path.exists("features.p"):
        print("Loading existing features.p ...")
        features_dict = load(open("features.p", "rb"))
    else:
        if args.extract_features:
            print("Extracting features (this may download model weights) ...")
            features_dict = extract_features_tfdata(dataset_images, limit=args.limit, batch_size=args.batch_size)
            if not features_dict:
                print("No features extracted; check dataset_images folder and file names. Exiting.")
                return
            dump(features_dict, open("features.p", "wb"))
            print(f"Saved {len(features_dict)} features -> features.p")
        else:
            print("features.p not found. Either run with --extract-features or place a features.p in the project root.")
            return

    # 3) Ensure descriptions.txt exists or build it from Flickr token file
    desc_file = "descriptions.txt"
    if not os.path.exists(desc_file):
        token_file = os.path.join(dataset_text, "Flickr8k.token.txt")
        if not os.path.exists(token_file):
            print("descriptions.txt and Flickr8k.token.txt missing. Provide token file or descriptions.txt.")
            return
        print("Building descriptions.txt from token file ...")
        raw = load_doc(token_file)
        table = str.maketrans('', '', string.punctuation)
        descs = {}
        for line in raw.splitlines():
            if not line.strip(): continue
            if '\t' in line:
                img_tag, caption = line.split('\t', 1)
            else:
                parts = line.split()
                img_tag = parts[0]
                caption = " ".join(parts[1:])
            img = img_tag.split('#')[0]
            words = [w.lower().translate(table) for w in caption.split()]
            words = [w for w in words if len(w) > 1 and w.isalpha()]
            caption_clean = " ".join(words)
            if caption_clean:
                descs.setdefault(img, []).append(caption_clean)
        if not descs:
            print("Failed to parse captions from token file.")
            return
        save_descriptions(descs, desc_file)
        print(f"Wrote {desc_file} ({sum(len(v) for v in descs.values())} captions)")

    # 4) Load training lists and descriptions/features
    train_imgs = load_photos_list(images_list_file)
    train_descriptions = load_clean_descriptions(desc_file, train_imgs)
    train_features = {k: v for k, v in load(open("features.p", "rb")).items() if k in train_imgs}

    if not train_descriptions:
        print("No train descriptions found for listed train images. Exiting.")
        return

    # 5) Tokenizer, vocab and length
    tokenizer = create_tokenizer(train_descriptions)
    dump(tokenizer, open("tokenizer.p", "wb"))
    vocab_size = len(tokenizer.word_index) + 1
    max_len = max_length(train_descriptions)

    print("Vocabulary size:", vocab_size)
    print("Max description length:", max_len)
    print("Train images:", len(train_descriptions))

    # 6) Create dataset and model
    batch_size = args.batch_size
    dataset = data_generator(train_descriptions, train_features, tokenizer, max_len, vocab_size, batch_size=batch_size)

    steps = args.steps_per_epoch if args.steps_per_epoch is not None else get_steps_per_epoch(train_descriptions, batch_size=batch_size, cap=DEFAULT_STEPS_CAP)
    print("Using steps_per_epoch:", steps)

    model = define_model(vocab_size, max_len)
    os.makedirs("models", exist_ok=True)

    for epoch in range(args.epochs):
        print(f"Starting epoch {epoch+1}/{args.epochs}")
        model.fit(dataset, epochs=1, steps_per_epoch=steps, verbose=1)
        model_path = os.path.join("models", f"model_{epoch}.h5")
        model.save(model_path)
        print("Saved model to", model_path)


if __name__ == "__main__":
    main()
