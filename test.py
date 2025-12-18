
import argparse
import numpy as np
from pickle import load
from PIL import Image
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.models import load_model
import tensorflow as tf

def extract_feature_single(filename, model):
    img = load_img(filename, target_size=(299,299))
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feat = model.predict(arr)
    return feat.reshape((feat.shape[0], feat.shape[1]))  # (1,2048)

def word_for_id(integer, tokenizer):
    for w, i in tokenizer.word_index.items():
        if i == integer:
            return w
    return None

def generate_desc(model, tokenizer, photo, max_length):
    in_text = 'start'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([photo, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = word_for_id(yhat, tokenizer)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'end':
            break
    return in_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()

    tokenizer = load(open("tokenizer.p", "rb"))
    vocab_size = len(tokenizer.word_index) + 1
    try:
        max_length = int(open("max_length.txt").read().strip())
        print("Loaded max_length =", max_length)
    except:
        max_length = 34 # set to the same max length you used for training or compute similarly

    # load model and xception feature extractor
    model = load_model(args.model)
    xcep = Xception(include_top=False, pooling='avg', weights='imagenet')

    photo = extract_feature_single(args.image, xcep)
    description = generate_desc(model, tokenizer, photo, max_length)
    print("Generated caption:", description)
