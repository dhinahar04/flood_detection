from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

# Note: ImageDataGenerator is deprecated, using tf.keras.preprocessing.image_dataset_from_directory instead

CLASS_NAMES = ['Flooding', 'No Flooding']
IMG_SIZE = (224, 224)
BATCH_SIZE = 10


def build_data_generators(data_root: Path, batch_size: int = BATCH_SIZE):
    train_dir = data_root / 'train'
    valid_dir = data_root / 'valid'
    test_dir = data_root / 'test'

    required_dirs = [train_dir, valid_dir, test_dir]
    missing = [str(p) for p in required_dirs if not p.exists()]
    if missing:
        raise FileNotFoundError(
            'Missing data folders. Expected train/valid/test under '
            f'{data_root}. Missing: {missing}'
        )

    # Use modern API instead of deprecated ImageDataGenerator
    train_gen = tf.keras.preprocessing.image_dataset_from_directory(
        directory=train_dir,
        labels='inferred',
        label_mode='categorical',
        seed=42,
        shuffle=True,
        batch_size=batch_size,
        image_size=IMG_SIZE,
        interpolation='bilinear'
    )
    
    # Apply preprocessing to training data
    train_gen = train_gen.map(
        lambda x, y: (tf.keras.applications.mobilenet.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    valid_gen = tf.keras.preprocessing.image_dataset_from_directory(
        directory=valid_dir,
        labels='inferred',
        label_mode='categorical',
        seed=42,
        shuffle=False,
        batch_size=batch_size,
        image_size=IMG_SIZE,
        interpolation='bilinear'
    )
    
    # Apply preprocessing to validation data
    valid_gen = valid_gen.map(
        lambda x, y: (tf.keras.applications.mobilenet.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    test_gen = tf.keras.preprocessing.image_dataset_from_directory(
        directory=test_dir,
        labels='inferred',
        label_mode='categorical',
        seed=42,
        shuffle=False,
        batch_size=batch_size,
        image_size=IMG_SIZE,
        interpolation='bilinear'
    )
    
    # Apply preprocessing to test data
    test_gen = test_gen.map(
        lambda x, y: (tf.keras.applications.mobilenet.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return train_gen, valid_gen, test_gen


def build_model() -> keras.Model:
    base_model = tf.keras.applications.mobilenet.MobileNet(
        weights='imagenet',
        include_top=False,
        input_shape=IMG_SIZE + (3,)
    )
    for layer in base_model.layers[:-23]:
        layer.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)

    model = keras.Model(inputs, outputs, name='flood_detector')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_model(args):
    train_gen, valid_gen, test_gen = build_data_generators(args.data_root, args.batch_size)
    model = build_model()

    history = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen),
        validation_data=valid_gen,
        validation_steps=len(valid_gen),
        epochs=args.epochs,
        verbose=2
    )

    model.save(args.model_path)
    print(f'Model saved to {args.model_path}')

    plot_history(history, args.output_dir / 'training_curves.png')
    evaluate_model(model, test_gen, args.output_dir / 'test_metrics.json')


def plot_history(history, save_path: Path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(history.history['loss'], label='Train loss')
    axs[0].plot(history.history['val_loss'], label='Val loss')
    axs[0].set_title('Loss')
    axs[0].legend()

    axs[1].plot(history.history['accuracy'], label='Train acc')
    axs[1].plot(history.history['val_accuracy'], label='Val acc')
    axs[1].set_title('Accuracy')
    axs[1].legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f'Training curves saved to {save_path}')


def evaluate_model(model: keras.Model, test_gen, save_path: Path):
    # Collect all predictions and labels
    y_true = []
    y_pred = []
    
    for images, labels in test_gen:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = dict(
        precision=float(precision_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred)),
        accuracy=float(accuracy_score(y_true, y_pred))
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    save_path.write_text(json.dumps({'metrics': metrics, 'confusion_matrix': cm}, indent=2))
    print(f'Evaluation metrics saved to {save_path}')


def preprocess_single_image(file_path: Path):
    img = image.load_img(file_path, target_size=IMG_SIZE)
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    return tf.keras.applications.mobilenet.preprocess_input(arr)


def run_inference(args):
    model = keras.models.load_model(args.model_path)
    infer_images = sorted([
        path for path in args.eval_dir.iterdir()
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    ])
    if not infer_images:
        raise FileNotFoundError(f'No images found in {args.eval_dir}')

    results = []
    for img_path in infer_images:
        preds = model.predict(preprocess_single_image(img_path))
        idx = int(np.argmax(preds))
        results.append({
            'file': str(img_path),
            'label': CLASS_NAMES[idx],
            'probabilities': preds[0].tolist()
        })

    output_json = args.output_dir / 'eval_predictions.json'
    output_json.write_text(json.dumps(results, indent=2))
    print(f'Saved predictions for {len(results)} images to {output_json}')


def make_parser():
    parser = argparse.ArgumentParser(description='Flood detection trainer/evaluator')
    parser.add_argument('--mode', choices=['train', 'evaluate'], required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--eval-dir', type=Path, default=Path('evaluate'))
    parser.add_argument('--model-path', type=Path, default=Path('fine_tuned_flood_detection_model.keras'))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'evaluate':
        run_inference(args)
    else:
        raise ValueError(f'Unsupported mode: {args.mode}')


if __name__ == '__main__':
    main()

