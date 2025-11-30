import tensorflow as tf
import matplotlib.pyplot as plt
import os
import numpy as np
import random
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Set random seeds for reproducibility
seed = 123
tf.random.set_seed(seed)
np.random.seed(seed)
random.seed(seed)

print("GPU available:", tf.config.list_physical_devices('GPU'))

# Parameters (update dataset path accordingly)
dataset_path = r"D:\house_plant_species_AI"
img_size = (224, 224)
batch_size = 64

# Load file paths and labels
def get_file_paths_and_labels(directory):
    file_paths = []
    labels = []
    class_names = sorted(os.listdir(directory))
    for label_index, class_name in enumerate(class_names):
        class_dir = os.path.join(directory, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            if fpath.lower().endswith((".jpg", ".jpeg", ".png")):
                file_paths.append(fpath)
                labels.append(label_index)
    return file_paths, labels, class_names

file_paths, labels, class_names = get_file_paths_and_labels(dataset_path)
num_classes = len(class_names)
print("Classes:", class_names, "Number of classes:", num_classes)

# Split into train / val / test
X_temp, X_test, y_temp, y_test = train_test_split(file_paths, labels, test_size=0.1, stratify=labels, random_state=seed)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, stratify=y_temp, random_state=seed)

# Decode and preprocess images
def decode_and_resize(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, img_size)
    return img, tf.cast(label, tf.int32)

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).map(decode_and_resize)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).map(decode_and_resize)
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).map(decode_and_resize)

# Data augmentation first
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.1)
])

# Preprocessing for ResNet50V2
preprocess_input = tf.keras.applications.resnet_v2.preprocess_input

# Prepare dataset pipeline
def prepare(ds, training=False):
    if training:
        ds = ds.map(lambda x, y: (data_augmentation(x), y))
    ds = ds.map(lambda x, y: (preprocess_input(x), tf.one_hot(y, num_classes)))
    ds = ds.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = prepare(train_ds, training=True)
val_ds = prepare(val_ds)
test_ds = prepare(test_ds)

# Load pretrained base (transfer learning)
base_model = tf.keras.applications.ResNet50V2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Final classification model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=3, verbose=1),
    tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True)
]

print("--- Training model ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=200,
    callbacks=callbacks
)

# Load best saved model and save final version
model = tf.keras.models.load_model("best_model.keras")
model.save("plant_model_final.keras")

# Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.legend()
plt.show()

# Evaluate on test set
print("--- Testing model ---")
loss, acc = model.evaluate(test_ds)
print(f"Test accuracy: {acc:.4f}")

# Predictions and classification report
preds = model.predict(test_ds)
y_pred = np.argmax(preds, axis=1)
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for x, y in test_ds])

print("Classification report:")
print(classification_report(y_true, y_pred, target_names=class_names))