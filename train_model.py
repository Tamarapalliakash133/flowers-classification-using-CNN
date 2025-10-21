import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, BatchNormalization, Dense, Flatten
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Load dataset
flowers = tf.keras.utils.image_dataset_from_directory(
    "flower images/flowers",
    label_mode="int",
    batch_size=None
)

# Preprocessing function
def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (32, 32)) / 255.0
    return image, label

# Apply preprocessing
dataset = flowers.map(preprocess).batch(30, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

# Split data
train_data = dataset.take(20)
val_data = dataset.skip(20).take(5)
test_data = dataset.skip(25).take(5)

# Define Sequential model
model = Sequential([
    Conv2D(6, 2, activation='relu', padding='valid', input_shape=(32, 32, 3)),
    BatchNormalization(),
    MaxPool2D(2, strides=1),
    
    Conv2D(16, 2, activation='relu', padding='valid'),
    BatchNormalization(),
    MaxPool2D(2, strides=1),
    
    Flatten(),
    Dense(30, activation='relu'),
    BatchNormalization(),
    Dense(5, activation='softmax')
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
checkpoint = ModelCheckpoint(
    filepath="akash_weights.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# Train model
model.fit(train_data, validation_data=val_data, epochs=20, callbacks=[checkpoint, early_stop])

# Save full model
model.save("akash_model.keras")
