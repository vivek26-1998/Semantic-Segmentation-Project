import os
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, BatchNormalization, Activation
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import TerminateOnNaN
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# Function to preprocess and augment images and masks
def process_image_and_mask(image_path, mask_path, target_size=(512, 512), augment=True):
    # Read and preprocess image
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)  # Assuming images are still JPEG
    image = tf.image.resize(image, target_size)
    image = tf.cast(image, tf.float32) / 255.0  # Normalize image to [0, 1]

    # Read and preprocess mask
    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)  # Decode PNG mask
    mask = tf.image.resize(mask, target_size, method='nearest')  # Resize mask with nearest interpolation
    mask = tf.cast(mask, tf.int32)  # Ensure mask is integer type

    # Data Augmentation (only for training)
    if augment:
        # Random horizontal and vertical flipping
        if tf.random.uniform(()) > 0.5:
            image = tf.image.flip_left_right(image)
            mask = tf.image.flip_left_right(mask)
        if tf.random.uniform(()) > 0.5:
            image = tf.image.flip_up_down(image)
            mask = tf.image.flip_up_down(mask)

        # Random rotation (90-degree increments)
        k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)  # Random 0, 1, 2, or 3
        image = tf.image.rot90(image, k)
        mask = tf.image.rot90(mask, k)

        # Random brightness adjustment (only for images)
        image = tf.image.random_brightness(image, max_delta=0.1)

        # Random contrast adjustment (only for images)
        image = tf.image.random_contrast(image, lower=0.8, upper=1.2)

    return image, mask

# Function to create a data generator with augmentation option
def data_generator(image_dir, mask_dir, batch_size, target_size=(512, 512), augment=True):
    image_files = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg')])
    mask_files = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.png')])

    if len(image_files) == 0 or len(mask_files) == 0:
        raise ValueError("Error: Image or mask directory is empty.")
    if len(image_files) != len(mask_files):
        raise ValueError(f"Mismatch: {len(image_files)} images vs {len(mask_files)} masks.")

    dataset = tf.data.Dataset.from_tensor_slices((image_files, mask_files))
    dataset = dataset.map(lambda img, mask: process_image_and_mask(img, mask, target_size, augment),
                          num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).shuffle(buffer_size=100).prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

# U-Net model definition with BatchNormalization
def unet(input_size=(512, 512, 3), num_classes=4):
    inputs = Input(input_size)
    
    # Downsampling path
    c1 = Conv2D(64, (3, 3), padding='same')(inputs)
    c1 = BatchNormalization()(c1)
    c1 = Activation('relu')(c1)
    c1 = Conv2D(64, (3, 3), padding='same')(c1)
    c1 = BatchNormalization()(c1)
    c1 = Activation('relu')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, (3, 3), padding='same')(p1)
    c2 = BatchNormalization()(c2)
    c2 = Activation('relu')(c2)
    c2 = Conv2D(128, (3, 3), padding='same')(c2)
    c2 = BatchNormalization()(c2)
    c2 = Activation('relu')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(256, (3, 3), padding='same')(p2)
    c3 = BatchNormalization()(c3)
    c3 = Activation('relu')(c3)
    c3 = Conv2D(256, (3, 3), padding='same')(c3)
    c3 = BatchNormalization()(c3)
    c3 = Activation('relu')(c3)

    # Upsampling path
    u4 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c3)
    u4 = concatenate([u4, c2])
    c4 = Conv2D(128, (3, 3), padding='same')(u4)
    c4 = BatchNormalization()(c4)
    c4 = Activation('relu')(c4)
    c4 = Conv2D(128, (3, 3), padding='same')(c4)
    c4 = BatchNormalization()(c4)
    c4 = Activation('relu')(c4)

    u5 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = concatenate([u5, c1])
    c5 = Conv2D(64, (3, 3), padding='same')(u5)
    c5 = BatchNormalization()(c5)
    c5 = Activation('relu')(c5)
    c5 = Conv2D(64, (3, 3), padding='same')(c5)
    c5 = BatchNormalization()(c5)
    c5 = Activation('relu')(c5)

    # Output layer with softmax activation for multi-class segmentation
    outputs = Conv2D(num_classes, (1, 1), activation='softmax')(c5)
    return Model(inputs, outputs)

# Main script
if __name__ == "__main__":
    # Directories
    train_image_dir = './dataset/train/images'
    train_mask_dir = './dataset/train/masks'
    val_image_dir = './dataset/val/images'
    val_mask_dir = './dataset/val/masks'

    # Hyperparameters
    BATCH_SIZE = 8
    EPOCHS = 30
    INPUT_SIZE = (512, 512, 3)
    NUM_CLASSES = 4

    # Create data generators
    train_data = data_generator(train_image_dir, train_mask_dir, batch_size=BATCH_SIZE, augment=True)  # Augment training data
    val_data = data_generator(val_image_dir, val_mask_dir, batch_size=BATCH_SIZE, augment=False)  # No augmentation for validation

    # Create and compile the model
    model = unet(input_size=INPUT_SIZE, num_classes=NUM_CLASSES)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), 
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Add TerminateOnNaN callback to stop training if NaNs occur
    callbacks = [TerminateOnNaN(),
                 EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]

    # Train the model
    model.fit(train_data, validation_data=val_data, epochs=EPOCHS, callbacks=callbacks)

    # Save the model
    model.save('unet_model_augmented.h5')
