import tensorflow as tf

def build_conv1d_model(max_images_per_series, num_features, num_classes):
    """
    Builds the 1D Convolutional Neural Network architecture for time-series classification.
    Based on the original NASA ARSET AgML 2024 pipeline.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(
            filters=64, 
            kernel_size=5, 
            activation='relu', 
            input_shape=(max_images_per_series, num_features)
        ),
        tf.keras.layers.Conv1D(filters=64, kernel_size=5, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(units=50, activation='relu'),
        tf.keras.layers.Dense(units=num_classes),
        tf.keras.layers.Softmax(),
    ])
    return model