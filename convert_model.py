import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

# Rebuild model architecture (same as training)
model = Sequential([
    Embedding(input_dim=10000, output_dim=128, input_length=500),
    SimpleRNN(128, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Load old weights
model.load_weights("simple_rnn_imdb.h5")

# Save in modern format
model.save("simple_rnn_imdb.keras")

print("Model converted successfully!")
