import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Bidirectional

def run_bidirectional_model(input_text):
    text = "Ini adalah contoh text yang diaktifkan oleh Recurrent Neural Networks"
    chars = sorted(list(set(text)))
    char_to_index = {char: i for i, char in enumerate(chars)}
    index_to_char = {i: char for i, char in enumerate(chars)}

    seq_length = 5
    sequences, labels = [], []

    for i in range(len(text) - seq_length):
        seq = text[i:i + seq_length]
        label = text[i + seq_length]
        sequences.append([char_to_index[char] for char in seq])
        labels.append(char_to_index[label])

    X = np.array(sequences)
    y = np.array(labels)
    X_one_hot = tf.one_hot(X, len(chars))
    y_one_hot = tf.one_hot(y, len(chars))

    model = Sequential([
        Bidirectional(SimpleRNN(50, activation='relu'), input_shape=(seq_length, len(chars))),
        Dense(len(chars), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_one_hot, y_one_hot, epochs=50, verbose=0)

    generated_text = input_text
    for i in range(60):
        x = np.array([[char_to_index.get(char, 0) for char in generated_text[-seq_length:]]])
        x_one_hot = tf.one_hot(x, len(chars))
        prediction = model.predict(x_one_hot, verbose=0)
        next_index = np.argmax(prediction)
        next_char = index_to_char[next_index]
        generated_text += next_char

    return generated_text
