import pandas as pd
df = pd.read_csv('letter-recognition.data', header=None)
# Assign column names (1 label + 16 features)
df.columns = ['letter','x1','x2','x3','x4','x5','x6','x7','x8',
              'x9','x10','x11','x12','x13','x14','x15','x16']
df.head()

#

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
# X = input features, y = output labels
X = df.drop('letter', axis=1)
y = df['letter']

# Convert letters (A–Z) → numbers (0–25)
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#

# Standardize features (important for neural networks)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)   # fit + transform on train
X_test = scaler.transform(X_test)         # only transform on test

#

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
# Build Deep Neural Network
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(16,))) # Hidden layer 1
model.add(Dense(32, activation='relu')) # Hidden layer 2
model.add(Dense(26, activation='softmax')) # Output layer (26 classes → softmax)

# Compile model
model.compile(
    optimizer='adam',                           # optimizer
    loss='sparse_categorical_crossentropy',     # for integer labels
    metrics=['accuracy']                        # evaluation metric
)

# Display a summary of the model architecture
model.summary()

#

# Train model
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

#

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Accuracy:", accuracy)
print("Loss:", loss)

#

import matplotlib.pyplot as plt
# Plot training vs validation accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.show()

#

from sklearn.metrics import confusion_matrix
# Confusion matrix (optional)
y_pred = model.predict(X_test)
y_pred = y_pred.argmax(axis=1)

cm = confusion_matrix(y_test, y_pred)
print(cm)