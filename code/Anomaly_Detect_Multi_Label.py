import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Set seed for reproduction of results
tf.random.set_seed(123)
np.random.seed(123)


# Configuration 
DATA_DIR = '/home/engmo/Projects/Anomaly_Detection/data'
HDF5_FILE = 'RadComAWGN.hdf5' 
RAW_IN = os.path.join(DATA_DIR, HDF5_FILE)  # PATH To input RF signals
BATCH_SIZE = 128
LATENT_DIM = 100 # Dimension of the noise vector for the generator
EPOCHS = 8000
INPUT_SHAPE = (256,1) # Signal length, will be use to set the input layer of the GAN models
NUM_CLASSES = 12 # Number of different signal classes
N_TRAIN_PER_CLASS = 3200 #(All normal)
N_Test_PER_CLASS = 300   #(300 Normal + 300 Anomalous)
test_normal_ratio = 0.2       # The portion of clean (normal) signals that will be held for testing
num_anomal_test_data = 1400

embedding_dim = 50


# File to save the trained generator

GENERATOR_MODEL_PATH = 'generator_detection_model.keras'


# Load Data 
def load_data(in_file):
    """
    Loads and normalizes raw RF signals from a hdf5 file
    Args:
        RAW_IN: Input file 
    Return:
        signals (np.ndarray): raw and normalized signals    
        labels (np.ndarray): two levels of labels per signals inlcuding signal class and mod type
        snr (np.ndarray): SNR levels of each signal
    """
    
    dkeys = []
    snr = []
    W = []
    with h5py.File(in_file, 'r') as f:    
        for key in f.keys():
            dkeys.append(key.split(',')[0].strip('(" \' ') + " - " + key.split(',')[1].strip('" \'')) # Labels per signals
            snr.append(int(key.split(',')[2].strip(' ')))  # SNR per signal
            W.append(f[key][:])  # signal
    f.close()
        
    dkeys = np.array(dkeys)  # Labels and SNRs                   
    W = np.array(W)
    snr = np.array(snr)
    
    # Create discrete labels from categorical
    label_map = {}
    
    disc_labels = []
    
    for i, label in enumerate(np.unique(dkeys)):
        label_map[label] = i
        dkeys[dkeys == label] = i
        
    dkeys = dkeys.astype(int)  # cast labels as int array    
    
    # Normalize the loaded data
    W = (W - np.min(W, axis=0)) / (np.max(W, axis=0) - np.min(W, axis = 0))
    W = (W * 2) - 1
    
    # Reshape signals for GAN input: (num_samples, 256, 1)
    W = W.reshape(len(W), -1,1)
    
    return W, dkeys, label_map, snr


# plot a sample clean signal of each label
def plot_sample(signal_set, label_set):
    n_labels = len(label_set)
    fig, axs = plt.subplots(n_labels,1, figsize=(12, 30))
    for i in range(n_labels):
        axs[i].plot(signal_set[i])
        axs[i].set_ylabel(label_set[i])
    plt.savefig('sample_signal_per_type.png')
    plt.show()


def create_conditional_dataset(signals, labels, snr):
    anomal_signals = signals[snr <= 0]
    anomal_labels = labels[snr <= 0]
    clean_signals = signals[snr >= 10]
    clean_labels = labels[snr >= 10]
    
    test_data = []
    train_data = []
    #clean_test_data = []   
    train_labels = []
    test_labels = []
    binary_labels = [] # these are only for test set to differentiate nomrmal and anomalous signals
    
    for label in label_map.values():
        anomal_signals_per_type = anomal_signals[anomal_labels == label]                                    
        clean_signals_per_type = clean_signals[clean_labels == label]
        
        # choose random signals for nomral and anomalous dataset every run 
        anomal_idxs = np.random.permutation(np.arange(len(anomal_signals_per_type)))
        normal_idxs = np.random.permutation(np.arange(len(clean_signals_per_type)))
        test_data.extend(anomal_signals_per_type[anomal_idxs[:num_anomal_test_data]])  
        test_data.extend(clean_signals_per_type[normal_idxs[:int(test_normal_ratio * len(clean_signals_per_type))]])
        train_data.extend(clean_signals_per_type[normal_idxs[int(test_normal_ratio * len(clean_signals_per_type)):]])
        train_labels.extend([label]*int((1 - test_normal_ratio) * len(clean_signals_per_type)))
        test_labels.extend([label]*int((test_normal_ratio * len(clean_signals_per_type)) + num_anomal_test_data))
    
    binary_labels = ([1] * num_anomal_test_data + [0] * int(test_normal_ratio * len(clean_signals_per_type))) * NUM_CLASSES
    
    return np.array(train_data), np.array(test_data), \
np.array(train_labels), np.array(test_labels), np.array(binary_labels)

def build_generator_cgan(latent_dim, NUM_CLASSES, embedding_dim, output_shape):
    """
    Builds the Conditional Generator model.
    Inputs: Noise vector (latent_dim) and signal type label (integer)
    Output: Synthetic RF signal (output_shape)
    """
    noise_input = layers.Input(shape=(latent_dim,), name='noise_input')
    label_input = layers.Input(shape=(1,), dtype='int32', name='label_input')

    # Label embedding
    label_embedding = layers.Embedding(NUM_CLASSES, embedding_dim)(label_input)
    label_embedding = layers.Flatten()(label_embedding)

    # Concatenate noise and label embedding
    merged_input = layers.concatenate([noise_input, label_embedding])

    model = models.Sequential([
        layers.Dense(256, use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Dense(512, use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Dense(1024, use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Dense(output_shape, activation='tanh') # Output scaled to [-1, 1]
    ], name="cgan_generator")
    
    output = model(merged_input)
    return models.Model(inputs=[noise_input, label_input], outputs=output)

def build_discriminator_cgan(NUM_CLASSES, embedding_dim, input_shape):
    """
    Builds the Conditional Discriminator model.
    Inputs: RF signal (input_shape) and signal type label (integer)
    Output: Probability of being real (1 for real, 0 for fake)
    """
    signal_input = layers.Input(shape=(input_shape,), name='signal_input')
    label_input = layers.Input(shape=(1,), dtype='int32', name='label_input')

    # Label embedding
    label_embedding = layers.Embedding(NUM_CLASSES, embedding_dim)(label_input)
    label_embedding = layers.Flatten()(label_embedding)

    # Concatenate signal and label embedding
    merged_input = layers.concatenate([signal_input, label_embedding])

    model = models.Sequential([
        layers.Dense(512),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Dense(256),
        layers.LeakyReLU(),
        layers.Dropout(0.3),

        layers.Dense(1, activation='sigmoid') # Binary classification
    ], name="cgan_discriminator")
    
    output = model(merged_input)
    return models.Model(inputs=[signal_input, label_input], outputs=output)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

# Training Step 
@tf.function
def train_step(signals, labels):
    batch_size = tf.shape(signals)[0]
    noise = tf.random.normal([batch_size, LATENT_DIM])
    
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_signals = generator([noise, labels], training=True)

        # Discriminator receives real signals with their actual labels
        real_output = discriminator([signals, labels], training=True)
        
        # Discriminator receives fake signals with the labels used to generate them
        fake_output = discriminator([generated_signals, labels], training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

    return gen_loss, disc_loss

# Anomaly Detection Function (using the loaded_generator for demonstration) ---

def detect_anomaly_cgan(test_signal, test_label, trained_generator_model, threshold):
    """
    Detects anomaly based on MSE between test_signal and a randomly generated signal
    conditioned on the test_label.
    """
    # Reshape test_signal and test_label for model input
    #test_signal_reshaped = tf.expand_dims(test_signal, axis=0)
    test_signal_reshaped = test_signal
    test_label_reshaped = tf.constant([test_label], dtype=tf.int32)

    # Generate a signal from the trained generator using random noise and the test_label
    random_noise = tf.random.normal([1, LATENT_DIM])
    generated_signal = trained_generator_model([random_noise, test_label_reshaped], training=False)[0].numpy()

    # Calculate MSE
    mse = mean_squared_error(test_signal_reshaped, generated_signal)
    return mse, mse > threshold

signals, labels, label_map, snr = load_data(RAW_IN)

train_data, test_data, train_labels, test_labels, binary_labels = \
                         create_conditional_dataset(signals, labels, snr)

print(f"shape of train_data: {train_data.shape}, ... test_data: {test_data.shape} \
   , train labels: {train_labels.shape}, test labels: {test_labels.shape}, and Binary labels {binary_labels.shape}")

# Create TensorFlow Dataset
# .repeat() to ensure the dataset can be iterated over multiple epochs

train_dataset = tf.data.Dataset.from_tensor_slices((train_data, train_labels)) \
    .shuffle(len(train_data)).batch(BATCH_SIZE).repeat()


# Shuffle test data, labels, and binary labels together
permutation = np.random.permutation(len(test_data))
test_data = test_data[permutation]
test_labels = test_labels[permutation] # This is the type label for CGAN conditioning
binary_labels = binary_labels[permutation] # This is the true anomaly status

print(f"Test data shapes: Signals {test_data.shape}, Type Labels {test_labels.shape}, Binary Labels {binary_labels.shape}")

# Create the models
generator = build_generator_cgan(LATENT_DIM, NUM_CLASSES, embedding_dim, INPUT_SHAPE[0])
discriminator = build_discriminator_cgan(NUM_CLASSES, embedding_dim, INPUT_SHAPE[0])

generator.summary()
discriminator.summary()

# --- Loss Functions and Optimizers ---
cross_entropy = losses.BinaryCrossentropy(from_logits=False) # sigmoid is used

generator_optimizer = optimizers.Adam(learning_rate = 2e-3, beta_1=0.5)
discriminator_optimizer = optimizers.Adam(learning_rate = 2e-3, beta_1=0.5)

# Training Loop 

print("Starting CGAN training...")

# Calculate total steps per epoch
total_batches_per_epoch = len(train_data) // BATCH_SIZE
if len(train_data) % BATCH_SIZE != 0:
    total_batches_per_epoch += 1 # Account for partial last batch

# Create a single iterator for the repeated dataset
train_iterator = iter(train_dataset)

# Avg Loss over one batch 
gen_loss_avg = tf.keras.metrics.Mean()
disc_loss_avg = tf.keras.metrics.Mean()


for epoch in range(EPOCHS):

    # Iterate a fixed number of steps per epoch 
    for batch_num in range(total_batches_per_epoch):
        batch_signals, batch_labels = next(train_iterator)
        g_loss, d_loss = train_step(batch_signals, batch_labels)
        gen_loss_avg.update_state(g_loss)
        disc_loss_avg.update_state(d_loss)

    if epoch % 5 == 0:
        print(f"Epoch {epoch}/{EPOCHS}, Gen Loss: {gen_loss_avg.result():.4f}, Disc Loss: {disc_loss_avg.result():.4f}")

print("CGAN training complete.")

# Save the Generator Model
print(f"\nSaving the generator model to: {GENERATOR_MODEL_PATH}")

generator.save(GENERATOR_MODEL_PATH)
print("Generator model saved successfully.")

# Load the Generator Model (Example) ---
print(f"\nLoading the generator model from: {GENERATOR_MODEL_PATH}")
# Check if the directory exists before attempting to load
if os.path.exists(GENERATOR_MODEL_PATH):
    loaded_generator = tf.keras.models.load_model(GENERATOR_MODEL_PATH)
    print("Generator model loaded successfully.")
    
else:
    print(f"Error: Model directory '{GENERATOR_MODEL_PATH}' not found. Cannot load model.")
    loaded_generator = generator # Fallback to the freshly trained generator if loading fails

# --- Evaluation ---
print("\nPerforming anomaly detection on test data...")

# Determine a suitable threshold.
# Calculate MSEs for a subset of *known normal* data from the training set, conditioned on their types.
mse_values_normal_sample = {}

# Find the threshold by calculating the 95th percentile of mse values accross normal signals 
for s_type in range(NUM_CLASSES):
    mse_per_type = []
    normal_signals_type = train_data[train_labels == s_type]
    for signal in normal_signals_type:
        mse, _ = detect_anomaly_cgan(signal, s_type, loaded_generator, 0) # Threshold doesn't matter here
        mse_per_type.append(mse)
    mse_per_type = np.array(mse_per_type)
    mse_values_normal_sample[s_type] = np.percentile(mse_per_type, 95)

print(f"Estimated anomaly detection threshold (based on normal samples across types):")
print(mse_values_normal_sample)

predictions = []
actual_binary_labels = []
mse_scores = []

for i, signal in enumerate(test_data):
    current_label = test_labels[i] # The type label for CGAN conditioning
    current_binary_label = binary_labels[i] # The true anomaly status

    mse, is_anomaly = detect_anomaly_cgan(signal, current_label, loaded_generator, mse_values_normal_sample[current_label])
    predictions.append(is_anomaly)
    actual_binary_labels.append(current_binary_label)
    mse_scores.append(mse)

predictions = np.array(predictions)
actual_binary_labels = np.array(actual_binary_labels)
mse_scores = np.array(mse_scores)

# Calculate performance metrics
true_positives = np.sum((predictions == True) & (actual_binary_labels == 1))
true_negatives = np.sum((predictions == False) & (actual_binary_labels == 0))
false_positives = np.sum((predictions == True) & (actual_binary_labels == 0))
false_negatives = np.sum((predictions == False) & (actual_binary_labels == 1))

accuracy = (true_positives + true_negatives) / len(test_data)
precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0


print(f"\n--- Anomaly Detection Results (Threshold: {mse_values_normal_sample}) ---")
print(f"Total Test Samples: {len(test_data)}")
print(f"True Positives (Detected Anomaly, Actual Anomaly): {true_positives}")
print(f"True Negatives (Detected Normal, Actual Normal): {true_negatives}")
print(f"False Positives (Detected Anomaly, Actual Normal): {false_positives}")
print(f"False Negatives (Detected Normal, Actual Anomaly): {false_negatives}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")

