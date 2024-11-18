# %% Parameters
import os
import time
import jax
from matplotlib import pyplot as plt
import numpy as np
import optax
import equinox as eqx
import jax.numpy as jnp
from jax import random

from EquinoxAE import Autoencoder
from VisualizeOBJ import visualize_triangle_soup
from preprocessing import load_processed_data, process_folder

from Settings import Settings

BATCH_SIZE = 64
FEATURES = 9
NUMBER_BINS = 256
GROUPS = Settings.TRIANGLE_TARGET_COUNT

# %% Loss function
def mse_loss(logits, labels):
    labels = (labels - NUMBER_BINS / 2) / (NUMBER_BINS / 2)
    # custom error that regulates distance within triangles
    return jnp.mean((labels - logits) ** 2)

# %% Training step
def loss_fn(model, x, labels):
    """Compute the forward pass and loss."""
    logits = model(x, labels)
    return mse_loss(logits, x)

def train_step(model, x, labels, optimizer, opt_state):
    """Perform a single training step."""
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, labels)

    # For debugging: print the gradients to ensure they're not zero
    # Uncomment the next line if you want to print gradients
    # jax.tree_util.tree_map(lambda g: print(f"Shape: {g.shape}, Values:\n{g}\n"), grads)

    updates, opt_state = optimizer.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)

    return loss, model, opt_state

# %% Main Training Loop

def train_fn(train_set, validation_set, model, num_epochs, key):
    """Train the autoencoder model and plot training and test loss."""

    train_data, train_labels = train_set
    validation_data, validation_labels = validation_set

    # todo move this cast to load_processed_data
    train_data = jnp.array(train_data)
    validation_data = jnp.array(validation_data)

    # turn label list into one hots
    train_label_data = jnp.array(train_labels)
    print(Settings.LABEL_DIM)
    train_label_1h = jax.nn.one_hot(train_label_data, Settings.LABEL_DIM)


    validation_label_data = jnp.array(validation_labels)
    validation_label_1h = jax.nn.one_hot(validation_label_data, Settings.LABEL_DIM)

    # Initialize optimizer
    optimizer = optax.adam(Settings.LEARNING_RATE)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    VAL_INTERVAL = 5
    train_losses = []
    val_losses = []

    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0
        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i : i + BATCH_SIZE]
            labels = train_labels[i : i + BATCH_SIZE]
            key, subkey = random.split(key)

            # Perform a single training step
            batch_loss, model, opt_state = train_step(model, batch, train_label_1h, optimizer, opt_state)
            epoch_loss += batch_loss

        # Compute average loss for the epoch and record it
        epoch_loss /= (len(train_data) / BATCH_SIZE)
        train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}")

        # Calculate and record test loss every VAL_INTERVAL epochs
        if (epoch + 1) % VAL_INTERVAL == 0:
            test_loss = loss_fn(model, validation_data, validation_label_1h)
            val_losses.append(test_loss)
            print(f"Test Loss at Epoch {epoch + 1}: {test_loss}")

    # Plot training and test loss
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, label="Training Loss")
    plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), val_losses, label="Test Loss", marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.show()

    return model

# for now label can only be a string, later when we train on all labels, this will be extended to also support lists
def train_auto_encoder(num_epochs : int, train_set, validation_set, dimensions : dict):

    key = random.PRNGKey(0)

    # Initialize the autoencoder
    model = Autoencoder(
        dimensions=dimensions,
        label_dim=Settings.LABEL_DIM,
        key=key)

    print()
    print("-------------------------------------------")
    print("-------------STARTING TRAINING-------------")
    print("-------------------------------------------")
    print()

    # Run training
    model = train_fn(
        train_set=train_set,
        validation_set=validation_set, 
        model=model, 
        num_epochs=num_epochs, 
        key=key)
    
    return model

# for now label can only be a string, later when we train on all labels, this will be extended to also support lists
def visualize_reconstructions(model, label : str, TEST=False):

    preprocessed_folder = "Models/" + label + "/PreprocessedModels"
    input_folder = "Models/" + label + "/Models"

    assert os.path.isdir(preprocessed_folder), "Invalid label. Directory: " + preprocessed_folder + " doesnt exit"

    if len(os.listdir(preprocessed_folder)) == 0:
        process_folder(input_folder, preprocessed_folder, target_triangles=Settings.TRIANGLE_TARGET_COUNT)

    train_data, test_data = load_processed_data(preprocessed_folder, target_triangles=Settings.TRIANGLE_TARGET_COUNT)
    
    data = None
    logits = None
    if TEST:
        data = test_data
    else:
        data = train_data

    logits = model(data)

    for i, filename in enumerate(os.listdir(preprocessed_folder)):

        f = os.path.join(preprocessed_folder, filename)
        if os.path.isfile(f):
            visualize_triangle_soup(np.array(logits[i]), "reconst-" + filename, multiple_angles=True)
            visualize_triangle_soup(np.array(data[i]), "org-"+filename, multiple_angles=True)
        time.sleep(0.5)
# %%
