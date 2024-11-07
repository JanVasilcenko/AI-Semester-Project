# %% Imports
import jax
import jax.numpy as jnp
import optax
import equinox as eqx
from jax import random, vmap

# %% Variables

ENCODER_INPUT_DIMS = [9, 64, 128, 256, 512, 1024]
ENCODER_OUTPUT_DIMS = [64, 128, 256, 512, 1024, 1024]

DECODER_INPUT_DIMS = [1024, 512, 256, 128, 64, 32]
DECODER_OUTPUT_DIMS = [512, 256, 128, 64, 32, 9]

LEARNING_RATE = 0.0001
BATCH_SIZE = 4
GROUPS = 64
FEATURES = 9
EPOCHS = 2
NUMBER_BINS = 256

# %% Define MLP, Encoder, Decoder, and Autoencoder with Equinox
class MLP(eqx.Module):
    layers: list

    def __init__(self, input_dims, output_dims, key):
        """Initialize MLP layers for the encoder or decoder."""
        keys = jax.random.split(key, len(input_dims))
        self.layers = [
            eqx.nn.Linear(in_dim, out_dim, key=k)
            for in_dim, out_dim, k in zip(input_dims, output_dims, keys)
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)  # Linear layer
            x = jax.nn.relu(x)  # Activation function
        return x


class Encoder(eqx.Module):
    mlp: MLP

    def __init__(self, input_dims, output_dims, key):
        self.mlp = MLP(input_dims, output_dims, key)

    def __call__(self, x):
        # x has shape (batch_size, groups, features)
        # Apply the MLP independently to each group in each batch
        x = vmap(vmap(self.mlp))(x)  # Apply MLP over `groups` within `batch_size`
        return x


class Decoder(eqx.Module):
    mlp: MLP

    def __init__(self, input_dims, output_dims, key):
        self.mlp = MLP(input_dims, output_dims, key)

    def __call__(self, x):
        # x has shape (batch_size, groups, features)
        # Apply the MLP independently to each group in each batch
        x = vmap(vmap(self.mlp))(x)  # Apply MLP over `groups` within `batch_size`
        return x


class Autoencoder(eqx.Module):
    encoder: Encoder
    decoder: Decoder

    def __init__(self, key):
        key1, key2 = random.split(key)
        self.encoder = Encoder(ENCODER_INPUT_DIMS, ENCODER_OUTPUT_DIMS, key1)
        self.decoder = Decoder(DECODER_INPUT_DIMS, DECODER_OUTPUT_DIMS, key2)

    def __call__(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# %% Loss function
def mse_loss(logits, labels):
    labels = (labels - NUMBER_BINS / 2) / (NUMBER_BINS / 2)
    return jnp.mean((labels - logits) ** 2)


# %% Training step
def loss_fn(model, x):
    """Compute the forward pass and loss."""
    logits = model(x)
    return mse_loss(logits, x)


def train_step(model, x, optimizer, opt_state):
    """Perform a single training step."""
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x)

    # For debugging: print the gradients to ensure they're not zero
    jax.tree_util.tree_map(lambda g: print(f"Shape: {g.shape}, Values:\n{g}\n"), grads)

    updates, opt_state = optimizer.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)

    return loss, model, opt_state


# %% Main Training Loop
def train(data, model, key):
    """Train the autoencoder model."""

    # Initialize optimizer
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(model)

    # Training loop
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i : i + BATCH_SIZE]
            key, subkey = random.split(key)

            # Perform a single training step
            batch_loss, model, opt_state = train_step(model, batch, optimizer, opt_state)
            print("Batch loss:", batch_loss)
            epoch_loss += batch_loss

        # Compute average loss for the epoch
        epoch_loss /= (len(data) / BATCH_SIZE)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}")


# %% Initialize Model, Data, and Run Training
key = random.PRNGKey(0)

# Initialize the autoencoder
model = Autoencoder(key)

# Mockup data for testing (replace with actual data)
processed_data_jax = jax.random.normal(
    key, (BATCH_SIZE, GROUPS, FEATURES)
)  # Mock data with shape (BATCH_SIZE, groups, features)

# Run training
train(processed_data_jax, model, key)
# %%