# %% Imports
import jax
import jax.numpy as jnp
import numpy as np
import optax
import equinox as eqx
from jax import random, vmap
import trimesh

from grouping import greedy_grouping, split_and_reshape
from preprocessing import load_processed_data
from postprocessing import triangle_soup_to_obj
from VisualizeOBJ import visualize_obj

# %% Variables

DEBUG = False

LEARNING_RATE = 0.00001
BATCH_SIZE = 16
GROUPS = 64
FEATURES = 9
EPOCHS = 200
NUMBER_BINS = 256

# Adjusted dimensions based on grouping functions
# The following dimensions are illustrative; adjust them based on your actual functions
ENCODER_INPUT_DIMS = [18, 128, 256, 512, 1024, 2048]
ENCODER_OUTPUT_DIMS = [64, 128, 256, 512, 1024, 2048]

DECODER_INPUT_DIMS = [2048, 1024, 512, 256, 128, 64]
DECODER_OUTPUT_DIMS = [2048, 1024, 512, 256, 128, 18]

# %% Define MLP, Encoder, Decoder, and Autoencoder with Equinox

def debug(*args):
    if DEBUG:
        print(str(args))

class MLP(eqx.Module):
    layers: list
    activation: callable = eqx.static_field(default=jax.nn.tanh)

    def __init__(self, dims, key):
        """Initialize MLP layers."""
        keys = jax.random.split(key, len(dims) - 1)
        self.layers = [
            eqx.nn.Linear(in_dim, out_dim, key=k)
            for in_dim, out_dim, k in zip(dims[:-1], dims[1:], keys)
        ]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        x = self.layers[-1](x)  # No activation on the last layer
        return x

class EncoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Encoder(eqx.Module):
    layers: list  # List of EncoderLayer instances

    def __init__(self, input_dims, output_dims, key):
        keys = random.split(key, len(input_dims))
        self.layers = []
        for in_dim, out_dim, k in zip(input_dims, output_dims, keys):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = EncoderLayer(func=greedy_grouping, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x):
        # x is of shape (batch_size, groups, features)
        def apply_layers(x_sample):
            # x_sample is of shape (groups, features)
            for layer in self.layers:
                debug("Before grouping: ",x_sample.shape)
                x_sample = layer.func(x_sample)  # Should output (groups', features')
                debug("After grouping: ",x_sample.shape)
                x_sample = vmap(layer.mlp)(x_sample)  # Apply MLP to each group
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x)
        debug("Encoder done")
        return x

class DecoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Decoder(eqx.Module):
    layers: list  # List of DecoderLayer instances

    def __init__(self, input_dims, output_dims, key):
        keys = random.split(key, len(input_dims))
        self.layers = []
        for in_dim, out_dim, k in zip(input_dims, output_dims, keys):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = DecoderLayer(func=split_and_reshape, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x):

        debug("Decoder start")

        # x is of shape (batch_size, groups, features)
        def apply_layers(x_sample):
            # x_sample is of shape (groups, features)
            for layer in self.layers:
                x_sample = vmap(layer.mlp)(x_sample)  # Apply MLP to each group
                debug("Before splitting: ", x_sample.shape)
                x_sample = layer.func(x_sample)  # Should output (groups', features')
                debug("After splitting: ", x_sample.shape)
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x)
        debug("Decoder done")
        return x

class Autoencoder(eqx.Module):
    encoder: Encoder
    decoder: Decoder

    def __init__(self, key):
        key1, key2 = random.split(key)
        self.encoder = Encoder(
            input_dims=ENCODER_INPUT_DIMS,
            output_dims=ENCODER_OUTPUT_DIMS,
            key=key1
        )
        self.decoder = Decoder(
            input_dims=DECODER_INPUT_DIMS,
            output_dims=DECODER_OUTPUT_DIMS,
            key=key2
        )

    def __call__(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# %% Loss function
def mse_loss(logits, labels):
    labels = (labels - NUMBER_BINS / 2) / (NUMBER_BINS / 2)
    # custom error that regulates distance within triangles
    return jnp.mean((labels - logits) ** 2)

# %% Training step
def loss_fn(model, x):
    """Compute the forward pass and loss."""
    logits = model(x)
    debug("completed pass")
    return mse_loss(logits, x)

def train_step(model, x, optimizer, opt_state):
    """Perform a single training step."""
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x)

    # For debugging: print the gradients to ensure they're not zero
    # Uncomment the next line if you want to print gradients
    # jax.tree_util.tree_map(lambda g: print(f"Shape: {g.shape}, Values:\n{g}\n"), grads)

    updates, opt_state = optimizer.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)

    return loss, model, opt_state

# %% Main Training Loop
def train(data, model, key):
    """Train the autoencoder model."""

    # Initialize optimizer
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    # Training loop
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i : i + BATCH_SIZE]
            key, subkey = random.split(key)

            # Perform a single training step
            batch_loss, model, opt_state = train_step(model, batch, optimizer, opt_state)
            epoch_loss += batch_loss

        # Compute average loss for the epoch
        epoch_loss /= (len(data) / BATCH_SIZE)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}")

    return model

# %% Initialize Model, Data, and Run Training
key = random.PRNGKey(0)

# Initialize the autoencoder
# model = Autoencoder(key=key)

output_folder = 'PreprocessedModels'
processed_data = load_processed_data(output_folder, target_triangles=64)

processed_data_jax = jnp.array(processed_data)

# Run training
model = train(jnp.array(processed_data_jax), model, key)

# %% forward pass

logits = model(processed_data_jax)
labels = processed_data_jax

print("Loss after learning: ", mse_loss(logits, labels))
# logits = model(processed_data_jax[0:1])


#%% visualize
def triangle_soup_to_obj_trimesh(triangles, filename):
    vertices, faces = triangles_to_vertices_faces(triangles)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export(filename)

def triangles_to_vertices_faces(triangles):
    all_vertices = triangles.reshape(-1, 3)
    vertices, indices = np.unique(all_vertices, axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    return vertices, faces

for i in range(10):

    triangles_flat = np.array(logits[i])
    triangles = triangles_flat.reshape(-1, 3, 3)
    triangle_soup_to_obj_trimesh(triangles, 'output.obj')

    visualize_obj("output.obj")

    triangles_flat = np.array(processed_data_jax[i])
    triangles = triangles_flat.reshape(-1, 3, 3)
    triangle_soup_to_obj_trimesh(triangles, 'preprocessed.obj')

    visualize_obj("preprocessed.obj")


# %% visualize preprocessed



# %%
