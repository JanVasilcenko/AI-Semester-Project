
# %% imports
import jax
import jax.numpy as jnp
import optax
from jax import random, grad, jit, vmap
from jax.nn import softmax
from jax import value_and_grad

from preprocessing import process_folder, load_processed_data
from VAE import Encoder, Decoder

# jax.tree_util.register_pytree_node(Encoder, Encoder.tree_flatten, Encoder.tree_unflatten)
# jax.tree_util.register_pytree_node(Decoder, Decoder.tree_flatten, Decoder.tree_unflatten)

#%% Variables (how to make them global??)
output_folder = 'PreprocessedModels'
target_triangle_count = 64
bins = 256
final_embedding_size = 1024

#%% Loss
# Define a function to compute cross-entropy loss
def cross_entropy_loss(logits, labels):
    """Compute the cross-entropy loss."""
    # Calculate the negative log likelihood for each class
    return -jnp.mean(jnp.sum(labels * jnp.log(softmax(logits) + 1e-10), axis=-1))

# @jit
def train_step(encoder, decoder, params, x, y):
    """Perform a single training step."""
    def loss_fn(params):
        """Compute the loss given parameters."""
        # Unpack the encoder and decoder parameters
        encoder_params, decoder_params = params

        # Forward pass through the encoder
        encoded = encoder.apply(encoder_params, x)

        # Forward pass through the decoder
        decoded = decoder.apply(decoder_params, encoded)

        # Compute the loss
        loss = cross_entropy_loss(decoded, y)
        return loss

    # Compute the gradients and loss
    (loss, grads) = value_and_grad(loss_fn)(params)
    
    return loss, grads

# Function to train the model
def train(encoder, decoder, train_data, train_labels, num_epochs=10, batch_size=32, learning_rate=1e-3):
    """Train the encoder-decoder model."""
    
    # Initialize parameters
    key = random.PRNGKey(0)
    encoder_params = encoder.init(key, jnp.ones((batch_size, target_triangle_count, 9)))  # Initializing encoder
    decoder_params = decoder.init(key, jnp.ones((batch_size, 1, final_embedding_size)))  # Initializing decoder
    params = (encoder_params, decoder_params)  # Combine parameters

    # Create the optimizer
    optimizer = optax.adam(learning_rate)
    optimizer_state = optimizer.init(params)

    # Training loop
    for epoch in range(num_epochs):
        for i in range(0, len(train_data), batch_size):
            # Get the batch data
            x_batch = train_data[i:i + batch_size]
            y_batch = train_labels[i:i + batch_size]

            # Perform a training step
            loss, grads = train_step(encoder, decoder, params, x_batch, y_batch)
            print(grads)
            # Update the parameters using the optimizer
            updates, optimizer_state = optimizer.update(grads, optimizer_state, params)
            params = optax.apply_updates(params, updates)

            # Print loss every few steps
            if i % (batch_size * 10) == 0:
                print(f"Epoch {epoch}, Step {i // batch_size}, Loss: {loss:.4f}")

    return params 

#%% run
def start_training():
    processed_data = load_processed_data(output_folder, target_triangles=target_triangle_count)

    train_data = jnp.array(processed_data)
    train_labels = train_data

    encoder = Encoder()
    decoder = Decoder()

    # Train the model
    trained_params = train(encoder, decoder, train_data, train_labels)

start_training()
# %%
