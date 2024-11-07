#%% imports
import jax.numpy as jnp
from jax import grad, jit, random, value_and_grad, vmap
import functools
from flax import linen as nn
from jax.nn import softmax
import optax

from preprocessing import process_folder, load_processed_data
from grouping import greedy_grouping_batched, greedy_grouping

#%% Variables

# # Define the hidden dimensions for the encoder and decoder
# ENCODER_INPUT_DIMS = [9, 64, 128, 256, 512, 1024]
# ENCODER_OUTPUT_DIMS = [64, 128, 256, 512, 1024, 1024]

# DECODER_INPUT_DIMS = [1024, 512, 256, 128, 64, 32]
# DECODER_OUTPUT_DIMS = [512, 256, 128, 64, 32, 9]

ENCODER_INPUT_DIMS = [9]
ENCODER_OUTPUT_DIMS = [10]

DECODER_INPUT_DIMS = [10]
DECODER_OUTPUT_DIMS = [9]

# Define the number of bins for input normalization
NUMBER_BINS = 256
TARGET_TRIANGLE_COUNT = 64

#%% mlps

def xavier_init(key, shape):
    """Xavier (Glorot) initialization for a dense layer."""
    in_dim = shape[0]  # Input dimension
    stddev = jnp.sqrt(2.0 / (in_dim + shape[1]))  # Xavier scaling factor
    return jax.random.uniform(key, shape, minval=-stddev, maxval=stddev)


def dense_layer(input_dim, output_dim, key):
    """Initialize weights and biases for a dense layer."""
    w_key, b_key = random.split(key)
    weights = xavier_init(w_key, (input_dim, output_dim)) * 10.0
    biases = jnp.zeros(output_dim)
    return weights, biases

def create_mlp_layers(input_dims, output_dims, key):
    """Create a list of (weights, biases) for each dense layer."""
    mlps = []
    for (in_dim, out_dim) in zip(input_dims, output_dims):
        key, subkey = random.split(key)
        weights, biases = dense_layer(in_dim, out_dim, subkey)
        mlps.append((weights, biases))
    return mlps

def apply_dense(x, weights, biases):
    """Apply the dense layer transformation: x @ weights + biases."""
    output = jnp.dot(x, weights) + biases
    # print(f"Dense output mean: {jnp.mean(output)}, Min: {jnp.min(output)}, Max: {jnp.max(output)}")
    return output

def encoder_fn(x, mlps):
    batch_size, amount_groups, features = x.shape
    x = (x - NUMBER_BINS / 2) / 10.0 #(NUMBER_BINS / 2)  # Normalize x
    
    x = x.reshape(batch_size * amount_groups, features)  # Flatten to apply MLP to all at once
    for idx, (weights, biases) in enumerate(mlps):
        x = apply_dense(x, weights, biases)
        x = nn.tanh(x)  # Add non-linearity to avoid collapsing gradients
        print(f"Encoder layer {idx} output: {jnp.mean(x)}, Min: {jnp.min(x)}, Max: {jnp.max(x)}")  # Inspect layer output


    return x.reshape(batch_size, amount_groups, -1)

def decoder_fn(x, mlps):
    """Apply decoder MLP layers to each batch element independently."""
    batch_size, amount_groups, features = x.shape
    
    # Flatten (batch_size * amount_groups, features) for a single pass through MLPs
    x = x.reshape(batch_size * amount_groups, features)

    for idx, (weights, biases) in enumerate(mlps):
        x = apply_dense(x, weights, biases)
        x = nn.tanh(x)  # Add non-linearity to avoid collapsing gradients
        print(f"Dencoder layer {idx} output: {jnp.mean(x)}, Min: {jnp.min(x)}, Max: {jnp.max(x)}")  # Inspect layer output

    return x.reshape(batch_size, amount_groups, -1)


#%% training
EPOCHS = 2
BATCH_SIZE = 4
LEARNING_RATE = 1

def mse_loss(logits, labels):
    labels = (labels - NUMBER_BINS / 2) / 10.0 #(NUMBER_BINS / 2)
    return jnp.mean((labels-logits)**2)

# Updated loss function for training
def loss_fn(params, x, encoder_mlps, decoder_mlps):
    encoded = encoder_fn(x, encoder_mlps)
    logits = decoder_fn(encoded, decoder_mlps)

    return mse_loss(logits, x)

# Training function
def train(data, encoder_mlps, decoder_mlps, key):
    # Initialize optimizer

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init((encoder_mlps, decoder_mlps))
    params = (encoder_mlps, decoder_mlps)

    # @jit
    def train_step(i, optimizer_state, params, x):
        # Get current model parameters
        encoder_params, decoder_params = params
        # print(encoder_params[0])
        # Compute gradients
        loss_grad = grad(loss_fn)(params, processed_data_jax, encoder_mlps, decoder_mlps)
        # Since loss_grad is a tuple, extract gradients for each parameter group
        encoder_grads, decoder_grads = loss_grad

        encoder_grad_sum = jnp.sum(jnp.concatenate([jnp.abs(grad[0]).flatten() for grad in encoder_grads]))
        decoder_grad_sum = jnp.sum(jnp.concatenate([jnp.abs(grad[0]).flatten() for grad in decoder_grads]))

        print("Encoder Gradient Sum: ", encoder_grad_sum)
        print("Decoder Gradient Sum: ", decoder_grad_sum)
        
        loss, grads = value_and_grad(loss_fn)(params, x, encoder_params, decoder_params)
        updates, optimizer_state = optimizer.update(grads, optimizer_state, params)
        params = optax.apply_updates(params, updates)
        print(grads)
        return loss, optimizer_state, params

    # Training loop
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i:i + BATCH_SIZE]
            key, subkey = random.split(key)

            # Perform a single training step
            batch_loss, opt_state, params = train_step(epoch * len(data) + i, opt_state, params, batch)
            print("Batch loss:" ,batch_loss)
            epoch_loss += batch_loss

        # Compute average loss for the epoch
        epoch_loss /= (len(data) / BATCH_SIZE)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}")

# Initialize MLP layers for encoder and decoder
key = random.PRNGKey(0)
encoder_mlps = create_mlp_layers(ENCODER_INPUT_DIMS, ENCODER_OUTPUT_DIMS, key)
decoder_mlps = create_mlp_layers(DECODER_INPUT_DIMS, DECODER_OUTPUT_DIMS, key)

output_folder = 'PreprocessedModels'
processed_data = load_processed_data(output_folder, target_triangles=TARGET_TRIANGLE_COUNT)

processed_data_jax = jnp.array(processed_data)

# train(data=processed_data_jax, encoder_mlps=encoder_mlps, decoder_mlps=decoder_mlps, key=key)
# %%

# %%
#Test single gradient calculation to verify non-zero gradients
params = (encoder_mlps, decoder_mlps)

test_key = random.PRNGKey(42)
test_x = jax.random.normal(test_key, (BATCH_SIZE, 64, 9))  # Replace with appropriate shape
test_loss_grad = grad(loss_fn)(params, test_x, encoder_mlps, decoder_mlps)

#Check if gradients are non-zero
encoder_grads, decoder_grads = test_loss_grad
print("Encoder Gradients: ", encoder_grads)
print("Decoder Gradients: ", decoder_grads)
# %%
