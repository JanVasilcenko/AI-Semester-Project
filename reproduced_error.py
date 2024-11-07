#%% Imports
import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn
from functools import partial

# @jax.tree_util.register_pytree_node_class
# @dataclass
class Dummy(nn.Module):

    params = None

    def setup(self):
        """Define the MLP layers."""
        mlps : list = []

        # Create MLP layers
        input_dim = 10
        for _ in range(5):
            mlps.append(nn.Dense(10))  # Add Dense layer
            input_dim = 10  # Update the input dimension for the next layer
        self.mlps = mlps
        
    def set_params(self, params):
        self.params = params

    def __call__(self, x):
        """Apply the model MLPs to the input."""
        for i, mlp in enumerate(self.mlps):
            x = mlp(x)
            x = nn.relu(x)
        return x

    # def tree_flatten(self):
    #     return (self.params,), None

    # @classmethod
    # def tree_unflatten(cls, aux_data, children):
    #     return cls(*children, aux_data)

# Define a simple mean squared error loss function
def mse_loss(pred, target):
    return jnp.mean((pred - target) ** 2)

# Define a single training step
@jax.jit
def train_step(model, params, optimizer, optimizer_state, x, y):
    def loss_fn(params):
        # Forward pass through the model
        pred = model.apply(params, x)
        # Compute mean squared error loss
        return mse_loss(pred, y)
    
    # Compute gradients
    loss, grads = jax.value_and_grad(loss_fn)(params)
    
    # Apply gradients to update parameters
    updates, optimizer_state = optimizer.update(grads, optimizer_state, params)
    params = optax.apply_updates(params, updates)
    
    return loss, params, optimizer_state

# Initialize model, optimizer, and data
key = jax.random.PRNGKey(0)
model = Dummy()
params = model.init(key, jnp.ones((10, 10)))  # Input shape: [batch_size, features]
model.set_params(params)
optimizer = optax.adam(learning_rate=1e-3)
optimizer_state = optimizer.init(params)

# Generate random data
x_data = jax.random.normal(key, (10, 10))  # 10 samples, 18 features
y_data = jax.random.normal(key, (10, 10))  # Expected output shape after encoding

# Run training for a few steps
num_steps = 100
for step in range(num_steps):
    loss, params, optimizer_state = train_step(model, params, optimizer, optimizer_state, x_data, y_data)
    
    # Print loss every 10 steps
    if step % 10 == 0:
        print(f"Step {step}, Loss: {loss:.4f}")