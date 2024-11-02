#%% Imports
from preprocessing import process_folder, load_processed_data
from grouping import greedy_grouping

#%% process data
input_folder = 'OriginalModels'
output_folder = 'PreprocessedModels'
target_triangle_count = 64
bins = 256

# process_folder(input_folder, output_folder, target_triangles=target_triangle_count, num_bins=bins)

#%% Load data
processed_data = load_processed_data(output_folder, target_triangles=target_triangle_count)

processed_data_jax = jnp.array(processed_data)

print(processed_data_jax.shape)

#%% Group data
grouping = greedy_grouping(processed_data_jax[0])

assert len(grouping) == target_triangle_count/2
assert grouping.shape[1] == processed_data_jax[0].shape[1]*2

print(grouping.shape)

# %%
