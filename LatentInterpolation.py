# %%
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from preprocessing import load_processed_data
from DataSplit import split_data

#%% Interpolation functions 

# TODO: 
# Add function that takes two embeddings and interpolates between them
# to create a new embedding corresponding to a ratio between the two inputs.


#%% Data Loading
dir = 'Models/Data'
label_filter = [4, 5]
data, labels = load_processed_data(dir, 128, input_filter=label_filter)
train_set, validation_set, test_set = split_data(data, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
# %% Sanity Check

# %% Training
model = train_auto_encoder(num_epochs=500,
    train_set=train_set,
    validation_set=None)



# %%
visualize_reconstructions(model, test_set)

# %%
