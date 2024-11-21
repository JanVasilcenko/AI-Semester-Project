# %%
from AutoEncoderTraining import train_auto_encoder
from preprocessing import load_processed_data
from DataSplit import split_data

#%% Interpolation functions

#%% Data Loading
dir = 'Models/Data'
label_filter = [4, 5]
data, labels = load_processed_data(dir, 128, input_filter=label_filter)
train_set, validation_set, test_set = split_data(data, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
# %% Sanity Check
hidden_size_1 = 128
hidden_size_2 = 256
hidden_size_3 = 512
hidden_size_4 = 1024
hidden_size_5 = 2048
hidden_size_6 = 4096
hidden_size_7 = 8192

dimension_dict = {
    "ENCODER_INPUT_DIMS": [18, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
    "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],
    "DECODER_INPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, hidden_size_1],
    "DECODER_OUTPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, 18]
    }
# %% Training
model = train_auto_encoder(num_epochs=200,
    train_set=train_set,
    validation_set=validation_set,
    dimensions=dimension_dict)



# %%
