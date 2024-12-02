#%%
from AutoEncoderTraining import train_auto_encoder, visualize_reconstructions
from Settings import Settings
from preprocessing import load_processed_data
from DataSplit import split_data
# %%

# Potentially add data augmentation. 

""" 

    Model generation through current models with rotation, translation.

    Scalability is questionable. 

    Adjust initial learning rate with subsequent reduction.

    Introduce dropout during training

    


"""
label_dict = Settings.LABEL_DICT
label = "Tree"
data, labels = load_processed_data(input_filter=[label_dict[label]])

train, test = split_data(labels=labels, train_ratio=0.8, val_ratio=0.0, test_ratio=0.2, data=data)
# %% 
model = train_auto_encoder(num_epochs=200, train_set=train, validation_set=None, VAE=False)

#%% 
visualize_reconstructions(model, test)
