import pickle
import os

# @staticmethod
def debug(message):
    if Settings.DEBUG:
        print(message)

class Settings:
    LEARNING_RATE = 0.0005
    TRIANGLE_TARGET_COUNT = 64*2
    LABEL_DICT = {}
    LABEL_DIM = -1

    DEBUG = True

    START_LEARNING_RATE = 0.01
    END_LEARNING_RATE = 0.0001
    MAX_BETA = 2.0
    L2_PENALTY_WEIGHT = 0.01
    LAMBDA_REG = 0.025
    EPOCH_NUMBER = 50

    hidden_size_1 = 128
    hidden_size_2 = 256
    hidden_size_3 = 512
    hidden_size_4 = 512*2
    hidden_size_5 = 512*10
    hidden_size_6 = 512*2
    hidden_size_7 = 4096

    LATENT_DIM = hidden_size_7

    DIMENSIONS = {
    "ENCODER_INPUT_DIMS": [18, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
    "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],
    "DECODER_INPUT_DIMS": [hidden_size_7, (int)(hidden_size_7/2), (int)(hidden_size_6/2), (int)(hidden_size_5/2), (int)(hidden_size_4/2), (int)(hidden_size_3/2), (int)(hidden_size_2/2)],
    "DECODER_OUTPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, 18]
    }

    @staticmethod
    def load_label_dict():
        file_path = 'LABEL-DICT.pkl'

        if not Settings.LABEL_DICT:
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    Settings.LABEL_DICT = pickle.load(f)
                    Settings.LABEL_DIM = len(Settings.LABEL_DICT)
            else:
                print("LABEL-DICT.pkl does not exist. LABEL_DICT will remain empty")

Settings.load_label_dict()
