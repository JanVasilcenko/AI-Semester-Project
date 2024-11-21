import pickle
import os

# @staticmethod
def debug(message):
    if Settings.DEBUG:
        print(message)

class Settings:
    LEARNING_RATE = 0.00005
    TRIANGLE_TARGET_COUNT = 64*2
    LABEL_DICT = {}
    LABEL_DIM = -1
    DEBUG = True
    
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
