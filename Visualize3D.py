# %%
from panda3d.core import Filename, AmbientLight, DirectionalLight
from direct.showbase.ShowBase import ShowBase
import sys
# %%
class ModelViewer(ShowBase):
    def __init__(self, model_path):
        super().__init__()

        # Load the 3D model
        model = self.loader.loadModel(Filename.from_os_specific(model_path))
        if not model:
            print("Failed to load model.")
            sys.exit(1)

        # Reparent the model to render so it is visible
        model.reparentTo(self.render)
        model.setScale(1)  # Adjust the scale if needed
        model.setPos(0, 50, 0)  # Position the model

        # Set up basic lighting
        ambient_light = AmbientLight("ambient_light")
        ambient_light.setColor((0.5, 0.5, 0.5, 1))
        self.render.setLight(self.render.attachNewNode(ambient_light))

        directional_light = DirectionalLight("directional_light")
        directional_light.setColor((0.7, 0.7, 0.7, 1))
        self.render.setLight(self.render.attachNewNode(directional_light))

        # Set the camera position for a good initial view
        self.camera.setPos(0, -100, 25)
        self.camera.lookAt(0, 0, 0)

        self.acceptOnce('escape', self.exit)  # Exit on pressing the 'Escape' key
        print("ModelViewer initialized. Press 'Escape' to exit or close the window.")

    def exit(self):
        print("Exiting application...") 
        self.ignore()   
        self.destroy()
        self.exit()
        

    def ignore(self):
        self.ignoreAll()       

# %%
model_path = "OriginalModels/Fish.fbx"

#%%
if __name__ == "__main__":
     # Replace with your actual .fbx file path
    app = ModelViewer(model_path)
    app.run()
