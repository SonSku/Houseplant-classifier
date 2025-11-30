import tkinter as tk
from tkinter import Label, filedialog
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
import os
import pygame
import random

# Wczytaj model
model = load_model("plant_model_final.keras")

# Lista nazw klas
class_names = ['African Violet (Saintpaulia ionantha)', 'Aloe Vera', 'Anthurium (Anthurium andraeanum)',
               'Areca Palm (Dypsis lutescens)', 'Asparagus Fern (Asparagus setaceus)', 'Begonia (Begonia spp.)',
               'Bird of Paradise (Strelitzia reginae)', 'Birds Nest Fern (Asplenium nidus)',
               'Boston Fern (Nephrolepis exaltata)',
               'Calathea', 'Cast Iron Plant (Aspidistra elatior)', 'Chinese Money Plant (Pilea peperomioides)',
               'Chinese evergreen (Aglaonema)', 'Christmas Cactus (Schlumbergera bridgesii)', 'Chrysanthemum',
               'Ctenanthe',
               'Daffodils (Narcissus ssp.)', 'Dracaena', 'Dumb Cane (Dieffenbachia spp.)',
               'Elephant Ear (Alocasia spp.)',
               'English Ivy (Hedera helix)', 'Hyacinth (Hyacinthus orientalis)',
               'Iron Cross begonia (Begonia masoniana)',
               'Jade plant (Crassula ovata)', 'Kalanchoe', 'Lilium (Hemerocallis)',
               'Lily of the valley (Convallaria majalis)',
               'Money Tree (Pachira aquatica)', 'Monstera Deliciosa (Monstera deliciosa)', 'Orchid',
               'Parlor Palm (Chamaedorea elegans)', 'Peace lily', 'Poinsettia (Euphorbia pulcherrima)',
               'Polka Dot Plant (Hypoestes phyllostachya)', 'Ponytail Palm (Beaucarnea recurvata)', 'Pothos (Ivy arum)',
               'Prayer Plant (Maranta leuconeura)', 'Rattlesnake Plant (Calathea lancifolia)',
               'Rubber Plant (Ficus elastica)',
               'Sago Palm (Cycas revoluta)', 'Schefflera', 'Snake plant (Sanseviera)', 'Tradescantia', 'Tulip',
               'Venus Flytrap', 'Yucca', 'ZZ Plant (Zamioculcas zamiifolia)']


def predict_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)[0]
    predicted_class = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction))
    return predicted_class, confidence


# GUI
class PlantRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Rozpoznawanie rośliny")
        self.root.geometry("600x500")
        self.root.configure(bg="white")

        # Stwórz canvas w tle dla konfetti (na początku, żeby był w tle)
        self.canvas = tk.Canvas(root, width=600, height=500, bg="white", highlightthickness=0)
        self.canvas.place(x=0, y=0)

        # Główne elementy GUI
        self.label = Label(root, text="Przeciągnij tu zdjęcie rośliny lub kliknij, aby wybrać",
                           bg="white", fg="green", font=("Helvetica", 14))
        self.label.pack(pady=20)

        self.image_label = Label(root, bg="white")
        self.image_label.pack()

        self.result_label = Label(root, text="", bg="white", fg="black", font=("Helvetica", 16))
        self.result_label.pack(pady=20)

        # Podnieś wszystkie elementy GUI nad canvas
        self.label.tkraise()
        self.image_label.tkraise()
        self.result_label.tkraise()

        # Konfiguracja drag & drop
        self.label.bind("<Button-1>", self.browse_file)
        self.root.update()
        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind("<<Drop>>", self.drop_event)

        # Inicjalizacja pygame dla muzyki
        pygame.mixer.init()

    def start_confetti(self):
        self.confetti_particles = []

        for _ in range(100):
            x = random.randint(0, 600)
            y = random.randint(-500, 0)
            r = random.randint(5, 10)
            color = random.choice(["red", "blue", "green", "orange", "purple", "pink", "yellow"])
            particle = self.canvas.create_oval(x, y, x + r, y + r, fill=color, outline="")
            self.confetti_particles.append((particle, random.uniform(1, 5)))

        self.animate_confetti()

    def animate_confetti(self):
        for particle, speed in self.confetti_particles:
            self.canvas.move(particle, 0, speed)
            coords = self.canvas.coords(particle)
            if coords[1] > 500:
                self.canvas.move(particle, 0, -600)
        self.root.after(50, self.animate_confetti)

    def play_music(self):
        try:
            pygame.mixer.music.load("celebration.mp3")  # lub .wav
            pygame.mixer.music.play()
        except Exception as e:
            print("Błąd przy odtwarzaniu muzyki:", e)

    def browse_file(self, event=None):
        file_path = filedialog.askopenfilename(filetypes=[("Obrazy", "*.jpg *.jpeg *.png")])
        if file_path:
            self.show_prediction(file_path)

    def drop_event(self, event):
        file_path = event.data.strip()
        if os.path.isfile(file_path):
            self.show_prediction(file_path)

    def show_prediction(self, file_path):
        try:
            img = Image.open(file_path).convert("RGB")
            display_img = img.resize((300, 300))
            photo = ImageTk.PhotoImage(display_img)
            self.image_label.configure(image=photo)
            self.image_label.image = photo

            predicted_class, confidence = predict_image(file_path)
            self.result_label.config(text=f"{predicted_class}\nPewność: {confidence:.2%}")
            self.play_music()
            self.start_confetti()
        except Exception as e:
            self.result_label.config(text=f"Błąd: {str(e)}")


if __name__ == "__main__":
    from tkinterdnd2 import DND_FILES, TkinterDnD

    root = TkinterDnD.Tk()
    app = PlantRecognizerApp(root)
    root.mainloop()