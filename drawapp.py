import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from tkinter import messagebox


def prepare_image(image):
    """Převede nakreslený obrázek 280x280 na vstup pro síť (1, 28, 28, 1).

    Číslice v MNIST jsou bílé na černém pozadí, vejdou se do čtverce 20x20
    a leží uprostřed obrázku 28x28. Stejně upravíme i nakreslený obrázek.
    """
    img = ImageOps.invert(image)  # bílá číslice na černém pozadí
    bbox = img.getbbox()          # ohraničení nakreslené číslice
    if bbox is None:              # nic není nakreslené
        return None
    img = img.crop(bbox)

    # zmenšení tak, aby se delší strana vešla do 20 px (poměr stran zůstane)
    w, h = img.size
    scale = 20 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    # vložení doprostřed černého obrázku 28x28
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - img.size[0]) // 2, (28 - img.size[1]) // 2))
    arr = np.array(canvas).astype("float32") / 255

    # posun podle těžiště (stejně jako v MNIST): těžiště číslice dáme do středu
    ys, xs = np.nonzero(arr)
    weights = arr[ys, xs]
    cy = int(round((ys * weights).sum() / weights.sum()))
    cx = int(round((xs * weights).sum() / weights.sum()))
    arr = np.roll(arr, (14 - cy, 14 - cx), axis=(0, 1))

    return arr.reshape(1, 28, 28, 1)


# Okno pro kreslení
class DrawApp:
    def __init__(self, model):
        self.model = model

        self.root = tk.Tk()
        self.root.title("Nakresli číslici")

        self.canvas = tk.Canvas(self.root, width=280, height=280, bg='white')
        self.canvas.pack()

        self.button_predict = tk.Button(self.root, text="Předpovědět", command=self.predict)
        self.button_predict.pack()

        self.button_clear = tk.Button(self.root, text="Smazat", command=self.clear)
        self.button_clear.pack()

        self.canvas.bind('<B1-Motion>', self.paint)

        self.image = Image.new("L", (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)

        self.root.mainloop()

    def paint(self, event):
        r = 12  # silnější štětec – čáry v MNIST jsou po zmenšení dost tlusté
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', outline='black')
        self.draw.ellipse([x1, y1, x2, y2], fill='black')

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill='white')

    def predict(self):
        small = prepare_image(self.image)
        if small is None:
            messagebox.showwarning("Prázdné plátno", "Nejdřív nakresli číslici.")
            return

        prediction = self.model.predict(small, verbose=0)[0]
        number = int(np.argmax(prediction))
        jistota = prediction[number] * 100

        # 3 nejpravděpodobnější číslice – je vidět, mezi čím síť váhá
        top3 = np.argsort(prediction)[::-1][:3]
        poradi = "\n".join(f"{i}: {prediction[i] * 100:.1f} %" for i in top3)

        print(f"Předpovězená číslice: {number} (jistota {jistota:.1f} %)")
        messagebox.showinfo("Výsledek", f"Předpovězená číslice: {number}\n\nNejpravděpodobnější:\n{poradi}")
