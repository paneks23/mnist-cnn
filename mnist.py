import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp

MODEL_FILE = "mnist_model.keras"


def pridej_carku(img, rng):
    """Do obrázku sedmičky (28x28, hodnoty 0–1) dokreslí vodorovnou čárku přes nožičku."""
    rows = np.nonzero(img.max(axis=1) > 0.3)[0]
    if len(rows) == 0:
        return img
    top, bottom = rows[0], rows[-1]
    r = int(top + (bottom - top) * rng.uniform(0.45, 0.6))   # výška čárky
    cols = np.nonzero(img[r] > 0.3)[0]
    if len(cols) == 0:
        return img
    c = int(cols.mean())
    left = max(0, c - rng.integers(4, 7))
    right = min(28, c + rng.integers(4, 7) + 1)
    out = img.copy()
    out[r:r + 2, left:right] = 1.0                            # čárka tlustá 2 px
    return out


def preskrtni_sedmicky(X, y, rng):
    """Všem sedmičkám v datech přidá čárku (česká sedmička)."""
    for i in np.nonzero(y == 7)[0]:
        X[i, :, :, 0] = pridej_carku(X[i, :, :, 0], rng)


def main():
    # ulozeny model se jen nacte; nove uceni: python mnist.py --retrain
    if os.path.exists(MODEL_FILE) and "--retrain" not in sys.argv:
        print(f"Načítám uložený model ze souboru {MODEL_FILE}")
        model = models.load_model(MODEL_FILE)
        DrawApp(model)
        return

    # Načtení dat
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Převod tvarů: (60000, 28, 28) → (60000, 28, 28, 1)
    # tady to prevede 60000 obrazku, kazdy s delkou 784 bytu na obrazky
    # 28x28 bytu. Hodnoty bytu jsou 0-255 ale to se nam pro uceni nehodi
    # takze kazdy byte vydelime 255ti a dostavame tak cisla v rozsahu 0.0-1.0
    X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255
    X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255

    # Vsechny sedmicky dostanou carku -> sit se nauci, ze 7 ma carku,
    # a nebude ji plest s jednickou s nozickou (ta carku nema)
    rng = np.random.default_rng(42)
    preskrtni_sedmicky(X_train, y_train, rng)
    preskrtni_sedmicky(X_test, y_test, rng)

    # One-hot encoding výstupů
    # tady se vytvori pro 10 cisel vektory, napriklad pro jednicku
    # 1 -> [0,1,0,0,0,0,0,0,0,0] (jednicka na pozici dane cislice), coz rika,
    # ze jednicka ma pravdepodobnost 1 a ostatni cislice 0.
    # Jsou to vystupy pro trenovani a testovani
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # Architektura sítě
    model = models.Sequential([
        # vstup: sedotonovy obrazek 28x28 s 1 kanalem
        layers.Input(shape=(28, 28, 1)),
        # augmentace dat – jen pri treninku nahodne natoci, zvetsi a posune
        # obrazky, sit tak vidi vic stylu psani (pri predict se vypnou)
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        # konvolucni vrstva
        layers.Conv2D(32, (3, 3), activation='relu'),
        # vrstva, ktera vybira maximum ze submatic a redukuje tim velikost
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        # flatten vrstva prevadi 2D na 1D
        layers.Flatten(),
        # nasleduji 2 dense vrstvy, ktere maji propojene neurony kazdy s kazdym
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    # Kompilace modelu
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Trénink (s augmentaci se sit uci dele, proto 8 epoch misto 5)
    model.fit(X_train, y_train, epochs=8, batch_size=64, validation_split=0.1)

    # Vyhodnocení
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Testovací přesnost: {test_acc:.4f}")

    model.save(MODEL_FILE)
    print(f"Model uložen do {MODEL_FILE}")

    DrawApp(model)

if __name__ == "__main__":
    main()
