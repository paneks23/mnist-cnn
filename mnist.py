import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp

MODEL_FILE = "mnist_model.keras"


def vycentruj(img):
    """Posune číslici tak, aby její těžiště bylo uprostřed (jako v MNIST)."""
    ys, xs = np.nonzero(img)
    if len(ys) == 0:
        return img
    w = img[ys, xs]
    cy = int(round((ys * w).sum() / w.sum()))
    cx = int(round((xs * w).sum() / w.sum()))
    return np.roll(img, (14 - cy, 14 - cx), axis=(0, 1))


def pridej_carku(img, rng):
    """Sedmičce dokreslí vodorovnou čárku přes nožičku (česká sedmička)."""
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


def pridej_nozicku(img, rng):
    """Jedničce dokreslí šikmou nožičku nahoře (česká jednička)."""
    rows = np.nonzero(img.max(axis=1) > 0.3)[0]
    if len(rows) == 0:
        return img
    top, bottom = rows[0], rows[-1]
    c0 = np.nonzero(img[top] > 0.3)[0].mean()                # vršek jedničky
    delka = (bottom - top) * rng.uniform(0.3, 0.45)           # délka nožičky
    uhel = np.radians(rng.uniform(30, 60))                    # sklon pod vodorovnou
    out = img.copy()
    for t in np.linspace(0, 1, 40):
        r = int(round(top + t * delka * np.sin(uhel)))
        c = int(round(c0 - t * delka * np.cos(uhel)))
        out[max(r - 1, 0):r + 1, max(c - 1, 0):c + 1] = 1.0   # tloušťka 2 px
    return out


def ceske_cislice(X, y, rng):
    """Z obrázků MNIST vyrobí české sedmičky (s čárkou) a české jedničky (s nožičkou)."""
    X7 = [vycentruj(pridej_carku(X[i, :, :, 0], rng)) for i in np.nonzero(y == 7)[0]]
    X1 = [vycentruj(pridej_nozicku(X[i, :, :, 0], rng)) for i in np.nonzero(y == 1)[0]]
    return np.array(X7)[..., None], np.array(X1)[..., None]


def build_model():
    return models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # augmentace dat – jen při tréninku náhodně natočí, zvětší a posune obrázky
        # (menší natočení, aby se natočená 7 nepletla s 1)
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),

        # konvoluční vrstva
        layers.Conv2D(32, (3, 3), activation='relu'),
        # vrstva, která vybírá maximum ze submatic a redukuje tím velikost
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        # flatten vrstva převádí 2D na 1D
        layers.Flatten(),
        # 2 dense vrstvy, neurony propojené každý s každým
        layers.Dense(64, activation='relu'),
        # dropout náhodně vypíná 30 % neuronů při tréninku -> síť se méně přeučí
        layers.Dropout(0.3),
        layers.Dense(10, activation='softmax'),
    ])


def main():
    # uložený model se jen načte; nové učení: python mnist.py --retrain
    if os.path.exists(MODEL_FILE) and "--retrain" not in sys.argv:
        print(f"Načítám uložený model ze souboru {MODEL_FILE}")
        model = models.load_model(MODEL_FILE)
        DrawApp(model)
        return

    # Načtení dat
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # (60000, 28, 28) -> (60000, 28, 28, 1), hodnoty 0–255 -> 0.0–1.0
    X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255
    X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255

    rng = np.random.default_rng(42)

    # K původním datům přidáme české sedmičky s čárkou a české jedničky
    # s nožičkou. Původní sedmičky bez čárky zůstávají, takže síť pozná obě
    # sedmičky a jedničku s nožičkou se naučí brát jako 1, ne jako 7.
    X7, X1 = ceske_cislice(X_train, y_train, rng)
    X_train = np.concatenate([X_train, X7, X1])
    y_train = np.concatenate([y_train, np.full(len(X7), 7), np.full(len(X1), 1)])

    # Zamíchání – validation_split bere posledních 10 % dat, přidané obrázky
    # by jinak skončily jen ve validaci a síť by se z nich neučila
    p = rng.permutation(len(X_train))
    X_train, y_train = X_train[p], y_train[p]

    # české číslice z testovacích dat pro kontrolu přesnosti
    X7_test, X1_test = ceske_cislice(X_test, y_test, rng)

    # One-hot encoding, např. 1 -> [0,1,0,0,0,0,0,0,0,0]
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = build_model()

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    acc7 = np.mean(np.argmax(model.predict(X7_test, verbose=0), axis=1) == 7)
    acc1 = np.mean(np.argmax(model.predict(X1_test, verbose=0), axis=1) == 1)
    print(f"Testovací přesnost (MNIST):         {test_acc:.4f}")
    print(f"Přesnost na sedmičkách s čárkou:    {acc7:.4f}")
    print(f"Přesnost na jedničkách s nožičkou:  {acc1:.4f}")

    model.save(MODEL_FILE)
    print(f"Model uložen do {MODEL_FILE}")

    DrawApp(model)


if __name__ == "__main__":
    main()