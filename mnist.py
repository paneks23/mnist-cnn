import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp


def main():
    # Načtení dat
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Převod tvarů: (60000, 28, 28) → (60000, 28, 28, 1)
    # tady to prevede 60000 obrazku, kazdy s delkou 784 bytu na obrazky
    # 28x28 bytu. Hodnoty bytu jsou 0-255 ale to se nam pro uceni nehodi
    # takze kazdy byte vydelime 255ti a dostavame tak cisla v rozsahu 0.0-1.0
    X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255
    X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255

    # One-hot encoding výstupů
    # tady se vytvori pro 10 cisel vektory, napriklad pro jednicku
    # 1 -> [1,0,0,0,0,0,0,0,0,0], coz rika, ze jednicka je nejpravdepodobnejsi
    # a ostatni cislice maji pravdepodobnost 0. Jsou to vystupy pro trenovani a testovani
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # Architektura sítě
    model = models.Sequential([
        # konvolucni vrstva
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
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

    # Trénink
    model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

    # Vyhodnocení
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Testovací přesnost: {test_acc:.4f}")

    DrawApp(model)

if __name__ == "__main__":
    main()
