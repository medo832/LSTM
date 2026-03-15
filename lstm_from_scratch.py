import math


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def tanh(x):
    return math.tanh(x)


# weights
Wf, Wi, Wg, Wo = 0.5, 0.6, 0.4, 0.7
Uf, Ui, Ug, Uo = 0.1, 0.2, 0.3, 0.4
bf, bi, bg, bo  = 0.1, 0.0, 0.0, 0.1

# output layer
Wy, by = 1.5, 0.5

# starting states
h = 0.0
c = 0.0

sequence = [1, 2, 3]

for t, x in enumerate(sequence, start=1):
    print(f"\n--- Time Step {t}, input = {x} ---")

    f = sigmoid(Wf * x + Uf * h + bf)
    print(f"forget gate  : {f:.4f}")

    i = sigmoid(Wi * x + Ui * h + bi)
    print(f"input gate   : {i:.4f}")

    g = tanh(Wg * x + Ug * h + bg)
    print(f"candidate    : {g:.4f}")

    c = f * c + i * g
    print(f"cell state   : {c:.4f}")

    o = sigmoid(Wo * x + Uo * h + bo)
    print(f"output gate  : {o:.4f}")

    h = o * tanh(c)
    print(f"hidden state : {h:.4f}")

prediction = Wy * h + by
print(f"\nprediction: {prediction:.4f}  (expected ≈ 4)")
