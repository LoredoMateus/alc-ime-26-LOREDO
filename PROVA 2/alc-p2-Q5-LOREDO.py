''' Questão 5 - Prova 2 - MAteus Barros Loredo - ALC'''


import numpy as np


def imagem_espelhada(v, u1, u2):
    vetores = []
    for arg in (v, u1, u2):
        arr = np.array(arg, dtype=float)
        if arr.ndim == 1 and arr.size > 0:
            arr = arr.reshape(-1, 1)
        elif not (arr.ndim == 2 and arr.shape[1] == 1 and arr.shape[0] > 0):
            raise ValueError("Cada argumento deve ser um vetor coluna de dimensão n.")
        vetores.append(arr)

    v, u1, u2 = vetores
    if not (v.shape == u1.shape == u2.shape):
        raise ValueError("Os três vetores devem ter a mesma dimensão n.")

    # Gram-Schmidt  {e1, e2}
    norma_u1 = float(np.sqrt((u1.T @ u1)[0, 0]))
    norma_u2 = float(np.sqrt((u2.T @ u2)[0, 0]))
    if norma_u1 == 0.0 or norma_u2 == 0.0:
        raise ValueError("Os vetores geradores do plano não podem ser nulos.")

    e1 = u1 / norma_u1

    w2 = u2 - float((u2.T @ e1)[0, 0]) * e1
    norma_w2 = float(np.sqrt((w2.T @ w2)[0, 0]))
    if norma_w2 <= 1e-12 * norma_u2:
        raise ValueError("Os vetores geradores são LD e não definem um plano.")

    e2 = w2 / norma_w2

    # Projeção ortogonal de v no plano e reflexão pelo resíduo
    proj = float((v.T @ e1)[0, 0]) * e1 + float((v.T @ e2)[0, 0]) * e2
    residuo = v - proj
    return v - 2.0 * residuo


if __name__ == "__main__":
    u1 = np.array([[1], [-1], [1], [-1]])
    u2 = np.array([[3], [-1], [1], [-3]])
    v = np.array([[5], [1], [3], [-1]])

    v_linha = imagem_espelhada(v, u1, u2)

    print("Gerador 1 do plano (u1):")
    print(u1)
    print("\nGerador 2 do plano (u2):")
    print(u2)
    print("\nVetor original (v):")
    print(v)
    print("\nImagem espelhada (v'):")
    print(v_linha)