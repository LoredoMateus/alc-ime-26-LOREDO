''' Questão 5 - Prova 2 - Mateus Barros Loredo - ALC '''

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

    # Gram-Schmidt nos geradores do plano para obter a base ortonormal {e1, e2}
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

    # Verificacao
    # Se Mesmo tamanho: ||v'|| == ||v||
    norma_v = float(np.sqrt((v.T @ v)[0, 0]))
    norma_vl = float(np.sqrt((v_linha.T @ v_linha)[0, 0]))

    # (v - v') perpendicular a u1 e u2
    diff = v - v_linha
    ort_u1 = float((diff.T @ u1)[0, 0])
    ort_u2 = float((diff.T @ u2)[0, 0])

    # 3) Ponto médio p = (v + v')/2 pertence ao plano (sistema 2x2 de A^T A c = A^T p)
    p = 0.5 * (v + v_linha)
    a11 = float((u1.T @ u1)[0, 0])
    a12 = float((u1.T @ u2)[0, 0])
    a22 = float((u2.T @ u2)[0, 0])
    b1 = float((u1.T @ p)[0, 0])
    b2 = float((u2.T @ p)[0, 0])

    det = a11 * a22 - a12 * a12
    c1 = (a22 * b1 - a12 * b2) / det
    c2 = (-a12 * b1 + a11 * b2) / det
    erro_plano = p - (c1 * u1 + c2 * u2)
    res_plano = float(np.sqrt((erro_plano.T @ erro_plano)[0, 0]))

    # 4) Espelhar novamente devolve v
    v_volta = imagem_espelhada(v_linha, u1, u2)
    erro_volta = v_volta - v
    res_volta = float(np.sqrt((erro_volta.T @ erro_volta)[0, 0]))

    print("\n--- Prova real ---")
    print(f"||v|| = {norma_v:.6f} | ||v'|| = {norma_vl:.6f}")
    print(f"<v - v', u1> = {ort_u1:.2e} | <v - v', u2> = {ort_u2:.2e}")
    print(f"Erro do ponto médio no plano = {res_plano:.2e}")
    print(f"Erro ao espelhar 2x (||v'' - v||) = {res_volta:.2e}")