import numpy as np

def crossprod(u, v):
    # Calcula o produto vetorial - Definicao 6.4 do livro do Ford.
    # Coordenadas do vetor resultante com base no determinante (Eq 6.8)
    c1 = u[1]*v[2] - u[2]*v[1]
    c2 = u[2]*v[0] - u[0]*v[2]
    c3 = u[0]*v[1] - u[1]*v[0]
    
    return np.array([c1, c2, c3])

# Criacao dos vetores u e v
u = np.array([4, 5, 10])
v = np.array([1, 9, 24])

# Computando u x v e v x u
u_cross_v = crossprod(u, v)
v_cross_u = crossprod(v, u)

# Produtos internos: <u x v, u> e <v x u, v> (ortogonalidade -> resultado 0)
dot_1 = np.dot(u_cross_v, u)
dot_2 = np.dot(v_cross_u, v)

# Duplos produtos vetoriais: (u x v) x u e (v x u) x v (nao nulos)
cross_1 = crossprod(u_cross_v, u)
cross_2 = crossprod(v_cross_u, v)

# Resultados
print("Vetores:")
print(f"u = {u}")
print(f"v = {v}\n")

print("Produtos vetoriais:")
print(f"u x v = {u_cross_v}")
print(f"v x u = {v_cross_u}\n")

print("Produtos internos (ortogonalidade):")
print(f"<u x v, u> = {dot_1}")
print(f"<v x u, v> = {dot_2}\n")

print("Duplos produtos vetoriais (comparacao):")
print(f"(u x v) x u = {cross_1}")
print(f"(v x u) x v = {cross_2}")