import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Letra A: Função da Matriz de Wilkinson (com dtype=float)
# ==========================================
def wilkinson_bidiagonal(n):
    main_diag = np.arange(n, 0, -1, dtype=float)
    super_diag = np.full(n - 1, n, dtype=float)
    A = np.diag(main_diag) + np.diag(super_diag, k=1)
    return A

# ==========================================
# Letra B: Condicionamento de n=1 a 15 (Linear e Log)
# ==========================================
n_values = range(1, 16)
cond_numbers = []

for n in n_values:
    A = wilkinson_bidiagonal(n)
    cond = np.linalg.cond(A)
    cond_numbers.append(cond)

# 1. Figura em Escala Linear
plt.figure(figsize=(10, 6))
plt.plot(n_values, cond_numbers, marker='o', linestyle='-', color='b')
plt.title('Condicionamento da Matriz Bidiagonal de Wilkinson - Escala Linear (n = 1 a 15)')
plt.xlabel('Ordem da matriz (n)')
plt.ylabel('Número de Condicionamento (escala linear)')
plt.xticks(range(1, 16))
plt.grid(True, ls="--", linewidth=0.5)
plt.tight_layout()
plt.savefig('linear.png', dpi=300)
plt.show()

# 2. Figura em Escala Logarítmica
plt.figure(figsize=(10, 6))
plt.plot(n_values, cond_numbers, marker='o', linestyle='-', color='r')
plt.yscale('log')
plt.title('Condicionamento da Matriz Bidiagonal de Wilkinson - Escala Logarítmica (n = 1 a 15)')
plt.xlabel('Ordem da matriz (n)')
plt.ylabel('Número de Condicionamento (escala log)')
plt.xticks(range(1, 16))
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.tight_layout()
plt.savefig('log.png', dpi=300)
plt.show()

# ==========================================
# Letra C: Perturbação de Autovalores (n=20)
# ==========================================
A20 = wilkinson_bidiagonal(20)
eig_orig = np.linalg.eigvals(A20)

A20_pert = A20.copy()
A20_pert[19, 0] += 1e-10
eig_pert = np.linalg.eigvals(A20_pert)

print("Autovalores ORIGINAIS (ordenados):")
print(np.sort(eig_orig))
print("\nAutovalores PERTURBADOS (ordenados):")
print(np.round(np.sort_complex(eig_pert), 4))

# 3. Figura dos Autovalores no Plano Complexo (salva como autovalores.png)
plt.figure(figsize=(10, 6))
plt.scatter(eig_orig.real, eig_orig.imag, color='b', label='Originais (Reais)', zorder=3)
plt.scatter(eig_pert.real, eig_pert.imag, color='r', marker='x', s=70, label='Perturbados (Complexos)', zorder=4)
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.title('Espectro da Matriz de Wilkinson (n = 20): Original vs. Perturbado em A(20,1)')
plt.xlabel('Parte Real Re(λ)')
plt.ylabel('Parte Imaginária Im(λ)')
plt.xticks(range(1, 21))
plt.legend()
plt.grid(True, ls="--", linewidth=0.5)
plt.tight_layout()
plt.savefig('autovalores.png', dpi=300)
plt.show()