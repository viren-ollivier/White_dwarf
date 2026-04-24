import numpy as np
import matplotlib.pyplot as plt

# Constantes physiques (SI)
G = 6.674e-11
c = 3e8
hbar = 1.054e-34
me = 9.11e-31
mn = 1.67e-27

# Composition (A/Z = 2 typique WD)
A_over_Z = 56/26

# Constante Kn
Kn = (mn**4 * c**5) / (32 * np.pi**2 * hbar**3)

# Paramètre y
y = np.exp(np.linspace(-8, 5, 100)) # éviter 0

# Densité rho(y)
rho = (32/3) * (me/mn)**3 * (Kn/c**2) * (A_over_Z) * y**3

# Pression P(y)
P = (4/3) * (me/mn)**4 * Kn * (
    y*(2*y**2 - 3)*np.sqrt(1 + y**2)
    + 3*np.log(y + np.sqrt(1 + y**2))
)



# 🔹 Graphe
plt.figure()

plt.plot(rho, P, '+')


plt.xscale('log')
plt.yscale('log')

plt.xlabel("rho")
plt.ylabel("P")
plt.legend()
plt.grid()

plt.show()