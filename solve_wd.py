import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

# Constantes
G = 6.67e-11
c = 3e8
me = 9.10958215e-31
mn = 1.6749e-27
Msun = 2e30
hbar = 1.054571628e-34

Z = 1
A = 2 * Z

b = np.sqrt(hbar**3 / (me**4 * G * c))

def rho(y):
    return (1/3) * mn/me * (1/np.pi**2) * (A/Z) * y**3

def P(y):
    return (1/(24*np.pi**2)) * (
        y * (2*y**2 - 3) * np.sqrt(1 + y**2)
        + 3 * np.log(y + np.sqrt(1 + y**2))
    )
    
def system(x, Y):
    M, y = Y
    y = np.clip(y, 1e-10, 1e10)
    r = rho(y)

    dMdx = +4 * np.pi * x**2 * r

    # Équation simplifiée issue de ton eqP
    dydx = - 3*np.pi**2*(r * M / x**2) * np.sqrt(1 + y**2) / (y)

    return [dMdx, dydx]

xi = 1e-8
xf = 10




for n in range(4,13):
    rho_c = 10**n * G * b**2 / c**2

    Mi = 4 * np.pi * xi**3 * rho_c / 3

    yc = ( (3 * np.pi**2 * rho_c*me) / (2* mn) )**(1/3)
    def event_surface(x, Y):
        return Y[1] - 1e-6  # y ≈ 0

    event_surface.terminal = True
    event_surface.direction = -1
    sol = solve_ivp(system, (xi, xf), [Mi, yc],method='Radau',events=event_surface,max_step=1e-4)

    np.savez(f"solution_{n}.npz",
             t=sol.t,
             M=sol.y[0],
             y=sol.y[1],p=P(sol.y[1]))
