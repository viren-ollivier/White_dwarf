import numpy as np
import matplotlib.pyplot  as plt
from solve2 import rhor,store_results
c=3e8
G=6.67e-11
K=-1e8
def R2(rho0,k):
    C=1/(8*np.pi*G/c**2)
    y=C*3*(1-k)/rho0
    return y

x=np.linspace(0,3e4,1000)

def rho(r,rho0,k):
    return rho0*(1-k*r**2/(3*R2(rho0,k)))/(1-k*r**2/R2(rho0,k))**2

def r(x,rho0,K):
    C=8*np.pi*G/c**2 *R2(rho0)/(1-K)
    return np.sqrt(-R2(rho0)/K * (-1+(1+np.sqrt(1+8*C*x))/(2*C*x)))

#store_results(6,9,0)
n=9
for n in range (8,14):   
    rho_c=10**n
    plt.plot(x,rho(1000*x,rho_c,-1e8)/rho_c,label=f"minoration_{n}")   
    rhor(n,0)
    plt.xlabel("Radius [km]")
    plt.ylabel("rho/rho_c")
    plt.title(f"Density vs Radius, rho_c=10^{n-3} g/cm^3, Tikekar model")
    plt.legend()
    plt.grid()
    
    plt.savefig(f"Radius_vs_density_10^{n-3}_Tikekar_2.png")
    plt.show()
"""
plt.plot(x,rho(1000*x,rho_c,-1)/rho_c,label=f"K=-1")
plt.plot(x,rho(1000*x,rho_c,-2)/rho_c,label=f"K=-2")
plt.plot(x,rho(1000*x,rho_c,-3)/rho_c,label=f"K=-3")
plt.plot(x,rho(1000*x,rho_c,-6)/rho_c,label=f"K=-6")"""
        

