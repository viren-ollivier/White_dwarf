import numpy as np
import scipy.interpolate as si
import scipy.optimize as so
import matplotlib.pyplot as plt
A=1
R=1
G=6.67e-11
c=3.0e8
hbar=1.054571628e-34

me=9.11e-31
mn=1.67e-27
Ms=1.99e30
b = np.sqrt(hbar**3 / (me**4 * G * c))

Crho=2*(me**3* (mn)*c**3)/(3*np.pi**2*hbar**3)
Cp=me**4*c**5/(24*np.pi**2*hbar**3)

def rho(x):
    return (c**2/(G*8*np.pi*A**2)) *((1+3*A**2/R**2 + 3*x**2/R**2)/(1+2*x**2/A**2)+2 * (1-x**2/R**2)/(1+2*x**2/A**2)**2)

x=np.exp(np.linspace(5,20,200)*np.log(10))


def inverse(y):
    func = lambda x : rho(x)-y
    return so.fsolve(func,0)

def pressure(x):
    return (c**4/(G*8*np.pi*A**2))*(1-A**2/R**2 -3*x**2/R**2)/(1+2*x**2/A**2)


def pQS(rho):
    x=(rho/Crho)**(1/3)
    return Cp*(x*(2*x**2-3)*np.sqrt(1+x**2)+3*np.log(x+np.sqrt(1+x**2)))

def pc_bis(rho):
    return c**2*rho*(1+2/np.sqrt(3))

def R2(rho,n):
    if n==0:
        pc=pQS(rho)
    if n==1:
        pc=pc_bis(rho)
        
    return 6*c**4/(8*np.pi*G*(c**2*rho-3*pc))

def A2(rho,n):
    if n==0:
        pc=pQS(rho)
    if n==1:
        pc=pc_bis(rho)
    return 6*c**4/(8*np.pi*G*(c**2*rho+3*pc))

def rb(rho,n):
    return np.sqrt(R2(rho,n)-A2(rho,n))/np.sqrt(3)

def mass(rho,n):
    r2=R2(rho,n)
    a2=A2(rho,n)
    r=rb(rho,n)
    return c**2*r/(G*2) * (1-(1-r**2/r2)*(1+r**2/a2)/(1+2*r**2/a2))    


def mass_vs_density(x,n):
    plt.plot(x,mass(x,n)/Ms,'+')
    plt.xlabel("central density [kg/m^3]")
    plt.ylabel("M/Msun")
    plt.xscale('log')
    plt.grid()
    plt.show()

def radius_vs_density(x,n):
    plt.plot(x,rb(x,n),'+')
    plt.xlabel("central density [kg/m^3]")
    plt.ylabel("Radius [m]")
    plt.xscale('log')
    plt.grid()
    plt.show()
    


def mass_vs_radius(x,n):
    plt.plot(rb(x,n),mass(x,n)/Ms)
    plt.xlabel("Radius [m]")
    plt.ylabel("M/Msun")
    plt.grid()
    plt.show()


mass_vs_radius(x,0)
    
