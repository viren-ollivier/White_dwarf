"""
Modèle de structure d'une naine blanche (gaz de Fermi relativiste dégénéré)
Transcription du notebook Mathematica en Python
"""

import numpy as np
from scipy.integrate import solve_ivp, quad
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline


# ─────────────────────────────────────────────
# Constantes physiques (CGS)
# ─────────────────────────────────────────────
G     = 6.67e-11          # constante gravitationnelle [m^3 / (kg·s^2)]
c     = 2.99792458e8            # vitesse de la lumière [m/s]
me    = 9.10958215e-31   # masse de l'électron [kg]
mn    = 1.6749e-27       # masse du neutron [kg]
hbar  = 1.054571628e-34  # constante de Planck réduite [kg·m^2/s]
Msun  = 1.988e30             # masse du Soleil [kg]
A_Z   = 2               # rapport A/Z (noyaux d'hélium)
alpha = 1/137.035999084  # constante de structure fine
pi    = np.pi
kB    = 1.380649e-23 #Constante de Boltzmann 
# Paramètre d'échelle (longueur/masse)
b = np.sqrt(hbar**3 / (me**4 * G * c))



# ─────────────────────────────────────────────
# Profils de densité et pression (gaz de Fermi relativiste)
# ─────────────────────────────────────────────


def rho(y):
    """Densité en fonction du paramètre de Fermi y"""
    return (1/3) * (mn / me) * (1/np.pi**2) * (A_Z) * y**3


def P(y):
    """Pression complète du gaz de Fermi relativiste"""
    sq = np.sqrt(1 + y**2)
    return (1/(24*np.pi**2)) * (y*(2*y**2 - 3)*sq + 3*np.arcsinh(y))






def pressure_salpeter(x,Z):
    """
    Pression totale de Salpeter (équations 16-19)
    
    Paramètres:
    x : paramètre de relativité (p_F / m_e c)
    Z : charge nucléaire
    
    Retour:
    P total (en unités SI : Pa)
    """

    # --- (16) pression Fermi idéale ---
    p0 = (1/ (24 * pi**2)) * (
        x * (2*x**2 - 3) * np.sqrt(1 + x**2)
        + 3 * np.log(x + np.sqrt(1+x**2))
    )

    # --- (17) Coulomb + Thomas-Fermi ---
    Pc_Ptf = - (
        (1 / (10 * pi**2)) * (4 / (9*pi))**(1/3) * (alpha * Z**(2/3)) * x**4
        + (162 / (175*9 * pi**2)) * (4 / (9*pi))**(2/3)
          * (alpha * Z**(2/3))**2 * x**5 / np.sqrt(1 + x**2)
    )

    # --- (18) échange ---
    beta = x + np.sqrt(1 + x**2)
    
    term = (
        1/32 *(beta**4+1/beta**4) +1/4 *(beta**2 +1/beta**2)-9/16
        - (3/4) * (beta**2 - 1/beta**2) * np.log(beta)
        + (3/2) * (np.log(beta)**2)
        - (x/3) * (1 + x / np.sqrt(1 + x**2)) * (1/8 * (beta**3 - 1/beta**5)
        - (1/4) * (beta - 1/beta**3)
        - (3/2) * (beta + 1/beta**3) * np.log(beta)
        + (3/beta) * np.log(beta))
    )
    
    Pex = -alpha/(4*pi**3)*term 
    # --- (19) corrélation ---
    Pcor = - (0.0311 * alpha**2 / (9 * pi**2)) * x**3

    # somme totale
    P_total = p0 + Pc_Ptf + Pex + Pcor

    return P_total
    

# ─────────────────────────────────────────────
# Équations de structure stellaire
# dM/dx = 4π x² ρ(y)
# dy/dx = -ρ(y) * M(x) / x²  *  [dP/dy]^{-1}   (équilibre hydrostatique)
# ─────────────────────────────────────────────

def dP_dy(y):
    """Dérivée de la pression par rapport à y"""
    return y**4 / (3 * np.pi**2 * np.sqrt(1 + y**2))   # dP/dy analytique simplifié


#Correction de température 


def dPsalp_dy(y,Z):
    dPc_Ptf = - (
        (1 / (10 * pi**2)) * (4 / (9*pi))**(1/3) * (alpha * Z**(2/3)) * 4*y**3
        + (162 / (175*9 * pi**2)) * (4 / (9*pi))**(2/3)
          * (alpha * Z**(2/3))**2 * (5*y**4+4*y**6 )/ (np.sqrt(1 + y**2)**3)
    )
    
    dbeta=1+y/np.sqrt(1+y**2)
    beta=y+np.sqrt(1+y**2)
    dterm = (
        1/32 *(4*dbeta*beta**3-4*dbeta/beta**5) +1/4 *(2*dbeta*beta -2*dbeta/beta**3)
        - (3/4) * (2*dbeta*beta + 2*dbeta/beta**3) * np.log(beta)-3/4 * (beta**2-1/beta**2)*dbeta/beta
        + (3/2) * (2*dbeta*np.log(beta)/beta)
        - (1/3) * (1 + y / np.sqrt(1 + y**2)) * (1/8 * (beta**3 - 1/beta**5)
        - (1/4) * (beta - 1/beta**3)
        - (3/2) * (beta + 1/beta**3) * np.log(beta)
        + (3/beta) * np.log(beta))
        - (y/3) * (1 / np.sqrt(1 + y**2)**3) *(1/8 * (beta**3 - 1/beta**5)
        - (1/4) * (beta - 1/beta**3)
        - (3/2) * (beta + 1/beta**3) * np.log(beta)
        + (3/beta) * np.log(beta))
        - (y/3) * (1 + y / np.sqrt(1 + y**2)) * (1/8 * (3*dbeta*beta**2 +5*dbeta/beta**6)
        - (1/4) * (dbeta +3* dbeta/beta**4)
        - (3/2) * (dbeta -3*dbeta/beta**4) * np.log(beta)-3/2*(beta+1/beta**3)*dbeta/beta
        -3*dbeta/(beta**2) * np.log(beta)
        + (3/beta) * dbeta/beta)
    )
    dPex = -alpha/(4*pi**3)*dterm 
    # --- (19) corrélation ---
    dPcor = - (0.0311 * alpha**2 / (9 * pi**2)) *3* y**2
    
    dP_tot=dP_dy(y)+dPc_Ptf+dPcor+dPex
    return dP_tot





def equations(x, state,TOV=False):
    M, y = state
    if y <= 0 or x <= 0:
        return [0, 0]
    rho_val = rho(y)
    dM = 4 * np.pi * x**2 * rho_val
    p=P(y)
    # dP/dx = -rho * M / x^2   =>   dy/dx = (dP/dx) / (dP/dy)
    if TOV :
        dPdx = -rho_val * M / x**2 *(1+p/rho_val)*(1+4*np.pi*p*x**3)/(1-2*M/x)
    else :
        dPdx = -rho_val * M / x**2
    dPdy = dP_dy(y)
    
        
    """
    if abs(dPdy) < 1e-30:
        return [dM, 0]
        """
    dy = dPdx / dPdy
    return [dM, dy]

def equations_salp(x, state,Z,TOV=False):
    M, y = state
    if y <= 0 or x <= 0:
        return [0, 0]
    rho_val = rho(y)
    dM = 4 * np.pi * x**2 * rho_val
    # dP/dx = -rho * M / x^2   =>   dy/dx = (dP/dx) / (dP/dy)
    p=pressure_salpeter(y,Z)
    if TOV :
        dPdx = -rho_val * M / x**2 *(1+p/rho_val)*(1+4*np.pi*p*x**3)/(1-2*M/x)
    else :
        dPdx = -rho_val * M / x**2
   
    dPdy=dPsalp_dy(y,Z)
        
    """
    if abs(dPdy) < 1e-30:
        return [dM, 0]
    """    
    dy = dPdx / dPdy
    return [dM, dy]

# ─────────────────────────────────────────────
# Résolution pour une densité centrale donnée
# ─────────────────────────────────────────────

def solve_white_dwarf(rho_c,Z,TOV=False):
    """
    Intègre les équations de structure pour une densité centrale rho_c [g/cm³].
    Retourne un dictionnaire avec les profils et grandeurs globales.
    """
    # Conditions initiales
    xi = 1e-10
    xf = 10.0

    yc  = (3 * me * np.pi**2 * rho_c / (A_Z * (mn)))**(1/3)
    Mi  = 4 * np.pi / 3 * xi**3 * rho_c
    
    def event_zero_P(x, state):
        M, y = state
        return pressure_salpeter(max(y, 0))-1e-8
    event_zero_P.terminal  = True
    event_zero_P.direction = -1
    if Z==0:
        sol = solve_ivp(
            equations,
            [xi, xf],
            [Mi, yc],
            args=(TOV,),
            method='RK45',
            rtol=1e-9,
            atol=1e-13,
        )
    else :
        sol = solve_ivp(
            equations_salp,
            [xi, xf],
            [Mi, yc],
            
            args=(Z,TOV),
            method='RK45', 
            rtol=1e-9,
            atol=1e-13,
        )
        

    xs_val = sol.t[-1]          # rayon adimensionné de surface
    x_arr  = sol.t
    M_arr  = sol.y[0]
    y_arr  = sol.y[1]
    
    rho_arr = np.array(rho(np.maximum(y_arr, 0)))*me * (me*c/hbar)**3
    P_arr   = P(np.maximum(y_arr, 0))

    # Rayon et masse physiques
    R_km  = b * xs_val  *1e-3        
    M_sol = M_arr[-1] * b * c**2 / G / Msun

    return {
        'x': x_arr, 'M': M_arr, 'y': y_arr,
        'rho': rho_arr, 'P': P_arr,
        'xs': xs_val, 'R_km': R_km, 'M_sol': M_sol,
        'rho_c': rho_c*c**2/(G*b**2)
    }






def store_results(ni,nf,Z,TOV=False):
    alpha=hbar**3/(me**4*c**3)
    for n in range (ni,nf):
        rho_c=10**(n)*alpha
        print(f"valeur de départ (n={n}) : ",rho_c/alpha)
        sol=solve_white_dwarf(rho_c,Z,TOV)
        print(f"valeur de enregistrée (n={n}) : ", sol["rho_c"])
        print(f"valeur dans la liste (n={n}) : ", sol["rho"][0])
        np.savez(f"solution_{n}_{Z}_{TOV}.npz",
                x=sol['x'],
                M=sol['M'],
                y=sol['y'],
                rho=sol['rho'],
                P=sol['P'],
                xs=sol['xs'],
                R_km=sol['R_km'],
                M_sol=sol['M_sol'],
                rho_c=sol['rho_c'])
    print("Results successfully stored")
    

def RM(ni,nf,Z,TOV=False):
     
    mass=[]
    R=[]
    for n in range(ni,nf):
        
        data = np.load(f"solution_{n}_{Z}_{TOV}.npz")

        mass.append(data["M_sol"])
        R.append(data["R_km"])
        #print(Pression_integrale(data['y'][-1],Z))
        #print(data['xs'])
    #print(mass,R)
    if Z==0:
        str="Chandarsekhar"
    else :
        str=f"Salpeter : Z={Z}"
    plt.plot(R,mass,label=f"type : {str}, TOV : {TOV}")
    
    plt.xlabel("Radius [km]")
    plt.ylabel("M/Msun")
    
    
        
    
    
def RhoM(ni,nf,Z):
       
    mass=[]
    Rho=[]
    for n in range(ni,nf):
        
        data = np.load(f"solution_{n}_{Z}.npz")

        mass.append(data["M_sol"])
        Rho.append(10**n)
        
    if Z==0:
        str="Chandarsekhar"
    else :
        str=f"Salpeter : Z={Z}"
    plt.plot(Rho,mass,label=f'type : {str}')
    
    plt.xlabel("central density")
    plt.ylabel("M/Msun")
    plt.xscale('log')
        
      
    
def rhor(n,Z):
    data=np.load(f"solution_{n}_{Z}.npz")
    rho=data["rho"]/10**n
    r=data['x']*b*1e-3
    
    if Z==0:
        str="Chandarsekhar"
    else :
        str=f"Salpeter : Z={Z}"
    plt.plot(r,rho,label=f'type : {str}, rho_c=10^{n-3} g/cm^3')
    plt.xlabel('Radius [km]')
    plt.ylabel('rho/rho_c')


"""
def T_Fermi(y):
    return me*c**2*(np.sqrt(1+y**2)-1)/kB
T0=25000
dPdy_interp_inverse = precalcul_dPdy_inverse(T0)   # une seule fois
print("Successfully interpolated")

y_grid = np.logspace(np.log10(1e-14), np.log10(100), 500)
valls=[dPdy_interp_inverse(y) for y in y_grid]
plt.plot(y_grid,valls)
plt.xscale('log')
plt.show()
"""
store_results(7,19,0,True)
store_results(7,19,8,True)
store_results(7,19,0,False)
store_results(7,19,8,False)
RM(7,19,0,True)
RM(7,19,0,False)
RM(7,19,8,True)
RM(7,19,8,False)
plt.plot([5800],[1.018],'.',label="Sirus B")
plt.plot([2500],[1.35],'.',label='RE J0317-853')
plt.legend()
plt.grid()
plt.show()
"""z=[0,26]
n=10
store_results(7,20,26)
store_results(7,20,0)
for Z in z:
    rhor(n,Z)
plt.title(f"Radius vs density at rho_c = 10^{n} kg/m^3")
plt.legend()
plt.grid()
plt.show()


z=[0,26]
for Z in z:
    
    RM(7,20,Z)   
plt.title("Total mass vs total radius")
plt.legend()
plt.grid()
plt.show()
#rhor(9)"""


"""
y=np.linspace(0.01,1,100)

r_vals = [Pression_integrale(yy, 25000) for yy in y]
#plt.plot(y,T_Fermi(y))
plt.plot(y, r_vals/P(y)-1)
plt.grid()
plt.show()
"""



