#!/usr/bin/env python3
"""
Projeto: Lançamento de Projétil, segundo solicitado pelo prof Rielson
Uso rápido:
  python projetil.py --planet all          # compara Terra, Lua e Marte (com arrasto)
  python projetil.py --planet Terra --no-drag
  python projetil.py --v0 50 --angle 45 --g 9.81 --rho 1.225 --m 10 --A 0.1 --Cd 0.47

Saída: gráfico Altura (m) x Distância (m).

Modelo:
  Sem arrasto: solução analítica (y(x) via t).
  Com arrasto: integração RK4, com arrasto quadrático Fd = 0.5*rho*Cd*A*|v|*v (oposto à velocidade).
"""
import argparse
from math import sin, cos, radians, sqrt
import numpy as np
import matplotlib.pyplot as plt

PLANETS = {
    "Terra": {"g": 9.81, "rho": 1.225},
    "Lua":   {"g": 1.62, "rho": 0.0},
    "Marte": {"g": 3.71, "rho": 0.015},
}

def simulate(v0=50.0, angle_deg=45.0, g=9.81, rho=1.225, m=10.0, A=0.1, Cd=0.47, dt=0.01, drag=True, tmax=60.0):
    """
    Retorna x, y e alcance (x quando y cruza zero) a partir de (0,0).
    - Se drag=False: usa solução analítica e ignora rho, A, Cd, m.
    - Se drag=True: integra RK4 com arrasto.
    """
    theta = radians(angle_deg)
    v0x, v0y = v0*cos(theta), v0*sin(theta)

    if not drag:
        # Sem arrasto: paramétrico em t até o impacto (y=0)
        t_flight = 2*v0y/g if g > 0 else tmax
        t = np.arange(0, t_flight+dt, dt)
        x = v0x*t
        y = v0y*t - 0.5*g*t**2
        # Ajuste fino do alcance por interpolação linear no último cruzamento
        idx = np.where(y < 0)[0]
        if len(idx) > 0 and idx[0] > 0:
            i = idx[0]
            x1, y1 = x[i-1], y[i-1]
            x2, y2 = x[i], y[i]
            # x no cruzamento y=0
            xr = x1 + (0 - y1)*(x2 - x1)/(y2 - y1)
            x[i] = xr; y[i] = 0.0
            x = x[:i+1]; y = y[:i+1]
        return x, y, x[-1]

    # Com arrasto: RK4
    D = 0.5*rho*Cd*A  # constante do arrasto (N·s^2/m^2)
    def deriv(state):
        x, y, vx, vy = state
        v = sqrt(vx*vx + vy*vy)
        ax = - (D/m) * v * vx
        ay = - g - (D/m) * v * vy
        return np.array([vx, vy, ax, ay], dtype=float)

    state = np.array([0.0, 0.0, v0x, v0y], dtype=float)
    xs = [0.0]; ys = [0.0]
    t = 0.0
    while t < tmax and state[1] >= 0.0:
        k1 = deriv(state)
        k2 = deriv(state + 0.5*dt*k1)
        k3 = deriv(state + 0.5*dt*k2)
        k4 = deriv(state + dt*k3)
        state = state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        xs.append(state[0]); ys.append(state[1])
        t += dt

    x = np.array(xs); y = np.array(ys)

    # Interpolação para y=0
    xr = x[-1]
    if len(y) >= 2 and y[-1] < 0.0:
        x1, y1 = x[-2], y[-2]
        x2, y2 = x[-1], y[-1]
        xr = x1 + (0 - y1)*(x2 - x1)/(y2 - y1)
        x[-1] = xr; y[-1] = 0.0

    return x, y, xr

def plot_trajs(curves, title="Trajetória do Projétil"):
    plt.figure(figsize=(8,5))
    for x, y, label in curves:
        plt.plot(x, y, label=label)  # sem especificar cores
    plt.xlabel("Distância (m)")
    plt.ylabel("Altura (m)")
    plt.title(title)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    p = argparse.ArgumentParser(description="Simulador de lançamento de projétil (suckless).")
    p.add_argument("--v0", type=float, default=50.0, help="Velocidade inicial (m/s)")
    p.add_argument("--angle", type=float, default=45.0, help="Ângulo (graus)")
    p.add_argument("--g", type=float, default=None, help="Gravidade (m/s^2). Se não definido, usa do planeta.")
    p.add_argument("--rho", type=float, default=None, help="Densidade do ar (kg/m^3). Se não definido, usa do planeta.")
    p.add_argument("--m", type=float, default=10.0, help="Massa (kg)")
    p.add_argument("--A", type=float, default=0.1, help="Área frontal (m^2)")
    p.add_argument("--Cd", type=float, default=0.47, help="Coeficiente de arrasto (adimensional)")
    p.add_argument("--dt", type=float, default=0.01, help="Passo de tempo (s)")
    p.add_argument("--tmax", type=float, default=120.0, help="Tempo máximo de simulação (s)")
    p.add_argument("--planet", type=str, default="Terra", help="Terra | Lua | Marte | all")
    p.add_argument("--no-drag", action="store_true", help="Desliga o arrasto (usa solução analítica)")
    args = p.parse_args()

    curves = []
    if args.planet.lower() == "all":
        for name in ("Terra", "Lua", "Marte"):
            g = args.g if args.g is not None else PLANETS[name]["g"]
            rho = args.rho if args.rho is not None else PLANETS[name]["rho"]
            x, y, R = simulate(v0=args.v0, angle_deg=args.angle, g=g, rho=rho,
                               m=args.m, A=args.A, Cd=args.Cd, dt=args.dt,
                               drag=(not args.no_drag), tmax=args.tmax)
            curves.append((x, y, f"{name} (alcance ≈ {R:.1f} m)"))
        title = f"Trajetória: v0={args.v0} m/s, ângulo={args.angle}°  ({'sem arrasto' if args.no_drag else 'com arrasto'})"
        plot_trajs(curves, title)
        return

    # Um único planeta
    name = args.planet if args.planet in PLANETS else "Terra"
    g = args.g if args.g is not None else PLANETS[name]["g"]
    rho = args.rho if args.rho is not None else PLANETS[name]["rho"]
    x, y, R = simulate(v0=args.v0, angle_deg=args.angle, g=g, rho=rho,
                       m=args.m, A=args.A, Cd=args.Cd, dt=args.dt,
                       drag=(not args.no_drag), tmax=args.tmax)
    plot_trajs([(x,y,f"{name} (alcance ≈ {R:.1f} m)")],
               f"{name}: v0={args.v0} m/s, ângulo={args.angle}°  ({'sem arrasto' if args.no_drag else 'com arrasto'})")

if __name__ == "__main__":
    main()
