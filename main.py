"""Classifica e plota a cônica Ax² + By² + Cxy + Dx + Ey + F = 0, inclusive as degeneradas."""
import re

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    rationalize,
    standard_transformations,
)

x, y = sp.symbols("x y")
# rationalize: 0.1 vira 1/10, para que os testes "== 0" sejam exatos
TRANSFORMACOES = standard_transformations + (rationalize,)


def ler_equacao(texto):
    """Converte o texto da equação nos coeficientes exatos (A, B, C, D, E, F)."""
    s = texto.lower().replace("²", "^2").replace("−", "-").replace(",", ".")
    s = s.replace("**", "^")
    # só aceita caracteres esperados, pois parse_expr usa eval internamente
    if not re.fullmatch(r"[0-9xy+\-*/^.()=\s]+", s):
        raise ValueError("use apenas números, x, y e os símbolos + - * / ^ ( ) =")
    if re.search(r"[xy]\s*\d", s):
        raise ValueError("escreva x² ou x^2, e não x2")
    if re.search(r"\^(?!\s*2(?![\d.]))", s):
        raise ValueError("o único expoente permitido é 2")
    if s.count("=") > 1:
        raise ValueError("a equação tem mais de um sinal de igual")

    # 2xy vira 2*x*y (sem isso o Python leria "0xy" como número hexadecimal)
    s = re.sub(r"(?<=[0-9.xy)])\s*(?=[xy(])", "*", s)
    esquerda, _, direita = s.replace("^", "**").partition("=")
    try:
        lados = [
            parse_expr(lado, {"x": x, "y": y}, TRANSFORMACOES)
            for lado in (esquerda, direita or "0")
        ]
        p = sp.Poly(sp.expand(lados[0] - lados[1]), x, y)
    except Exception as erro:
        raise ValueError("não consegui interpretar a equação") from erro

    if p.total_degree() > 2:
        raise ValueError("a equação tem grau maior que 2")
    coeficientes = tuple(p.coeff_monomial(m) for m in (x**2, y**2, x*y, x, y, 1))
    if not all(c.is_Rational for c in coeficientes):
        raise ValueError("coeficientes inválidos (divisão por zero?)")
    return coeficientes


def classificar(A, B, C, D, E, F):
    """Classifica pelos invariantes da cônica, que não mudam com rotação e translação."""
    if A == B == C == 0:
        if D == E == 0:
            return "plano inteiro" if F == 0 else "vazio"
        return "reta"  # equação de 1º grau

    delta = sp.Matrix([[A, C/2, D/2], [C/2, B, E/2], [D/2, E/2, F]]).det()
    J = A*B - C**2/4  # > 0: tipo elipse, = 0: tipo parábola, < 0: tipo hipérbole
    traco = A + B

    if J > 0:
        if delta == 0:
            return "ponto"
        if delta*traco > 0:
            return "vazio"
        return "circunferência" if A == B and C == 0 else "elipse"
    if J < 0:
        return "retas concorrentes" if delta == 0 else "hipérbole"
    if delta != 0:
        return "parábola"
    K = D**2 + E**2 - 4*traco*F
    if K > 0:
        return "retas paralelas"
    return "reta dupla" if K == 0 else "vazio"


def geometria(tipo, coeficientes):
    """Devolve (curvas, retas, ponto notável, raio da janela).

    curvas: lista de arrays 2xN; retas: lista de (ponto, direção).
    """
    A, B, C, D, E, F = coeficientes
    linear = np.array([D, E], dtype=float)

    if tipo == "reta":
        ponto = -float(F)*linear/(linear @ linear)
        direcao = np.array([-linear[1], linear[0]])
        return [], [(ponto, direcao)], ponto, 5.0

    # os autovetores dão as direções dos eixos da cônica
    valores, vetores = np.linalg.eigh(np.array([[A, C/2], [C/2, B]], dtype=float))
    J = A*B - C**2/4

    if J != 0:  # cônicas com centro
        cx = (C*E - 2*B*D)/(4*J)
        cy = (C*D - 2*A*E)/(4*J)
        F0 = float(F + (D*cx + E*cy)/2)  # termo constante com a origem no centro
        centro = np.array([cx, cy], dtype=float)
        v1, v2 = vetores.T

        if tipo == "ponto":
            return [], [], centro, 5.0
        if tipo == "retas concorrentes":
            a, b = np.sqrt(np.abs(valores))
            return [], [(centro, b*v1 + a*v2), (centro, b*v1 - a*v2)], centro, 5.0

        a, b = np.sqrt(np.abs(F0/valores))  # semieixos
        if tipo in ("elipse", "circunferência"):
            t = np.linspace(0, 2*np.pi, 500)
            curva = centro[:, None] + a*np.outer(v1, np.cos(t)) + b*np.outer(v2, np.sin(t))
            return [curva], [], centro, 1.3*max(a, b)

        # hipérbole: o eixo real é o do autovalor de sinal oposto ao de F0
        if valores[0]*F0 > 0:
            a, b, v1, v2 = b, a, v2, v1
        t = np.linspace(-4, 4, 800)
        ramos = [
            centro[:, None] + s*a*np.outer(v1, np.cosh(t)) + b*np.outer(v2, np.sinh(t))
            for s in (1, -1)
        ]
        return ramos, [], centro, 4*max(a, b)

    # J = 0: nos eixos (u, w) a equação é  lam*s² + d*s + e*t + F = 0
    i = np.argmax(np.abs(valores))
    lam, u, w = valores[i], vetores[:, i], vetores[:, 1 - i]
    d, e = linear @ u, linear @ w
    s0 = -d/(2*lam)

    if tipo == "parábola":
        foco = abs(e/(4*lam))  # distância do vértice ao foco
        s = np.linspace(s0 - 8*foco, s0 + 8*foco, 500)
        t = -(lam*s**2 + d*s + float(F))/e
        t0 = -(lam*s0**2 + d*s0 + float(F))/e
        return [np.outer(u, s) + np.outer(w, t)], [], s0*u + t0*w, 8*foco

    # retas paralelas ou reta dupla
    K = float(D**2 + E**2 - 4*(A + B)*F)
    r = np.sqrt(K)/(2*abs(lam))
    deslocamentos = [s0] if K == 0 else [s0 - r, s0 + r]
    return [], [(s*u, w) for s in deslocamentos], s0*u, max(5.0, 3*r)


def plotar(tipo, coeficientes, titulo):
    curvas, retas, ponto, raio = geometria(tipo, coeficientes)
    fig, ax = plt.subplots(figsize=(7, 7))
    for curva in curvas:
        ax.plot(*curva, color="tab:blue", lw=2)
    for origem, direcao in retas:
        ax.axline(origem, origem + direcao/np.linalg.norm(direcao), color="tab:blue", lw=2)

    if tipo == "ponto":
        ax.plot(*ponto, "o", color="tab:blue", ms=8)
    elif tipo not in ("reta", "reta dupla", "retas paralelas"):
        nome = {"parábola": "vértice", "retas concorrentes": "interseção"}.get(tipo, "centro")
        ax.plot(*ponto, "o", color="tab:red", ms=5,
                label=f"{nome} ({ponto[0]:.4g}, {ponto[1]:.4g})")
        ax.legend()

    ax.set_xlim(ponto[0] - raio, ponto[0] + raio)
    ax.set_ylim(ponto[1] - raio, ponto[1] + raio)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.grid(True, alpha=0.4)
    ax.set(xlabel="x", ylabel="y", title=f"{titulo}\n{tipo}")
    plt.show()


def conica(eq):
    coeficientes = ler_equacao(eq)
    tipo = classificar(*coeficientes)
    print(f"Tipo: {tipo}")
    if tipo == "vazio":
        print("Nenhum ponto real satisfaz a equação, então não há gráfico.")
    elif tipo == "plano inteiro":
        print("Todo ponto (x, y) satisfaz a equação, então não há gráfico.")
    else:
        plotar(tipo, coeficientes, eq.strip())
    return tipo


if __name__ == "__main__":
    print("Exemplos: x² + 4y² = 4   |   xy = 1   |   x^2 - 2xy + y^2 - 3x + 1 = 0")
    try:
        conica(input("Digite a equação: "))
    except ValueError as erro:
        print(f"Erro: {erro}")