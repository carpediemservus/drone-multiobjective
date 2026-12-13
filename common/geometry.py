"""Primitivas geométricas del tema 7: orientación, intersección de segmentos,
punto en polígono y distancias.

Todas las funciones trabajan con tuplas (x, y) de floats. Los tests de
intersección usan el signo del producto vectorial (orientación), que es la
forma robusta y sin divisiones de decidir si dos segmentos se cortan.
"""
from __future__ import annotations

import math

EPS = 1e-9


def orient(a, b, c) -> float:
    """Producto vectorial (b - a) x (c - a).

    > 0 si a, b, c giran en sentido antihorario, < 0 si horario, 0 si son
    colineales.
    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(p, q, r) -> bool:
    """Con p, q, r colineales, indica si q está dentro de la caja de pr."""
    return (min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS
            and min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS)


def segments_intersect(p1, p2, p3, p4) -> bool:
    """True si los segmentos p1p2 y p3p4 comparten al menos un punto.

    Caso general: los extremos de cada segmento quedan a lados opuestos de la
    recta del otro. Casos degenerados: algún extremo es colineal y cae dentro
    del otro segmento (contacto o solape).
    """
    d1 = orient(p3, p4, p1)
    d2 = orient(p3, p4, p2)
    d3 = orient(p1, p2, p3)
    d4 = orient(p1, p2, p4)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and \
       ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)):
        return True
    if abs(d1) <= EPS and on_segment(p3, p1, p4):
        return True
    if abs(d2) <= EPS and on_segment(p3, p2, p4):
        return True
    if abs(d3) <= EPS and on_segment(p1, p3, p2):
        return True
    if abs(d4) <= EPS and on_segment(p1, p4, p2):
        return True
    return False


def point_in_polygon(p, poly) -> bool:
    """Ray casting: True si p está estrictamente dentro del polígono."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > p[1]) != (yj > p[1]):
            x_cross = (xj - xi) * (p[1] - yi) / (yj - yi) + xi
            if p[0] < x_cross:
                inside = not inside
        j = i
    return inside


def segment_hits_polygon(p1, p2, poly) -> bool:
    """True si el segmento p1p2 toca el borde o entra en el interior del
    polígono. Se usa para invalidar tramos que atraviesan una zona no-fly."""
    n = len(poly)
    for i in range(n):
        if segments_intersect(p1, p2, poly[i], poly[(i + 1) % n]):
            return True
    # Segmento totalmente contenido: basta comprobar un punto
    mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    return point_in_polygon(mid, poly)


def point_segment_distance(p, a, b) -> float:
    """Distancia euclídea mínima del punto p al segmento ab."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    if L2 == 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def point_polygon_distance(p, poly) -> float:
    """Distancia del punto p al borde del polígono."""
    n = len(poly)
    return min(point_segment_distance(p, poly[i], poly[(i + 1) % n])
               for i in range(n))


def polygon_centroid(poly):
    """Centroide aproximado (media de vértices), suficiente para polígonos
    convexos como los del generador."""
    n = len(poly)
    return (sum(v[0] for v in poly) / n, sum(v[1] for v in poly) / n)


def inflate_vertices(poly, margin):
    """Desplaza cada vértice hacia fuera (dirección radial desde el
    centroide). Para un polígono convexo los vértices desplazados quedan
    fuera del polígono y el dron puede bordearlo pasando por ellos."""
    cx, cy = polygon_centroid(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        L = math.hypot(dx, dy) or 1.0
        out.append((x + margin * dx / L, y + margin * dy / L))
    return out
