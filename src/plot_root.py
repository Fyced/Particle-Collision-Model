#!/usr/bin/env python3
"""
Grafica la información de un fichero .root (CERN Open Data) con uproot.

Ejemplos:
    python plot_root.py datos.root --info                    # solo muestra la estructura
    python plot_root.py datos.root                           # histogramas de las primeras variables
    python plot_root.py datos.root --tree Events --branches Muon_pt Muon_eta MET_pt
    python plot_root.py datos.root --x Muon_pt --y Muon_eta  # histograma 2D
    python plot_root.py datos.root --max-eventos 50000 --log
    python plot_root.py https://.../fichero.root --info      # también acepta URLs

Requisitos: pip install uproot awkward numpy matplotlib
"""
import argparse
import math
import os

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot


def listar_arboles(f):
    """Nombres de los TTree del fichero (sin el número de ciclo)."""
    return [k.split(";")[0] for k, c in f.classnames().items() if c == "TTree"]


def mostrar_estructura(f, arboles, max_ramas=60):
    print(f"\nTTrees encontrados: {arboles}")
    for nombre in arboles:
        t = f[nombre]
        tipos = t.typenames()
        print(f"\n[{nombre}]  eventos: {t.num_entries:,}  ramas: {len(tipos)}")
        for i, (rama, tipo) in enumerate(tipos.items()):
            if i >= max_ramas:
                print(f"  ... y {len(tipos) - max_ramas} ramas más")
                break
            print(f"  {rama:<35} {tipo}")


def leer_rama(tree, nombre, n_max):
    """Devuelve (valores_aplanados, es_jagged) o None si no es numérica."""
    try:
        arr = tree[nombre].array(library="ak", entry_stop=n_max)
        jagged = arr.ndim > 1
        v = ak.to_numpy(ak.flatten(arr, axis=None))
    except Exception as e:  # ramas con objetos no numéricos, cadenas, etc.
        print(f"  (se omite {nombre}: {type(e).__name__})")
        return None
    if v.dtype == bool:
        v = v.astype(int)
    if not np.issubdtype(v.dtype, np.number):
        return None
    v = v[np.isfinite(v)]
    return (v, jagged) if len(v) else None


def histogramas(datos, salida, log=False, bins=20):
    n = len(datos)
    cols = min(3, n)
    filas = math.ceil(n / cols)
    fig, axes = plt.subplots(filas, cols, figsize=(5 * cols, 3.4 * filas),
                             squeeze=False)
    for ax, (nombre, (v, jagged)) in zip(axes.flat, datos.items()):
        lo, hi = np.percentile(v, [0.5, 99.5])  # recorta valores extremos
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        ax.hist(v, bins=bins, range=(lo, hi), color="#0a7c8c", alpha=0.85)
        ax.set_title(nombre + (" (varios por evento)" if jagged else ""), fontsize=10)
        ax.set_ylabel("Entradas")
        if log:
            ax.set_yscale("log")
        print(f"  {nombre:<30} n={len(v):>9,}  min={v.min():.4g}  "
              f"media={v.mean():.4g}  max={v.max():.4g}")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print(f"\nGuardado: {salida}")


def hist2d(tree, x, y, n_max, salida, log=False):
    ax_arr = tree[x].array(library="ak", entry_stop=n_max)
    ay_arr = tree[y].array(library="ak", entry_stop=n_max)
    vx = ak.to_numpy(ak.flatten(ax_arr, axis=None)).astype(float)
    vy = ak.to_numpy(ak.flatten(ay_arr, axis=None)).astype(float)
    if len(vx) != len(vy):
        raise SystemExit(
            f"{x} tiene {len(vx):,} valores y {y} tiene {len(vy):,}: no se pueden "
            "emparejar (una tiene un número distinto de elementos por evento).")
    ok = np.isfinite(vx) & np.isfinite(vy)
    vx, vy = vx[ok], vy[ok]
    rx = np.percentile(vx, [0.5, 99.5])
    ry = np.percentile(vy, [0.5, 99.5])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    h = ax.hist2d(vx, vy, bins=100, range=[rx, ry], cmap="viridis",
                  norm="log" if log else None)
    fig.colorbar(h[3], ax=ax, label="Entradas")
    ax.set(xlabel=x, ylabel=y, title=f"{y} vs {x}")
    fig.tight_layout()
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print(f"Guardado: {salida}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fichero", help="ruta o URL del .root")
    ap.add_argument("--tree", help="nombre del TTree (por defecto, el primero)")
    ap.add_argument("--branches", nargs="+", help="ramas a graficar")
    ap.add_argument("--n-ramas", type=int, default=9,
                    help="cuántas ramas graficar si no indicas --branches")
    ap.add_argument("--max-eventos", type=int, default=100000)
    ap.add_argument("--x", help="rama del eje X para un histograma 2D")
    ap.add_argument("--y", help="rama del eje Y para un histograma 2D")
    ap.add_argument("--log", action="store_true", help="escala logarítmica")
    ap.add_argument("--info", action="store_true", help="solo mostrar la estructura")
    ap.add_argument("--out", default="results/root")
    a = ap.parse_args()

    with uproot.open(a.fichero) as f:
        arboles = listar_arboles(f)
        if not arboles:
            raise SystemExit("El fichero no contiene ningún TTree.")
        if a.info:
            mostrar_estructura(f, arboles)
            return

        nombre_arbol = a.tree or arboles[0]
        tree = f[nombre_arbol]
        print(f"TTree: {nombre_arbol} | eventos: {tree.num_entries:,} | "
              f"leyendo hasta {a.max_eventos:,}")
        os.makedirs(a.out, exist_ok=True)

        if a.x and a.y:
            hist2d(tree, a.x, a.y, a.max_eventos,
                   os.path.join(a.out, f"{a.y}_vs_{a.x}.png"), a.log)
            return

        candidatas = a.branches or list(tree.keys())
        datos = {}
        for rama in candidatas:
            r = leer_rama(tree, rama, a.max_eventos)
            if r is not None:
                datos[rama] = r
            if not a.branches and len(datos) >= a.n_ramas:
                break
        if not datos:
            raise SystemExit("No se pudo leer ninguna rama numérica.")
        histogramas(datos, os.path.join(a.out, "histogramas.png"), a.log)


if __name__ == "__main__":
    main()