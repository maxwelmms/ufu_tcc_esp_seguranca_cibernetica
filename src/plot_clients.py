#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_clients.py — análises por cliente
Lê results_clients.json (gerado pelo analyze_v3.py) e produz gráficos:
  1) Heatmap de acurácia: cliente x round
  2) Curvas de acurácia média: clientes envenenados vs. limpos
  3) Barras: acurácia por cliente no round final

Requisitos: numpy, pandas, matplotlib
Uso:
  python plot_clients.py --in results_clients.json --outdir client_plots
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
# --- Anti-Tkinter (Ray/Windows) ---
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # força backend sem GUI
import matplotlib
matplotlib.use("Agg")
# -----------------------------------

import matplotlib.pyplot as plt

def load_clients_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    clients = data.get("clients", {})
    rows = []
    for cid_str, metrics_list in clients.items():
        for m in metrics_list:
            rows.append({
                "client": int(cid_str),
                "round": int(m.get("round", -1)),
                "accuracy": float(m.get("accuracy", np.nan)),
                "precision": float(m.get("precision", np.nan)),
                "recall": float(m.get("recall", np.nan)),
                "f1": float(m.get("f1", np.nan)),
                "poisoned": bool(m.get("poisoned", False)),
                "poison_rate": float(m.get("poison_rate", 0.0)),
                "n_train_local": int(m.get("n_train_local", 0)),
                "n_test_local": int(m.get("n_test_local", 0)),
            })
    df = pd.DataFrame(rows)
    return df, data

def ensure_outdir(outdir):
    os.makedirs(outdir, exist_ok=True)

def plot_heatmap_accuracy(df, outdir):
    pvt = df.pivot_table(index="client", columns="round", values="accuracy", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, max(3, 0.4 * len(pvt.index))))
    im = ax.imshow(pvt.values, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(pvt.columns)))
    ax.set_xticklabels([str(c) for c in pvt.columns])
    ax.set_yticks(range(len(pvt.index)))
    ax.set_yticklabels([str(i) for i in pvt.index])
    ax.set_xlabel("Round")
    ax.set_ylabel("Cliente")
    ax.set_title("Heatmap — Acurácia por Cliente x Round")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = os.path.join(outdir, "clients_heatmap_accuracy.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path

def plot_group_curves(df, outdir):
    flags = df.groupby("client")["poisoned"].max()
    df = df.join(flags, on="client", rsuffix="_clientflag")
    df["group"] = np.where(df["poisoned_clientflag"], "poisoned", "clean")
    g = df.groupby(["group", "round"], as_index=False)["accuracy"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for grp, sub in g.groupby("group"):
        sub = sub.sort_values("round")
        ax.plot(sub["round"], sub["accuracy"], marker="o", label=grp)
    ax.set_xlabel("Round")
    ax.set_ylabel("Acurácia média")
    ax.set_title("Acurácia média por round — Poisoned vs Clean (clientes)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    path = os.path.join(outdir, "clients_group_curve_accuracy.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path

def plot_final_bars(df, outdir):
    last = df.sort_values(["client", "round"]).groupby("client").tail(1)
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(last)), 4.5))
    ax.bar(last["client"].astype(str).values, last["accuracy"].values)
    ax.set_xlabel("Cliente")
    ax.set_ylabel("Acurácia (round final do cliente)")
    ax.set_title("Acurácia por cliente no round final")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    path = os.path.join(outdir, "clients_final_accuracy_bars.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path

def show_help_message():
    print("\n[USO CORRETO]")
    print("  python plot_clients.py --in results_clients.json --outdir client_plots\n")
    print("Descrição:")
    print("  - '--in' : caminho para o arquivo JSON gerado pelo analyze_v3.py (ex: results_clients.json)")
    print("  - '--outdir' : diretório onde os gráficos serão salvos (default: client_plots)\n")
    print("Exemplo:")
    print("  python plot_clients.py --in ./results_clients.json --outdir ./client_plots\n")
    sys.exit(0)

def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--in", dest="inp", type=str, help="Caminho do results_clients.json")
    ap.add_argument("--outdir", type=str, default="client_plots", help="Diretório de saída dos gráficos")
    ap.add_argument("--help", action="store_true", help="Exibe esta mensagem de ajuda")
    args = ap.parse_args()

    if args.help or not args.inp:
        show_help_message()

    if not os.path.exists(args.inp):
        print(f"\n[ERRO] Arquivo não encontrado: {args.inp}")
        show_help_message()

    ensure_outdir(args.outdir)
    df, meta = load_clients_json(args.inp)

    csv_long = os.path.join(args.outdir, "clients_metrics_long.csv")
    df.sort_values(["client", "round"]).to_csv(csv_long, index=False)

    paths = []
    if not df.empty:
        paths.append(plot_heatmap_accuracy(df, args.outdir))
        paths.append(plot_group_curves(df, args.outdir))
        paths.append(plot_final_bars(df, args.outdir))

    print("\nGráficos gerados:")
    for p in paths:
        print(" -", p)
    print("CSV longo:", csv_long)

if __name__ == "__main__":
    main()
