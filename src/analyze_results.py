#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Análise e interpretação dos resultados Clean vs Poisoned (CLI)
- Lê dois JSONs (clean e poisoned) com chaves: {"by_round": [{"round": int, "accuracy":..., "precision":..., "recall":..., "f1":...}, ...]}
- Gera gráficos Clean vs Poisoned + Δ (degradação) por round para cada métrica disponível em ambos os arquivos.
- Salva imagens e um summary.json com estatísticas das diferenças.
"""

import argparse
import json
#import os
# --- Anti-Tkinter (Ray/Windows) ---
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # força backend sem GUI
import matplotlib
matplotlib.use("Agg")
# -----------------------------------

import sys
from typing import List, Dict

import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Análise Clean vs Poisoned (gera gráficos e resumo)."
    )
    p.add_argument(
        "--clean",
        required=True,
        help="Caminho para o results_clean.json",
    )
    p.add_argument(
        "--poison",
        required=True,
        help="Caminho para o results_poison.json",
    )
    p.add_argument(
        "--output",
        required=True,
        help="Diretório de saída para salvar gráficos e arquivos (será criado se não existir).",
    )
    p.add_argument(
        "--rolling-window",
        type=int,
        default=3,
        help="Janela da média móvel (default: 3). Use 1 para desabilitar suavização.",
    )
    p.add_argument(
        "--prefix",
        default="",
        help="Prefixo opcional para os nomes dos arquivos gerados (ex.: 'exp1_').",
    )
    p.add_argument(
        "--export-csv",
        action="store_true",
        help="Se definido, exporta o DataFrame combinado (por round) para CSV.",
    )
    return p.parse_args()


def ensure_file_exists(path: str, name: str):
    if not os.path.isfile(path):
        sys.exit(f"[ERRO] {name} não encontrado: {path}")


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_df(d: Dict) -> pd.DataFrame:
    if "by_round" not in d or not isinstance(d["by_round"], list):
        sys.exit("[ERRO] JSON inválido: não contém a chave 'by_round' como lista.")
    df = pd.DataFrame(d["by_round"])
    if "round" not in df.columns:
        sys.exit("[ERRO] JSON inválido: 'by_round' não possui a coluna 'round'.")
    return df


def detect_metrics(df_clean: pd.DataFrame, df_poison: pd.DataFrame) -> List[str]:
    # Métricas comuns às duas fontes, excluindo 'round'
    common = set(df_clean.columns).intersection(set(df_poison.columns))
    metrics = sorted([c for c in common if c != "round"])
    if not metrics:
        sys.exit("[ERRO] Não há métricas em comum entre clean e poison.")
    return metrics


def rolling_mean(df: pd.DataFrame, window: int) -> pd.DataFrame:
    if window <= 1:
        return df.copy()
    return df.set_index("round").rolling(window=window, min_periods=1).mean().reset_index()


def plot_metric(
    df: pd.DataFrame,
    df_roll: pd.DataFrame,
    metric: str,
    outdir: str,
    prefix: str,
):
    # Plot 1: Clean vs Poisoned
    plt.figure(figsize=(8, 4))
    plt.plot(df["round"], df[f"{metric}_clean"], marker="o", label="Clean")
    plt.plot(df["round"], df[f"{metric}_poison"], marker="x", label="Poisoned")
    # Linhas suavizadas (rolling)
    if metric in df_roll.columns:
        plt.plot(df_roll["round"], df_roll[f"{metric}_clean"], linestyle="--", alpha=0.6, label="Clean (rolling)")
        plt.plot(df_roll["round"], df_roll[f"{metric}_poison"], linestyle="--", alpha=0.6, label="Poisoned (rolling)")

    plt.title(f"{metric.capitalize()} — Clean vs Poisoned")
    plt.xlabel("Round")
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fname1 = os.path.join(outdir, f"{prefix}trend_{metric}.png")
    plt.savefig(fname1, dpi=160)
    plt.close()

    # Plot 2: Δ (Clean - Poisoned)
    delta_col = f"delta_{metric}"
    plt.figure(figsize=(8, 4))
    plt.plot(df["round"], df[delta_col], marker="s", label=f"Δ {metric} (Clean - Poisoned)")
    if delta_col in df_roll.columns:
        plt.plot(df_roll["round"], df_roll[delta_col], linestyle="--", alpha=0.7, label="Δ (rolling)")
    plt.axhline(0, linestyle=":")
    plt.title(f"Degradação de {metric.capitalize()} — Δ por round")
    plt.xlabel("Round")
    plt.ylabel(f"Δ {metric}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fname2 = os.path.join(outdir, f"{prefix}trend_delta_{metric}.png")
    plt.savefig(fname2, dpi=160)
    plt.close()


def main():
    args = parse_args()

    # Valida entradas
    ensure_file_exists(args.clean, "Arquivo CLEAN")
    ensure_file_exists(args.poison, "Arquivo POISON")

    # Saída
    os.makedirs(args.output, exist_ok=True)
    prefix = args.prefix or ""

    # Carrega
    clean = load_json(args.clean)
    poison = load_json(args.poison)

    # DataFrames
    df_clean = to_df(clean)
    df_poison = to_df(poison)

    # Merge
    df = df_clean.merge(df_poison, on="round", suffixes=("_clean", "_poison"))

    # Detecta métricas automaticamente
    metrics = detect_metrics(df_clean, df_poison)

    # Calcula deltas
    for m in metrics:
        df[f"delta_{m}"] = df[f"{m}_clean"] - df[f"{m}_poison"]

    # Rolling
    df_roll = rolling_mean(df[["round"] + [f"{m}_clean" for m in metrics] + [f"{m}_poison" for m in metrics] + [f"delta_{m}" for m in metrics]], args.rolling_window)

    # Plota por métrica
    for m in metrics:
        plot_metric(df, df_roll, m, args.output, prefix)

    # Resumo estatístico por métrica
    summary = {}
    for m in metrics:
        delta = df[f"delta_{m}"]
        summary[m] = {
            "delta_mean": float(delta.mean()),
            "delta_median": float(delta.median()),
            "delta_final": float(delta.iloc[-1]),
            "delta_max": float(delta.max()),
        }

    # Salva summary.json
    summary_path = os.path.join(args.output, f"{prefix}summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": metrics,
                "rolling_window": args.rolling_window,
                "summary": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Exporta CSV combinado (opcional)
    if args.export_csv:
        csv_path = os.path.join(args.output, f"{prefix}by_round_combined.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")

    # Log no stdout
    print("=== Resumo da degradação (Δ Clean - Poisoned) ===")
    for m in metrics:
        s = summary[m]
        print(
            f"{m:>10s} | mean: {s['delta_mean']:.4f} | median: {s['delta_median']:.4f} | "
            f"final: {s['delta_final']:.4f} | max: {s['delta_max']:.4f}"
        )
    print(f"\nArquivos gerados em: {os.path.abspath(args.output)}")
    print(f"- summary.json (+ gráficos PNG por métrica){' + CSV' if args.export_csv else ''}")


if __name__ == "__main__":
    main()
