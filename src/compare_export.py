#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_export.py — Une CLEAN e POISON em um único JSON/CSV com Δ por round.

Uso:
  python compare_export.py \
      --clean results_clean.json \
      --poison results_poison.json \
      --out-json results_compare.json \
      --out-csv results_compare.csv

Se os caminhos não forem passados, mostra esta mensagem de ajuda.
"""
import argparse, json, csv, os, sys

METRICS = ["accuracy", "precision", "recall", "f1"]

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def idx_by_round(by_round_list):
    m = {}
    for item in by_round_list:
        r = int(item["round"])
        m[r] = {k: float(item[k]) for k in METRICS if k in item}
    return m

def compute_delta(c, p):
    return {k: float(c.get(k, 0.0) - p.get(k, 0.0)) for k in METRICS}

def show_help_message():
    print("\n[USO CORRETO]")
    print("  python compare_export.py \\")
    print("      --clean results_clean.json \\")
    print("      --poison results_poison.json \\")
    print("      --out-json results_compare.json \\")
    print("      --out-csv results_compare.csv\n")
    print("Descrição:")
    print("  - '--clean' : caminho para o JSON do modelo treinado com dados limpos")
    print("  - '--poison': caminho para o JSON do modelo envenenado (poisoned)")
    print("  - '--out-json': nome do arquivo JSON de saída (comparativo)")
    print("  - '--out-csv' : nome do arquivo CSV de saída (comparativo por round)\n")
    print("Exemplo:")
    print("  python compare_export.py --clean ./results_clean.json --poison ./results_poison.json "
          "--out-json ./results_compare.json --out-csv ./results_compare.csv\n")
    sys.exit(0)

def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--clean", type=str, help="Caminho para results_clean.json")
    ap.add_argument("--poison", type=str, help="Caminho para results_poison.json")
    ap.add_argument("--out-json", type=str, help="Arquivo JSON de saída (comparativo)")
    ap.add_argument("--out-csv", type=str, help="Arquivo CSV de saída (comparativo)")
    ap.add_argument("--help", action="store_true", help="Mostra esta mensagem de ajuda")
    args = ap.parse_args()

    # Se nenhum argumento ou se o usuário pedir ajuda → exibir mensagem
    if args.help or not (args.clean and args.poison and args.out_json and args.out_csv):
        show_help_message()

    if not os.path.exists(args.clean):
        print(f"\n[ERRO] Arquivo não encontrado: {args.clean}")
        show_help_message()
    if not os.path.exists(args.poison):
        print(f"\n[ERRO] Arquivo não encontrado: {args.poison}")
        show_help_message()

    jc = load_json(args.clean)
    jp = load_json(args.poison)

    # Indexar métricas por round
    idxc = idx_by_round(jc.get("by_round", []))
    idxp = idx_by_round(jp.get("by_round", []))
    all_rounds = sorted(set(idxc.keys()) | set(idxp.keys()))

    rows = []
    for r in all_rounds:
        c = idxc.get(r, {})
        p = idxp.get(r, {})
        d = compute_delta(c, p)
        rows.append({"round": r, "clean": c, "poison": p, "delta": d})

    # Resumo final (último round comum)
    final_round = all_rounds[-1] if all_rounds else None
    final_clean = idxc.get(final_round, {}) if final_round is not None else {}
    final_poison = idxp.get(final_round, {}) if final_round is not None else {}
    final_delta = compute_delta(final_clean, final_poison)

    out = {
        "dataset": jc.get("dataset", jp.get("dataset", "")),
        "setup": {
            "rounds": len(all_rounds),
            "metrics": METRICS,
            "source_clean": os.path.abspath(args.clean),
            "source_poison": os.path.abspath(args.poison),
        },
        "by_round": rows,
        "final": {
            "clean": final_clean,
            "poison": final_poison,
            "delta": final_delta,
        },
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Exportar CSV
    fieldnames = (
        ["round"]
        + [f"clean_{m}" for m in METRICS]
        + [f"poison_{m}" for m in METRICS]
        + [f"delta_{m}" for m in METRICS]
    )
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            rec = {"round": row["round"]}
            for m in METRICS:
                rec[f"clean_{m}"] = row["clean"].get(m, "")
                rec[f"poison_{m}"] = row["poison"].get(m, "")
                rec[f"delta_{m}"] = row["delta"].get(m, "")
            w.writerow(rec)

    print(f"[OK] JSON salvo em: {args.out_json}")
    print(f"[OK] CSV  salvo em: {args.out_csv}")

if __name__ == "__main__":
    main()
