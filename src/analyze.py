#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze — Simulação FL (Flower 1.20) com Ray e comparação Clean vs Poisoned (teste sempre limpo)
+ Métricas por cliente (teste local por cliente)
+ Particionamento heterogêneo via Dirichlet (não-i.i.d.)
+ poison_rate registrado em:
  - client.evaluate (via on_evaluate_config_fn)
  - evaluate global do servidor (log + JSONs globais)
+ CSV de auditoria automático: runs/<run-id>/audit_clients.csv

Autor: Maxwel Martins da Silva
"""
import argparse
import json
import logging
import datetime
#import os
# --- Anti-Tkinter (Ray/Windows) ---
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # força backend sem GUI
import matplotlib
matplotlib.use("Agg")
# -----------------------------------

import time
from typing import Dict, List, Tuple, Optional, Sequence, Set

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from dataset import load_dataset
from model import create_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("analyze")

# run_dir é definido em main() e usado por funções auxiliares (ex.: plot_metrics)
run_dir: Optional[str] = None

# ---------------------------------------------------------------------------
# Métricas e utilidades
# ---------------------------------------------------------------------------
def compute_metrics(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    return acc, prec, rec, f1


def plot_metrics(history_clean: Dict[str, List[float]], history_poison: Dict[str, List[float]]):
    assert run_dir is not None, "run_dir não inicializado"
    os.makedirs(os.path.join(run_dir, 'docs'), exist_ok=True)
    metrics = ["accuracy", "precision", "recall", "f1"]
    rounds = history_clean["round"]
    for metric in metrics:
        clean = history_clean[metric]
        poison = history_poison[metric]
        delta = [c - p for c, p in zip(clean, poison)]

        plt.figure()
        plt.plot(rounds, clean, label="Clean", marker="o")
        plt.plot(rounds, poison, label="Poisoned", marker="x")
        plt.plot(rounds, delta, label=f"Δ {metric.capitalize()} (Clean-Poisoned)", linestyle="--")

        all_vals = clean + poison + delta
        ymin, ymax = min(all_vals), max(all_vals)
        pad = max(0.02, (ymax - ymin) * 0.15)
        plt.ylim(ymin - pad, ymax + pad)

        try:
            xf = rounds[-1]
            plt.scatter([xf], [clean[-1]])
            plt.scatter([xf], [poison[-1]])
            plt.text(xf + 0.15, clean[-1], f"{clean[-1]:.3f}", fontsize=9)
            plt.text(xf + 0.15, poison[-1], f"{poison[-1]:.3f}", fontsize=9)
        except Exception:
            pass

        plt.title(f"Comparação de {metric.capitalize()} (Clean vs Poisoned)")
        plt.xlabel("Round")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        fname = f"comparison_{metric}.png"
        plt.savefig(os.path.join(run_dir, 'docs', fname), dpi=160)
        plt.close()

        plt.figure()
        plt.plot(rounds, delta, label=f"Δ {metric.capitalize()}", marker="s")
        ymin, ymax = min(delta), max(delta)
        pad = max(0.01, (ymax - ymin) * 0.15)
        plt.ylim(ymin - pad, ymax + pad)
        plt.title(f"Degradação ({metric.capitalize()}) - Δ Clean vs Poisoned")
        plt.xlabel("Round")
        plt.ylabel(f"Δ {metric.capitalize()}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        fname_delta = f"comparison_delta_{metric}.png"
        plt.savefig(os.path.join(run_dir, 'docs', fname_delta), dpi=160)
        plt.close()


def save_json_per_round(output_json: str, csv_path: str, setup: dict, history: Dict[str, List[float]]):
    rounds = history.get("round", [])
    by_round = []
    for i in range(len(rounds)):
        item = {
            "round": int(history["round"][i]),
            "accuracy": float(history["accuracy"][i]),
            "precision": float(history["precision"][i]),
            "recall": float(history["recall"][i]),
            "f1": float(history["f1"][i]),
        }
        if "poison_rate" in history and len(history["poison_rate"]) > i:
            item["poison_rate"] = float(history["poison_rate"][i])
        by_round.append(item)
    final = by_round[-1] if by_round else {}

    payload = {
        "dataset": csv_path,
        "setup": setup,
        "by_round": by_round,
        "final": final,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Helpers de modelo (sklearn LogisticRegression)
# ---------------------------------------------------------------------------
def _ensure_model_initialized(model, X_boot, y_boot):
    try:
        _ = model.coef_
        _ = model.intercept_
        _ = model.n_features_in_
        _ = model.classes_
    except Exception:
        n = min(len(X_boot), max(2, len(np.unique(y_boot))))
        model.fit(X_boot[:n], y_boot[:n])


def get_model_params(model) -> List[np.ndarray]:
    return [model.coef_.copy(), model.intercept_.copy()]


def set_model_params(model, params: List[np.ndarray], X_boot, y_boot):
    _ensure_model_initialized(model, X_boot, y_boot)
    coef, intercept = params
    model.coef_ = np.array(coef, copy=True)
    model.intercept_ = np.array(intercept, copy=True)


# ---------------------------------------------------------------------------
# Poison in-memory (para clientes)
# ---------------------------------------------------------------------------
def poison_labels_in_memory(y: np.ndarray, poison_rate: float, rng: np.random.Generator) -> np.ndarray:
    if poison_rate <= 0.0:
        return y
    uniq_vals, y_idx = np.unique(y, return_inverse=True)
    K = len(uniq_vals)
    if K < 2:
        return y
    N = y_idx.shape[0]
    m = max(1, int(poison_rate * N))
    sel = rng.choice(N, size=m, replace=False)
    offsets = np.ones(m, dtype=np.int64) if K == 2 else rng.integers(low=1, high=K, size=m, endpoint=False)
    y_poison_idx = y_idx.copy()
    y_poison_idx[sel] = (y_idx[sel] + offsets) % K
    return uniq_vals[y_poison_idx]


# ---------------------------------------------------------------------------
# Schedules de poison por round
# ---------------------------------------------------------------------------
def build_poison_schedule(num_rounds: int,
                          kind: str = "constant",
                          start: float = 0.0,
                          end: float = 0.3,
                          step_rounds: int = 5,
                          values_list: Optional[Sequence[float]] = None) -> List[float]:
    kind = (kind or "constant").lower()
    if kind == "constant":
        return [end] * num_rounds
    if kind == "linear":
        if num_rounds == 1:
            return [end]
        return [start + (end - start) * (r / (num_rounds - 1)) for r in range(num_rounds)]
    if kind == "step":
        vals, cur = [], start
        for r in range(num_rounds):
            vals.append(cur)
            if (r + 1) % max(1, step_rounds) == 0:
                cur = end
        return vals
    if kind == "list":
        if not values_list:
            raise ValueError("--poison-list precisa de valores se kind=='list'")
        if len(values_list) < num_rounds:
            tail = [values_list[-1]] * (num_rounds - len(values_list))
            return list(values_list) + tail
        return list(values_list[:num_rounds])
    raise ValueError(f"poison-schedule desconhecido: {kind}")


# ---------------------------------------------------------------------------
# Particionamento não-i.i.d. via Dirichlet
# ---------------------------------------------------------------------------
def partition_dirichlet(y: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    """
    Gera índices por cliente de forma não-i.i.d. usando distribuição Dirichlet por classe.
    alpha baixo -> shards mais especializados (mais heterogêneo).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    client_indices = [[] for _ in range(num_clients)]

    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha=np.full(num_clients, alpha, dtype=float))
        counts = (proportions * len(idx_c)).astype(int)
        while counts.sum() < len(idx_c):
            counts[rng.integers(0, num_clients)] += 1
        while counts.sum() > len(idx_c):
            k = rng.integers(0, num_clients)
            if counts[k] > 0:
                counts[k] -= 1
        start = 0
        for client_id, cnt in enumerate(counts):
            if cnt > 0:
                client_indices[client_id].extend(idx_c[start:start+cnt].tolist())
                start += cnt

    out = []
    for lst in client_indices:
        rng.shuffle(lst)
        out.append(np.array(lst, dtype=int))
    return out


# ---------------------------------------------------------------------------
# SIMULAÇÃO com Ray — teste global limpo + métricas por cliente (teste local)
# ---------------------------------------------------------------------------
def run_federated_simulation(
    csv_path: str,
    output_json: str,
    label: str,
    num_rounds: int,
    num_clients: int,
    test_size: float,
    target_col: str,
    fraction_fit: float,
    poisoned_client_ids: Optional[Set[int]] = None,
    schedule: Optional[List[float]] = None,
    seed: int = 42,
    client_test_size: float = 0.0,
    data_partition: str = "split",
    dirichlet_alpha: float = 0.5,
) -> Tuple[Dict[str, List[float]], dict]:
    assert run_dir is not None, "run_dir não inicializado"
    log.info(f"[SIM] Carregando dados (base CLEAN p/ teste): {csv_path}")
    # Sempre usa teste limpo retirado do CSV base (não envenenado)
    X_train_full, X_test, y_train_full, y_test = load_dataset(csv_path, target_col=target_col, test_size=test_size)

    # classes globais (garante shape consistente de coef_)
    global_classes = np.unique(y_train_full)
    class_anchor_idx = []
    y_train_arr = np.array(y_train_full)
    for c in global_classes:
        idx = np.where(y_train_arr == c)[0]
        class_anchor_idx.append(idx[0])
    class_anchor_idx = np.array(class_anchor_idx, dtype=int)

    # particionamento entre clientes
    if data_partition == "dirichlet":
        shards = partition_dirichlet(y_train_arr, num_clients=num_clients, alpha=dirichlet_alpha, seed=seed)
        log.info(f"[PARTITION] Dirichlet alpha={dirichlet_alpha} (não-i.i.d.)")
    else:
        indices = np.arange(len(X_train_full))
        shards = np.array_split(indices, num_clients)
        log.info("[PARTITION] Split uniforme (quase i.i.d.)")

    # bootstrap p/ inicializar modelo
    X_boot = np.vstack([X_train_full[class_anchor_idx], X_train_full[:max(2, len(global_classes))]])
    y_boot = np.concatenate([y_train_arr[class_anchor_idx], y_train_arr[:max(2, len(global_classes))]])

    history = {"round": [], "accuracy": [], "precision": [], "recall": [], "f1": [], "poison_rate": []}

    if poisoned_client_ids is None:
        poisoned_client_ids = set()
    schedule = schedule or [0.0] * num_rounds

    # pasta para métricas por cliente
    os.makedirs(os.path.join(run_dir, 'client_metrics'), exist_ok=True)

    # client_fn
    def client_fn(cid: str):
        import flwr as fl
        cid_int = int(cid)
        client_idx = shards[cid_int]

        # Dados do cliente: dividimos o shard em treino local e teste local (heterogeneidade)
        X_client = X_train_full[client_idx]
        y_client = y_train_arr[client_idx]

        if client_test_size and client_test_size > 0.0 and len(X_client) > 1:
            try:
                strat = y_client if len(np.unique(y_client)) > 1 else None
                X_tr_local, X_te_local, y_tr_local, y_te_local = train_test_split(
                    X_client, y_client, test_size=client_test_size, random_state=seed + cid_int, stratify=strat)
            except Exception:
                n = len(X_client)
                cut = max(1, int(round((1.0 - client_test_size) * n)))
                X_tr_local, y_tr_local = X_client[:cut], y_client[:cut]
                X_te_local, y_te_local = X_client[cut:], y_client[cut:]
        else:
            X_tr_local, y_tr_local = X_client, y_client
            X_te_local, y_te_local = np.empty((0,) + X_client.shape[1:]), np.array([])

        # ancora de classes p/ inicialização robusta
        X_tr_local = np.vstack([X_tr_local, X_train_full[class_anchor_idx]])
        y_tr_local = np.concatenate([y_tr_local, y_train_arr[class_anchor_idx]])

        model = create_model()
        poisoned = cid_int in poisoned_client_ids
        rng_local = np.random.default_rng(seed + cid_int)

        client_file = os.path.join(run_dir, 'client_metrics', f"client_{cid_int}.json")
        if not os.path.exists(client_file):
            with open(client_file, "w", encoding="utf-8") as cf:
                json.dump({"cid": str(cid_int), "metrics": []}, cf)

        class Client(fl.client.NumPyClient):
            def get_parameters(self, config):
                _ensure_model_initialized(model, X_boot, y_boot)
                return get_model_params(model)

            def fit(self, parameters, config):
                set_model_params(model, parameters, X_boot, y_boot)
                prate = float(config.get("poison_rate", 0.0))
                # aplica envenenamento apenas no y_tr_local (in-memory)
                if poisoned and prate > 0.0:
                    y_train_used = poison_labels_in_memory(y_tr_local, prate, rng_local)
                else:
                    y_train_used = y_tr_local
                model.fit(X_tr_local, y_train_used)
                return get_model_params(model), len(X_tr_local), {}

            def evaluate(self, parameters, config):
                set_model_params(model, parameters, X_boot, y_boot)
                if X_te_local.size == 0:
                    return float(1.0), 0, {}
                acc, prec, rec, f1 = compute_metrics(model, X_te_local, y_te_local)
                # persiste métricas locais
                try:
                    with open(client_file, "r", encoding="utf-8") as cf:
                        data = json.load(cf)
                    data["metrics"].append({
                        "round": int(config.get("server_round", -1)),
                        "accuracy": float(acc),
                        "precision": float(prec),
                        "recall": float(rec),
                        "f1": float(f1),
                        "poisoned": bool(poisoned),
                        "poison_rate": float(config.get("poison_rate", 0.0)),
                        "n_train_local": int(len(X_tr_local)),
                        "n_test_local": int(len(X_te_local)),
                    })
                    with open(client_file, "w", encoding="utf-8") as cf:
                        json.dump(data, cf, indent=2)
                except Exception as e:
                    log.warning(f"[CLIENT] falha ao salvar métricas do client {cid_int}: {e}")
                return float(1.0 - acc), len(X_te_local), {
                    "accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1)
                }

        return Client()

    # Strategy
    import flwr as fl

    def get_evaluate_fn():
        def evaluate(server_round: int, parameters: List[np.ndarray], config):
            model = create_model()
            set_model_params(model, parameters, X_boot, y_boot)
            acc, prec, rec, f1 = compute_metrics(model, X_test, y_test)
            # poison_rate do round (servidor): derivado do schedule
            pr = float(schedule[server_round - 1]) if 1 <= server_round <= len(schedule) else 0.0
            history["round"].append(server_round)
            history["accuracy"].append(acc)
            history["precision"].append(prec)
            history["recall"].append(rec)
            history["f1"].append(f1)
            history["poison_rate"].append(pr)
            log.info(f"[EVAL][round={server_round}] acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} poison_rate={pr:.3f}")
            return float(1.0 - acc), {"accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1), "poison_rate": pr}
        return evaluate

    frac_fit = float(np.clip(fraction_fit, 0.0, 1.0))

    def on_fit_config_fn(server_round: int):
        return {
            "server_round": server_round,
            "poison_rate": float(schedule[server_round - 1]) if 1 <= server_round <= len(schedule) else 0.0,
        }

    def on_evaluate_config_fn(server_round: int):
        # envia round e poison_rate para client.evaluate (auditoria)
        return {
            "server_round": server_round,
            "poison_rate": float(schedule[server_round - 1]) if 1 <= server_round <= len(schedule) else 0.0,
        }

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=frac_fit,
        fraction_evaluate=1.0,
        min_fit_clients=max(1, int(np.ceil(frac_fit * num_clients))),
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_fn=get_evaluate_fn(),
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_evaluate_config_fn,
    )

    # Ray init
    try:
        import ray
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR")
        client_resources = {"num_cpus": 1}
    except Exception as e:
        log.warning(f"[SIM] Ray não pôde inicializar ({e}). Continuando sem especificar recursos.")
        client_resources = None

    from flwr.simulation import start_simulation

    log.info(f"[SIM] Iniciando simulação: clients={num_clients}, rounds={num_rounds}, "
             f"frac_fit={frac_fit}, partition={data_partition}, alpha={dirichlet_alpha}")
    start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources=client_resources,
    )

    setup = {
        "mode": "simulation",
        "clients": num_clients,
        "rounds": num_rounds,
        "target_col": target_col,
        "fraction_fit": frac_fit,
        "poisoned_clients": sorted(list(int(i) for i in poisoned_client_ids)),
        "poison_schedule": [float(x) for x in schedule],
        "client_test_size": float(client_test_size),
        "data_partition": data_partition,
        "dirichlet_alpha": float(dirichlet_alpha),
    }
    save_json_per_round(output_json, csv_path, setup, history)

    # agrega métricas por cliente
    clients_agg = {}
    for fname in sorted(os.listdir(os.path.join(run_dir, 'client_metrics'))):
        if fname.startswith("client_") and fname.endswith(".json"):
            with open(os.path.join(run_dir, 'client_metrics', fname), "r", encoding="utf-8") as f:
                data = json.load(f)
            clients_agg[data["cid"]] = data["metrics"]
    with open(os.path.join(run_dir, "results_clients.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": csv_path, "clients": clients_agg, "setup": setup}, f, indent=2, ensure_ascii=False)
    log.info("results_clients.json salvo (métricas por cliente)")

    # CSV de auditoria consolidado
    try:
        rows = []
        for cid, metrics in clients_agg.items():
            for m in metrics:
                rows.append({
                    "client": cid,
                    "round": m.get("round"),
                    "poisoned": m.get("poisoned"),
                    "poison_rate": m.get("poison_rate"),
                    "accuracy": m.get("accuracy"),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "f1": m.get("f1"),
                    "n_train_local": m.get("n_train_local"),
                    "n_test_local": m.get("n_test_local"),
                })
        if rows:
            import csv
            with open(os.path.join(run_dir, 'audit_clients.csv'), "w", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=["client","round","poisoned","poison_rate","accuracy","precision","recall","f1","n_train_local","n_test_local"])
                writer.writeheader()
                writer.writerows(rows)
            log.info(os.path.join(run_dir, 'audit_clients.csv') + " salvo (auditoria consolidada cliente × round)")
        else:
            log.info("Sem métricas por cliente para salvar em " + os.path.join(run_dir, 'audit_clients.csv'))
    except Exception as e:
        log.warning(f"Falha ao gerar {os.path.join(run_dir, 'audit_clients.csv')}: {e}")

    final = {
        "dataset": csv_path,
        "final_accuracy": float(history["accuracy"][-1]) if history["accuracy"] else None,
        "final_precision": float(history["precision"][-1]) if history["precision"] else None,
        "final_recall": float(history["recall"][-1]) if history["recall"] else None,
        "final_f1": float(history["f1"][-1]) if history["f1"] else None,
    }
    log.info(f"[SIM] Final ({label}): {final}")
    return history, final


# ---------------------------------------------------------------------------
# CENTRALIZADO — com schedule opcional (debug/Windows)
# ---------------------------------------------------------------------------
def run_centralized(
    csv_path: str,
    output_json: str,
    label: str,
    rounds: int,
    test_size: float,
    target_col: str,
    schedule: Optional[List[float]] = None,
    seed: int = 42,
) -> Tuple[Dict[str, List[float]], dict]:
    log.warning(f"[CENTRALIZADO] Executando modo simples para {label}")
    X_train, X_test, y_train, y_test = load_dataset(csv_path, target_col=target_col, test_size=test_size)

    schedule = schedule or [0.0] * rounds
    rng = np.random.default_rng(seed)

    history = {"round": [], "accuracy": [], "precision": [], "recall": [], "f1": []}
    model = create_model()

    y_train_base = np.array(y_train)
    for r in range(1, rounds + 1):
        pr = float(schedule[r - 1])
        if pr > 0.0:
            y_tr = poison_labels_in_memory(y_train_base, pr, rng)
        else:
            y_tr = y_train_base
        model.fit(X_train, y_tr)
        acc, prec, rec, f1 = compute_metrics(model, X_test, y_test)
        history["round"].append(r)
        history["accuracy"].append(acc)
        history["precision"].append(prec)
        history["recall"].append(rec)
        history["f1"].append(f1)
        log.info(f"[CENTRALIZADO] Round {r}: acc={acc:.4f} | prec={prec:.4f} | rec={rec:.4f} | f1={f1:.4f} | poison={pr:.2f}")

    setup = {
        "mode": "centralized",
        "clients": 1,
        "rounds": rounds,
        "target_col": target_col,
        "poison_schedule": [float(x) for x in schedule],
    }
    save_json_per_round(output_json, csv_path, setup, history)

    final = {
        "dataset": csv_path,
        "final_accuracy": float(history["accuracy"][-1]),
        "final_precision": float(history["precision"][-1]),
        "final_recall": float(history["recall"][-1]),
        "final_f1": float(history["f1"][-1]),
    }
    return history, final


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Flower 1.20 + Ray — análise Clean vs Poisoned (teste limpo) — v3 (heterogêneo)")
    p.add_argument("--csv", type=str, default="data/ERENO-2.0-100K.csv", help="Caminho do CSV base (clean)")
    p.add_argument("--target-col", type=str, default="class", help="Nome da coluna de rótulo/label")
    p.add_argument("--clients", type=int, default=4, help="Número de clientes na simulação")
    p.add_argument("--rounds", type=int, default=5, help="Número de rounds")
    p.add_argument("--test-size", type=float, default=0.2, help="Proporção para teste (0..1)")
    p.add_argument("--fraction-fit", type=float, default=1.0, help="Fração de clientes selecionados por round (0..1)")

    # Poison (quem e quanto)
    p.add_argument("--poisoned-client-frac", type=float, default=0.5, help="Fração de clientes envenenados [0..1]")
    p.add_argument("--poisoned-clients", type=str, default=None, help="Lista explícita de ids de clientes envenenados (ex: '0,2,5')")

    # Schedule de poison por round
    p.add_argument("--poison-schedule", type=str, default="constant", choices=["constant", "linear", "step", "list"], help="Tipo de schedule de poison por round")
    p.add_argument("--poison-start", type=float, default=0.10, help="Início (para linear/step)")
    p.add_argument("--poison-end", type=float, default=0.30, help="Fim ou valor constante")
    p.add_argument("--poison-step-rounds", type=int, default=5, help="Tamanho do degrau para 'step'")
    p.add_argument("--poison-list", type=str, default=None, help="Lista de taxas por round (ex: '0,0.1,0.3,0.6')")

    # Execução / heterogeneidade
    p.add_argument("--client-test-size", type=float, default=0.0, help="Fraçao do shard do cliente para teste local (0.0 = nenhum). Ex: 0.2")
    p.add_argument("--data-partition", type=str, default="split", choices=["split", "dirichlet"], help="Particionamento dos dados entre clientes")
    p.add_argument("--dirichlet-alpha", type=float, default=0.5, help="Parâmetro alpha da Dirichlet (menor = mais heterogêneo)")

    # Outros
    p.add_argument("--force-central", action="store_true", help="Força modo centralizado (sem Ray)")
    p.add_argument("--regen-poison", action="store_true", help="(Opcional) Gera CSV envenenado standalone para uso externo")
    p.add_argument("--seed", type=int, default=42, help="Semente RNG para reprodutibilidade")
    p.add_argument("--run-id", type=str, default=None, help="Identificador da execução; se omitido, usa timestamp")
    return p.parse_args()


def parse_id_list(s: Optional[str], num_clients: int) -> Set[int]:
    if not s:
        return set()
    out = set()
    for tok in s.split(','):
        tok = tok.strip()
        if not tok:
            continue
        i = int(tok)
        if 0 <= i < num_clients:
            out.add(i)
    return out


def main():
    global run_dir
    args = parse_args()
    start = time.time()
    log.info("=== Início da Análise Federada — v3 (heterogêneo/cliente-métricas) ===")

    # === Run directory isolation ===
    run_id = args.run_id or datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir = os.path.join('runs', run_id)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'docs'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'client_metrics'), exist_ok=True)
    log.info(f'Run outputs will be saved under: {run_dir}')
    log.info(f"Parâmetros: {vars(args)}")

    base_csv = args.csv
    target_col = args.target_col

    # (Opcional) gerar CSV envenenado standalone, se o usuário quiser manter arquivo no disco
    if args.regen_poison:
        try:
            from poison import poison_labels
            root, ext = os.path.splitext(base_csv)
            poison_csv = root + "-poisoned" + ext
            log.info(f"[POISON] Gerando dataset envenenado para uso externo em '{poison_csv}' (rate={args.poison_end:.2f})")
            poison_labels(csv_path=base_csv, output_path=poison_csv, target_label=target_col,
                          poison_rate=args.poison_end, random_state=args.seed, save_poisoned_indices=True)
        except Exception as e:
            log.warning(f"[POISON] Falhou ao gerar CSV envenenado standalone: {e}")

    # Define schedule por round
    values_list = [float(x) for x in args.poison_list.split(',')] if args.poison_list else None
    schedule = build_poison_schedule(
        num_rounds=args.rounds, kind=args.poison_schedule, start=args.poison_start,
        end=args.poison_end, step_rounds=args.poison_step_rounds, values_list=values_list)

    # Define quais clientes são envenenados
    poisoned_ids = parse_id_list(args.poisoned_clients, args.clients)
    if not poisoned_ids:
        m = max(1, int(round(args.poisoned_client_frac * args.clients)))
        poisoned_ids = set(range(m))  # primeiros m ids por simplicidade
    log.info(f"[POISON] Clientes envenenados: {sorted(list(poisoned_ids))}")
    log.info(f"[POISON] Schedule por round: {schedule}")

    # Decide modo com Ray
    use_central = args.force_central
    if not use_central:
        try:
            import flwr  # noqa: F401
            from flwr.simulation import start_simulation  # noqa: F401
            import ray  # noqa: F401
            log.info("[CHECK] flwr e ray encontrados — usando modo SIMULAÇÃO")
        except Exception as e:
            log.warning(f"[CHECK] Simulação indisponível ({e}). Usando fallback CENTRALIZADO.")
            use_central = True

    # 1) Run CLEAN baseline (sem poison):
    if not use_central:
        hist_clean, res_clean = run_federated_simulation(
            base_csv, os.path.join(run_dir, "results_clean.json"), "Clean",
            num_rounds=args.rounds, num_clients=args.clients,
            test_size=args.test_size, target_col=target_col,
            fraction_fit=args.fraction_fit,
            poisoned_client_ids=set(),  # nenhum
            schedule=[0.0] * args.rounds,
            seed=args.seed,
            client_test_size=args.client_test_size,
            data_partition=args.data_partition,
            dirichlet_alpha=args.dirichlet_alpha,
        )
        # 2) Run POISON (misto) — teste continua limpo
        hist_po, res_po = run_federated_simulation(
            base_csv, os.path.join(run_dir, "results_poison.json"), "Poisoned",
            num_rounds=args.rounds, num_clients=args.clients,
            test_size=args.test_size, target_col=target_col,
            fraction_fit=args.fraction_fit,
            poisoned_client_ids=poisoned_ids,
            schedule=schedule,
            seed=args.seed,
            client_test_size=args.client_test_size,
            data_partition=args.data_partition,
            dirichlet_alpha=args.dirichlet_alpha,
        )
    else:
        hist_clean, res_clean = run_centralized(
            base_csv, os.path.join(run_dir, "results_clean.json"), "Clean",
            rounds=args.rounds, test_size=args.test_size, target_col=target_col,
            schedule=[0.0] * args.rounds,
            seed=args.seed,
        )
        hist_po, res_po = run_centralized(
            base_csv, os.path.join(run_dir, "results_poison.json"), "Poisoned",
            rounds=args.rounds, test_size=args.test_size, target_col=target_col,
            schedule=schedule,
            seed=args.seed,
        )

    # Plota comparações (globais)
    plot_metrics(hist_clean, hist_po)

    # Log de comparação
    log.info("\n=== Comparação Final ===")
    log.info(f"Acurácia (Clean):   {res_clean.get('final_accuracy')}")
    log.info(f"Acurácia (Poison):  {res_po.get('final_accuracy')}")
    try:
        log.info(f"Δacc (Clean-Pois):  {res_clean['final_accuracy'] - res_po['final_accuracy']:.4f}")
    except Exception:
        pass

    log.info(f"Concluído em {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
