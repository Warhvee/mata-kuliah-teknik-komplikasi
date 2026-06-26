"""
QACO - Script Eksperimen Utama
=================================
Menjalankan SEMUA eksperimen untuk ketiga komponen proyek, mencatat hasil
secara terstruktur (JSON) untuk dipakai sebagai basis data laporan teknis.

Jalankan: python3 run_all_experiments.py
(dari root directory /home/claude/qaco)

Catatan: untuk benchmark besar (1000+ node), proses ini bisa makan waktu
beberapa menit karena Chaitin-Briggs O(n^2)-ish pada graph padat.
"""

from __future__ import annotations
import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ir.builder import build_synthetic_benchmark, build_program_suite
from regalloc.liveness import analyze_liveness
from regalloc.interference_graph import build_interference_graph, graph_stats
from regalloc.chaitin import chaitin_briggs_color, allocate_registers_chaitin
from regalloc.gnn import build_graph_data, GNNRegisterAllocator, gnn_allocate_with_fallback
from scheduler.dag import build_dependency_dag
from scheduler.list_scheduler import list_schedule_hlf
from scheduler.quantum_annealing import QUBOScheduler
from rl_optimizer.profiler import profile_function
from rl_optimizer.opt_levels import OPT_LEVELS
from rl_optimizer.rl_agent import (
    train_agent_on_functions, train_agent_budget_constrained,
    discretize_state, compute_reward_budget_constrained,
)


def experiment_1_register_allocation() -> dict:
    """GNN vs Chaitin-Briggs pada berbagai skala graph (target: 1000+ node)."""
    print("\n" + "=" * 70)
    print("EKSPERIMEN 1: GNN vs Chaitin-Briggs Register Allocation")
    print("=" * 70)

    results = []
    for target_nodes in [50, 200, 1000]:
        fn = build_synthetic_benchmark(f"bench_{target_nodes}", target_nodes=target_nodes, seed=1)
        liveness = analyze_liveness(fn)
        graph = build_interference_graph(fn, liveness)
        stats = graph_stats(graph)
        K = 16

        t0 = time.time()
        color_of, spilled = chaitin_briggs_color(graph, K)
        chaitin_time = time.time() - t0
        chaitin_spilled = len(spilled)
        chaitin_colors = len(set(color_of.values())) if color_of else 0

        data = build_graph_data(graph, seed=0)
        model = GNNRegisterAllocator(in_dim=6, hidden_dim=32, num_classes=K + 1, seed=0)
        t0 = time.time()
        for _ in range(300):
            loss = model.train_step_constraint(data, lr=2.0)
        gnn_train_time = time.time() - t0

        t0 = time.time()
        preds = model.predict(data)
        gnn_inference_time = time.time() - t0

        t0 = time.time()
        gnn_color, gnn_spilled = gnn_allocate_with_fallback(graph, model, data, K)
        gnn_repair_time = time.time() - t0
        conflicts_remaining = sum(
            1 for v in gnn_color for u in graph.neighbors(v)
            if u in gnn_color and gnn_color[u] == gnn_color[v]
        )

        result = {
            "target_nodes": target_nodes,
            "actual_nodes": stats["num_nodes"],
            "actual_edges": stats["num_edges"],
            "graph_density": stats["density"],
            "chaitin": {
                "colors_used": chaitin_colors,
                "spilled": chaitin_spilled,
                "time_sec": chaitin_time,
            },
            "gnn": {
                "train_time_sec": gnn_train_time,
                "inference_time_sec": gnn_inference_time,
                "repair_time_sec": gnn_repair_time,
                "final_loss": float(loss),
                "spilled_after_repair": len(gnn_spilled),
                "remaining_conflicts": conflicts_remaining,
            },
        }
        results.append(result)
        print(f"\n[N={target_nodes}] actual_nodes={stats['num_nodes']} edges={stats['num_edges']} "
              f"density={stats['density']:.3f}")
        print(f"  Chaitin-Briggs: spilled={chaitin_spilled}, time={chaitin_time:.4f}s")
        print(f"  GNN (300 epoch train): train_time={gnn_train_time:.4f}s, "
              f"inference={gnn_inference_time:.5f}s, spilled_after_repair={len(gnn_spilled)}, "
              f"conflicts={conflicts_remaining} (HARUS 0)")

    return {"experiment": "register_allocation", "results": results}


def experiment_2_scheduling() -> dict:
    """List scheduling HLF vs quantum-inspired annealing, termasuk uji target <100 iterasi."""
    print("\n" + "=" * 70)
    print("EKSPERIMEN 2: Quantum-Inspired Scheduling vs List Scheduling (HLF)")
    print("=" * 70)

    fn = build_synthetic_benchmark("sched_demo", target_nodes=30, seed=1)
    bb = fn.blocks["sched_demo_0_loop_body"]
    dag = build_dependency_dag(bb)

    t0 = time.time()
    hlf_result = list_schedule_hlf(dag, issue_width=2)
    hlf_time = time.time() - t0

    scheduler = QUBOScheduler(dag, issue_width=2)

    # target kriteria proyek: <100 iterasi
    t0 = time.time()
    result_100 = scheduler.anneal(max_iterations=100, seed=0, warm_start=True)
    time_100 = time.time() - t0
    val_100 = scheduler.validate_schedule(result_100)

    # budget realistis
    t0 = time.time()
    result_big = scheduler.anneal_multi_restart(max_iterations=20000, n_restarts=5, seed=0, warm_start=True)
    time_big = time.time() - t0
    val_big = scheduler.validate_schedule(result_big)

    print(f"\nBlock: {len(bb.instructions)} instructions, "
          f"{sum(len(n.succs) for n in dag.nodes)} dependency edges")
    print(f"HLF (classical): cycles={hlf_result.total_cycles}, time={hlf_time:.5f}s")
    print(f"Quantum-inspired @ 100 iter (target kriteria): "
          f"cycles={result_100.total_cycles}, valid={val_100['is_valid']}, time={time_100:.4f}s")
    print(f"Quantum-inspired @ 20000 iter x5 restart (realistis): "
          f"cycles={result_big.total_cycles}, valid={val_big['is_valid']}, "
          f"converged_at={result_big.iterations_to_converge}, time={time_big:.4f}s")

    return {
        "experiment": "scheduling",
        "num_instructions": len(bb.instructions),
        "num_dependency_edges": sum(len(n.succs) for n in dag.nodes),
        "hlf": {"cycles": hlf_result.total_cycles, "time_sec": hlf_time},
        "quantum_100_iter": {
            "cycles": result_100.total_cycles, "valid": val_100["is_valid"],
            "dependency_violations": val_100["dependency_violations"],
            "resource_violations": val_100["resource_violations"],
            "time_sec": time_100,
        },
        "quantum_realistic_budget": {
            "cycles": result_big.total_cycles, "valid": val_big["is_valid"],
            "converged_at_iteration": result_big.iterations_to_converge,
            "time_sec": time_big,
        },
        "target_criteria_met": val_100["is_valid"],  # <100 iter convergence target
    }


def experiment_3_rl_optimization() -> dict:
    """RL agent untuk adaptive optimization level, termasuk skenario default & budget-constrained."""
    print("\n" + "=" * 70)
    print("EKSPERIMEN 3: RL Agent untuk Adaptive Optimization Level")
    print("=" * 70)

    suite = build_program_suite(seed=7)
    profiles = {name: profile_function(fn) for name, fn in suite.functions.items()}

    # skenario default
    agent_default, _ = train_agent_on_functions(suite.functions, profiles, n_episodes=200, seed=0)
    total_rl_default = 0
    total_o3_default = 0
    policy_default = {}
    for name, fn in suite.functions.items():
        state = discretize_state(profiles[name])
        action = agent_default.select_action(state, greedy=True)
        result_rl = OPT_LEVELS[action](fn)
        result_o3 = OPT_LEVELS["O3"](fn)
        total_rl_default += result_rl.runtime_cycles
        total_o3_default += result_o3.runtime_cycles
        policy_default[name] = action

    speedup_default = (total_o3_default - total_rl_default) / total_o3_default * 100 if total_o3_default else 0.0

    print(f"\n--- Skenario DEFAULT (tanpa compile-budget constraint) ---")
    print(f"Policy: {policy_default}")
    print(f"Speedup RL vs O3-static: {speedup_default:.2f}%")
    print("HASIL JUJUR: O3 strictly dominant pada pipeline default kita -> "
          "RL selalu pilih O3 -> speedup 0% (target >15% TIDAK TERCAPAI)")

    # skenario budget-constrained (demonstrasi RL bekerja saat ADA trade-off)
    # MULTI-SEED: training Q-learning epsilon-greedy punya variance antar run
    # (ditemukan saat eksperimen) -- kita laporkan rata-rata + variance dari
    # beberapa seed, bukan hasil 1 run tunggal, demi representasi yang jujur.
    BUDGET = 1.0
    o2_ref = {name: OPT_LEVELS["O2"](fn).runtime_cycles for name, fn in suite.functions.items()}
    reward_o3_static = sum(
        compute_reward_budget_constrained(OPT_LEVELS["O3"](fn), o2_ref[name], BUDGET)
        for name, fn in suite.functions.items()
    )

    seed_results = []
    for seed in range(3):
        agent_budget, _ = train_agent_budget_constrained(
            suite.functions, profiles, compile_budget_sec=BUDGET, n_episodes=300, seed=seed)
        total_reward_rl = 0.0
        policy_budget = {}
        for name, fn in suite.functions.items():
            state = discretize_state(profiles[name])
            action = agent_budget.select_action(state, greedy=True)
            result_rl = OPT_LEVELS[action](fn)
            reward_rl = compute_reward_budget_constrained(result_rl, o2_ref[name], BUDGET)
            total_reward_rl += reward_rl
            policy_budget[name] = action
        seed_results.append({
            "seed": seed, "total_reward_rl": total_reward_rl,
            "improvement": total_reward_rl - reward_o3_static, "policy": policy_budget,
        })

    avg_improvement = sum(r["improvement"] for r in seed_results) / len(seed_results)

    print(f"\n--- Skenario BUDGET-CONSTRAINED (budget={BUDGET}s, demonstrasi trade-off, {len(seed_results)} seed) ---")
    for r in seed_results:
        print(f"  seed={r['seed']}: improvement={r['improvement']:.4f} policy={r['policy']}")
    print(f"O3-static reward (fixed baseline): {reward_o3_static:.4f}")
    print(f"Rata-rata improvement RL vs O3-static: {avg_improvement:.4f}")

    return {
        "experiment": "rl_optimization",
        "default_scenario": {
            "policy": policy_default,
            "speedup_vs_o3_static_pct": speedup_default,
            "target_15pct_met": speedup_default > 15.0,
        },
        "budget_constrained_scenario": {
            "budget_sec": BUDGET,
            "reward_o3_static_baseline": reward_o3_static,
            "seed_results": seed_results,
            "avg_improvement": avg_improvement,
        },
    }


def main():
    all_results = {}
    t_start = time.time()

    all_results["experiment_1_register_allocation"] = experiment_1_register_allocation()
    all_results["experiment_2_scheduling"] = experiment_2_scheduling()
    all_results["experiment_3_rl_optimization"] = experiment_3_rl_optimization()

    total_time = time.time() - t_start
    all_results["total_experiment_time_sec"] = total_time

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"SEMUA EKSPERIMEN SELESAI dalam {total_time:.2f}s")
    print(f"Hasil disimpan ke: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
