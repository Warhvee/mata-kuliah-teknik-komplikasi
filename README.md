# QACO — Quantum-Active Compiler Optimizer (Prototype Riset)

Prototype compiler backend yang mengeksplorasi tiga teknik machine learning
untuk optimasi compiler:

1. **GNN Register Allocation** — Graph Neural Network dari scratch (NumPy)
   untuk graph coloring pada interference graph.
2. **Quantum-Inspired Instruction Scheduling** — formulasi QUBO + simulated
   annealing untuk instruction scheduling.
3. **RL Adaptive Optimization Level** — Q-learning tabular dari scratch
   untuk memilih level optimasi `{O1, O2, O3}` per fungsi.

> ⚠️ **Baca dulu**: [`report/QACO_Laporan_Teknis.docx`](report/QACO_Laporan_Teknis.docx)
> berisi laporan teknis lengkap (format Word, ~13 halaman), termasuk seluruh
> hasil yang **tidak** mencapai target awal proyek. Ringkasannya: ketiga
> komponen ML berhasil diimplementasikan dan berjalan end-to-end, namun
> **tidak mengungguli** baseline klasik (Chaitin-Briggs, list scheduling
> HLF, static -O3) pada benchmark sintetis yang digunakan, kecuali pada
> skenario tambahan yang dirancang khusus untuk menciptakan trade-off
> bermakna (lihat Bagian 5.3 laporan). Laporan menjelaskan akar masalah
> untuk masing-masing komponen, termasuk bug signifikan yang ditemukan dan
> diperbaiki selama pengembangan.

## Instalasi

Butuh Python 3.10+ (memakai sintaks `tuple | None` dan `dict[str, int]`).

```bash
pip install -r requirements.txt
```

Tidak ada dependency lain di luar `numpy` — sesuai kriteria proyek
"implement from scratch tanpa library ML existing".

## Menjalankan di VSCode

Buka folder `qaco/` ini sebagai workspace root di VSCode. File `.vscode/settings.json`
sudah mengatur `PYTHONPATH` otomatis, jadi setiap file bisa langsung dijalankan
dengan tombol Run (▶) tanpa perlu konfigurasi tambahan.

Atau dari terminal (root folder project):

```bash
# Jalankan modul individual
python3 -m ir.builder
python3 -m regalloc.chaitin
python3 -m regalloc.gnn
python3 -m scheduler.quantum_annealing
python3 -m rl_optimizer.rl_agent

# Jalankan unit test
python3 tests/test_gnn_gradient.py
python3 tests/test_rl_agent_sanity.py

# Jalankan seluruh eksperimen (2-3 menit, hasil disimpan ke experiment_results.json)
python3 run_all_experiments.py
```

## Struktur Project

```
qaco/
├── ir/                     # Intermediate Representation
│   ├── ir.py               # Instruction, BasicBlock, Function, Program
│   └── builder.py          # Generator benchmark sintetis
├── regalloc/                # Register Allocation
│   ├── liveness.py          # Liveness analysis (dataflow)
│   ├── interference_graph.py
│   ├── chaitin.py           # Baseline klasik: Chaitin-Briggs
│   └── gnn.py                # Komponen ML #1: GNN register allocator
├── scheduler/                # Instruction Scheduling
│   ├── dag.py                 # Dependency DAG builder
│   ├── list_scheduler.py      # Baseline klasik: HLF list scheduling
│   └── quantum_annealing.py   # Komponen ML #2: QUBO simulated annealing
├── rl_optimizer/              # Adaptive Optimization Level
│   ├── profiler.py             # Profiler metrik (IPC, cache miss, dst.)
│   ├── opt_levels.py            # Definisi pipeline O1/O2/O3
│   └── rl_agent.py               # Komponen ML #3: Q-learning agent
├── tests/                      # Unit test (gradient checking, sanity check)
├── run_all_experiments.py       # Runner seluruh eksperimen -> experiment_results.json
├── experiment_results.json      # Hasil eksperimen (basis data laporan)
└── report/
    └── QACO_Laporan_Teknis.docx  # Laporan teknis lengkap (baca ini!)
```

## Catatan Kejujuran Metodologis (ringkas)

- Benchmark adalah **program sintetis buatan sendiri**, bukan gcc/llvm-testsuite asli.
- IR adalah **toy IR sederhana**, bukan parser LLVM IR.
- "Quantum-inspired" = **simulated annealing klasik** dengan formulasi QUBO,
  BUKAN quantum computing sungguhan (tidak ada Qiskit/D-Wave).
- Profiler metrik (IPC, cache miss, stall) adalah **estimasi statis**, bukan
  hardware profiler asli.
- Klaim "novelty/first-time-ever" dari brief awal proyek **dikoreksi** —
  ketiga area (GNN-for-regalloc, RL-for-compiler, QUBO-for-scheduling) sudah
  diteliti di literatur, sebagaimana dijelaskan di laporan teknis Bagian 1.2.

Detail lengkap, termasuk seluruh angka eksperimen dan analisis akar masalah
ada di `report/QACO_Laporan_Teknis.docx`.
