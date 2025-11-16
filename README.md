# cuda-matrix-optimizer

Projet d'exemple C++17/CUDA montrant différentes implémentations de multiplication de matrices (CPU, GPU naïf et GPU optimisé). Il inclut des benchmarks multi-tailles, un test de validité et des instructions pour profiler avec Nsight Compute.

## Architecture
```
cuda-matrix-optimizer/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── cpu_matmul.hpp            # Référence CPU simple
│   ├── gpu_matmul_naive.cuh      # Interface kernel GPU naïf
│   ├── gpu_matmul_optimized.cuh  # Interface kernel optimisé (tiling + shared memory)
│   └── utils.hpp                 # Helpers (allocation, random, timers, macros CUDA)
├── src/
│   ├── main.cpp                  # Benchmarks et affichage des speedups
│   ├── cpu_matmul.cpp
│   ├── gpu_matmul_naive.cu
│   ├── gpu_matmul_optimized.cu
│   └── utils.cpp
└── tests/
    └── test_correctness.cpp      # Validation rapide CPU vs GPU
```

## Compilation
```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
```
Ceci génère l'exécutable `cuda-matrix-optimizer` ainsi que `test_correctness`.

## Benchmarks
Exécuter depuis `build/` pour mesurer CPU vs GPU sur les tailles 512/1024/2048 :
```bash
./cuda-matrix-optimizer
```
Exemple de sortie (les timings dépendent du GPU) :
```
Running cuda-matrix-optimizer on GPU: NVIDIA RTX 6000
Benchmarking matrix multiplication for sizes 512, 1024, 2048

N       CPU (us)       GPU Naive (us)  GPU Optimized (us) Speedup Naive  Speedup Optimized
512     420000.00      3800.00         640.00             110.53         656.25
1024    3400000.00     32000.00        5200.00            106.25         653.85
2048    27200000.00    250000.00       39000.00           108.80         697.44

All implementations validated against CPU reference.
```
Les durées GPU incluent les transferts host↔device. Les speedups sont calculés en comparant les microsecondes CPU vs GPU.

## Tests
```bash
cd build
ctest -V
```
`test_correctness` multiplie une petite matrice 64×64 et vérifie que les versions GPU concordent avec la référence CPU avec un epsilon relatif 1e-3.

## Profiling avec Nsight Compute
1. Construire en mode Release (`-DCMAKE_BUILD_TYPE=Release`).
2. Lancer Nsight Compute sur l'exécutable :
   ```bash
   ncu --set full --target-processes all ./cuda-matrix-optimizer
   ```
3. Dans l'interface GUI ou via le rapport CLI, inspecter les kernels `matMulNaiveKernel` et `matMulTiledKernel`.
4. Points d'observation suggérés :
   - Occupancy et ratios de warps actifs.
   - Transactions mémoire globales vs utilisation du cache.
   - Efficacité de la shared memory (conflicts réduits grâce au padding `+1`).
   - Comparaison des temps kernel pour différentes tailles.

## Notes d'optimisation
- `matMulNaiveKernel` illustre une version simple où chaque thread accumule un élément, avec accès mémoire non coalescés.
- `matMulTiledKernel` utilise un tiling carré (par défaut 32×32), charge des blocs en shared memory avec padding pour éviter les bank conflicts et réduit les lectures globales.
- Les timers CUDA (cudaEvent) fournissent des durées millisecondes précises côté GPU, converties en microsecondes pour l'affichage cohérent avec la version CPU (std::chrono).
- Les allocations/copies device sont explicitement gérées pour illustrer la séquence complète host↔device.
