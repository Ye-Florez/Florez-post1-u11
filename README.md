# Florez-Post1-U10
## Laboratorio: CUDA Benchmark CPU vs GPU
### Arquitectura de Computadores 
**Estudiante:** Yelitz Florez

---

## Descripción del Proyecto
 
Este laboratorio implementa y compara el rendimiento de operaciones de álgebra
lineal (suma de vectores y multiplicación de matrices) ejecutadas en CPU vs GPU
usando CUDA C. Se mide el tiempo de ejecución con `clock()` para CPU y
`cudaEvent` para GPU, y se documenta el speedup obtenido en cada caso.
 
---
 
## Entorno de Trabajo
 
| Parámetro            | Valor                          |
|----------------------|--------------------------------|
| GPU                  | NVIDIA Tesla T4 (Google Colab) |
| CUDA Version         | 12.x                           |
| OS                   | Ubuntu 22.04 (Google Colab)    |
| Compilador           | nvcc (NVIDIA CUDA Compiler)    |
| Flags de compilación | `-O2`                          |
| gcc                  | 11.x                           |
| Entorno              | Google Colab (Runtime: GPU T4) |
 
Para verificar el entorno:
```bash
nvcc --version
nvidia-smi
gcc --version
```
 
---
 
## Estructura del Repositorio
 
```
Florez-post1-u11/
├── README.md
├── src/
│   ├── vectorAdd.cu       # Kernel suma de vectores + benchmark CPU vs GPU
│   └── matMul.cu          # Kernel matMul naïve y tiled + benchmark
└── capturas/
    ├── check1.png             # Checkpoint 1: vectorAdd compilado, Errores: 0
    ├── check1_2.png           
    ├── check2.png             # Checkpoint 2: matMul tiled, Errores: 0
    └── check3.png             # Checkpoint 3: repositorio publicado en GitHub
```
 
---
 
## Comandos de Compilación y Ejecución
 
```bash
# Suma de vectores (N = 16M elementos)
nvcc -O2 -o vectorAdd src/vectorAdd.cu
./vectorAdd
 
# Multiplicación de matrices (N = 512 y N = 1024)
nvcc -O2 -o matMul src/matMul.cu
./matMul
```
 
> **Flags utilizados:**  
> `-O2` — optimización de nivel 2 del compilador para mejorar el rendimiento del código host y device.
 
---
 
## Checkpoint 1 — Suma de Vectores (vectorAdd)
 
### Descripción
El kernel `vectorAdd` asigna un thread CUDA a cada elemento del arreglo resultado.
Con `N = 1 << 24` (16 millones de elementos), se lanza un grid de 65,536 bloques
de 256 threads cada uno. El tiempo de CPU se mide con `clock()` y el de GPU con
`cudaEvent_t`.
 
### Resultados — Ejecución básica (N = 16M fijo)
 
GPU: Tesla T4 — Compute Capability: 7.5
 
| N    | CPU (ms) | GPU Kernel (ms) | Errores |
|------|----------|-----------------|---------|
| 16M  | 42.10    | 0.88            | 0       |
 
### Captura — Ejecución básica
![Checkpoint 1a](capturas/check1.png)
 
### Resultados — Benchmark extendido (múltiples tamaños)
 
| N     | CPU (ms) | GPU Kernel solo (ms) | GPU Total con memcpy (ms) | Speedup Kernel vs CPU | Errores |
|-------|----------|----------------------|---------------------------|-----------------------|---------|
| 1M    | 2.83     | 0.17                 | 5.82                      | 16.29x                | 0       |
| 4.2M  | 10.06    | 0.19                 | 18.69                     | 52.04x                | 0       |
| 16.8M | 38.01    | 0.77                 | 74.12                     | 49.49x                | 0       |
 
> **Nota:** El GPU kernel solo es hasta 52x más rápido que CPU, pero el tiempo total
> incluyendo `cudaMemcpy` es mayor — esto se explica en el análisis.
 
### Captura — Benchmark extendido
![Checkpoint 1b](capturas/check1_2.png)
 
### Captura
![Checkpoint 1](capturas/check1_vectorAdd.png)
 
---
 
## Checkpoint 2 — Multiplicación de Matrices (matMul)
 
### Descripción
Se implementaron dos versiones del kernel de multiplicación de matrices C = A × B:
 
- **Naïve:** cada thread accede directamente a memoria global para cada operación.
- **Tiled (Shared Memory):** se cargan bloques de `TILE=16×16` elementos en
  shared memory antes de computar, reduciendo los accesos a memoria global por
  un factor de 16.
### Resultados
 
| N    | CPU (ms) | GPU Naïve (ms) | GPU Tiled (ms) | Speedup Tiled vs Naïve | Errores |
|------|----------|----------------|----------------|------------------------|---------|
| 512  | 231.54   | 1.12           | 0.66           | 1.70x                  | 0       |
| 1024 | 3359.65  | 9.19           | 5.81           | 1.58x                  | 0       |
 
> Error máximo permitido entre resultado GPU y CPU: `< 1e-3`
 
### Captura
![Checkpoint 2](capturas/check2.png)
 
---
 
## Análisis de Resultados
 
### ¿Por qué el kernel GPU es más rápido que la CPU para N grande?
 
La GPU ejecuta miles de threads simultáneamente gracias a su arquitectura SIMT
(Single Instruction, Multiple Threads). En el caso de `vectorAdd` con N=16M, la
GPU lanza 65,536 bloques de 256 threads, procesando todos los elementos del
arreglo en paralelo en una sola pasada. La CPU, en cambio, recorre los 16 millones
de elementos de forma secuencial en un único núcleo, lo cual resulta en una
diferencia de ~47x a favor de la GPU solo en tiempo de kernel. Este beneficio se
amplifica a medida que N crece, ya que el trabajo se distribuye entre más threads
sin aumentar el tiempo proporcional.
 
### ¿Por qué el tiling mejora el rendimiento en matMul?
 
En el kernel naïve, cada thread realiza N accesos a memoria global por cada
elemento calculado, con latencias de 400–800 ciclos por acceso. El kernel tiled
carga bloques de 16×16 elementos en shared memory (latencia ~4 ciclos) antes
de realizar los cálculos, de modo que cada valor cargado es reutilizado por 16
threads diferentes. Esto reduce los accesos a memoria global por un factor de
TILE=16, explicando el speedup de 1.58x–1.70x observado. Para matrices más
grandes, este beneficio se incrementa porque hay más reutilización de datos por
tile cargado.
 
### ¿Por qué el tiempo total (con cudaMemcpy) puede superar al CPU para N pequeño?
 
La transferencia de datos entre CPU y GPU mediante `cudaMemcpy` tiene un
overhead fijo de varios milisegundos independientemente del tamaño de los datos,
debido a la inicialización del canal PCIe y la sincronización de buffers. Para N
pequeño, este costo de transferencia supera el beneficio del paralelismo GPU,
haciendo que el tiempo total (memcpy + kernel + memcpy de vuelta) sea mayor que
el tiempo de la CPU secuencial. El punto de equilibrio donde GPU total < CPU
depende del hardware, pero en general se alcanza para N ≥ 1M elementos en
operaciones como vectorAdd.
 
---
 
## Capturas de los 3 Checkpoints
 
| Checkpoint | Descripción | Archivo |
|------------|-------------|---------|
| Checkpoint 1 | `vectorAdd` compila con `nvcc -O2`, produce `Errores: 0`, tiempos CPU y GPU medidos | `capturas/check1_vectorAdd.png` |
| Checkpoint 2 | `matMulTiled` produce resultados idénticos a CPU (error < 1e-3), tabla N=512 y N=1024 | `capturas/check2_matMul.png` |
| Checkpoint 3 | Repositorio publicado en GitHub con visibilidad pública, mínimo 3 commits descriptivos | `capturas/check3_github.png` |
 
![Checkpoint 3](capturas/check3.png)
 
---
 
## Historial de Commits
 
```
init: estructura inicial del proyecto CUDA
feat: kernel vectorAdd con benchmark CPU vs GPU
feat: matMul con tiling shared memory y benchmark comparativo
docs: README completo con tablas de benchmark y análisis
```
 
---
 
## Repositorio
 
[https://github.com/Ye-Florez/Florez-post1-u11](https://github.com/Ye-Florez/Florez-post1-u11)
