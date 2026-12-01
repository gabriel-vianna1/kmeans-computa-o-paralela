/*
 * K-means — versão CUDA
 * Base: US Census 1990 (N=2458285, D=68), K=20, 50 iterações
 * Máquina CPU: Apple M5, 10 núcleos (4P + 6E)   GPU: Tesla T4 (Colab)
 *
 * Tempos (laço do K-means, média de 3 execuções):
 *   Sequencial ........ 34.68 s
 *   OpenMP  1 thread .. 35.00 s  (speedup 0.99)
 *   OpenMP  2 threads . 17.81 s  (speedup 1.95)
 *   OpenMP  4 threads . 10.34 s  (speedup 3.35)
 *   OpenMP  8 threads .  8.30 s  (speedup 4.18)
 *   OpenMP 16 threads .  7.16 s  (speedup 4.84)
 *   OpenMP 32 threads .  6.61 s  (speedup 5.25)
 *   CUDA (T4) .........  5.65 s  (speedup 30.51 vs seq no Colab: 172.38 s)
 *
 * Uso: ./kmeans_cuda <arquivo> <K> <max_iter> [n_pontos_max]
 * Compilar: nvcc -O3 -arch=sm_75 -o kmeans_cuda kmeans_cuda.cu
 *
 * Derivado de kmeans_seq.c. Tudo que difere está marcado com // [PARALELO].
 * A leitura do CSV, o LCG e a saída são idênticos às outras versões.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <time.h>
#include <cuda_runtime.h>

#define D_MAX 256
#define SEED  42
#define BLOCO 256          // [PARALELO] threads por bloco (não é preciso variar)

// [PARALELO] Macro para checar erro de toda chamada CUDA
#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "Erro CUDA em %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* Relógio de parede para a leitura do arquivo (roda no Colab/Linux) */
static double agora(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---------- Gerador LCG próprio (igual nas 3 versões) ---------- */
static uint64_t lcg_estado = SEED;
static uint32_t lcg_proximo(void) {
    lcg_estado = lcg_estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(lcg_estado >> 33);
}

/* ---------- Leitura do CSV (igual às outras versões) ---------- */
static float *ler_csv(const char *nome, int max_pontos, int *n_out, int *d_out) {
    FILE *f = fopen(nome, "r");
    if (!f) { fprintf(stderr, "Erro: nao consegui abrir '%s'\n", nome); exit(1); }

    static char linha[1 << 16];
    if (!fgets(linha, sizeof linha, f)) { fprintf(stderr, "Arquivo vazio\n"); exit(1); }

    int colunas = 1;
    for (char *p = linha; *p; p++) if (*p == ',') colunas++;
    int d = colunas - 1;
    if (d < 1 || d > D_MAX) { fprintf(stderr, "Numero de colunas invalido\n"); exit(1); }

    int cap = (max_pontos > 0) ? max_pontos : 2500000;
    float *pontos = (float *)malloc((size_t)cap * d * sizeof(float));
    if (!pontos) { fprintf(stderr, "Sem memoria\n"); exit(1); }

    int n = 0;
    while ((max_pontos <= 0 || n < max_pontos) && fgets(linha, sizeof linha, f)) {
        if (n == cap) {
            cap *= 2;
            pontos = (float *)realloc(pontos, (size_t)cap * d * sizeof(float));
            if (!pontos) { fprintf(stderr, "Sem memoria\n"); exit(1); }
        }
        char *p = linha;
        char *fim;
        strtol(p, &fim, 10);                    /* descarta caseid */
        p = fim;
        int j = 0;
        while (j < d && *p == ',') {
            p++;
            pontos[(size_t)n * d + j] = (float)strtol(p, &fim, 10);
            p = fim;
            j++;
        }
        if (j == d) n++;
    }
    fclose(f);
    *n_out = n;
    *d_out = d;
    return pontos;
}

/* ====================== KERNELS (rodam na GPU) ====================== */

// [PARALELO] Kernel 1 — ATRIBUIÇÃO: 1 thread por ponto.
// Os centróides (K*D floats = 5.440 B para K=20, D=68) são lidos por TODAS as threads,
// então cada bloco os copia uma vez da memória global (lenta) para a memória
// COMPARTILHADA (rápida, visível a todas as threads do bloco).
// Se sse_out != NULL, também acumula contagens e SSE (usado só no resultado final).
__global__ void atribuir(const float *pontos, const float *cent, int *rotulo,
                         int N, int K, int D,
                         int *cont_final, double *sse_out) {
    extern __shared__ float cent_sh[];          // tamanho K*D, definido na chamada

    // As threads do bloco cooperam para copiar os centróides
    for (int k = threadIdx.x; k < K * D; k += blockDim.x)
        cent_sh[k] = cent[k];
    __syncthreads();                            // espera a cópia terminar

    int i = blockIdx.x * blockDim.x + threadIdx.x;   // índice do ponto desta thread
    if (i >= N) return;

    float melhor = FLT_MAX;
    int   cmelhor = 0;
    for (int c = 0; c < K; c++) {
        float s = 0.0f;
        for (int j = 0; j < D; j++) {
            float t = pontos[(size_t)i * D + j] - cent_sh[c * D + j];
            s += t * t;
        }
        if (s < melhor) { melhor = s; cmelhor = c; }
    }
    rotulo[i] = cmelhor;

    if (sse_out != NULL) {                      // só na passada final
        atomicAdd(&cont_final[cmelhor], 1);
        atomicAdd(sse_out, (double)melhor);
    }
}

// [PARALELO] Kernel 2 — ACUMULAÇÃO: 1 thread por ponto soma o ponto no seu cluster.
// Várias threads podem somar no mesmo cluster ao mesmo tempo (condição de corrida),
// por isso a soma é feita com atomicAdd direto na memória global: a operação é
// indivisível, nenhuma soma se perde. Vale para os contadores (int) e para as somas
// (double). atomicAdd em double exige sm_60 ou superior (a T4 é sm_75).
__global__ void acumular(const float *pontos, const int *rotulo,
                         double *soma, int *cont, int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // índice do ponto desta thread
    if (i >= N) return;

    int c = rotulo[i];
    atomicAdd(&cont[c], 1);
    for (int j = 0; j < D; j++)
        atomicAdd(&soma[c * D + j], (double)pontos[(size_t)i * D + j]);
}

// [PARALELO] Kernel 3 — DIVISÃO: 1 thread por (cluster, dimensão) calcula a média.
// Cluster vazio mantém o centróide anterior (mesma regra das outras versões).
__global__ void dividir(const double *soma, const int *cont, float *cent, int K, int D) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;   // k = c*D + j
    if (k >= K * D) return;
    int c = k / D;
    if (cont[c] > 0) cent[k] = (float)(soma[k] / cont[c]);
}

/* ============================== MAIN ============================== */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo> <K> <max_iter> [n_pontos_max]\n", argv[0]);
        return 1;
    }
    const char *arquivo = argv[1];
    int K        = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    int max_pts  = (argc > 4) ? atoi(argv[4]) : 0;

    /* ---- Leitura (CPU, tempo à parte) ---- */
    double t0 = agora();
    int N, D;
    float *pontos = ler_csv(arquivo, max_pts, &N, &D);
    double t_leitura = agora() - t0;
    if (K < 1 || K > N) { fprintf(stderr, "K invalido\n"); return 1; }

    float *cent = (float *)malloc((size_t)K * D * sizeof(float));
    int   *cont = (int *)malloc((size_t)K * sizeof(int));

    /* ---- Inicialização determinística (igual às outras versões) ---- */
    for (int c = 0; c < K; c++) {
        int idx = (int)(lcg_proximo() % (uint32_t)N);
        memcpy(&cent[(size_t)c * D], &pontos[(size_t)idx * D], D * sizeof(float));
    }

    // [PARALELO] Eventos CUDA para cronometrar: total (com cópias) e só o laço
    cudaEvent_t ev_ini_total, ev_ini_laco, ev_fim_laco, ev_fim_total;
    CHECK(cudaEventCreate(&ev_ini_total));
    CHECK(cudaEventCreate(&ev_ini_laco));
    CHECK(cudaEventCreate(&ev_fim_laco));
    CHECK(cudaEventCreate(&ev_fim_total));
    CHECK(cudaEventRecord(ev_ini_total));

    // [PARALELO] Memória da GPU (device). Os pontos são copiados UMA vez só.
    float  *d_pontos, *d_cent;
    double *d_soma, *d_sse;
    int    *d_rotulo, *d_cont;
    CHECK(cudaMalloc(&d_pontos, (size_t)N * D * sizeof(float)));
    CHECK(cudaMalloc(&d_cent,   (size_t)K * D * sizeof(float)));
    CHECK(cudaMalloc(&d_soma,   (size_t)K * D * sizeof(double)));
    CHECK(cudaMalloc(&d_cont,   (size_t)K * sizeof(int)));
    CHECK(cudaMalloc(&d_rotulo, (size_t)N * sizeof(int)));
    CHECK(cudaMalloc(&d_sse,    sizeof(double)));
    CHECK(cudaMemcpy(d_pontos, pontos, (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_cent,   cent,   (size_t)K * D * sizeof(float), cudaMemcpyHostToDevice));

    // [PARALELO] Configuração de lançamento dos kernels
    int blocos_pontos = (N + BLOCO - 1) / BLOCO;                    // 1 thread por ponto
    int blocos_div    = (K * D + BLOCO - 1) / BLOCO;
    size_t sh_atribuir = (size_t)K * D * sizeof(float);

    CHECK(cudaEventRecord(ev_ini_laco));
    for (int it = 0; it < max_iter; it++) {
        // [PARALELO] zera as somas globais na GPU
        CHECK(cudaMemset(d_soma, 0, (size_t)K * D * sizeof(double)));
        CHECK(cudaMemset(d_cont, 0, (size_t)K * sizeof(int)));

        // 1) Atribuição
        atribuir<<<blocos_pontos, BLOCO, sh_atribuir>>>(d_pontos, d_cent, d_rotulo,
                                                        N, K, D, NULL, NULL);
        CHECK(cudaGetLastError());
        // 2) Atualização: acumular + dividir (os centróides ficam na GPU o tempo todo)
        acumular<<<blocos_pontos, BLOCO>>>(d_pontos, d_rotulo, d_soma, d_cont, N, D);
        CHECK(cudaGetLastError());
        dividir<<<blocos_div, BLOCO>>>(d_soma, d_cont, d_cent, K, D);
        CHECK(cudaGetLastError());
    }
    // [PARALELO] os kernels são assíncronos: o evento só marca depois que todos terminam
    CHECK(cudaEventRecord(ev_fim_laco));
    CHECK(cudaEventSynchronize(ev_fim_laco));

    /* ---- Resultado final: contagens e SSE (fora do tempo do laço) ---- */
    CHECK(cudaMemset(d_cont, 0, (size_t)K * sizeof(int)));
    CHECK(cudaMemset(d_sse, 0, sizeof(double)));
    atribuir<<<blocos_pontos, BLOCO, sh_atribuir>>>(d_pontos, d_cent, d_rotulo,
                                                    N, K, D, d_cont, d_sse);
    CHECK(cudaGetLastError());
    double sse;
    // [PARALELO] cudaMemcpy síncrono: espera o kernel acabar antes de copiar de volta
    CHECK(cudaMemcpy(&sse, d_sse, sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(cont, d_cont, (size_t)K * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(ev_fim_total));
    CHECK(cudaEventSynchronize(ev_fim_total));

    float ms_laco = 0, ms_total = 0;
    CHECK(cudaEventElapsedTime(&ms_laco, ev_ini_laco, ev_fim_laco));
    CHECK(cudaEventElapsedTime(&ms_total, ev_ini_total, ev_fim_total));

    printf("Versao: cuda  Threads: -  N=%d D=%d K=%d Iter=%d\n", N, D, K, max_iter);
    printf("Tempo leitura: %.3f s\n", t_leitura);
    printf("Tempo kmeans:  %.3f s\n", ms_laco / 1000.0);
    printf("Tempo total (kmeans + copias host<->device): %.3f s\n", ms_total / 1000.0);
    printf("SSE final:     %.6e\n", sse);
    printf("Pontos por cluster:");
    for (int c = 0; c < K; c++) printf(" %d", cont[c]);
    printf("\n");

    cudaFree(d_pontos); cudaFree(d_cent); cudaFree(d_soma);
    cudaFree(d_cont); cudaFree(d_rotulo); cudaFree(d_sse);
    free(pontos); free(cent); free(cont);
    return 0;
}
