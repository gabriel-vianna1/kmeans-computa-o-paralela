/*
 * K-means — versão Sequencial
 * Base: US Census 1990 (N=2458285, D=68), K=20, 50 iterações
 * Máquina CPU: <modelo, núcleos/threads>   GPU: Tesla T4 (Colab)
 *
 * Tempos (laço do K-means, média de 3 execuções):
 *   Sequencial ........ XX.XX s
 *   OpenMP  1 thread .. XX.XX s  (speedup X.XX)
 *   OpenMP  2 threads . XX.XX s  (speedup X.XX)
 *   OpenMP  4 threads . XX.XX s  (speedup X.XX)
 *   OpenMP  8 threads . XX.XX s  (speedup X.XX)
 *   OpenMP 16 threads . XX.XX s  (speedup X.XX)
 *   OpenMP 32 threads . XX.XX s  (speedup X.XX)
 *   CUDA (T4) ......... XX.XX s  (speedup X.XX vs seq no Colab: XX.XX s)
 *
 * Uso: ./kmeans_seq <arquivo> <K> <max_iter> [n_pontos_max]
 *
 * Observação: este arquivo NÃO tem nenhum #pragma. Ele é compilado com
 * -fopenmp apenas para usar omp_get_wtime() como relógio (funciona igual
 * em Linux/WSL e Windows/MSYS2).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <omp.h>   /* só para omp_get_wtime() */

#define D_MAX 256          /* máximo de colunas aceitas por linha */
#define SEED  42           /* semente fixa: mesma inicialização nas 3 versões */

/* ---------- Gerador LCG próprio (igual nas 3 versões) ---------- */
static uint64_t lcg_estado = SEED;
static uint32_t lcg_proximo(void) {
    lcg_estado = lcg_estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(lcg_estado >> 33);
}

/* ---------- Leitura do CSV ----------
 * Pula o cabeçalho e a 1ª coluna (caseid). Devolve vetor contíguo
 * float[n*d] (row-major). Se max_pontos > 0, lê no máximo essa quantidade. */
static float *ler_csv(const char *nome, int max_pontos, int *n_out, int *d_out) {
    FILE *f = fopen(nome, "r");
    if (!f) { fprintf(stderr, "Erro: nao consegui abrir '%s'\n", nome); exit(1); }

    static char linha[1 << 16];
    if (!fgets(linha, sizeof linha, f)) { fprintf(stderr, "Arquivo vazio\n"); exit(1); }

    /* D = número de colunas do cabeçalho menos 1 (caseid) */
    int colunas = 1;
    for (char *p = linha; *p; p++) if (*p == ',') colunas++;
    int d = colunas - 1;
    if (d < 1 || d > D_MAX) { fprintf(stderr, "Numero de colunas invalido\n"); exit(1); }

    int cap = (max_pontos > 0) ? max_pontos : 2500000;
    float *pontos = (float *)malloc((size_t)cap * d * sizeof(float));
    if (!pontos) { fprintf(stderr, "Sem memoria\n"); exit(1); }

    int n = 0;
    while ((max_pontos <= 0 || n < max_pontos) && fgets(linha, sizeof linha, f)) {
        if (n == cap) {                         /* base maior que o esperado: cresce */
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
        if (j == d) n++;                        /* ignora linhas incompletas */
    }
    fclose(f);
    *n_out = n;
    *d_out = d;
    return pontos;
}

/* Distância euclidiana ao quadrado (sem sqrt) entre um ponto e um centróide */
static inline float dist2(const float *a, const float *b, int d) {
    float s = 0.0f;
    for (int j = 0; j < d; j++) {
        float t = a[j] - b[j];
        s += t * t;
    }
    return s;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo> <K> <max_iter> [n_pontos_max]\n", argv[0]);
        return 1;
    }
    const char *arquivo = argv[1];
    int K        = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    int max_pts  = (argc > 4) ? atoi(argv[4]) : 0;

    /* ---- Leitura (tempo medido à parte) ---- */
    double t0 = omp_get_wtime();
    int N, D;
    float *pontos = ler_csv(arquivo, max_pts, &N, &D);
    double t_leitura = omp_get_wtime() - t0;
    if (K < 1 || K > N) { fprintf(stderr, "K invalido\n"); return 1; }

    float  *cent   = (float  *)malloc((size_t)K * D * sizeof(float));
    double *soma   = (double *)malloc((size_t)K * D * sizeof(double));
    int    *cont   = (int    *)malloc((size_t)K * sizeof(int));
    int    *rotulo = (int    *)malloc((size_t)N * sizeof(int));

    /* ---- Inicialização determinística: K pontos sorteados pelo LCG ---- */
    for (int c = 0; c < K; c++) {
        int idx = (int)(lcg_proximo() % (uint32_t)N);
        memcpy(&cent[(size_t)c * D], &pontos[(size_t)idx * D], D * sizeof(float));
    }

    /* ---- Laço do K-means (apenas isto é cronometrado) ---- */
    double t1 = omp_get_wtime();
    for (int it = 0; it < max_iter; it++) {

        /* 1) ATRIBUIÇÃO: cada ponto vai para o centróide mais próximo */
        for (int i = 0; i < N; i++) {
            float melhor = FLT_MAX;
            int   cmelhor = 0;
            for (int c = 0; c < K; c++) {
                float dist = dist2(&pontos[(size_t)i * D], &cent[(size_t)c * D], D);
                if (dist < melhor) { melhor = dist; cmelhor = c; }
            }
            rotulo[i] = cmelhor;
        }

        /* 2) ATUALIZAÇÃO: novo centróide = média dos pontos do cluster */
        memset(soma, 0, (size_t)K * D * sizeof(double));
        memset(cont, 0, (size_t)K * sizeof(int));
        for (int i = 0; i < N; i++) {
            int c = rotulo[i];
            cont[c]++;
            for (int j = 0; j < D; j++)
                soma[(size_t)c * D + j] += pontos[(size_t)i * D + j];
        }
        for (int c = 0; c < K; c++) {
            if (cont[c] == 0) continue;         /* cluster vazio: mantém o centróide */
            for (int j = 0; j < D; j++)
                cent[(size_t)c * D + j] = (float)(soma[(size_t)c * D + j] / cont[c]);
        }
    }
    double t_kmeans = omp_get_wtime() - t1;

    /* ---- Resultado final (fora do tempo): rótulos, contagens e SSE ---- */
    memset(cont, 0, (size_t)K * sizeof(int));
    double sse = 0.0;
    for (int i = 0; i < N; i++) {
        float melhor = FLT_MAX;
        int   cmelhor = 0;
        for (int c = 0; c < K; c++) {
            float dist = dist2(&pontos[(size_t)i * D], &cent[(size_t)c * D], D);
            if (dist < melhor) { melhor = dist; cmelhor = c; }
        }
        cont[cmelhor]++;
        sse += melhor;
    }

    printf("Versao: seq  Threads: -  N=%d D=%d K=%d Iter=%d\n", N, D, K, max_iter);
    printf("Tempo leitura: %.3f s\n", t_leitura);
    printf("Tempo kmeans:  %.3f s\n", t_kmeans);
    printf("SSE final:     %.6e\n", sse);
    printf("Pontos por cluster:");
    for (int c = 0; c < K; c++) printf(" %d", cont[c]);
    printf("\n");

    free(pontos); free(cent); free(soma); free(cont); free(rotulo);
    return 0;
}
