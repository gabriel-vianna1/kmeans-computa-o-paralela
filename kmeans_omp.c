/*
 * K-means — versão OpenMP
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
 * Uso: OMP_NUM_THREADS=8 ./kmeans_omp <arquivo> <K> <max_iter> [n_pontos_max] [threads]
 *
 * Derivado de kmeans_seq.c. Tudo que mudou está marcado com // [PARALELO].
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>
#include <omp.h>   // [PARALELO] biblioteca do OpenMP (pragmas e omp_get_wtime)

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
        fprintf(stderr, "Uso: %s <arquivo> <K> <max_iter> [n_pontos_max] [threads]\n", argv[0]);
        return 1;
    }
    const char *arquivo = argv[1];
    int K        = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    int max_pts  = (argc > 4) ? atoi(argv[4]) : 0;

    // [PARALELO] número de threads: argumento opcional; senão vale OMP_NUM_THREADS
    if (argc > 5) omp_set_num_threads(atoi(argv[5]));
    int threads = omp_get_max_threads();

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

        memset(soma, 0, (size_t)K * D * sizeof(double));
        memset(cont, 0, (size_t)K * sizeof(int));

        // [PARALELO] Uma região paralela por iteração: as threads são criadas aqui
        // e os dois laços abaixo (atribuição e acumulação) são divididos entre elas.
        #pragma omp parallel
        {
            // [PARALELO] Vetores LOCAIS de cada thread. Se todas somassem direto em
            // soma[]/cont[] haveria condição de corrida (duas threads lendo, somando
            // e escrevendo na mesma posição ao mesmo tempo, perdendo valores).
            // Com vetores locais cada thread soma só no seu, sem conflito e sem
            // sincronização; é bem mais rápido do que um atomic a cada soma.
            double *soma_local = (double *)calloc((size_t)K * D, sizeof(double));
            int    *cont_local = (int *)calloc((size_t)K, sizeof(int));

            /* 1) ATRIBUIÇÃO */
            // [PARALELO] cada ponto é independente dos outros (lê os centróides e
            // escreve só em rotulo[i]); o laço é dividido em blocos iguais entre as
            // threads (schedule static: o custo por ponto é o mesmo).
            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                float melhor = FLT_MAX;
                int   cmelhor = 0;
                for (int c = 0; c < K; c++) {
                    float dist = dist2(&pontos[(size_t)i * D], &cent[(size_t)c * D], D);
                    if (dist < melhor) { melhor = dist; cmelhor = c; }
                }
                rotulo[i] = cmelhor;
            }   // [PARALELO] barreira implícita: todos os rótulos prontos a partir daqui

            /* 2a) ACUMULAÇÃO nos vetores locais */
            // [PARALELO] cada thread percorre uma fatia dos pontos.
            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                int c = rotulo[i];
                cont_local[c]++;
                for (int j = 0; j < D; j++)
                    soma_local[(size_t)c * D + j] += pontos[(size_t)i * D + j];
            }

            /* 2b) JUNÇÃO dos vetores locais no global */
            // [PARALELO] só uma thread por vez entra (critical). São apenas K*D somas
            // por thread, custo desprezível perto do laço de N pontos.
            #pragma omp critical
            {
                for (int k = 0; k < K * D; k++) soma[k] += soma_local[k];
                for (int c = 0; c < K; c++)     cont[c] += cont_local[c];
            }
            free(soma_local);
            free(cont_local);
        }   // [PARALELO] fim da região paralela: threads sincronizadas

        /* 2c) Divisão: laço pequeno (K*D), fica sequencial */
        for (int c = 0; c < K; c++) {
            if (cont[c] == 0) continue;         /* cluster vazio: mantém o centróide */
            for (int j = 0; j < D; j++)
                cent[(size_t)c * D + j] = (float)(soma[(size_t)c * D + j] / cont[c]);
        }
    }
    double t_kmeans = omp_get_wtime() - t1;

    /* ---- Resultado final (fora do tempo): contagens e SSE ---- */
    memset(cont, 0, (size_t)K * sizeof(int));
    double sse = 0.0;
    // [PARALELO] reduction: cada thread tem cópia privada de sse e cont[] e o OpenMP
    // soma todas no fim (reduction de array exige OpenMP 4.5, gcc >= 6).
    #pragma omp parallel for schedule(static) reduction(+:sse) reduction(+:cont[:K])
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

    printf("Versao: omp  Threads: %d  N=%d D=%d K=%d Iter=%d\n", threads, N, D, K, max_iter);
    printf("Tempo leitura: %.3f s\n", t_leitura);
    printf("Tempo kmeans:  %.3f s\n", t_kmeans);
    printf("SSE final:     %.6e\n", sse);
    printf("Pontos por cluster:");
    for (int c = 0; c < K; c++) printf(" %d", cont[c]);
    printf("\n");

    free(pontos); free(cent); free(soma); free(cont); free(rotulo);
    return 0;
}
