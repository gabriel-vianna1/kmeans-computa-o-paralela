#!/bin/bash
# Roda a sequencial e a OpenMP (1,2,4,8,16,32 threads), 3 vezes cada, e grava a média.
# Funciona no Linux/WSL, MSYS2 e macOS (bash 3.2).
# Uso: ./run_omp.sh dados/USCensus1990.data.txt [K] [max_iter] [n_pontos_max]
#
# Usa os executáveis kmeans_seq e kmeans_omp se já estiverem compilados.
# Se não estiverem, compila com "make seq omp". No Mac o compilador padrão (clang)
# não tem OpenMP: compile antes com o gcc do Homebrew, por exemplo
#   make seq CC=gcc-15 ; make omp CC=gcc-15
ARQ=${1:-dados/USCensus1990.data.txt}
K=${2:-20}
ITER=${3:-50}
MAXP=${4:-0}
REPS=3
SAIDA=resultados/resultados_omp.txt

mkdir -p resultados
if [ ! -x ./kmeans_seq ] || [ ! -x ./kmeans_omp ]; then
    make seq omp || exit 1
fi

# --- Informações da máquina (anote no readme e nos cabeçalhos) ---
echo "Resultados OpenMP" > "$SAIDA"
if [ "$(uname)" = "Darwin" ]; then
    echo "CPU: $(sysctl -n machdep.cpu.brand_string)" | tee -a "$SAIDA"
    echo "Nucleos logicos: $(sysctl -n hw.ncpu)" | tee -a "$SAIDA"
    P0=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null)
    P1=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null)
    if [ -n "$P0" ]; then
        echo "Nucleos de desempenho: $P0  Nucleos de eficiencia: $P1" | tee -a "$SAIDA"
    fi
else
    lscpu 2>/dev/null | grep "Model name" | tee -a "$SAIDA"
    echo "Nucleos logicos: $(nproc)" | tee -a "$SAIDA"
fi
echo "Arquivo=$ARQ K=$K iter=$ITER n_max=$MAXP reps=$REPS" | tee -a "$SAIDA"

# Média dos "Tempo kmeans" de REPS execuções do comando passado como argumento
media() {
    soma=0
    for r in 1 2 3; do
        t=$("$@" | tee -a resultados/saida_bruta.txt | awk '/Tempo kmeans/ {print $3}')
        soma=$(awk -v a="$soma" -v b="$t" 'BEGIN{print a+b}')
    done
    awk -v s="$soma" -v n="$REPS" 'BEGIN{printf "%.2f", s/n}'
}

T_SEQ=$(media ./kmeans_seq "$ARQ" "$K" "$ITER" "$MAXP")
echo "Sequencial: $T_SEQ s" | tee -a "$SAIDA"

for P in 1 2 4 8 16 32; do
    T=$(media env OMP_NUM_THREADS=$P ./kmeans_omp "$ARQ" "$K" "$ITER" "$MAXP")
    SP=$(awk -v a="$T_SEQ" -v b="$T" 'BEGIN{printf "%.2f", a/b}')
    echo "OpenMP $P threads: $T s (speedup $SP)" | tee -a "$SAIDA"
done
echo "Saida completa em resultados/saida_bruta.txt; resumo em $SAIDA"
