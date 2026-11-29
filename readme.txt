K-MEANS SEQUENCIAL, OPENMP E CUDA (EM C)
=========================================

1. O PROBLEMA E O ALGORITMO
---------------------------
K-means agrupa N pontos de D dimensões em K grupos (clusters). Começa com K
centróides e repete, por um número fixo de iterações:
  1) ATRIBUIÇÃO: cada ponto vai para o centróide mais próximo (distância
     euclidiana ao quadrado, sem raiz);
  2) ATUALIZAÇÃO: cada centróide passa a ser a média dos pontos do seu cluster
     (cluster vazio mantém o centróide anterior).
Custo: O(N * K * D * iterações). A atribuição domina (N*K*D por iteração).
O algoritmo converge quando as atribuições deixam de mudar; aqui usamos número
fixo de iterações (sem parada antecipada) para que os tempos sejam comparáveis.

2. BASE DE DADOS
----------------
US Census Data (1990), UCI Machine Learning Repository
  https://archive.ics.uci.edu/dataset/116/us+census+data+1990
Arquivo USCensus1990.data.txt: N = 2.458.285 pontos, 68 atributos inteiros
(a coluna caseid, que é só um identificador, é ignorada). Pré-processamento:
nenhum além de pular o cabeçalho e o caseid. Download:
  mkdir -p dados && cd dados
  wget https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip
      (no Mac, sem wget: curl -L -O https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip)
  unzip us+census+data+1990.zip
A base não acompanha a entrega (~345 MB).
Parâmetros usados: K = 20, 50 iterações [ajuste aqui se tiver mudado: XX].

3. AMBIENTE DE TESTE
--------------------
Sequencial e OpenMP (mesma máquina):
  Sistema operacional ...... <Windows (WSL ou MSYS2) / macOS / Linux, versão>
  CPU ...................... <modelo>
  Núcleos / threads ........ <núcleos físicos / núcleos lógicos>
                             (Mac com chip Apple: núcleos de desempenho + de eficiência)
  Compilador e versão ...... <gcc ou gcc-NN, saída de gcc --version>
CUDA e sequencial de comparação (Google Colab):
  GPU ...................... Tesla T4 (sm_75)
  CUDA (nvcc) .............. <versão, saída de nvcc --version>
  CPU do Colab ............. <modelo, saída de lscpu>

4. COMO COMPILAR E EXECUTAR
---------------------------
Compilar:
  make seq     # gcc -O3 -Wall -fopenmp -o kmeans_seq kmeans_seq.c -lm
               # (-fopenmp só para o relógio omp_get_wtime; a sequencial não tem #pragma)
  make omp     # gcc -O3 -Wall -fopenmp -o kmeans_omp kmeans_omp.c -lm
  make cuda    # nvcc -O3 -arch=sm_75 -o kmeans_cuda kmeans_cuda.cu
  No Mac, o clang da Apple não tem OpenMP: instale o gcc do Homebrew
  (brew install gcc) e passe o compilador, por exemplo: make omp CC=gcc-15
Executar:  ./kmeans_X <arquivo> <K> <max_iter> [n_pontos_max]
  ./kmeans_seq  dados/USCensus1990.data.txt 20 50
  OMP_NUM_THREADS=8 ./kmeans_omp dados/USCensus1990.data.txt 20 50
  ./kmeans_cuda dados/USCensus1990.data.txt 20 50
  ./run_omp.sh dados/USCensus1990.data.txt     # seq + OpenMP 1,2,4,8,16,32 threads
Teste rápido: ./kmeans_seq dados/USCensus1990.data.txt 20 10 100000
  (Windows sem WSL: run_omp.bat dados\USCensus1990.data.txt)
Passo a passo completo (Windows com WSL ou MSYS2, Mac, Colab): ver COMO_RODAR.txt.
Saída das três versões: tempo de leitura, tempo do laço do K-means (sem I/O),
SSE final (soma das distâncias ao quadrado) e pontos por cluster. As três devem
dar o mesmo SSE (diferença relativa < 1e-3) e contagens iguais ou quase.

5. COMO FOI PARALELIZADO
------------------------
Todas as versões usam o mesmo LCG com semente 42 para escolher os centróides
iniciais, float para pontos/centróides e double para as somas dos centróides.

OpenMP (kmeans_omp.c): trechos marcados com // [PARALELO].
  - Atribuição: #pragma omp for schedule(static). Cada ponto é independente
    (só lê os centróides e escreve em rotulo[i]).
  - Atualização: cada thread acumula em vetores LOCAIS (soma_local, cont_local)
    e depois os junta no global dentro de um #pragma omp critical (K*D somas por
    thread). Escrever direto no vetor global causaria condição de corrida;
    atomic a cada soma seria bem mais lento (milhões de operações atômicas).
  - A divisão soma/contagem (K*D contas) fica sequencial.
CUDA (kmeans_cuda.cu): pontos copiados para a GPU uma única vez.
  - Kernel atribuir: 1 thread por ponto, blocos de 256, centróides na memória
    compartilhada (K*D*4 = 5.440 B).
  - Kernel acumular: 1 thread por ponto, com atomicAdd direto nas somas (double) e
    nos contadores (int) globais. O atomicAdd evita a condição de corrida entre
    threads que somam no mesmo cluster.
  - Kernel dividir: 1 thread por (cluster, dimensão). Centróides ficam na GPU.
  - Tempo medido com cudaEvent (laço) e também o total com cópias host<->device.

6. TEMPOS E SPEEDUP (média de 3 execuções, só o laço do K-means)
----------------------------------------------------------------
Máquina CPU (seu PC):
  Versão              Tempo (s)   Speedup vs sequencial
  Sequencial          XX.XX       1.00
  OpenMP  1 thread    XX.XX       X.XX
  OpenMP  2 threads   XX.XX       X.XX
  OpenMP  4 threads   XX.XX       X.XX
  OpenMP  8 threads   XX.XX       X.XX
  OpenMP 16 threads   XX.XX       X.XX
  OpenMP 32 threads   XX.XX       X.XX
Colab (GPU T4):
  Sequencial (Colab)  XX.XX       1.00
  CUDA                XX.XX       X.XX   (total com cópias: XX.XX s)

Análise (preencher com os números medidos):
  - O ganho cresce com o número de threads enquanto houver núcleos físicos livres.
    Ele não é linear: parte do trabalho é sequencial (divisão dos centróides,
    junção dos vetores locais, criação das threads a cada iteração), o que limita
    o speedup pela Lei de Amdahl, e a memória é compartilhada entre os núcleos.
  - Com mais threads do que núcleos lógicos (oversubscription, ex.: 16/32 threads
    em CPU com menos núcleos) o ganho estabiliza ou cai.
  - Em CUDA, os pontos são copiados uma vez e a cópia é amortizada pelas 50
    iterações; por isso o "tempo total" fica próximo do tempo do laço.

7. PREPARAÇÃO PARA A ENTREVISTA (perguntas prováveis)
-----------------------------------------------------
- O que é o K-means e quando converge? Agrupa pontos em K clusters alternando
  atribuição ao centróide mais próximo e recálculo da média. Converge quando as
  atribuições não mudam mais (pode ser em mínimo local; depende da inicialização).
- Por que a atribuição é a parte cara? Para cada um dos N pontos calcula K
  distâncias de D dimensões: N*K*D. A atualização é só N*D.
- Por que a atribuição paraleliza trivialmente e a atualização não? Na atribuição
  cada ponto escreve só no seu rotulo[i]. Na atualização muitos pontos somam no
  mesmo centróide: duas threads fazendo soma[c] += x ao mesmo tempo perdem
  atualizações (condição de corrida).
- Vetores locais vs atomic vs critical? critical serializa (só uma thread por vez);
  atomic por soma gera N*D operações atômicas disputadas; vetores locais deixam
  cada thread somar sem conflito e só a junção final (K*D por thread) é protegida.
- Por que memória compartilhada para os centróides na GPU? Todas as threads do
  bloco leem os mesmos K*D valores várias vezes; copiar uma vez da memória global
  (lenta) para a compartilhada (rápida) evita milhões de leituras lentas.
- Por que atomicAdd no kernel acumular? Pela mesma condição de corrida, na GPU:
  várias threads somam no mesmo cluster ao mesmo tempo, e o atomicAdd garante que
  cada soma é feita por inteiro, sem perder valores.
- Por que medir sem I/O? Ler o arquivo é lento e igual em todas as versões; o que
  queremos comparar é o algoritmo paralelizado.
- Por que o speedup não é linear? Amdahl (parte sequencial), largura de banda de
  memória, custo de criar threads/sincronizar, e oversubscription além dos núcleos.
- Por que double nas somas? Somar milhões de float perde precisão; double evita.
