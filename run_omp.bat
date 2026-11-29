@echo off
rem Roda a sequencial e a OpenMP (1,2,4,8,16,32 threads), 3 vezes cada, e calcula a media.
rem Igual ao run_omp.sh, para Windows sem WSL (gcc do MSYS2 no PATH).
rem Uso: run_omp.bat dados\USCensus1990.data.txt [K] [max_iter] [n_pontos_max]
rem Usa kmeans_seq.exe e kmeans_omp.exe se ja estiverem compilados; senao compila com gcc.
setlocal EnableDelayedExpansion

set "ARQ=%~1"
if "%ARQ%"=="" set "ARQ=dados\USCensus1990.data.txt"
set "K=%~2"
if "%K%"=="" set "K=20"
set "ITER=%~3"
if "%ITER%"=="" set "ITER=50"
set "MAXP=%~4"
if "%MAXP%"=="" set "MAXP=0"
set "SAIDA=resultados\resultados_omp_win.txt"
set "BRUTA=resultados\saida_bruta_win.txt"

if not exist resultados mkdir resultados
if not exist kmeans_seq.exe gcc -O3 -Wall -fopenmp -o kmeans_seq.exe kmeans_seq.c -lm
if not exist kmeans_omp.exe gcc -O3 -Wall -fopenmp -o kmeans_omp.exe kmeans_omp.c -lm
if not exist kmeans_seq.exe goto :erro
if not exist kmeans_omp.exe goto :erro

rem --- Informacoes da maquina (anote no readme e nos cabecalhos) ---
echo Resultados OpenMP> "%SAIDA%"
call :registrar CPU: %PROCESSOR_IDENTIFIER%
call :registrar Nucleos logicos: %NUMBER_OF_PROCESSORS%
call :registrar Arquivo=%ARQ% K=%K% iter=%ITER% n_max=%MAXP% reps=3

call :media kmeans_seq.exe 0
set "SEQ_MS=%MEDIA_MS%"
call :formatar T_SEQ %SEQ_MS%
call :registrar Sequencial: %T_SEQ% s

for %%P in (1 2 4 8 16 32) do call :omp %%P

echo Saida completa em %BRUTA%; resumo em %SAIDA%
exit /b 0

:erro
echo Erro: nao consegui compilar. Confira se o gcc (MSYS2) esta no PATH.
exit /b 1

rem ---------------------------------------------------------------
rem :omp P  -> roda a OpenMP com P threads e mostra tempo e speedup
:omp
call :media kmeans_omp.exe %1
call :formatar T_OMP %MEDIA_MS%
set /a SP=SEQ_MS*100/MEDIA_MS
set /a SPI=SP/100
set /a SPF=100+SP%%100
call :registrar OpenMP %1 threads: %T_OMP% s (speedup %SPI%.!SPF:~1!)
goto :eof

rem :media PROGRAMA THREADS -> roda 3 vezes (THREADS=0 para a sequencial)
rem e deixa a media do "Tempo kmeans" em milissegundos em MEDIA_MS
:media
set /a SOMA=0
for /l %%r in (1,1,3) do (
    if "%~2"=="0" (
        "%~1" "%ARQ%" %K% %ITER% %MAXP% > resultados\ultima_saida.txt
    ) else (
        "%~1" "%ARQ%" %K% %ITER% %MAXP% %~2 > resultados\ultima_saida.txt
    )
    type resultados\ultima_saida.txt >> "%BRUTA%"
    for /f "tokens=3" %%t in ('findstr /c:"Tempo kmeans" resultados\ultima_saida.txt') do call :somar %%t
)
set /a MEDIA_MS=SOMA/3
if %MEDIA_MS% LEQ 0 set /a MEDIA_MS=1
goto :eof

rem :somar 12.345 -> soma 12345 (milissegundos) em SOMA
:somar
for /f "tokens=1,2 delims=." %%a in ("%1") do (
    set /a FR=1%%b-1000
    set /a SOMA=SOMA+%%a*1000+FR
)
goto :eof

rem :formatar VARIAVEL MS -> grava em VARIAVEL o tempo em segundos com 2 casas
:formatar
set /a CS=(%2+5)/10
set /a SI=CS/100
set /a SF=100+CS%%100
set "%~1=!SI!.!SF:~1!"
goto :eof

rem :registrar TEXTO -> mostra na tela e acrescenta no arquivo de resumo
:registrar
echo %*
>> "%SAIDA%" echo %*
goto :eof
