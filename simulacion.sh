#!/bin/bash
# Simulacion del Capitulo IV (Experimentacion) en Ubuntu, paso a paso
# Uso: bash simulacion.sh
set -e
cd "$(dirname "$0")"
pausa() { echo; read -rp ">>> Enter para continuar: " _; clear; }
titulo() { echo "=================================================================="; echo "  $1"; echo "=================================================================="; }

[ -d venv_alumno ] || { python3 -m venv venv_alumno; source venv_alumno/bin/activate; pip install -q -r requirements.txt; }
source venv_alumno/bin/activate
clear

titulo "0. ENTORNO DE EJECUCION"
grep PRETTY_NAME /etc/os-release | cut -d= -f2
echo "Kernel: $(uname -r)"
echo "Python: $(python3 --version)"
echo "CPU: $(nproc) hilos | RAM: $(free -h | awk '/Mem/{print $2}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "GPU: no disponible (se usara CPU)"
pausa

titulo "1. DESCARGA Y LIMPIEZA DEL DATASET (1_setup_data.py)"
# Se conserva el dataset crudo si ya existe (la demo funciona sin internet); se rehace la limpieza
rm -f data/huascaran_limpio.csv data/reporte_limpieza.txt
python3 1_setup_data.py
pausa

titulo "2. REPORTE DE LIMPIEZA (data/reporte_limpieza.txt)"
cat data/reporte_limpieza.txt
pausa

titulo "3. ENTRENAMIENTO LSTM Y GRU Y COMPARACION (2_train.py)"
python3 2_train.py 2>&1 | grep -v -i "warn"
pausa

titulo "4. ARCHIVOS GENERADOS"
ls -lh data outputs
echo
echo "Graficos: outputs/curvas_aprendizaje.png y outputs/viento_real_vs_predicho.png"
