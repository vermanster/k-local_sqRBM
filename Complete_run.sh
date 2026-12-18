#!/bin/sh
#PBS -N sqRBM_final_2
#PBS -q gpu
#PBS -e Run_logs/error.err
#PBS -o Run_logs/output.out
#PBS -l walltime=500:00:00
#PBS -l nodes=newton-gpu01:ncpus=20

cd $PBS_O_WORKDIR

# ---------------------------------------------------------------
# Timing helpers (POSIX sh compatible)
# ---------------------------------------------------------------
TIMELOG=Run_logs/timings.log
: > "$TIMELOG"   # clear log from previous runs

fmt() { printf '%02d:%02d:%02d' $(($1/3600)) $(($1%3600/60)) $(($1%60)); }
start_timer() { T0=$(date +%s); }
stop_timer() {  # usage: stop_timer "label" exit_status
    status=$2
    el=$(( $(date +%s) - T0 ))
    if [ "$status" -eq 0 ]; then res="OK"; else res="FAILED (exit $status)"; fi
    echo "[TIMING] $1: $(fmt $el)  $res" | tee -a "$TIMELOG"
}

JOB_START=$(date +%s)
echo "[TIMING] Job started: $(date)" | tee -a "$TIMELOG"

# ---------------------------------------------------------------
# Environment
# ---------------------------------------------------------------
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1

cat $PBS_NODEFILE > Run_logs/pbs_nodes1

. /etc/profile.d/modules.sh
module load python3/3.10.9

unset PYTHONPATH

source ~/venvs/jax/bin/activate

module load julia/1.11.5

# ---------------------------------------------------------------
# Fig. 3: data generation
# ---------------------------------------------------------------
#start_timer
#julia fig3_Data_generator.jl
#stop_timer "Fig 3 (data generation)" $?

# ---------------------------------------------------------------
# Fig. 4 and Fig. 10: benchmark datasets
# ---------------------------------------------------------------
start_timer
python fig4_train_datasets.py --workers 20 && python fig4_graph_datasets.py
stop_timer "Fig 4" $?

start_timer
python fig10_train_m.py --workers 20 && python fig10_graph_m.py
stop_timer "Fig 10" $?

# ---------------------------------------------------------------
# Fig. 5: hidden-layer calibration (needs Dataset/Probs_6 ... Probs_12)
# ---------------------------------------------------------------
#start_timer
#python fig5_train_min_m.py && python fig5_graph_min_m.py
#stop_timer "Fig 5" $?

# ---------------------------------------------------------------
# Fig. 6: one training run per panel, then the plot
# ---------------------------------------------------------------
start_timer
rc=0
for n in 8 9 10 11 12; do
    python fig6_train_cttf.py --n $n || rc=$?
done

python fig6_graph_cttf.py || rc=$?
stop_timer "Fig 6" $rc

# ---------------------------------------------------------------
# Fig. 8: classical RBM at the same (n, m), then the comparison
# ---------------------------------------------------------------
start_timer
python fig6_train_cttf.py --n 10 --m 16 --model rbm && python fig8_graphing_threshold_kl.py --n 10 --m 16 
stop_timer "Fig 8" $?

#start_timer
#python fig6_train_cttf.py --n 10 --m 48 --model rbm && python fig8_graph_extra_check.py --n 10 --m 16 --m-rbm 48
#stop_timer "Fig 8 alternative" $?

# ---------------------------------------------------------------
# Fig. 7: hardware cost 
# ---------------------------------------------------------------
#start_timer
#python fig7_simulate.py && python fig7_graph.py
#stop_timer "Fig 7" $?

# ---------------------------------------------------------------
# Fig. 11: sparse run at the same (n, m) and optimizer as the Fig. 6 panel
# ---------------------------------------------------------------
start_timer
python fig6_train_cttf.py --n 10 --connectivity random && 
python fig11_graph_random.py
stop_timer "Fig 11" $?

# ---------------------------------------------------------------
# Total
# ---------------------------------------------------------------
echo "[TIMING] Job finished: $(date)" | tee -a "$TIMELOG"
echo "[TIMING] TOTAL: $(fmt $(( $(date +%s) - JOB_START )))" | tee -a "$TIMELOG"
