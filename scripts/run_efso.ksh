#!/bin/ksh
#####################################
# DIRECTIVES:
#PBS -N mpas_efso
#PBS -o mpas_efso.out
#PBS -e mpas_efso.err
#PBS -l walltime=3:00:00
#PBS -j oe
#PBS -k eod
#PBS -P your_project_id
#PBS -m ae
#PBS -l select=2:ncpus=64:mpiprocs=8:ompthreads=1:mem=400GB

set -e
set -u
set -o pipefail

#####################################
# EFSO for every analysis of a cycling LETKF (docs/guide/efso.md).
#
# T = analysis time, V = T + forecast_length. Method "ensemble" reads
#   <exp>/ExtendedFC/<T>/mem<NNN>/mpasout.<V>.nc                 from the analysis members
#   <exp>/ExtendedFC/<T-cycling>/mem<NNN>/mpasout.<V>.nc         averaged: from the background
#   <exp>/CyclingDA/<T>/dbOut/obsout_da_<obs>.h5, ..._ana.h5     background and analysis HofX
# Method "preemptive" needs only the second and the background obsout files.
# The verifying analysis is <init_dir>/<V>/<mesh>.init.<V>.nc.
#
# Writes <exp>/EFSO/<T>/efso.<T>.nc for mpas-stat-efso-plot.
#####################################

export exp_name=exp_letkf
export method=ensemble                 # ensemble | preemptive

export ini_date=2024091706
export end_date=2024092700
export cycling_interval=6
export forecast_length=6               # hours from the analysis to the verification

export main_dir=/path/to/regional_mpasjedi
export init_dir=/path/to/ExternalAnalyses
export mesh_prefix='x1.522172'

export package_dir=/path/to/MPAS-STAT
export PYTHONPATH="${package_dir}/src${PYTHONPATH:+:${PYTHONPATH}}"
export config_template=${package_dir}/configs/efso_input.yaml

export nMember=30
export nRanks=16                       # select x mpiprocs; more ranks than members do not read faster
export nProcesses=8                    # per rank; they share the rank's memory
export OMP_NUM_THREADS=1
export launcher="mpiexec -n ${nRanks}" # "" to run without MPI

# Conda activation hooks may read unset variables.
set +u
# source /path/to/miniconda3/etc/profile.d/conda.sh
# conda activate mpas_mesh
set -u

file_date() { date -d "$1" "+%Y-%m-%d_%H.00.00"; }

idate=${ini_date}

while [[ ${idate} -le ${end_date} ]]; do

    now="$(echo ${idate} | cut -c1-8) $(echo ${idate} | cut -c9-10)"
    previous=$(date -d "${now} - ${cycling_interval} hours" "+%Y%m%d%H")
    verify=$(date -d "${now} + ${forecast_length} hours" "+%Y%m%d%H")
    valid=$(file_date "${now} + ${forecast_length} hours")

    from_analysis="${main_dir}/${exp_name}/ExtendedFC/${idate}/mem{:03d}/mpasout.${valid}.nc"
    from_background="${main_dir}/${exp_name}/ExtendedFC/${previous}/mem{:03d}/mpasout.${valid}.nc"
    verification="${init_dir}/${verify}/${mesh_prefix}.init.${valid}.nc"
    obs="${main_dir}/${exp_name}/CyclingDA/${idate}/dbOut/obsout_da_{obs}"
    run_dir="${main_dir}/${exp_name}/EFSO/${idate}"

    if [[ "${method}" == "ensemble" ]]; then
        members=${from_analysis}
        analysis_obs="[${obs}_ana.h5]"
    else
        members=${from_background}
        analysis_obs="null"
    fi

    mkdir -p "${run_dir}"
    cd "${run_dir}"
    echo "Analysis ${idate}, verification ${verify}"

    # Double quotes, because "{" is special inside a YAML list.
    sed -e "s#^method: ensemble#method: ${method}#" \
        -e "s#^forecast_file: forecastFile#forecast_file: ${members}#" \
        -e "s#^n_member: nMember#n_member: ${nMember}#" \
        -e "s#^verification_file: verificationFile#verification_file: ${verification}#" \
        -e "s#^background_forecast: backgroundFile#background_forecast: ${from_background}#" \
        -e "s#^grid_file: gridFile#grid_file: ${verification}#" \
        -e "s#^obs_files: .obsFile.#obs_files: [\"${obs}.h5\"]#" \
        -e "s#^analysis_obs_files: .analysisObsFile.#analysis_obs_files: $(echo ${analysis_obs} | sed 's#\[\(.*\)\]#["\1"]#')#" \
        -e "s#^hours_after_obs: hoursAfterObs#hours_after_obs: ${forecast_length}#" \
        -e "s#^output_file: outputFile#output_file: ${run_dir}/efso.$(file_date "${now}").nc#" \
        -e "s#^summary_file: summaryFile#summary_file: ${run_dir}/efso_summary.csv#" \
        -e "s#^n_processes: nProcesses#n_processes: ${nProcesses}#" \
        "${config_template}" > efso.yaml

    if ! ${launcher} python -m mpas_stat.cli.efso -c efso.yaml > efso.log 2>&1; then
        echo "ERROR: EFSO failed, see ${run_dir}/efso.log"
        exit 1
    fi

    idate=$(date -d "${now} + ${cycling_interval} hours" "+%Y%m%d%H")

done

echo "EFSO completed"
