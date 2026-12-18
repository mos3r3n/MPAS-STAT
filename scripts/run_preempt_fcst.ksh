#!/bin/ksh
#####################################
# DIRECTIVES:
#PBS -N mpas_preempt
#PBS -o mpas_preempt.out
#PBS -e mpas_preempt.err
#PBS -l walltime=3:00:00
#PBS -j oe
#PBS -k eod
#PBS -P your_project_id
#PBS -m ae
#PBS -l select=1:ncpus=4:mpiprocs=1:mem=64GB

set -e
set -u
set -o pipefail

#####################################
# Preemptive update of extended ENSEMBLE forecasts (docs/guide/preempt.md).
#
# For every forecast init time and lead, the member forecasts are updated
# with the observations of the first DA cycle after the init time, and
# written as experiment <exp_name>_preempt:
#
#   <main_dir>/<exp>/ExtendedFC/<init>/mem<NNN>/mpasout.<valid>.nc     read
#   <main_dir>/<exp>/CyclingDA/<init+cycling>/dbOut/obsout_da_*.h5     read
#   <main_dir>/<exp>_preempt/ExtendedFC/<init>/mem<NNN>/mpasout.<valid>.nc   written
#
# Verify it afterwards with run_verify_model_fcst.ksh, setting
# exp_name=<exp>_preempt and forecast_type=ensemble.
#####################################

#####################################
# Experiment
#####################################

export exp_name=exp_letkf
export out_exp_name=${exp_name}_preempt

export ini_date=2024091700
export end_date=2024092700

# Hours between forecast init times
export forecast_init_interval=6

# DA cycle length. The observations used are those of <init + cycling_interval>.
export cycling_interval=6

export forecast_length=24
export forecast_interval=6

#####################################
# Python environment
#####################################

# Conda activation hooks may read unset variables.
set +u
# source /path/to/miniconda3/etc/profile.d/conda.sh
# conda activate mpas_mesh
set -u

#####################################
# Directories
#####################################

export main_dir=/path/to/regional_mpasjedi
export init_dir=/path/to/ExternalAnalyses
export mesh_prefix='x1.522172'

export package_dir=/path/to/MPAS-STAT
export PYTHONPATH="${package_dir}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Edit the sensors and localization in this file (or point to your own copy).
export config_template=${package_dir}/configs/preempt_input.yaml

export nMember=30
export nProcesses=4
export ens_prefix="mem"
export ens_digits="03"

#####################################
# Main loop
#####################################

idate=${ini_date}

while [[ ${idate} -le ${end_date} ]]; do

    day=$(echo ${idate} | cut -c1-8)
    hour=$(echo ${idate} | cut -c9-10)

    obs_date=$(date -d "${day} ${hour} + ${cycling_interval} hours" "+%Y%m%d%H")
    gridFile="${init_dir}/${idate}/${mesh_prefix}.init.$(date -d "${day} ${hour}" "+%Y-%m-%d_%H.00.00").nc"
    obsFile="${main_dir}/${exp_name}/CyclingDA/${obs_date}/dbOut/obsout_da_{obs}.h5"

    lead=${forecast_interval}

    while [[ ${lead} -le ${forecast_length} ]]; do

        # Leads before the observation time cannot be updated.
        if [[ ${lead} -ge ${cycling_interval} ]]; then

            valid=$(date -d "${day} ${hour} + ${lead} hours" "+%Y-%m-%d_%H.00.00")
            member="ExtendedFC/${idate}/${ens_prefix}{:${ens_digits}d}/mpasout.${valid}.nc"
            run_dir="${main_dir}/${out_exp_name}/ExtendedFC/${idate}/f$(printf '%03d' ${lead})"

            mkdir -p "${run_dir}"
            cd "${run_dir}"

            echo "Init ${idate}, observations ${obs_date}, lead ${lead} h, valid ${valid}"

            sed -e "s|^obs_summary_file: obsSummaryFile|obs_summary_file: ${run_dir}/preempt_obs_fit.csv|" \
                -e "s|^forecast_file: forecastFile|forecast_file: ${main_dir}/${exp_name}/${member}|" \
                -e "s|^output_file: outputFile|output_file: ${main_dir}/${out_exp_name}/${member}|" \
                -e "s|^grid_file: gridFile|grid_file: ${gridFile}|" \
                -e "s|^  - obsFile|  - ${obsFile}|" \
                -e "s|^n_member: nMember|n_member: ${nMember}|" \
                -e "s|^hours_after_obs: hoursAfterObs|hours_after_obs: $((lead - cycling_interval))|" \
                -e "s|^n_processes: nProcesses|n_processes: ${nProcesses}|" \
                "${config_template}" > preempt.yaml

            if ! python -m mpas_stat.cli.preempt -c preempt.yaml > preempt.log 2>&1; then
                echo "ERROR: preemptive update failed, see ${run_dir}/preempt.log"
                exit 1
            fi

        fi

        lead=$((lead + forecast_interval))

    done

    idate=$(date -d "${day} ${hour} + ${forecast_init_interval} hours" "+%Y%m%d%H")

done

echo "Preemptive forecasts completed"
