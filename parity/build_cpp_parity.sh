#!/usr/bin/env bash
# Compile parity/cpp_parity_driver.cpp against an unmodified read-only MathCancer/PhysiCell tree.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF_DIR="${1:-${PHYSICELL_REF_DIR:-}}"
BUILD_DIR="${2:-${SCRIPT_DIR}/build}"
JOBS="${JOBS:-8}"

if [ -z "${REF_DIR}" ] || [ ! -f "${REF_DIR}/core/PhysiCell.h" ]; then
  echo "Usage: $0 /path/to/PhysiCell [build_dir] (or set PHYSICELL_REF_DIR)" >&2
  echo "ERROR: PhysiCell reference directory missing core/PhysiCell.h: ${REF_DIR:-<unset>}" >&2
  exit 1
fi

rm -rf "${BUILD_DIR}/obj"
mkdir -p "${BUILD_DIR}/obj"
CXX="${CXX:-g++}"
CXXFLAGS="-O2 -std=c++11 -fopenmp -m64 -I${REF_DIR} -I${REF_DIR}/BioFVM -I${REF_DIR}/core -I${REF_DIR}/modules"

SRCS=(
  "${REF_DIR}/BioFVM/BioFVM_vector.cpp"
  "${REF_DIR}/BioFVM/BioFVM_mesh.cpp"
  "${REF_DIR}/BioFVM/BioFVM_microenvironment.cpp"
  "${REF_DIR}/BioFVM/BioFVM_solvers.cpp"
  "${REF_DIR}/BioFVM/BioFVM_matlab.cpp"
  "${REF_DIR}/BioFVM/BioFVM_utilities.cpp"
  "${REF_DIR}/BioFVM/BioFVM_basic_agent.cpp"
  "${REF_DIR}/BioFVM/BioFVM_MultiCellDS.cpp"
  "${REF_DIR}/BioFVM/BioFVM_agent_container.cpp"
  "${REF_DIR}/BioFVM/pugixml.cpp"
  "${REF_DIR}/core/PhysiCell_phenotype.cpp"
  "${REF_DIR}/core/PhysiCell_cell_container.cpp"
  "${REF_DIR}/core/PhysiCell_standard_models.cpp"
  "${REF_DIR}/core/PhysiCell_cell.cpp"
  "${REF_DIR}/core/PhysiCell_custom.cpp"
  "${REF_DIR}/core/PhysiCell_utilities.cpp"
  "${REF_DIR}/core/PhysiCell_constants.cpp"
  "${REF_DIR}/core/PhysiCell_basic_signaling.cpp"
  "${REF_DIR}/core/PhysiCell_signal_behavior.cpp"
  "${REF_DIR}/core/PhysiCell_rules.cpp"
  "${REF_DIR}/modules/PhysiCell_SVG.cpp"
  "${REF_DIR}/modules/PhysiCell_pathology.cpp"
  "${REF_DIR}/modules/PhysiCell_MultiCellDS.cpp"
  "${REF_DIR}/modules/PhysiCell_various_outputs.cpp"
  "${REF_DIR}/modules/PhysiCell_pugixml.cpp"
  "${REF_DIR}/modules/PhysiCell_settings.cpp"
  "${REF_DIR}/modules/PhysiCell_geometry.cpp"
  "${SCRIPT_DIR}/cpp_parity_driver.cpp"
)

OBJS=()
pids=()
for src in "${SRCS[@]}"; do
  base="$(basename "${src}" .cpp)"
  obj="${BUILD_DIR}/obj/${base}.o"
  OBJS+=("${obj}")
  if [ ! -f "${obj}" ] || [ "${src}" -nt "${obj}" ]; then
    ${CXX} ${CXXFLAGS} -c "${src}" -o "${obj}" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "${JOBS}" ]; then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  fi
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

OUT_BIN="${BUILD_DIR}/cpp_parity_driver"
${CXX} ${CXXFLAGS} "${OBJS[@]}" -o "${OUT_BIN}"
echo "BUILT ${OUT_BIN}"
