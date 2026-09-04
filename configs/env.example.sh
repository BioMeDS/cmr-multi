# Machine-specific paths for the CMR-MULTI pipeline.
#
#   cp configs/env.example.sh configs/env.sh   # edit, then:
#   source configs/env.sh
#
# configs/default.yaml reads these; nothing in the repository hardcodes a path.
# Only CMR_ROOT and CMR_DATA_ROOT are normally needed — the rest derive from
# CMR_ROOT unless you override them individually.

# Where the pipeline keeps its working data. nnU-Net writes tens of GB here
# (unpacked training arrays, checkpoints), so choose a volume with room --
# not necessarily the same disk as this checkout.
export CMR_ROOT="${HOME}/cmr"

# Released challenge training data: contains CINE_MULTI/ and LGE_MULTI/.
export CMR_DATA_ROOT="${CMR_ROOT}/data/train"

# Released validation set: <seq>_MULTI/<VIEW>_VAL/{image,anno}.
# Only needed for inference and scoring.
export CMR_VAL_ROOT="${CMR_ROOT}/cmr_val"

# This checkout. Defaults to the working directory, so it is usually
# unnecessary unless you run the scripts from elsewhere.
export CMR_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- optional overrides -------------------------------------------------
# Set these only to split the working data across volumes.
# export CMR_RAW="${CMR_ROOT}/nnunet_v1/nnUNet_raw_data_base"
# export CMR_PREPROCESSED="${CMR_ROOT}/nnunet_v1/preprocessed"
# export CMR_RESULTS="${CMR_ROOT}/nnunet_v1/results"
# export CMR_OUTPUT="${CMR_PROJECT_ROOT}/outputs"
# export CMR_LOGS="${CMR_PROJECT_ROOT}/logs"

# Activate the environment holding torch and the MedNeXt fork
# (pip install -e ./mednext). Adjust if yours lives elsewhere.
if [ -f "${CMR_ROOT}/venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${CMR_ROOT}/venv/bin/activate"
fi
