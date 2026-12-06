#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${HOME}/nlp1
cd "${PROJECT_HOME}"
FOLD=0
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct-ft-lora"
INPUT_SWAP_PATH="part3/data/gender_swap_set.pkl"
OUTPUT_SWAP_PATH="part3/predictions/gender_swap"
ADAPTER_PATH="part3/lora-models"

echo "Activating environment"
#Add the path to the virtual environment you have created
source ${PROJECT_HOME}/.venv/bin/activate

echo "Executing python script"

# In order to generate the gender swap predictions
python3 part3/utils/generate.py \
  --fold "${FOLD}" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_SWAP_PATH}" \
  --output_path "${OUTPUT_SWAP_PATH}" \
  --adapter_path "${ADAPTER_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
