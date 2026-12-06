#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/nlp1
cd "${PROJECT_HOME}"
FOLD=0  
PARAPHRASE_MODEL="DipperParaphraser"
INPUT_PATH="part3/data/cross_validation_sets.pkl"
OUTPUT_PATH="part3/data/paraphrases"
NUM_SAMPLES_PER_CLASS=20

echo "Activating environment"
#Add the path to the virtual environment you have created
source ${PROJECT_HOME}/.venv/bin/activate

export NLTK_DATA=${HOME}/nltk_data
hf download kalpeshk2011/dipper-paraphraser-xxl --exclude "*.bin"

echo "Starting paraphrasing"
python3 part3/utils/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'
