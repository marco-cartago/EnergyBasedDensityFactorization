#!/bin/bash
#SBATCH --partition=lovelace
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:1

cd $SLURM_SUBMIT_DIR

source /share/ai-lab/ltonet/EnergyBasedDensityFactorization/refactor/.ebm_venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"


python3 /share/ai-lab/ltonet/EnergyBasedDensityFactorization/ablation_lfw.py --config ./configs/configFaces2.yaml

