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


python3 /share/ai-lab/ltonet/EnergyBasedDensityFactorization/refactor/train_faces.py --noise-std 0.005 --gen-steps 100 --epochs 100 --batch-size 64 --no-tc --sample-steps 100 --sample-step-size 10.0

