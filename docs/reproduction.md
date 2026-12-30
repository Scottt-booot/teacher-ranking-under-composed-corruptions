# Running the study

## 1. Offline reconstruction

Run the commands in the root README first. NumPy is sufficient for verification. Python 3.12 or newer is recommended. No original Git checkout is required. All paths below start at the extracted project root. Use a fresh environment and keep generated outputs separate from results/.

## 2. Inference

Use a compatible PyTorch and torchvision pair for the target platform. Install Git and run python -m pip install -r requirements.txt in an isolated environment. The pinned RobustBench source is a reconstruction option. The historical setup varied by host and is not fully locked. Confirm both public teacher IDs in src/experiment/dda_config.py before use. The first teacher load may need network access.

Place the [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1/tree/master/datasets) files cifar10.1_v6_data.npy and cifar10.1_v6_labels.npy in src/experiment/data/cifar10.1/. Place the extracted [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) under src/experiment/data/cifar10/cifar-10-batches-py/. The fixed student files must have paths RUN_DIR/S0/S0_best.pt, RUN_DIR/S_A/S_A_best.pt and RUN_DIR/S_AR/S_AR_best.pt. Use only trusted files and compare SHA-256 against checkpoints/checkpoint_manifest.csv.

The following example assumes seed 42 files are under checkpoints/seed42. For additional seeds use the matching seed, directory and unique tag. Use cpu in place of cuda when necessary.

~~~sh
python -c "import os,subprocess,sys; os.environ.update(DDA_TRAIN_SEED='42',DDA_RUN_DIR='checkpoints/seed42'); subprocess.run([sys.executable,'src/experiment/dda_eval.py','--tag','primary42','--device','cuda'],check=True)"
python src/experiment/evaluate_supplemental.py checkpoints/seed42 cifar10_test --out build/test42 --device cuda
~~~

## 3. New training

Run each command once after installing the training dependencies and preparing data. A CUDA device is the default. The smoke stage is a separate reduced run.

~~~sh
python src/experiment/run_pipeline.py smoke --workers 0 --tag check
python src/experiment/run_pipeline.py formal --seed 42 --workers 2 --tag core01
python src/experiment/run_pipeline.py formal --seed 2026 --workers 2 --tag core01
python src/experiment/run_pipeline.py formal --seed 4220 --workers 2 --tag core01
~~~

Use src/experiment/outputs/formal_seed42_core01 and analogous folders as RUN_DIR. Parameters and selection logic live in dda_config.py and dda_train.py. Repeated training may differ numerically. New weights require their own hashes.

## 4. New prediction records

The released summaries stay fixed. For a new three-seed study use python src/statistics/dda_handoff.py init cifar10.1_v6 NEW/manifest.json in an existing NEW directory. Follow its schema for labels.npy, prediction CSVs, hashes and run metadata. Document any shared teacher reference explicitly. Run python src/statistics/dda_handoff.py check NEW/manifest.json and then python src/statistics/dda_cross_seed.py NEW/manifest.json NEW/results. The handoff step is manual. The offline rebuild reads bundled evidence, not new inference folders.
