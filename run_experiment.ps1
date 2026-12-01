$ErrorActionPreference = 'Stop'

python verify_environment.py
python inspect_dataset.py
python prepare_data.py
python train_baseline.py
python train_textcnn.py
python train_bilstm.py
python evaluate_final.py
python report_final.py

Write-Output 'Experiment completed. See reports/final/ for the frozen evaluation and figures.'
