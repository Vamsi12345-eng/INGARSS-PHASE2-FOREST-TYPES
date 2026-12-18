# run from the repo folder: .\src\run_analysis.ps1
$ErrorActionPreference = "Stop"
python src\1_prepare.py
python src\2_features.py
python src\tuning.py | Out-File -Encoding utf8 results\tuning.txt
python src\3_classify.py
python src\3_classify.py position
python src\3_classify.py local
python src\3_classify.py swapped
python src\4_report.py
