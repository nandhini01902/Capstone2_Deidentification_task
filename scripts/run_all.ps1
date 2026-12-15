# End-to-end synthetic benchmark. Run from the project root.
param([string] $OutputDirectory = "reports")
$ErrorActionPreference = "Stop"
deid evaluate --out $OutputDirectory --data data/benchmark --images 30 --seed 41
exit $LASTEXITCODE
