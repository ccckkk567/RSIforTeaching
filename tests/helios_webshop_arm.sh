#!/bin/bash
# Offline submission test with fake Slurm commands. Run from the repository root.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp"/{scripts/helios,configs/local,bin,logs/helios,webshop-arm-base/{control,3.10}/bin}
cp scripts/helios/webshop-arm.sh "$tmp/scripts/helios/"
cd "$tmp"
touch scripts/helios/cpu-modules.sh configs/local/{runtime,webshop-runtime}.sh
export USER=test PATH="$PWD/bin:$PATH" WORK=$PWD RSI_DATA=$PWD RSI_CPU_VENV=$PWD WEBSHOP_ROOT=$PWD/webshop
export RSI_ARM_SIF=$PWD RSI_ARM_ENV=$PWD RSI_CREDENTIALS_FILE=$PWD
for f in webshop-arm-base/{control,3.10}/bin/python; do echo '#!/bin/bash' >"$f"; done
chmod +x webshop-arm-base/{control,3.10}/bin/python
cat >bin/python <<'END'
#!/bin/bash
echo "$PWD/${!#}"
END
cat >bin/squeue <<'END'
#!/bin/bash
cat queue
END
cat >bin/sbatch <<'END'
#!/bin/bash
echo "$*" >> calls
wc -l < calls
END
printf '#!/bin/bash\nexit 0\n' >bin/flock
chmod +x bin/*
touch queue
bash scripts/helios/webshop-arm.sh >/dev/null
test ! -f calls
bash scripts/helios/webshop-arm.sh --submit
test "$(grep -c -- '--nodes=1 .*--gres=gpu:1' calls)" = 7
test "$(grep -c -- '--dependency=' calls)" = 1
grep -q -- '--dependency=afterok:1:2:3 ' calls
test "$(grep -c 'RSI_CREDENTIALS_FILE' calls)" = 5
printf 'rsi-wx4r2 123\nrsi-wb4 456+0\nrsi-wb4 456+1\n' >queue
mkdir -p expert_sft/round_001
echo '{}' >expert_sft/round_001/collection.json
: >calls
bash scripts/helios/webshop-arm.sh --submit
test "$(wc -l < calls)" = 4
grep -q -- '--dependency=afterok:123:1 ' calls
set -- collect-expert --config c --local l --student s --round 2
[[ ${@: -2:1} == --round && ${!#} =~ ^[123]$ ]]
test "$(echo "${@:2:$#-3}")" = "--config c --local l --student s"
echo passed
