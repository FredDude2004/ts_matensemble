
export JOBNAME=parsl.localprovider.1798606805.8160727
set -e
export CORES=$(getconf _NPROCESSORS_ONLN)
[[ "1" == "1" ]] && echo "Found cores : $CORES"
WORKERCOUNT=1
FAILONANY=0
PIDS=""

CMD() {
/home/fred/miniforge3/envs/flux-env/bin/flux start --test-size=4 /home/fred/miniforge3/envs/flux-env/bin/python /home/fred/miniforge3/envs/flux-env/lib/python3.12/site-packages/parsl/executors/flux/flux_instance_manager.py tcp archlinux 45313 --cert-dir /home/fred/Desktop/github.com/FredDude2004/ts_matensemble/flux_002e916b-c80a-4b3a-8980-82aa1207ac59/certificates
}
for COUNT in $(seq 1 1 $WORKERCOUNT); do
    [[ "1" == "1" ]] && echo "Launching worker: $COUNT"
    CMD $COUNT &
    PIDS="$PIDS $!"
done

ALLFAILED=1
ANYFAILED=0
for PID in $PIDS ; do
    wait $PID
    if [ "$?" != "0" ]; then
        ANYFAILED=1
    else
        ALLFAILED=0
    fi
done

[[ "1" == "1" ]] && echo "All workers done"
if [ "$FAILONANY" == "1" ]; then
    exit $ANYFAILED
else
    exit $ALLFAILED
fi
