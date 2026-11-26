#!/usr/bin/env bash
# Serve a marimo notebook as an app from a Slurm GPU node, then print the SSH tunnel and URL to open it from your
# own machine. Usage: notebooks/serve.sh <notebook.py> [hours] [ssh destination of the login node]
set -euo pipefail

notebook=${1:?usage: notebooks/serve.sh <notebook.py> [hours] [user@login-host]}
hours=${2:-2}
login=${3:-$USER@turing.wpi.edu}
name=$(basename "$notebook" .py)

# A random port, so two sessions on one node don't collide
port=$((20000 + RANDOM % 20000))

# Any cluster user can reach the node's port, so require a token. It lives in a private file: on the command line
# it would show in `ps` for everyone on the node
token_file=$HOME/.cache/marimo/token-$port
mkdir -p "$(dirname "$token_file")" logs/notebooks
(umask 077; head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 32 > "$token_file")

# Compute nodes are offline, so models load from the Hugging Face cache
job=$(sbatch --parsable --job-name="marimo-$name" --output="logs/notebooks/$name-%j.out" \
    --partition=short --gres=gpu:1 --cpus-per-task=8 --mem=32G --time="$hours:00:00" \
    --export=ALL,HF_HUB_OFFLINE=1,PYTHONUNBUFFERED=1 \
    --wrap "uv run --group experiments marimo run $notebook --headless --host 0.0.0.0 --port $port \
            --token-password-file $token_file")
log=logs/notebooks/$name-$job.out
echo "submitted job $job ($hours h); waiting for it to start..."

# Wait for a node, then for marimo to start listening
until node=$(squeue -h -j "$job" -o %N) && [ -n "$node" ]; do
    [ -n "$(squeue -h -j "$job" -o %T)" ] || { echo "job $job ended before starting; see $log"; exit 1; }
    sleep 5
done
echo "running on $node; waiting for marimo..."
until grep -q "Network: http://" "$log" 2>/dev/null; do
    [ -n "$(squeue -h -j "$job" -o %T)" ] || { echo "job $job ended; see $log"; tail -n 20 "$log"; exit 1; }
    sleep 3
done

# Login nodes can't resolve compute-node names, so tunnel to the node's address, from marimo's Network line
address=$(grep -o "Network: http://[0-9.]*" "$log" | head -1 | sed 's|.*http://||')

# Relay the port to this login node (localhost only) until the job ends, so VS Code Remote-SSH, which forwards the
# ports of the machine it's connected to, picks it up like a local one
if command -v socat > /dev/null; then
    setsid nohup bash -c "socat TCP-LISTEN:$port,bind=127.0.0.1,fork,reuseaddr TCP:$address:$port & relay=\$!
        while [ -n \"\$(squeue -h -j $job -o %T)\" ]; do sleep 30; done; kill \$relay" > /dev/null 2>&1 < /dev/null &
    relayed="VS Code connected to $(hostname -s): forwards port $port on its own (or add $port in the Ports panel)"
else
    relayed="VS Code: Ports panel > Forward a Port > $address:$port"
fi

cat <<EOF

Forward the port to your machine, either way:
    $relayed
    a terminal on your machine: ssh -N -L $port:$address:$port $login
Then open:
    http://localhost:$port/?access_token=$(cat "$token_file")
(If VS Code forwards to a different local port, use that one in the link.)

Log: $log
Stop it: scancel $job
EOF
