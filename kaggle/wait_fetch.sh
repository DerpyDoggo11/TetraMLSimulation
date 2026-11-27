#!/usr/bin/env bash
# Wait for a Kaggle job to finish, then download its outputs.  Usage: ./wait_fetch.sh out2 [kernel-slug]
K="/c/Users/vrs18/AppData/Local/Packages/PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0/LocalCache/local-packages/Python313/Scripts/kaggle.exe"
cd "$(dirname "$0")"
until s=$("$K" kernels status vaughnrs/${2:-tetrasnake-rl} 2>&1); echo "$s" | grep -qiE "complete|error|cancel"; do sleep 30; done
echo "$s"
mkdir -p "$1" && cd "$1" && "$K" kernels output vaughnrs/${2:-tetrasnake-rl} -p . >/dev/null 2>&1
tail -25 log.txt
