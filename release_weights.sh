#!/usr/bin/env bash
# Wait for the merged weights, verify the merge, then publish to Hugging Face and Kaggle.
set -u
cd /d/ClaudeWorkspace/edith-indic
M=models/merged/EDITH-Indic-2B
until grep -q "Kernel log downloaded" models/merge_dl.log 2>/dev/null || [ -f models/merged/edith-indic-merge.log ]; do sleep 20; done
ls "$M"/*.partial "$M"/*kaggle-partial 2>/dev/null && { echo "partial files left"; exit 1; }
grep -o "merged, weights changed: [A-Za-z]*" models/merged/*.log | head -1
grep -q "merged, weights changed: True" models/merged/*.log || { echo "MERGE NOT VERIFIED"; exit 1; }
ls -la "$M"
echo "== HF upload"
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python hf_release.py model "$M" models/run2 || exit 1
echo "== Kaggle instance"
rm -rf kaggle/kmi_upload && mkdir -p kaggle/kmi_upload/adapter
cp "$M"/* kaggle/kmi_upload/ && cp models/run2/adapter_config.json models/run2/adapter_model.safetensors kaggle/kmi_upload/adapter/
cp kaggle/kmi/model-instance-metadata.json kaggle/kmi_upload/
PYTHONUTF8=1 python -m kaggle models instances create -p kaggle/kmi_upload --dir-mode zip 2>&1 | tail -3
echo "== ALL DONE"
