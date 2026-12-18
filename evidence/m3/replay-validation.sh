#!/usr/bin/env bash
# Recorded local replay of the selected R0 pair against validation, never the locked tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
export NUTRI_HOME="${NUTRI_HOME:-$HOME/nutri-loop}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$NUTRI_HOME/env/web/bin/python"
umask 077
"$PY" -u - <<'PY'
import sys,subprocess,tempfile,shutil,os,json,zipfile,time,fcntl
from pathlib import Path
from scripts.assets import HOME,sha
from nutri.train.supervise import atomic_json
from nutri.studio.reference import now
from nutri.train.pair import read_card
loc=HOME/"audit/m3"
m=json.loads((loc/"milestone.json").read_text())
assert m["completed"] and m["feedback"]["status"]=="reviewed"
model=m["validation"]["chosen_model"]
card=read_card(model)
record=next(row for row in json.loads((loc/"baseline-validation.json").read_text())["models"] if row["model"]==model)
with tempfile.TemporaryDirectory(dir=HOME/'m3') as t:
    run=Path(t)
    def copy(rel):
        dst=run/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(HOME/rel,dst)
        assert sha(dst)==sha(HOME/rel)
        return dst
    # The source archive, model cards and weights are pinned, no current working tree modules.
    archive=copy("registry/code/"+card["source"]["commit"]+"/code.zip")
    assert sha(archive)==card["source"]["sha256"]
    with zipfile.ZipFile(archive) as z:z.extractall(run/"src")
    for k,v in record["code"].items():assert sha(run/"src"/k)==v
    for rel in ("env","vendor","weights"):
        (run/rel).symlink_to(HOME/rel,target_is_directory=True)
    for rel in ("card.json","dict.txt"):copy("registry/models/"+model+"/"+rel)
    for item in card["weights"].values():copy(item["path"])
    # Validation only. Frozen partition files contain identifiers and digests, never answers.
    copy("audit/m2/milestone.json")
    copy("audit/m2/reference-receipt.json")
    copy("m2/private/frozen/manifest.json")
    shutil.copytree(HOME/'m2/private/frozen/parts',run/'m2/private/frozen/parts')
    shutil.copytree(HOME/'data/validation'/card["split"],run/'data/validation'/card["split"])
    assert not (run/'evaluation').exists() and not (run/'data/versions').exists()
    with (HOME/"audit/gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=dict(os.environ,NUTRI_HOME=str(run),PYTHONPATH=str(run/'src'),CUDA_VISIBLE_DEVICES='',
                 NVIDIA_VISIBLE_DEVICES='void',YOLO_OFFLINE='true',NO_ALBUMENTATIONS_UPDATE='1',
                 YOLO_CONFIG_DIR=str(run/"cache/yolo"),LD_LIBRARY_PATH="/usr/lib/wsl/lib:"+os.environ.get("LD_LIBRARY_PATH",""))
        code="from nutri.experiment.evaluate import evaluate;evaluate('"+model+"')"
        proc=subprocess.run([sys.executable,"-c",code],cwd=run/'src',env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480)
        if proc.returncode:
            print(proc.stdout[-650:])
            for file in (run/"m3/logs").glob("*.log"):print(file.read_text()[-430:])
        proc.check_returncode()
    actual=json.loads((run/"runs/m3"/card["binding"]/"validation/metrics.json").read_text())
    checks={k:actual[k]==record[k] for k in ("model","version","dataset","images","tables_exact","manual_ocr","manual_text","text","ap50","map50","e2e","errors")}
    print("archived source replay",checks,actual["latency"]["elapsed_ms"])
    assert all(checks.values()) and sha(HOME/"runs/m3"/card["binding"]/"validation/predictions.json")==record["outputs_sha256"]
    receipt=dict(when=now(),purpose="isolated_validation_only",training_run=False,code_commit=card["source"]["commit"],code_zip_sha256=sha(archive),dataset=card["dataset"],seed=card["seed"],model=model,validation=record["version"],images=actual["images"],checks=checks,
        training_images_present=False,locked_images_present=False,locked_answers_present=False,
        environment="existing local WSL packages and vendor runtimes",device="gpu:0",
        map50=actual["map50"],text_accuracy=actual["text"]["accuracy"],field_f1=actual["e2e"]["f1"],
        original_latency=record["latency"]["elapsed_ms"],replayed_latency=actual["latency"]["elapsed_ms"])
    atomic_json(loc/"archived-validation-replay.json",receipt)
PY
