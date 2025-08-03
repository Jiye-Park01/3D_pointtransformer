#!/bin/sh

export PYTHONPATH=./
eval "$(conda shell.bash hook)"
PYTHON=python
python exp/autoencoder/pointtransformer_autoencoder/train_autoencoder.py

TRAIN_CODE=train_autoencoder.py

dataset=autoencoder
exp_name=pointtransformer_autoencoder
exp_dir=exp/${dataset}/${exp_name}
model_dir=${exp_dir}/model
result_dir=${exp_dir}/result
config=config/${dataset}/${dataset}_${exp_name}.yaml

mkdir -p ${model_dir} ${result_dir}
mkdir -p ${result_dir}/last
mkdir -p ${result_dir}/best
cp tool/train_autoencoder.sh tool/${TRAIN_CODE} ${config} ${exp_dir}

now=$(date +"%Y%m%d_%H%M%S")
$PYTHON ${exp_dir}/${TRAIN_CODE} \
  --config=${config} \
  save_path ${exp_dir} \
  2>&1 | tee ${exp_dir}/train-$now.log 