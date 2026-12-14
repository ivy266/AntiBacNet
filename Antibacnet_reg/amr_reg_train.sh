## Reference: https://github.com/dptech-corp/Uni-pKa/blob/main/pretrain_pka.sh
# data_path='./data/reg'  # replace to your data path
# save_dir='./AMR_result_save'  # replace to your save path
# sleep 18000
MASTER_PORT=10092
n_gpu=1
dict_name='dict.txt'
weight_path='../antibio_pretrain_weight/checkpoint_best.pt'  # replace to your ckpt path
task_name='data_AMR_reg'  # data folder name
task_num=1
loss_func='finetune_mse'
lr=1e-4 # 1e-4
batch_size=64
epoch=150
dropout=0.1
warmup=0.06
# weight_decay=0.01
local_batch_size=64
only_polar=0 # -1 all h; 0 no h
conf_size=11
metric="valid_agg_rmse"
update_freq=1

data_path='../data/reg'  # replace to your data path

seed_list=(1234 1998 2023 2024 2025)

for seed in "${seed_list[@]}"
  do
    echo "===== SEED: $seed ====="
    export NCCL_ASYNC_ERROR_HANDLING=1
    export OMP_NUM_THREADS=1
    export CUDA_VISIBLE_DEVICES=2  # GPU id to use
    export PYTHONPATH=../unimol:$PYTHONPATH
    save_dir="./AMR_project_${seed}/AMR_result_save/"  # replace to your save path
    # cp ../example_data/molecule/$dict_name $data_path

    torchrun --nproc_per_node=$n_gpu --master_port=$MASTER_PORT ../unimol/unicore_cli/train.py $data_path --task-name $task_name --user-dir ../unimol --train-subset train --valid-subset valid \
        --conf-size $conf_size \
        --num-workers 8 --ddp-backend=c10d \
        --dict-name $dict_name \
        --task mol_finetune --loss $loss_func --arch unimol_base  \
        --classification-head-name $task_name --num-classes $task_num \
        --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
        --lr-scheduler polynomial_decay --lr $lr --warmup-ratio $warmup --max-epoch $epoch --batch-size $local_batch_size --pooler-dropout $dropout \
        --update-freq $update_freq --seed $seed \
        --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
        --log-interval 100 --log-format simple \
        --validate-interval 1 --keep-last-epochs 10 \
        --finetune-from-model $weight_path \
        --best-checkpoint-metric $metric --patience 30 \
        --save-dir $save_dir --only-polar $only_polar \
        # --maximize-best-checkpoint-metric  # classification only; regression minimizes RMSE

  done

# # nohup bash amr_reg_train.sh > amr_reg_train.log 2>&1 &