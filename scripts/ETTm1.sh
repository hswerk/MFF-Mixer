export CUDA_VISIBLE_DEVICES=2

model_name=MFF_Mixer

seq_len=96
e_layers=3
down_sampling_layers=3
down_sampling_window=2
learning_rate=0.01
dropout=0.2
d_model=16
d_ff=32
batch_size=1024
train_epochs=10
patience=3
begin_order=1

for pred_len in 96 192 336 720
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ETT-small/\
    --data_path ETTm1.csv \
    --model_id ETTm1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTm1 \
    --features M \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --e_layers $e_layers \
    --enc_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --itr 1 \
    --dropout $dropout \
    --d_model $d_model \
    --d_ff $d_ff \
    --train_epochs $train_epochs \
    --batch_size $batch_size \
    --patience $patience \
    --learning_rate $learning_rate \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_window $down_sampling_window\
    --begin_order $begin_order
done