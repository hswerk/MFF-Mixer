export CUDA_VISIBLE_DEVICES=0

model_name=MFF_Mixer

seq_len=96
e_layers=2
down_sampling_layers=3
down_sampling_window=2
down_sampling_method='avg'
learning_rate=0.001
d_model=16
d_ff=32
batch_size=512
train_epochs=10
patience=20
begin_order=0

for pred_len in 96 192 336 720
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ETT-small/\
    --data_path ETTh2.csv \
    --model_id ETTh2_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh2 \
    --features M \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --e_layers $e_layers \
    --enc_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --batch_size $batch_size\
    --itr 1 \
    --d_model $d_model \
    --d_ff $d_ff \
    --learning_rate $learning_rate \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_window $down_sampling_window \
    --down_sampling_method $down_sampling_method \
    --begin_order $begin_order\
    --train_epochs $train_epochs\
    --patience $patience
done