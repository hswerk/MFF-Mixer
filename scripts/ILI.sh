export CUDA_VISIBLE_DEVICES=2

model_name=MFF_Mixer

seq_len=36
e_layers=2
down_sampling_layers=2
down_sampling_window=2
learning_rate=0.01
dropout=0.1
d_model=16
d_ff=32
batch_size=128
train_epochs=50
patience=20
begin_order=0

for pred_len in 24 36 48 60
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ \
    --data_path national_illness.csv \
    --model_id ILI_$seq_len'_'$pred_len \
    --model $model_name \
    --data custom \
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
    --dropout $dropout \
    --d_model $d_model \
    --d_ff $d_ff \
    --learning_rate $learning_rate \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_window $down_sampling_window\
    --begin_order $begin_order\
    --train_epochs $train_epochs\
    --patience $patience
done