export CUDA_VISIBLE_DEVICES=0

model_name=MFF_Mixer
len_ratio=1
seq_len=96
e_layers=2
down_sampling_layers=3
down_sampling_window=2
down_sampling_method='avg'
learning_rate=0.01
dropout=0.2
d_model=16
d_ff=32
batch_size=1024
train_epochs=20
patience=10
begin_order=0

for pred_len in 96
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ETT-small/\
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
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
    --learning_rate $learning_rate \
    --train_epochs $train_epochs \
    --patience $patience \
    --batch_size $batch_size \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_window $down_sampling_window \
    --down_sampling_method $down_sampling_method \
    --len_ratio $len_ratio \
    --begin_order $begin_order
done

for pred_len in 192
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path  ./dataset/ETT-small/\
    --data_path ETTh1.csv \
    --model_id ETTh1_$seq_len'_'$pred_len \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --e_layers 1 \
    --enc_in 7 \
    --c_out 7 \
    --des 'Exp' \
    --itr 1 \
    --dropout 0.2 \
    --d_model $d_model \
    --d_ff $d_ff \
    --learning_rate $learning_rate \
    --train_epochs $train_epochs \
    --patience $patience \
    --batch_size $batch_size \
    --down_sampling_layers 1 \
    --down_sampling_window $down_sampling_window \
    --down_sampling_method $down_sampling_method \
    --len_ratio 1 \
    --begin_order $begin_order
done

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path  ./dataset/ETT-small/\
  --data_path ETTh1.csv \
  --model_id ETTh1_$seq_len'_'336 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len 336 \
  --e_layers $e_layers \
  --enc_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --dropout $dropout \
  --d_model $d_model \
  --d_ff $d_ff \
  --learning_rate 0.005 \
  --train_epochs $train_epochs \
  --patience $patience \
  --batch_size $batch_size \
  --down_sampling_layers $down_sampling_layers \
  --down_sampling_window $down_sampling_window \
  --down_sampling_method $down_sampling_method \
  --len_ratio $len_ratio \
  --begin_order $begin_order

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path  ./dataset/ETT-small/\
  --data_path ETTh1.csv \
  --model_id ETTh1_$seq_len'_'720 \
  --model $model_name \
  --data ETTh1 \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len 720 \
  --e_layers 1 \
  --enc_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --dropout 0.5 \
  --d_model $d_model \
  --d_ff $d_ff \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --patience $patience \
  --batch_size $batch_size \
  --down_sampling_layers 1 \
  --down_sampling_window $down_sampling_window \
  --down_sampling_method $down_sampling_method \
  --len_ratio $len_ratio \
  --begin_order $begin_order