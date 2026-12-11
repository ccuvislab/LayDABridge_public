BATCH_SIZE=16
DATA_ROOT=/
OUTPUT_DIR=./output/def-detr-base/D2N/BDDnight_Method3/evaluation

CUDA_VISIBLE_DEVICES=0 python -u main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--data_root ${DATA_ROOT} \
--source_dataset bdd100k_daytime \
--target_dataset bdd100k_night_all_eval \
--eval_batch_size ${BATCH_SIZE} \
--mode eval \
--output_dir ${OUTPUT_DIR} \
--resume ${OUTPUT_DIR}/../teaching/model_best.pth \
