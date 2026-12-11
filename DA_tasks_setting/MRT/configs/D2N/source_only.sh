N_GPUS=4
BATCH_SIZE=8
EVAL_BATCH_SIZE=4
DATA_ROOT=/
OUTPUT_DIR=./output/def-detr-base/D2N/BDDnight/source_only

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 python -m torch.distributed.run \
--rdzv_endpoint localhost:26509 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.1 \
--data_root ${DATA_ROOT} \
--source_dataset bdd100k_daytime \
--target_dataset bdd100k_night \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${EVAL_BATCH_SIZE} \
--num_workers 2 \
--lr 2e-4 \
--lr_backbone 2e-5 \
--lr_linear_proj 2e-5 \
--epoch 24 \
--epoch_lr_drop 18 \
--mode single_domain \
--output_dir ${OUTPUT_DIR}

