N_GPUS=4
BATCH_SIZE=8
EVAL_BATCH_SIZE=4
DATA_ROOT=/
OUTPUT_DIR=./output/def-detr-base/D2N/BDDnight_Method3/cross_domain_mae

CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 python -m torch.distributed.run \
--rdzv_endpoint localhost:26510 \
--nproc_per_node=${N_GPUS} \
main.py \
--backbone resnet50 \
--num_encoder_layers 6 \
--num_decoder_layers 6 \
--num_classes 9 \
--dropout 0.0 \
--data_root ${DATA_ROOT} \
--source_dataset bdd100k_daytime,bdd_night_Method3 \
--target_dataset bdd100k_night \
--batch_size ${BATCH_SIZE} \
--eval_batch_size ${EVAL_BATCH_SIZE} \
--num_workers 2 \
--lr 2e-5 \
--lr_backbone 2e-6 \
--lr_linear_proj 2e-6 \
--epoch 20 \
--epoch_lr_drop 20 \
--mode cross_domain_mae \
--output_dir ${OUTPUT_DIR} \
--resume ${OUTPUT_DIR}/../../BDDnight/source_only/model_best.pth \

