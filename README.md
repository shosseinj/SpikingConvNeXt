python main_32_32.py --spiking True --pretrained_ann ./ann_checkpoints/ann_best.pth --lr 1e-5 --batch_size 256 --epochs 100 --mixup 0.0 --cutmix 0.0 --smoothing 0.0 --weight_decay 1e-5 --lambda_delay 0.001 --lambda_sparsity 0.02 --output_dir ./snn_from_ann/

python main_32_32.py --spiking True --resume_hossein checkpoint-best.pth --lr 1e-4 --min_lr 1e-6 --warmup_epochs 5 --batch_size 256 --epochs 200 --mixup 0.0 --cutmix 0.0 --smoothing 0.0 --weight_decay 1e-5 --lambda_delay 0.001 --lambda_sparsity 0.02 --output_dir ./snn_from_ann/ --auto_resume False

python main_32_32.py --spiking True --pretrained_ann ./ann_checkpoints/ann_best.pth --lr 1e-4 --min_lr 1e-6 --warmup_epochs 5 --batch_size 1024 --epochs 150 --mixup 0.0 --cutmix 0.0 --smoothing 0.0 --weight_decay 1e-5 --lambda_delay 0.001 --lambda_sparsity 0.02 --output_dir ./snn_corrected/ --use_amp True --num_workers 8 --auto_resume False

# Train ANN

python train_ann_large.py --batch_size 512 --epochs 300 --output_dir ./ann_large_results
