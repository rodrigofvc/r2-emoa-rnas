@echo off
setlocal enabledelayedexpansion

set SEEDS=18906049 15798821 65381509 27293207 27522793
set LOSS_F=clean adversarial tchebycheff ws

set LOG_DIR=logs_r2_emoa

if not exist "%LOG_DIR%" (
    mkdir "%LOG_DIR%"
)

for %%S in (%SEEDS%) do (
    set LOG_FILE=%LOG_DIR%\r2_emoa_seed_%%S.log

    for %%L in (%LOSS_F%) do (
        echo ==================================================
        echo Initializing R2-EMOA seed=%%S loss=%%L
        echo Log: %LOG_FILE%
        echo Date: %date% %time%
        echo ==================================================

        python rnas_search.py ^
            --seed %%S ^
            --algorithm r2-emoa ^
            --search_space discrete ^
            --dataset cifar10 ^
            --batch_size 192 ^
            --n_population 40 ^
            --epochs_train_individual 10 ^
            --generations 31 ^
            --prob_cross 0.9 ^
            --prob_mut 0.1 ^
            --eta_cross 15 ^
            --eta_mut 3 ^
            --loss_type %%L ^
            --mu 0.3 ^
            --learning_rate 0.025 ^
            --learning_rate_min 0.001 ^
            --momentum 0.9 ^
            --weight_decay 3e-4 ^
            --report_freq 50 ^
            --gpu 0 ^
            --init_channels 8 ^
            --reduction ^
            --layers 5 ^
            --steps 4 ^
            --multiplier 4 ^
            --attack FGSM ^
            --grad_clip 5.0 ^
            --r2_weights_dir r2_weights\weights\weights_uniform_n40.json ^
            --initial_population initial\initial_population_40.npy ^
            --proxy_data_dir proxy-data\proxy_train\train_proxy_cifar10_resnet20_2500.npy ^
            --proxy_eval_dir proxy-data\proxy_eval\eval_proxy_indices_cifar10_192_5000.npy ^
            1>> "%LOG_FILE%" 2>&1

        if !errorlevel! equ 0 (
            echo Seed %%S completed successfully: %date% %time%
        ) else (
            echo ERROR: seed %%S finished with code !errorlevel!: %date% %time%
        )
    )
)

echo FINISHED: %date% %time%