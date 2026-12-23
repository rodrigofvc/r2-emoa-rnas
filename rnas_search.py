import os
import argparse
import shutil
import logging
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "" # Disable GPU usage for this script, as it may cause issues with multiprocessing on some platforms

from utils import (create_experiment_dir,
                   save_architecture, save_archive, save_archive_accuracy,
                   save_archive_losses, plot_archive_losses,
                   plot_archive_accuracy, plot_lr_scheduler,
                   plot_hypervolume, plot_hypervolume2, plot_r2,
                   save_statistics_to_csv, save_params)

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message=".*MPS backend.*")


# python rnas_search.py --seed 18906049 --algorithm r2-emoa-one-shot --dataset cifar10 --search_space continuous --batch_size 96 --n_population 40 --generations 30 --epochs_warmup 100 --epochs_train_supernet 10 --prob_cross 0.9 --prob_mut 0.1 --eta_cross 15 --eta_mut 20 --mu 0.1 --learning_rate 0.025 --learning_rate_min 0.001 --momentum 0.9 --weight_decay 3e-4 --report_freq 50 --gpu 0 --init_channels 16 --reduction --layers 5 --steps 4 --multiplier 4 --attack FGSM --drop_path_prob 0.3 --grad_clip 0.5 --train_portion 0.5
# python rnas_search.py --seed 18906049 --algorithm r2-emoa --search_space discrete --dataset cifar10 --batch_size 96 --n_population 40 --epochs_train_individual 10 --generations 30 --prob_cross 0.9 --prob_mut 0.1 --eta_cross 15 --eta_mut 20 --mu 0.1 --learning_rate 0.025 --learning_rate_min 0.001 --momentum 0.9 --weight_decay 3e-4 --report_freq 50 --gpu 0 --init_channels 16 --reduction --layers 5 --steps 4 --multiplier 4 --attack FGSM --cutout_length 16 --drop_path_prob 0.3 --grad_clip 0.5 --train_portion 0.5
# python rnas_search.py --seed 18906049 --algorithm random-search --search_space continuous --dataset cifar10 --batch_size 192 --n_population 40 --epochs_train_individual 10 --generations 15 --loss_type ws --lambda_1 1.0 --lambda_2 0 --learning_rate 0.025 --learning_rate_min 0.001 --momentum 0.9 --weight_decay 3e-4 --report_freq 50 --gpu 0 --init_channels 16 --reduction --layers 5 --steps 4 --multiplier 4 --attack FGSM --cutout_length 16 --drop_path_prob 0.3 --grad_clip 0.5 --train_portion 0.5
# python rnas_search.py --seed 18906049 --algorithm r2-emoa --search_space discrete --dataset cifar10 --batch_size 32 --n_population 10 --epochs_train_individual 1 --generations 3 --prob_cross 0.9 --prob_mut 0.1 --eta_mut 3 --mu 0.1 --learning_rate 0.025 --learning_rate_min 0.001 --momentum 0.9 --weight_decay 3e-4 --report_freq 50 --gpu 0 --init_channels 8 --reduction --layers 5 --steps 4 --multiplier 4 --attack FGSM --grad_clip 0.5 --train_portion 0.5 --increase_epochs --r2_weights_dir r2_weights/weights/weights_60_40_n40.json --proxy_data_dir proxy-data/proxy_indices/cifar10_train_25000.npy --proxy_eval_dir proxy-data/proxy_indices/cifar10_eval_25000.npy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Running R2-EMOA for RNAS")
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--algorithm', type=str, choices=['r2-emoa', 'r2-emoa-one-shot', 'random-search'], help='algorithm to run')
    parser.add_argument('--search_space', type=str, default="continuous", choices=['continuous', 'discrete'], help='search space to use')
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar100'], help='dataset to use')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--n_population', type=int, default=40, help='population size')
    parser.add_argument('--generations', type=int, default=30, help='number of generations to search')
    parser.add_argument('--epochs_warmup', type=int, default=0, help='number of epochs to warmup supernet')
    parser.add_argument('--pretrained_supernet', type=str, default=None, help='path to pretrained supernet to load before training')
    parser.add_argument('--epochs_train_supernet', type=int, default=0, help='number of epochs to train supernet per generation')
    parser.add_argument('--epochs_train_individual', type=int, default=1, help='number of epochs to train individual per generation')
    parser.add_argument('--objectives', type=int, default=4, help='number of objectives')
    parser.add_argument('--std_loss_index', type=int, default=0, help='index of standard loss in objectives')
    parser.add_argument('--adv_loss_index', type=int, default=1, help='index of adversarial loss in objectives')
    parser.add_argument('--flops_index', type=int, default=2, help='index of flops in objectives')
    parser.add_argument('--params_index', type=int, default=3, help='index of params in objectives')
    parser.add_argument('--data', type=str, default='./data', help='location of the data corpus')
    parser.add_argument('--num_workers', type=int, default=0, help='number of workers for data loading')
    parser.add_argument('--prob_cross', type=float, default=0.9, help='crossover probability')
    parser.add_argument('--tournament_size', type=int, default=2, help='tournament size for selection')
    parser.add_argument('--n_points_cross', type=int, default=2, help='number of crossover points')
    parser.add_argument('--prob_mut', type=float, default=0.1, help='mutation probability')
    parser.add_argument('--eta_cross', type=int, default=15, help='crossover eta')
    parser.add_argument('--eta_mut', type=int, default=20, help='mutation eta')
    parser.add_argument('--loss_type', type=str, default='tchebycheff', choices=['clean', 'adversarial', 'tchebycheff', 'ws'], help='type of loss function to use for backpropagation')
    parser.add_argument('--mu', type=float, default=0.1, help='mu for thchebycheff function')
    parser.add_argument('--lambda_1', type=float, default=0.5, help='weight for standard loss in two-objective scalarization')
    parser.add_argument('--lambda_2', type=float, default=0.5, help='weight for adversarial loss in two-objective scalarization')
    parser.add_argument('--optimizer', type=str, default='SGD', choices=['SGD', 'Adam'], help='optimizer to use')
    parser.add_argument('--learning_rate', type=float, default=0.025, help='init learning rate')
    parser.add_argument('--learning_rate_min', type=float, default=0.001, help='min learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
    parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay')
    parser.add_argument('--report_freq', type=float, default=45, help='report frequency')
    parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
    parser.add_argument('--init_channels', type=int, default=16, help='init channels')
    parser.add_argument('--reduction', action='store_true', default=False, help='use reduction cell or not')
    parser.add_argument('--layers', type=int, default=5, help='total number of layers (cells)')
    parser.add_argument('--steps', type=int, default=6, help='number of steps in one cell (intern nodes except input and output)')
    parser.add_argument('--multiplier', type=int, default=6, help='number of multiplier for number of channels (intern nodes to concat)')
    parser.add_argument('--attack', type=str, default='FGSM', help='adversarial attack to use')
    parser.add_argument('--attack_eps', type=float, default=8/255, help='attack epsilon')
    parser.add_argument('--attack_alpha', type=float, default=10/255, help='attack alpha for PGD or FGSM with random start')
    parser.add_argument('--cutout', action='store_true', default=False, help='use cutout')
    parser.add_argument('--cutout_length', type=int, default=16, help='cutout length')
    parser.add_argument('--drop_path_prob', type=float, default=0.3, help='drop path probability')
    parser.add_argument('--grad_clip', type=float, default=5.0, help='gradient clipping')
    parser.add_argument('--train_portion', type=float, default=0.5, help='portion of training data')
    parser.add_argument('--timestamp_supernet', type=int, default=240, help='timestamp in minutes for training supernet (including warmup) per generation in one-shot nas')
    parser.add_argument('--timestamp_individual', type=int, default=8, help='timestamp in minutes for training/eval each architecture')
    parser.add_argument('--debug_cuda', action='store_true', default=False, help='Enable CUDA_LAUNCH_BLOCKING for debugging')
    parser.add_argument('--increase_epochs', action='store_true', default=False, help='Increase the number of epochs to train the supernet and individuals as generations progress')
    parser.add_argument('--r2_weights_dir', type=str, default='r2_weights/weights/weights_75_25_n40.json', help='Directory to load the R2 weights from (only used for r2-emoa-based algorithms)')
    parser.add_argument('--proxy_data_dir', type=str, default=None, help='Directory to load the proxy data indices (if provided)')
    parser.add_argument('--proxy_eval_dir', type=str, default=None, help='Directory to load the proxy evaluation data indices (if provided)')
    parser.add_argument('--initial_population', type=str, default=None, help='Path to the initial population file (if provided)')
    parser.add_argument('--reload_dir', type=str, default=None, help='Directory to reload the experiment from if --reload is set')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )

    if args.reload_dir is None:
        results_dir = create_experiment_dir(args.algorithm, args.dataset, args.seed)
    elif args.reload_dir == 'auto-last':
        # reload the last experiment in the results directory for the given algorithm and dataset
        base_dir = Path("results") / args.algorithm / args.dataset
        # base_dir = Path(".")

        if not base_dir.exists():
            raise ValueError("No experiments found for the given algorithm and dataset")

        dirs = [d for d in base_dir.iterdir() if d.is_dir()]

        if not dirs:
            raise ValueError("No experiments found for the given algorithm and dataset")

        latest_dir = max(dirs, key=lambda d: d.stat().st_mtime)

        results_dir = str(latest_dir) + os.sep + "search"
        args.reload_dir = results_dir
    else:
        results_dir = args.reload_dir
    print(f'Results dir: {results_dir}' )
    # TODO: unnecessary to set repeated paths, but keeping for now for backward compatibility
    args.save_path_final_model = results_dir
    args.save_path_final_architect = results_dir
    args.save_dir = results_dir
    Path(args.save_dir, "logs").mkdir(parents=True, exist_ok=True)

    if args.algorithm == 'r2-emoa-one-shot':
        from r2_emoa_one_shot import r2_emoa_oneshot_nas
        # The search space is continuous because we are optimizing the architecture parameters (alphas) of the supernet
        args.search_space = 'continuous'
        if args.reload_dir is None:
            save_params(args, args.save_path_final_architect)
        archive, archive_accuracy, archive_losses, statistics = r2_emoa_oneshot_nas(
            args_=args
        )
        for i, individual in enumerate(archive):
            save_architecture(i, individual, args.save_path_final_architect)
        save_archive(archive, args.save_path_final_architect)
        save_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        save_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        plot_lr_scheduler(statistics, args.save_path_final_architect)
        plot_hypervolume(statistics, args.save_path_final_architect)
        plot_hypervolume2(statistics, args.save_path_final_architect)
        plot_r2(statistics, args.save_path_final_architect)
        save_statistics_to_csv(statistics, args.save_path_final_architect)
        logging.info(f"Experiment completed and results saved in {results_dir}")
    elif args.algorithm == 'r2-emoa':
        from r2_emoa import r2_emoa_rnas
        if args.reload_dir is None:
            save_params(args, args.save_path_final_architect)
        archive, archive_accuracy, archive_losses, statistics = r2_emoa_rnas(
            args
        )
        for i, individual in enumerate(archive):
            save_architecture(i, individual, args.save_path_final_architect)
        save_archive(archive, args.save_path_final_architect)
        save_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        save_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        plot_hypervolume(statistics, args.save_path_final_architect)
        plot_hypervolume2(statistics, args.save_path_final_architect)
        plot_r2(statistics, args.save_path_final_architect)
        save_statistics_to_csv(statistics, args.save_path_final_architect)
        logging.info(f"Experiment completed and results saved in {results_dir}")
    elif args.algorithm == 'moead':
        pass
    elif args.algorithm == 'sms-emoa':
        pass
    elif args.algorithm == 'random-search':
        from random_search import random_search_rnas
        if args.reload_dir is None:
            save_params(args, args.save_path_final_architect)
        archive, archive_accuracy, archive_losses, statistics = random_search_rnas(
            args_=args
        )
        for i, individual in enumerate(archive):
            save_architecture(i, individual, args.save_path_final_architect)
        save_archive(archive, args.save_path_final_architect)
        save_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        save_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_losses(archive_losses, args.save_path_final_architect)
        plot_archive_accuracy(archive_accuracy, args.save_path_final_architect)
        plot_hypervolume(statistics, args.save_path_final_architect)
        plot_hypervolume2(statistics, args.save_path_final_architect)
        plot_r2(statistics, args.save_path_final_architect)
        save_statistics_to_csv(statistics, args.save_path_final_architect)
        logging.info(f"Experiment completed and results saved in {results_dir}")
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")