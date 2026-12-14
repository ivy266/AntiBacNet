#!/usr/bin/env python3 -u
# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys
import pickle
import torch

from unicore import checkpoint_utils, distributed_utils, options, utils
from unicore.logging import progress_bar
from unicore import tasks
import numpy as np
from scipy.stats import entropy


logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("unimol.inference")


def entropy_uncertainty(preds_proba) -> np.ndarray:
    return np.array(entropy(np.transpose(preds_proba)))

def mc_dropout_cls(preds_probas):  # (T, batch_size, 2)
    '''https://www.depends-on-the-definition.com/model-uncertainty-in-deep-learning-with-monte-carlo-dropout/'''
    posterior_vars = np.std(preds_probas, axis=0) ** 2  # variance across the T sampling dim (axis 0)
    posterior_vars_c1 = posterior_vars[:, 1]            # variance of the class-1 probability
    return posterior_vars_c1

def mc_dropout_reg(preds):  # (T, batch_size, 1)
    posterior_vars = np.std(preds, axis=0) ** 2  # variance across the T sampling dim (axis 0)
    return posterior_vars

def main(args):

    assert (
        args.batch_size is not None
    ), "Must specify batch size either with --batch-size"

    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu

    if use_cuda:
        torch.cuda.set_device(args.device_id)

    if args.distributed_world_size > 1:
        data_parallel_world_size = distributed_utils.get_data_parallel_world_size()
        data_parallel_rank = distributed_utils.get_data_parallel_rank()
    else:
        data_parallel_world_size = 1
        data_parallel_rank = 0

    # Load model
    logger.info("loading model(s) from {}".format(args.path))
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    task = tasks.setup_task(args)
    model = task.build_model(args)
    model.load_state_dict(state["model"], strict=False)

    # Move models to GPU
    if use_cuda:
        model.cuda()
        # fp16 only supported on CUDA for fused kernels
        if use_fp16:
            model.half()

    # Print args
    logger.info(args)

    # Build loss
    loss = task.build_loss(args)
    loss.eval()

    for subset in args.valid_subset.split(","):
        try:
            task.load_dataset(subset, combine=False, epoch=1)
            dataset = task.dataset(subset)
        except KeyError:
            raise Exception("Cannot find dataset: " + subset)

        if not os.path.exists(args.results_path):
            os.makedirs(args.results_path)
        try:
            fname = (args.path).split("/")[-2]
        except:
            fname = 'infer'
        save_path = os.path.join(args.results_path, fname + "_" + subset + ".out.pkl")
        # Initialize data iterator
        itr = task.get_batch_iterator(
            dataset=dataset,
            batch_size=args.batch_size,
            ignore_invalid_inputs=True,
            required_batch_size_multiple=args.required_batch_size_multiple,
            seed=args.seed,
            num_shards=data_parallel_world_size,
            shard_id=data_parallel_rank,
            num_workers=args.num_workers,
            data_buffer_size=args.data_buffer_size,
        ).next_epoch_itr(shuffle=False)
        progress = progress_bar.progress_bar(
            itr,
            log_format=args.log_format,
            log_interval=args.log_interval,
            prefix=f"valid on '{subset}' subset",
            default_log_format=("tqdm" if not args.no_progress_bar else "simple"),
        )
        log_outputs = []
        for i, sample in enumerate(progress):
            sample = utils.move_to_cuda(sample) if use_cuda else sample
            if len(sample) == 0:
                continue
            _, _, log_output = task.valid_step(sample, model, loss, test=True)
            # log_output holds the prediction; the MC blocks below only add uncertainty
            if args.classification:
                # ---- entropy (single forward pass) ----
                preds_proba = log_output['prob'].cpu().numpy()  # model output probabilities
                log_output['entropy_uncertainty'] = entropy_uncertainty(preds_proba)

                # ---- MC-Dropout (multiple forward passes) ----
                if args.mc_dropout:
                    mc_preds_proba = []
                    for _ in range(args.mc_T):
                        # valid_step_uc is defined in unicore/tasks/unicore_task.py
                        _, _, mc_log_output = task.valid_step_uc(sample, model, loss, test=True, mc_dropout=True)
                        mc_preds_proba.append(mc_log_output['prob'].cpu().numpy())
                    mc_preds_proba = np.array(mc_preds_proba)  # shape: (T, batch_size, num_classes)
                    log_output['mc_preds_proba'] = mc_preds_proba
                    log_output['mc_dropout_uncertainty'] = mc_dropout_cls(mc_preds_proba)

            else:
                # regression task: MC-Dropout uncertainty
                if args.mc_dropout:
                    mc_preds_proba = []
                    for _ in range(args.mc_T):
                        _, _, mc_log_output = task.valid_step_uc(sample, model, loss, test=True, mc_dropout=True)
                        mc_preds_proba.append(mc_log_output['predict'].cpu().numpy())
                    mc_preds_proba = np.array(mc_preds_proba)  # shape: (T, batch_size, 1)
                    log_output['mc_preds'] = mc_preds_proba
                    log_output['mc_dropout_uncertainty'] = mc_dropout_reg(mc_preds_proba)


            progress.log({}, step=i)
            log_outputs.append(log_output)
        pickle.dump(log_outputs, open(save_path, "wb"))
        logger.info("Done inference! ")
    return None


def cli_main():
    parser = options.get_validation_parser()
    options.add_model_args(parser)
    # task-type and MC-Dropout flags
    parser.add_argument("--classification", action="store_true", help="Whether it's a classification task")
    parser.add_argument("--mc-dropout", action="store_true", help="Enable MC dropout uncertainty")
    parser.add_argument("--mc-T", type=int, default=10, help="MC dropout forward times")

    args = options.parse_args_and_arch(parser)

    distributed_utils.call_main(args, main)


if __name__ == "__main__":
    cli_main()
