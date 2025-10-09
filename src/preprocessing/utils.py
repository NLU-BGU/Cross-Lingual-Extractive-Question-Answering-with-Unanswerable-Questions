import argparse
import json
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AdamW, get_linear_schedule_with_warmup
import random
import numpy as np
import os
from collections import Counter
import string
import re
from tqdm.auto import tqdm
import psutil
import GPUtil
import logging
from typing import List, Dict
import lm_polygraph.estimators as estimators

UNCERTAINTY_METHODS = ['ClaimConditionedProbability', 'ClaimConditionedProbabilityClaim',
                       'ConditionalPointwiseMutualInformation', 'DegMat', 'EPSrmi', 'EPSrmiabs', 'EPStu', 'EPTdu',
                       'EPTent10', 'EPTent15', 'EPTent5', 'EPTepkl', 'EPTmi', 'EPTrmi', 'EPTtu', 'Eccentricity',
                       'EigValLaplacian', 'Estimator', 'FisherRao', 'LabelProb', 'LexicalSimilarity', 'Linguistic1S',
                       'MahalanobisDistanceSeq', 'MaxTokenEntropyClaim', 'MaximumClaimProbability',
                       'MaximumSequenceProbability', 'MaximumTokenProbability',
                       'MeanConditionalPointwiseMutualInformation', 'MeanPointwiseMutualInformation',
                       'MeanTokenEntropy', 'MonteCarloNormalizedSequenceEntropy', 'MonteCarloSequenceEntropy',
                       'NumSemSets', 'PESrmi', 'PESrmiabs', 'PEStu', 'PETdu', 'PETent10', 'PETent15', 'PETent5',
                       'PETepkl', 'PETmi', 'PETrmi', 'PETtu', 'PPLMDSeq', 'PTrue', 'PTrueClaim', 'PTrueEmpirical',
                       'PTrueSampling', 'Perplexity', 'PerplexityClaim', 'PointwiseMutualInformation',
                       'PointwiseMutualInformationClaim', 'RDESeq', 'RelativeMahalanobisDistanceSeq', 'RenyiNeg', 'SAR',
                       'SemanticEntropy', 'SemanticEntropyToken', 'SentenceSAR', 'TokenEntropy', 'TokenSAR',
                       'Verbalized1S', 'Verbalized2S']


def get_max_memory():
    """Get the maximum memory available for the currently visible GPU cards GPU, as well as, CPU for loading models."""
    max_memory_dict = dict()

    # GPU
    # Get list of GPUs that are visible to the process
    visible_devices = os.getenv('CUDA_VISIBLE_DEVICES')
    if visible_devices:
        visible_devices = [int(dev) for dev in visible_devices.split(',')]
    else:
        # If CUDA_VISIBLE_DEVICES is not set, consider all GPUs as visible
        visible_devices = list(range(len(GPUtil.getGPUs())))

    # Get list of all GPUs (both visible and not visible)
    gpus = GPUtil.getGPUs()

    visible_gpu_cnt = 0
    for i, gpu in enumerate(gpus):
        if i in visible_devices:
            free_in_GB = int(gpu.memoryFree / 1024)

            if visible_gpu_cnt == 0:  # the first card needs more memory
                if free_in_GB < 40:
                    raise Exception("Make sure you first visible GPU card has at least 40GiB available in memory.")
                max_memory = f'{free_in_GB - 20}GiB'
            else:
                if free_in_GB < 30:
                    raise Exception("Make sure all you visible GPU cards have at least 20GiB available in memory.")
                max_memory = f'{free_in_GB - 10}GiB'

            max_memory_dict[visible_gpu_cnt] = max_memory
            visible_gpu_cnt += 1

    # CPU
    available_memory = psutil.virtual_memory().available

    # Convert bytes to gigabytes for easier reading
    available_memory_gb = available_memory / (1024 ** 3)

    if available_memory_gb < 100:
        raise Exception("Make sure there are at least 100GiB available in the CPU memory.")
    max_memory_dict['cpu'] = f"{min(int(available_memory_gb / 2), 100)}GiB"

    gpu_max_memory_used_str = "\n".join(
        [f"card {str(visible_devices[gpu_i])}: {max_memory_dict[gpu_i]}" for gpu_i in range(len(max_memory_dict) - 1)])
    max_memory_used_str = f"GPU:\n{gpu_max_memory_used_str}\nCPU:\n{max_memory_dict['cpu']}"
    logging.info(f'max memory used:\n{max_memory_used_str}')
    return max_memory_dict


def get_uncertainty_method(name: str):
    """
    Dynamically load an uncertainty estimation class by name from lm_polygraph.estimators.

    Args:
        name (str): The class name of the uncertainty estimation method.

    Returns:
        An instance of the corresponding uncertainty estimator.

    Raises:
        ValueError: If the method name is not in the list of supported methods.
        ImportError: If the class is not found in lm_polygraph.estimators.
    """
    if name not in UNCERTAINTY_METHODS:
        raise ValueError(
            f"Unknown uncertainty method: '{name}'. Must be one of:\n{UNCERTAINTY_METHODS}"
        )

    try:
        method_cls = getattr(estimators, name)
        return method_cls()
    except AttributeError:
        raise ImportError(
            f"Uncertainty method '{name}' not found in 'lm_polygraph.estimators'."
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
