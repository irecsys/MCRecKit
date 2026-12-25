"""Combine per-fold metrics with equal fold weights."""

import numpy as np


def calculate_average_metrics(train_results, decimal_place=5):
    """Compute an equally weighted mean across folds for each output and metric.

    Args:
        train_results (list): Nonempty list of metric dictionaries in the same output and metric
            order.
        decimal_place (int): Number of decimal places to retain after averaging. Default is 5.

    Returns:
        dict: Rounded means by output label, using output for an ungrouped result.
    """
    # determine if these are metrics from multi output model
    try:
        multiple_outputs = isinstance(list(train_results[0].values())[0], dict)
    except AttributeError:
        multiple_outputs = False

    final_average_results = {}

    results = []
    if not multiple_outputs:
        # rebuild training results to be the same as multi output cases
        for fold in train_results:
            results.append({'output': fold})
    else:
        results = train_results

    # build result matrix for each output
    metric_array = {}
    fold_0 = results[0]
    for label in fold_0:
        metric_array[label] = np.zeros((len(results), len(fold_0[label])), float)

    # save metric value to metric array
    for i, fold in enumerate(results):
        for label in fold:
            for j, metric in enumerate(fold[label]):
                metric_array[label][i, j] = fold[label][metric]

    # calculate average across all folds
    for label in fold_0:
        average_results = {}
        for j, metric in enumerate(fold_0[label]):
            average_results[metric] = round(metric_array[label][:, j].mean(), decimal_place)
        final_average_results[label] = average_results

    return final_average_results
