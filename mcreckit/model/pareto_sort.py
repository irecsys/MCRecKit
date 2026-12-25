# @Time   : 2022/01/19
# @Author : David Wang, Yong Zheng

"""Compute candidate scores from dominance, distances and criterion ranks."""

import importlib
import itertools
import logging
import math
import numpy as np
import operator
import os
import warnings
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from mcreckit.model.ranking_utils import candidate_groups, valid_candidate_mask

from multiprocessing.dummy import Pool as ThreadPool
from numba import njit, cuda
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance

numba_logger = logging.getLogger('numba')
numba_logger.setLevel(logging.WARNING)

@njit(fastmath=True)
def greater_equal(lt1, lt2, margin):
    """Check additive-margin dominance independently in both directions.

    Args:
        lt1 (array-like): First vector of criterion scores.
        lt2 (array-like): Second vector in the same criterion order.
        margin (float): Finite, nonnegative additive comparison tolerance.

    Returns:
        tuple: Forward, reverse and neither flags. Identical vectors yield neither.
    """
    different = False
    forward_all, backward_all = True, True
    forward_any, backward_any = False, False
    for a, b in zip(lt1, lt2):
        different = different or a != b
        forward_all = forward_all and a + margin >= b
        forward_any = forward_any or a + margin > b
        backward_all = backward_all and b + margin >= a
        backward_any = backward_any or b + margin > a
    forward = different and forward_all and forward_any
    backward = different and backward_all and backward_any
    return forward, backward, not (forward or backward)


class FavourRelationGraph:
    """Represent majority preferences as a directed graph of items.

    Args:
        criteria_scores (numpy.ndarray): Candidate scores of shape (items, criteria).
        favor (str): Compare using bigger for higher ratings or smaller for lower ratings.
            Default is 'bigger'.

    Raises:
        ValueError: The comparison direction is unknown.
    """
    def dfs(self, start_node, end_node):
        """Reject the retired traversal interface.

        Args:
            start_node (int): Original graph vertex index.
            end_node (int): Destination vertex index.

        Returns:
            None: This call always raises.

        Raises:
            NotImplementedError: Direct traversal is unsupported.
        """
        raise NotImplementedError('Direct graph traversal is unsupported. See MIGRATION.md.')

    def __init__(self, criteria_scores, favor='bigger'):
        """Initialize FavourRelationGraph with the arguments documented on the class."""
        self.criteria_scores = criteria_scores
        self.num_criteria = criteria_scores.shape[1]
        self.num_scores = criteria_scores.shape[0]

        if favor == 'smaller':
            self.favour_op = operator.lt
        elif favor == 'bigger':
            self.favour_op = operator.gt
        else:
            raise ValueError(f'favour operator {favor} not supported')

        # create the graph without edge, each score is a node
        self.graph = {idx: [] for idx in range(self.num_scores)}
        self.scc_list = []
        self.scc_rank = None

    def build_edges(self):
        """Add directed edges for pairwise majority preferences.

        Returns:
            None.
        """
        values = np.asarray(self.criteria_scores)
        better = self.favour_op(values[:, None, :], values[None, :, :]).sum(axis=-1)
        edges = better > better.T
        self.graph = {i: np.flatnonzero(edges[i]).tolist() for i in range(self.num_scores)}

    def partition_graph(self):
        """Partition the graph into disjoint strongly connected components.

        Returns:
            None.
        """
        rows, cols = [], []
        for source, targets in self.graph.items():
            rows.extend([source] * len(targets))
            cols.extend(targets)
        adjacency = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                               shape=(self.num_scores, self.num_scores))
        count, labels = connected_components(adjacency, directed=True, connection='strong')
        self._component_labels = labels
        self.scc_list = [set() for _ in range(count)]
        for node, component in enumerate(labels):
            self.scc_list[component].add(node)
        # Condensation edges deduplicate parallel edges and remove self loops.
        source = labels[np.asarray(rows, dtype=int)]
        target = labels[np.asarray(cols, dtype=int)]
        keep = source != target
        self._condensation = csr_matrix((np.ones(int(keep.sum()), dtype=bool),
                                        (source[keep], target[keep])), shape=(count, count))

    def perform_level_sorting(self):
        """Assign levels by peeling all zero-indegree components at each step.

        Returns:
            None.

        Raises:
            RuntimeError: No component can be removed from the remaining graph.
        """
        graph = self._condensation
        indegree = np.asarray(graph.sum(axis=0)).reshape(-1).astype(np.int64)
        frontier = np.flatnonzero(indegree == 0).tolist()
        levels = np.zeros(len(indegree), dtype=np.int64)
        level, visited = 0, 0
        while frontier:
            level += 1
            next_frontier = []
            for node in frontier:
                levels[node] = level
                visited += 1
                for target in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        next_frontier.append(int(target))
            frontier = next_frontier
        if visited != len(indegree):
            raise RuntimeError('SCC condensation must be acyclic')
        self.scc_levels = levels
        self.scc_rank = level - levels + 1

    def calculate_criteria_rank(self):
        """Map component levels back to original item positions.

        Returns:
            numpy.ndarray: One rank per row with larger values preferred.
        """
        return self.scc_rank[self._component_labels]

    def get_fr_ranks(self):
        """Build, partition and rank the preference graph.

        Returns:
            numpy.ndarray: Per-item scores with ties inside each component.

        Raises:
            RuntimeError: Component level assignment fails.
        """
        self.build_edges()
        self.partition_graph()
        self.perform_level_sorting()

        return self.calculate_criteria_rank()


class MultiCriteriaSort(object):
    """Share field selection, candidate history and score transformations across sorters.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        bigger_is_better (bool): Indicate that higher criterion values are preferred. Default is
            True.
    """

    def __init__(self, config, bigger_is_better=True):
        """Initialize MultiCriteriaSort with the arguments documented on the class."""
        self.config = config
        self.bigger_is_better = bigger_is_better
        self.max_k = max(config['topk'])
        self.device = config['device']
        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.criteria_label = config['MULTI_LABEL_FIELD']

        self.sorting_label = config['sorting_label']
        self.sorting_label_index = self.get_sorting_label_index()

        self.history = None
        # set up dominance compare operator
        if self.bigger_is_better:
            self.dominate_operator = self.greater_equal
        else:
            self.dominate_operator = self.less_equal

        if self.device.type == 'cuda':
            self.use_gpu = True
        else:
            self.use_gpu = False

    uses_candidate_history = False

    def setCandidateHistory(self, history):
        """Propagate evaluator history keyed by real user IDs to secondary sorters.

        Args:
            history (dict): User IDs mapped to previously seen item IDs.

        Returns:
            None.
        """
        self.candidate_history = history
        child = getattr(self, 'sub_sort_algorithm', None)
        if child is not None:
            child.setCandidateHistory(history)

    def candidate_groups(self, interaction, dominated_scores=None):
        """Group eligible row indices by user and optionally by major score.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            Iterable: Lists of row indices in first-seen group order.
        """
        return candidate_groups(interaction, self.USER_ID, self.ITEM_ID,
                                getattr(self, 'candidate_history', None), dominated_scores)

    def get_sorting_label_index(self):
        """Resolve the configured sorting fields against criterion order.

        Returns:
            list or None: Selected column indices, or None to use every column.

        Raises:
            ValueError: A selected field is absent.
        """
        if self.sorting_label is None:
            return None

        label_index = []
        for label in self.sorting_label:
            label_index.append(self.criteria_label.index(label))

        return label_index

    def setHistoryItems(self, history_items):
        """Store the supplied item history for this sorter.

        Args:
            history_items (dict): Item history supplied by the evaluator.

        Returns:
            None.
        """
        self.history = history_items

    def cpu_sort_algorithm(self, criteria_ratings):
        """Reserve the per-user CPU algorithm for a concrete sorter.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            None: This call always raises.

        Raises:
            TypeError: The base class supplies no implementation.
        """
        raise None

    @staticmethod
    def sort_cuda_kernel(*args, **kwargs):
        """Reject direct use of the former device kernel.

        Args:
            args (tuple): Former arguments accepted only to report the unsupported call.
            kwargs (dict): Former arguments accepted only to report the unsupported call.

        Returns:
            None: This call always raises.

        Raises:
            NotImplementedError: Call a concrete sort method instead.
        """
        raise NotImplementedError('Direct kernel calls are unsupported. See MIGRATION.md.')

    @staticmethod
    def non_dominated_sort_cuda_kernel(*args, **kwargs):
        """Reject direct use of the former device kernel.

        Args:
            args (tuple): Former arguments accepted only to report the unsupported call.
            kwargs (dict): Former arguments accepted only to report the unsupported call.

        Returns:
            None: This call always raises.

        Raises:
            NotImplementedError: Call a concrete sort method instead.
        """
        raise NotImplementedError('Direct kernel calls are unsupported. See MIGRATION.md.')

    @staticmethod
    def greater_equal(lt1, lt2):
        """Test elementwise greater-or-equal and equality conditions.

        Args:
            lt1 (array-like): First vector of criterion scores.
            lt2 (array-like): Second vector in the same criterion order.

        Returns:
            tuple: Componentwise comparison and equality flags.
        """
        greater_eq = True
        greater_eq_done = False
        eq = True
        eq_done = False

        for a, b in zip(lt1, lt2):
            if greater_eq_done is False and a < b:
                greater_eq = False
                greater_eq_done = True
            if eq_done is False and a != b:
                eq = False
                eq_done = True
            if greater_eq_done and eq_done:
                break
        return greater_eq, eq

    @staticmethod
    def less_equal(lt1, lt2):
        """Test elementwise less-or-equal and equality conditions.

        Args:
            lt1 (array-like): First vector of criterion scores.
            lt2 (array-like): Second vector in the same criterion order.

        Returns:
            tuple: Componentwise comparison and equality flags.
        """
        less_eq = True
        less_eq_done = False
        eq = True
        eq_done = False

        for a, b in zip(lt1, lt2):
            if less_eq_done is False and a > b:
                less_eq = False
                less_eq_done = True
            if eq_done is False and a != b:
                eq = False
                eq_done = True
            if less_eq_done and eq_done:
                break
        return less_eq, eq

    def sort_parallel(self, interaction, criteria_ratings, sort_func=None):
        """Send contiguous user groups to a thread pool and restore input order.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            sort_func (Callable or None): Function mapping one user's rating matrix to scores.
                Default is None.

        Returns:
            torch.Tensor: CPU scores with one entry per row.

        Raises:
            ValueError: Ratings and interaction rows differ in length.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError(f'Number of criteria ratings ({len(criteria_ratings)}) is not the same as number of user '
                             f'item pairs ({len(interaction)})')

        num_of_ratings = len(criteria_ratings)

        # Allocate a score for each input row.
        rank_scores = np.zeros(num_of_ratings)

        last_uid = None
        idx = 0
        uid_idx_list = []
        uid_criteria_rating_list = []
        process_criteria_rating_list = []
        process_uid_idx_list = []

        for uid in interaction.interaction[self.USER_ID]:
            # encounter a new user id
            if last_uid and last_uid != uid:
                # save data for parallel processing
                process_criteria_rating_list.append(torch.stack(uid_criteria_rating_list, dim=0).cpu().numpy())
                process_uid_idx_list.append(uid_idx_list)

                # reset idx list
                uid_idx_list = []
                uid_criteria_rating_list = []

            uid_criteria_rating_list.append(criteria_ratings[idx])
            uid_idx_list.append(idx)
            last_uid = uid
            idx += 1

        # save data for last uid
        process_criteria_rating_list.append(torch.stack(uid_criteria_rating_list, dim=0).cpu().numpy())
        process_uid_idx_list.append(uid_idx_list)

        # build thread pool for user groups
        pool = ThreadPool()
        result_pool = pool.map(sort_func or self.cpu_sort_algorithm, process_criteria_rating_list)
        pool.close()
        pool.join()

        # collect data from result pool
        for uid_idx_list, sorted_score in zip(process_uid_idx_list, result_pool):
            for i, uid_idx in enumerate(uid_idx_list):
                rank_scores[uid_idx] = sorted_score[i]

        return torch.tensor(rank_scores)

    def sort_gpu(self, ratings, num_items, dominated_scores=None):
        """Route equal-sized user blocks to the device kernel.

        Args:
            ratings (numpy.ndarray): Rating matrix of shape (rows, criteria) ordered by user.
            num_items (int): Positive number of candidates per complete contiguous user block.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            numpy.ndarray: Host scores in original row order.

        Raises:
            ValueError: An item count was not supplied.
            AttributeError: The sorter supplies no device kernel.
        """
        if num_items is None:
            raise ValueError('Number of items is not assigned')

        ranks = np.zeros(ratings.shape[0])

        # load array to GPU memory
        ratings_gpu = cuda.to_device(ratings)
        num_items_gpu = cuda.to_device([num_items])
        ranks_gpu = cuda.to_device(ranks)
        if dominated_scores is not None:
            dominated_scores_gpu = cuda.to_device(dominated_scores)
        else:
            dominated_scores_gpu = cuda.to_device(np.zeros(ratings.shape[0]))

        # call CUDA kernel
        self._sort_cuda_kernel[2000, 256](ratings_gpu, num_items_gpu, ranks_gpu, dominated_scores_gpu)

        # return the results from GPU memory
        return ranks_gpu.copy_to_host()

    def sort(self, interaction, criteria_ratings, overall_ratings, dominated_scores=None):
        """Select criterion columns and route scoring to the configured device.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            torch.Tensor: One score per candidate row.

        Raises:
            ValueError: Ratings and interaction rows differ in length.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError(f'Number of criteria ratings ({len(criteria_ratings)}) is not the same as number of user '
                             f'item pairs ({len(interaction)})')

        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        if self.use_gpu:
            num_of_items = interaction.interaction[self.ITEM_ID].unique().shape[0]
            num_of_users_items = interaction.interaction[self.USER_ID].shape[0]

            if num_of_users_items % num_of_items != 0:
                raise ValueError('User item rating is not complete, cannot use this batch sort on GPU ')

            # sort ratings with GPU
            dominated_score = self.sort_gpu(sorting_ratings.cpu().numpy(), num_of_items, dominated_scores)
        else:
            dominated_score = self.sort_parallel(interaction, sorting_ratings)

        return torch.tensor(dominated_score)

    @staticmethod
    def lp_norm(rating, ideal, p, weight):
        """Compute weighted distance to the ideal under an Lp norm.

        Args:
            rating (numpy.ndarray): Matrix with a candidate per row and a criterion per column.
            ideal (numpy.ndarray): Ideal criterion values shared by all candidates.
            p (float): Finite norm exponent of at least one.
            weight (numpy.ndarray): Positive finite weights in criterion order summing to one.

        Returns:
            numpy.ndarray: Distance for each row.
        """
        return pow(np.dot(pow(abs(ideal - rating), p), weight), 1 / p)

    @staticmethod
    def tchebycheff_norm(rating, ideal, weight):
        """Take the largest absolute deviation divided by its criterion weight.

        Args:
            rating (numpy.ndarray): Matrix with a candidate per row and a criterion per column.
            ideal (numpy.ndarray): Ideal criterion values shared by all candidates.
            weight (numpy.ndarray): Positive finite weights in criterion order summing to one.

        Returns:
            numpy.ndarray: Maximum weighted deviation per row.
        """
        return (abs(ideal - rating) / weight).max(axis=1)

    @staticmethod
    def pbi_norm(rating, ideal, weight, theta):
        """Combine distance along the weight direction with penalized residual distance.

        Args:
            rating (numpy.ndarray): Matrix with a candidate per row and a criterion per column.
            ideal (numpy.ndarray): Ideal criterion values shared by all candidates.
            weight (numpy.ndarray): Positive finite weights in criterion order summing to one.
            theta (float): Positive finite penalty for perpendicular distance.

        Returns:
            numpy.ndarray: Boundary-intersection distance per row.
        """
        # Ratings maximize utility: map to nonnegative costs from the ideal.
        cost = abs(ideal - rating)
        direction = np.asarray(weight) / np.linalg.norm(weight)
        d_1 = np.dot(cost, direction)
        d_2 = np.linalg.norm(cost - d_1[:, None] * direction, axis=1)
        return d_1 + theta * d_2

    @staticmethod
    def min_max_scale(score, upper_bound, lower_bound):
        """Linearly rescale varying scores and clamp constant scores to the bounds.

        Args:
            score (torch.Tensor): Input scores on the working device.
            upper_bound (float): Upper limit of the target interval.
            lower_bound (float): Lower limit of the target interval.

        Returns:
            torch.Tensor: Values in the target interval with the input shape.
        """

        v_min = score.min()
        v_max = score.max()

        if v_max == v_min:
            scaled_score = torch.clamp(score, min=lower_bound, max=upper_bound)
        else:
            scaled_score = (score - v_min) / (v_max - v_min) * (upper_bound - lower_bound) + lower_bound

        return scaled_score


class FastNonDominatedSort(MultiCriteriaSort):
    """Count dominated candidates and optionally refine ties with a secondary score.

    The score counts dominated candidates. This is related to Deb et al., NSGA-II (PPSN VI,
    2000). A secondary score below one can break ties without reversing an integer difference.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Raises:
        ValueError: The additive error margin is negative or nonfinite.
    """

    def __init__(self, config):
        """Initialize FastNonDominatedSort with the arguments documented on the class."""
        super().__init__(config)

        self.error_margin = config['error_margin'] if config['error_margin'] is not None else 0
        if not math.isfinite(self.error_margin) or self.error_margin < 0:
            raise ValueError('error_margin is an additive finite tolerance g >= 0')

        if self.use_gpu:
            self.sort_algorithm = self.non_dominated_sort_gpu
        else:
            self.sort_algorithm = self.sort_cpu
        sub_sort = config['sub_sort']
        if sub_sort:
            self.sub_sort_algorithm = getattr(importlib.import_module('mcreckit.model.pareto_sort'), sub_sort)(config)
            self.local_sort = config['local_sort']
        else:
            self.sub_sort_algorithm = None

    uses_candidate_history = True
    requires_valid_candidates = True

    def valid_candidate_mask(self, interaction, mask=None):
        """Intersect an optional mask with the evaluator's real candidate domain.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            mask (torch.Tensor or None): Boolean vector with one entry per interaction, intersected
                with eligibility. Default is None.

        Returns:
            torch.Tensor: Boolean eligibility per interaction.

        Raises:
            ValueError: The supplied mask is incompatible with the rows.
        """
        expected = valid_candidate_mask(interaction, self.USER_ID, self.ITEM_ID,
                                        getattr(self, 'candidate_history', None))
        if mask is None:
            return expected
        if not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.ndim != 1 or len(mask) != len(interaction):
            raise ValueError('FNS valid_mask must be a boolean vector matching interaction rows')
        return expected & mask.to(expected.device)

    def sort_cpu(self, interaction, criteria_ratings, valid_mask=None):
        """Count dominance among eligible items on the CPU.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            valid_mask (torch.Tensor or None): Boolean vector with one entry per interaction,
                intersected with eligibility. Default is None.

        Returns:
            torch.Tensor: Scores aligned with the interaction rows.

        Raises:
            ValueError: Row counts or candidate masks are inconsistent.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError('criteria ratings and interaction lengths must match')
        mask = self.valid_candidate_mask(interaction, valid_mask).detach().cpu().numpy()
        users = interaction[self.USER_ID].detach().cpu().numpy()
        ratings = criteria_ratings.detach().cpu().numpy()
        ranks = np.zeros(len(interaction), dtype=np.float64)
        groups, values = [], []
        for user in np.unique(users):
            indices = np.flatnonzero((users == user) & mask)
            if len(indices):
                if not np.isfinite(ratings[indices]).all():
                    raise ValueError('effective candidate ratings must be finite')
                groups.append(indices)
                values.append(ratings[indices])
        if values:

            # A serial host loop around the parallel numba kernel is much slower.
            pool = ThreadPool()
            try:
                results = pool.map(lambda rows: self.cpu_sort_algorithm(rows, self.error_margin), values)
            finally:
                pool.close()
                pool.join()
            for indices, counts in zip(groups, results):
                ranks[indices] = counts
        return torch.tensor(ranks)

    @staticmethod
    @njit(fastmath=True)
    def cpu_sort_algorithm(criteria_ratings, error_margin):
        """Count dominated peers for each item under the additive tolerance.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.
            error_margin (float): Nonnegative finite tolerance added independently to each
                comparison side.

        Returns:
            numpy.ndarray: Counts for one user's candidates.
        """

        num_of_items = len(criteria_ratings)

        # Allocate a score for each input row.
        num_of_dominated = np.zeros(num_of_items)

        for i in range(num_of_items):
            for j in range(i):

                greater, smaller, conf = greater_equal(criteria_ratings[i], criteria_ratings[j], error_margin)
                if conf is False:
                    if greater:
                        num_of_dominated[i] += 1
                    if smaller:
                        num_of_dominated[j] += 1

        # Rank Score(u, i) = number of items that item i can dominate in the candidate list of user u, an integer as in
        # the GPU path (Zheng & Wang, IEEE Access 2022, Eq. 7), so that a sub sort score in [0, 1) only breaks ties
        return num_of_dominated

    @staticmethod
    @cuda.jit
    def _non_dominated_sort_cuda_kernel(ratings, num_items, ranks):
        """Count dominated candidates within the current user's block."""
        error_margin = num_items[1]
        start = cuda.grid(1)
        stride = cuda.gridsize(1)
        for idx in range(start, ratings.shape[0], stride):
            dominated = 0
            # calculate the rating item range for each user
            start_id = math.floor(idx / num_items[0]) * num_items[0]
            end_id = start_id + num_items[0]
            for k in range(start_id, end_id):
                if k == idx:
                    continue

                all_ge = True
                any_gt = False
                different = False
                for j in range(ratings.shape[1]):
                    a, b = ratings[idx, j], ratings[k, j]
                    different = different or a != b
                    all_ge = all_ge and a + error_margin >= b
                    any_gt = any_gt or a + error_margin > b
                if different and all_ge and any_gt:
                    dominated += 1

            ranks[idx] = dominated

    def non_dominated_sort_gpu(self, interaction, criteria_ratings, valid_mask=None):
        """Compute masked dominance counts on the GPU.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            valid_mask (torch.Tensor or None): Boolean vector with one entry per interaction,
                intersected with eligibility. Default is None.

        Returns:
            numpy.ndarray: Host copy of counts in input order.

        Raises:
            ValueError: Candidate rows or mask dimensions are inconsistent.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError('criteria ratings and interaction lengths must match')
        num_of_users_items = len(interaction)
        margin = self.error_margin
        users = interaction[self.USER_ID].to(criteria_ratings.device)
        valid = self.valid_candidate_mask(interaction, valid_mask).to(criteria_ratings.device)


        ranks = torch.zeros(num_of_users_items, dtype=torch.float32, device=self.device)


        for user in users.unique():
            indices = torch.nonzero(users == user).flatten()
            user_ratings = criteria_ratings[indices]
            user_valid = valid[indices]
            if not torch.isfinite(user_ratings[user_valid]).all():
                raise ValueError('effective candidate ratings must be finite')


            # user_ratings.unsqueeze(1): (N, 1, C)
            # user_ratings.unsqueeze(0): (1, N, C)

            # Use float64 like numba's addition of a Python float margin, so
            # rounding near g boundaries has the same definition on both paths.
            left = user_ratings.to(torch.float64).unsqueeze(1)
            right = user_ratings.to(torch.float64).unsqueeze(0)
            different = (left != right).any(dim=-1)
            shifted = left + margin
            dominates = different & (shifted >= right).all(dim=-1) & (shifted > right).any(dim=-1)
            dominates &= user_valid.unsqueeze(1) & user_valid.unsqueeze(0)
            dominates.fill_diagonal_(False)


            ranks[indices] = dominates.sum(dim=1).to(ranks.dtype)


        return ranks.cpu().numpy()

    def sort(self, interaction, criteria_ratings, overall_ratings=None, valid_mask=None):
        """Add a bounded secondary score to dominance counts and scale by row count.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor or None): Overall predictions aligned with candidates,
                used by overall-rating sorting. Default is None.
            valid_mask (torch.Tensor or None): Boolean vector with one entry per interaction,
                intersected with eligibility. Default is None.

        Returns:
            torch.Tensor: Scores on the configured device, aligned with the input rows.

        Raises:
            ValueError: Candidate and rating dimensions disagree.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError(f'Number of criteria ratings ({len(criteria_ratings)}) is not the same as number of user '
                             f'item pairs ({len(interaction)})')

        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        valid_mask = self.valid_candidate_mask(interaction, valid_mask)
        # Both comparison endpoints use the same evaluator candidate domain.
        dominated_score = self.sort_algorithm(interaction, sorting_ratings, valid_mask=valid_mask)

        # convert to tensor if needed
        if torch.is_tensor(dominated_score):
            dominated_score = dominated_score.to(self.device)
        else:
            dominated_score = torch.tensor(dominated_score).to(self.device)

        # apply sub sort
        if self.sub_sort_algorithm and valid_mask.any():
            selected = valid_mask.to(criteria_ratings.device)
            valid_interaction = interaction[valid_mask.to(interaction[self.USER_ID].device)]
            valid_ratings = criteria_ratings[selected]
            valid_overall = overall_ratings[selected] if overall_ratings is not None else None
            if not self.local_sort:
                sub_rank_score = self.sub_sort_algorithm.sort(valid_interaction, valid_ratings, valid_overall)
            else:
                sub_rank_score = \
                    self.sub_sort_algorithm.sort(valid_interaction, valid_ratings, valid_overall,
                                                 dominated_score[valid_mask.to(dominated_score.device)])

            # make sure the sub rank score is always in [0, 1), the bigger the better
            # (HybridScore = Score_major + Score_sub, Zheng & Wang, arXiv:2306.11233, Eq. 15)
            sub_rank_score = self.min_max_scale(sub_rank_score, upper_bound=0.9999, lower_bound=0.0)

            # add the sub rank score to non-dominated score, assume that the dominated score is always integer
            sub_scores = torch.zeros_like(dominated_score, dtype=sub_rank_score.dtype)
            sub_scores[valid_mask.to(sub_scores.device)] = sub_rank_score.to(self.device)
            dominated_score = dominated_score + sub_scores

        return dominated_score / len(criteria_ratings) if len(criteria_ratings) else dominated_score


class OverallRatingRanking(MultiCriteriaSort):
    """Rescale predicted overall ratings to rank eligible items.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize OverallRatingRanking with the arguments documented on the class."""
        super().__init__(config)

    def sort(self, interaction, criteria_ratings, overall_ratings):
        """Rescale predicted overall ratings to rank eligible items.

        Overall scores are scaled to the interval from zero to 0.9999. Constant scores are clamped
        to that interval.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Required vector of overall ratings from the overall
                model.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.
        """
        overall_ratings_score = self.min_max_scale(overall_ratings, upper_bound=0.9999, lower_bound=0.0)

        return overall_ratings_score


class WeightedSumRanking(MultiCriteriaSort):
    """Average selected criteria with normalized criterion weights.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Raises:
        ValueError: Weight and criterion counts do not agree.
    """

    def __init__(self, config):
        """Initialize WeightedSumRanking with the arguments documented on the class."""
        super().__init__(config)

        criteria_weight = np.array(config['criteria_weight'])
        if self.sorting_label:
            self.weights = criteria_weight[self.sorting_label_index]

            # check the weights is consistent with number of sorting labels
            if len(self.sorting_label) != len(self.weights):
                raise ValueError("The length of 'criteria_weight' is less than length of 'sorting_label'")

        else:
            self.weights = criteria_weight

            # check the weights is consistent with number of criteria labels
            if len(self.criteria_label) != len(self.weights):
                raise ValueError("'criteria_weight' setting does not have the same length as 'MULTI_LABEL_FIELD'")

        # normalize if needed
        if self.weights.sum() != 1.0:
            self.weights = self.weights / self.weights.sum()

    def cpu_sort_algorithm(self, criteria_ratings):
        """Average selected criteria with normalized criterion weights.

        Args:
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """
        return torch.sum(torch.mul(criteria_ratings, torch.tensor(self.weights).to(self.device)), dim=1)

    def sort(self, interaction, criteria_ratings, overall_ratings):

        """Average selected criteria with normalized criterion weights.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.
        """
        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        return self.cpu_sort_algorithm(sorting_ratings)


class AverageRanking(MultiCriteriaSort):
    """Rank items by the arithmetic mean of the selected ratings.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize AverageRanking with the arguments documented on the class."""
        super().__init__(config)
        logging.getLogger().info('AverageRanking: raw mean of criterion ratings (Avg), not rank-based AR')

    def sort(self, interaction, criteria_ratings, overall_ratings):

        """Rank items by the arithmetic mean of the selected ratings.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.
        """
        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        return torch.mean(sorting_ratings, dim=1)


class AverageRankRanking(MultiCriteriaSort):
    """Rank by the negative sum of descending criterion ranks with competition ties.

    Tied values share the first available position and the next position skips the occupied
    places. See Zheng and Wang, arXiv:2306.11233, equation 10.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        bigger_is_better (bool): Indicate that higher criterion values are preferred. Default is
            True.
    """
    uses_candidate_history = True

    @staticmethod
    def criterion_ranks(values):
        """Assign one-based competition ranks independently within each criterion.

        Args:
            values (numpy.ndarray): Candidate matrix of shape (items, criteria).

        Returns:
            numpy.ndarray: Integer ranks with the same shape as the input.
        """
        ranks = np.empty(values.shape, dtype=np.int64)
        for column in range(values.shape[1]):
            _, inverse, counts = np.unique(-values[:, column], return_inverse=True, return_counts=True)
            positions = 1 + np.r_[0, np.cumsum(counts[:-1])]
            ranks[:, column] = positions[inverse]
        return ranks

    @staticmethod
    def aggregate_ranks(ranks):
        """Negate the sum of each item's criterion ranks.

        Args:
            ranks (numpy.ndarray): Competition ranks of shape (items, criteria).

        Returns:
            numpy.ndarray: One score per item.
        """
        return -ranks.sum(axis=1)

    def sort(self, interaction, criteria_ratings, overall_ratings=None, dominated_scores=None):
        """Rank by the negative sum of descending criterion ranks with competition ties.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor or None): Reserved overall scores. This method uses
                criterion values only. Default is None.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.

        Raises:
            ValueError: The interaction and score dimensions disagree.
        """
        if len(interaction) != len(criteria_ratings):
            raise ValueError('criteria ratings and interaction lengths must match')
        values = criteria_ratings[:, self.sorting_label_index] if self.sorting_label else criteria_ratings
        scores = torch.zeros(len(values), dtype=torch.float64, device=self.device)
        for indices in self.candidate_groups(interaction, dominated_scores):
            ranks = self.criterion_ranks(values[indices].detach().cpu().numpy())
            scores[indices] = torch.as_tensor(self.aggregate_ranks(ranks), dtype=torch.float64, device=self.device)
        return scores


class BestRankRanking(AverageRankRanking):
    """Rank each item by its best position over individual criteria.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        bigger_is_better (bool): Indicate that higher criterion values are preferred. Default is
            True.
    """

    @staticmethod
    def aggregate_ranks(ranks):
        """Negate the smallest rank in each row.

        Args:
            ranks (numpy.ndarray): Competition ranks of shape (items, criteria).

        Returns:
            numpy.ndarray: One score per item.
        """
        return -ranks.min(axis=1)


class CrowdingDistanceRanking(MultiCriteriaSort):
    """Reward candidates separated from their neighbors in criterion space.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        bigger_is_better (bool): Indicate that higher criterion values are preferred. Default is
            True.
    """
    uses_candidate_history = True

    @staticmethod
    def finite_crowding(values):
        """Compute finite crowding distances within one candidate group.

        Args:
            values (numpy.ndarray): Candidate matrix of shape (items, criteria).

        Returns:
            numpy.ndarray: Finite scores for every row, including group boundaries.
        """
        if not len(values):
            return np.empty(0)
        if len(values) <= 2:
            return np.ones(len(values), dtype=float)
        distances = calc_crowding_distance(np.asarray(values))
        boundary = np.isposinf(distances)
        finite = ~boundary
        scores = np.ones(len(values), dtype=float)
        if finite.any():
            maximum = max(1., distances[finite].max())
            scores[finite] = (distances[finite] / maximum) * .5
        return scores

    def sort(self, interaction, criteria_ratings, overall_ratings=None, dominated_scores=None):
        """Reward candidates separated from their neighbors in criterion space.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor or None): Reserved overall scores. This method uses
                criterion values only. Default is None.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.

        Raises:
            ValueError: The interaction and score dimensions disagree.
        """
        if len(interaction) != len(criteria_ratings):
            raise ValueError('criteria ratings and interaction lengths must match')
        values = criteria_ratings[:, self.sorting_label_index] if self.sorting_label else criteria_ratings
        scores = torch.zeros(len(values), dtype=torch.float64, device=self.device)
        for indices in self.candidate_groups(interaction, dominated_scores):
            distances = self.finite_crowding(values[indices].detach().cpu().numpy())
            scores[indices] = torch.as_tensor(distances, dtype=torch.float64, device=self.device)
        return scores


class MaximumRanking(MultiCriteriaSort):
    """Rank by the highest selected criterion rating.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize MaximumRanking with the arguments documented on the class."""
        super().__init__(config)
        logging.getLogger().info('MaximumRanking: raw maximum of criterion ratings, not rank-based MR')

    def sort(self, interaction, criteria_ratings, overall_ratings):

        """Rank by the highest selected criterion rating.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.
        """
        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        return torch.max(sorting_ratings, dim=1).values


class FavourRelationRanking(MultiCriteriaSort):
    """Assign majority-preference graph levels to candidates.

    The majority graph groups strongly connected components before assigning levels. See
    Drechsler, Drechsler and Becker, EMO 2001, pages 154-166.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize FavourRelationRanking with the arguments documented on the class."""
        super().__init__(config)

    def cpu_sort_algorithm(self, criteria_ratings):
        """Assign majority-preference graph levels to candidates.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """
        fr_graph = FavourRelationGraph(criteria_ratings)
        fr_ranks = fr_graph.get_fr_ranks()

        return torch.tensor(fr_ranks)

    def sort(self, interaction, criteria_ratings, overall_ratings):

        """Assign majority-preference graph levels to candidates.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.
        """
        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        return self.sort_parallel(interaction, sorting_ratings)


def _numpy_pairwise_sum(values):
    """Match NumPy's pairwise summation order so exact CPU ties survive device reduction."""
    n = values.shape[-1]
    if n < 8:
        result = torch.zeros_like(values[..., 0]) if n else values.sum(dim=-1)
        for i in range(n):
            result = result + values[..., i]
        return result
    if n <= 128:
        accum = [values[..., i] for i in range(8)]
        stop = n - n % 8
        for i in range(8, stop, 8):
            accum = [a + values[..., i + j] for j, a in enumerate(accum)]
        result = ((accum[0] + accum[1]) + (accum[2] + accum[3])) + \
                 ((accum[4] + accum[5]) + (accum[6] + accum[7]))
        for i in range(stop, n):
            result = result + values[..., i]
        return result
    mid = (n // 2) // 8 * 8
    return _numpy_pairwise_sum(values[..., :mid]) + _numpy_pairwise_sum(values[..., mid:])


class _TorchPairSort(MultiCriteriaSort):
    """Evaluate supported pairwise comparison formulas with PyTorch tensors."""

    def _torch_group(self, ratings, dominated_scores=None):
        """Compute the configured pairwise score within one candidate group."""
        ratings = torch.as_tensor(ratings, device=self.device)
        n, c = ratings.shape
        result = torch.zeros(n, dtype=torch.float64, device=self.device)
        groups = None if dominated_scores is None else torch.as_tensor(dominated_scores, device=self.device)
        for start in range(0, n, 256):
            end = min(start + 256, n)
            left, right = ratings[start:end, None, :], ratings[None, :, :]
            eligible = None if groups is None else groups[start:end, None] == groups[None, :]
            if isinstance(self, (GlobalDetriment, ProfitGain)):
                diff = left - right
                gains = _numpy_pairwise_sum(diff.clamp_min(0)).to(torch.float64)
                if eligible is not None:
                    gains = gains.masked_fill(~eligible, 0)
                if isinstance(self, GlobalDetriment):
                    score = _numpy_pairwise_sum(gains)
                else:
                    losses = _numpy_pairwise_sum((-diff).clamp_min(0)).to(torch.float64)
                    if eligible is not None:
                        losses = losses.masked_fill(~eligible, 0)
                    score = gains.max(dim=1).values - losses.max(dim=1).values
            elif isinstance(self, KDominance):
                diff = left - right
                equal = (diff == 0).sum(dim=-1)
                better = (diff > 0).sum(dim=-1)
                dominates = (equal < c) & (better >= (c - equal).to(torch.float64) / (self.config['dominance_k'] + 1))
                if eligible is not None:
                    dominates &= eligible
                score = dominates.sum(dim=1).to(torch.float64)
            elif isinstance(self, EpsilonDominance):
                dominates = (((self.config['epsilon'] + 1) * left - right) >= 0).all(dim=-1)
                if eligible is not None:
                    dominates &= eligible
                score = dominates.sum(dim=1).to(torch.float64)
            else:
                raise TypeError('unregistered torch pair-sort equation')
            result[start:end] = score
        return result

    def sort_gpu(self, ratings, num_items, dominated_scores=None):
        """Compute pairwise scores for complete user blocks.

        Args:
            ratings (array-like): Matrix with a criterion per column and contiguous user blocks.
            num_items (int): Positive number of candidates in each block.
            dominated_scores (array-like or None): Major score per candidate for restricting
                comparisons to tied groups on the device. Default is None.

        Returns:
            numpy.ndarray: Host scores in candidate order.

        Raises:
            ValueError: A block has an invalid size or is incomplete.
        """
        if num_items is None or num_items <= 0 or len(ratings) % num_items:
            raise ValueError('Number of items must describe complete per-user blocks')
        values = torch.as_tensor(ratings, device=self.device)
        result = torch.empty(len(values), dtype=torch.float64, device=self.device)
        for start in range(0, len(values), num_items):
            group = None if dominated_scores is None else dominated_scores[start:start + num_items]
            result[start:start + num_items] = self._torch_group(values[start:start + num_items], group)
        return result.cpu().numpy()

    def sort(self, interaction, criteria_ratings, overall_ratings=None, dominated_scores=None):
        """Apply the pairwise comparison to the selected criterion columns.

        Args:
            interaction (Interaction): Candidate rows grouped by user.
            criteria_ratings (torch.Tensor): Matrix of shape (rows, criteria).
            overall_ratings (torch.Tensor or None): Unused overall scores. Default is None.
            dominated_scores (torch.Tensor or None): Major scores to restrict comparisons
                within ties on CUDA. The CPU path groups by user only. Default is None.

        Returns:
            torch.Tensor: One score per row on the selected device.

        Raises:
            ValueError: Interaction and criterion row counts differ.
        """
        if not self.use_gpu:
            return super().sort(interaction, criteria_ratings, overall_ratings, dominated_scores)
        if len(interaction) != len(criteria_ratings):
            raise ValueError('criteria ratings and interaction lengths must match')
        values = criteria_ratings[:, self.sorting_label_index] if self.sorting_label else criteria_ratings
        values = values.to(self.device)
        users = interaction[self.USER_ID].to(self.device)
        result = torch.empty(len(values), dtype=torch.float64, device=self.device)
        for user in torch.unique(users):
            indices = (users == user).nonzero(as_tuple=True)[0]
            group = None if dominated_scores is None else dominated_scores.to(self.device)[indices]
            result[indices] = self._torch_group(values[indices], group)
        return result


class GlobalDetriment(_TorchPairSort):
    """Sum positive criterion gains over competing items.

    For each peer, retain the positive criterion differences and sum over peers and criteria.
    See Zheng and Wang, arXiv:2306.11233, equation 13.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize GlobalDetriment with the arguments documented on the class."""
        super().__init__(config)

    def cpu_sort_algorithm(self, criteria_ratings):
        """Sum positive criterion gains over competing items.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """

        num_ratings = criteria_ratings.shape[0]

        # calculate difference matrix
        diff_matrix = np.zeros([num_ratings, num_ratings])
        for i, j in itertools.product(range(num_ratings), range(num_ratings)):
            # find difference for each criterion
            diff = criteria_ratings[i] - criteria_ratings[j]

            # set zero if negative
            diff[diff < 0] = 0
            diff_matrix[i, j] = diff.sum()

        # calculate rank
        gd_ranks = diff_matrix.sum(axis=1)

        return torch.tensor(gd_ranks)


class ProfitGain(_TorchPairSort):
    """Subtract the largest incoming gain from each item's largest outgoing gain.

    See Garza-Fabre, Toscano Pulido and Coello Coello, Ranking Methods for Many-Objective
    Optimization (MICAI 2009).

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize ProfitGain with the arguments documented on the class."""
        super().__init__(config)

    def cpu_sort_algorithm(self, criteria_ratings):
        """Subtract the largest incoming gain from each item's largest outgoing gain.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """

        num_ratings = criteria_ratings.shape[0]

        # calculate difference matrix
        diff_matrix = np.zeros([num_ratings, num_ratings])
        for i, j in itertools.product(range(num_ratings), range(num_ratings)):
            # find difference for each criterion
            diff = criteria_ratings[i] - criteria_ratings[j]

            # set zero if negative
            diff[diff < 0] = 0
            diff_matrix[i, j] = diff.sum()

        # calculate rank
        gd_ranks = diff_matrix.max(axis=1) - diff_matrix.max(axis=0)

        return torch.tensor(gd_ranks)


class DistanceBestSolution(MultiCriteriaSort):
    """Prefer smaller Euclidean distances to the per-criterion maxima.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        bigger_is_better (bool): Indicate that higher criterion values are preferred. Default is
            True.
    """
    uses_candidate_history = True

    @staticmethod
    def cpu_sort_algorithm(criteria_ratings):
        """Prefer smaller Euclidean distances to the per-criterion maxima.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """
        values = np.asarray(criteria_ratings)
        if not len(values):
            return torch.empty(0, dtype=torch.float64)
        return torch.as_tensor(-np.linalg.norm(values - values.max(axis=0), axis=1))

    @staticmethod
    def tensor_distance(values):
        """Compute negative distances to the column maxima on the input device.

        Args:
            values (torch.Tensor): Criterion scores of shape (items, criteria) on one device.

        Returns:
            torch.Tensor: One score per row.
        """
        return -torch.linalg.vector_norm(values - values.max(dim=0).values, dim=1)

    def sort(self, interaction, criteria_ratings, overall_ratings=None, dominated_scores=None):
        """Prefer smaller Euclidean distances to the per-criterion maxima.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor or None): Reserved overall scores. This method uses
                criterion values only. Default is None.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.

        Raises:
            ValueError: The interaction and score dimensions disagree.
        """
        if len(interaction) != len(criteria_ratings):
            raise ValueError('criteria ratings and interaction lengths must match')
        values = criteria_ratings[:, self.sorting_label_index] if self.sorting_label else criteria_ratings
        scores = torch.zeros(len(values), dtype=torch.float64, device=self.device)
        for indices in self.candidate_groups(interaction, dominated_scores):
            group = values[indices].detach().to(device=self.device, dtype=torch.float64)
            scores[indices] = self.tensor_distance(group)
        return scores

    def sort_gpu(self, ratings, num_items, dominated_scores=None):
        """Evaluate distances in complete user blocks on the configured device.

        Args:
            ratings (numpy.ndarray): Rating matrix of shape (rows, criteria) ordered by user.
            num_items (int): Positive number of candidates per complete contiguous user block.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            numpy.ndarray: Host scores in input order.

        Raises:
            ValueError: The item count is missing or the block layout is unsupported.
        """
        if num_items is None or num_items <= 0 or len(ratings) % num_items:
            raise ValueError('Number of items must define complete per-user candidate blocks')
        values = torch.as_tensor(ratings, dtype=torch.float64, device=self.device)
        scores = torch.zeros(len(values), dtype=torch.float64, device=self.device)
        for start in range(0, len(values), num_items):
            end = start + num_items
            if dominated_scores is None:
                scores[start:end] = self.tensor_distance(values[start:end])
            else:
                levels = torch.as_tensor(dominated_scores[start:end], device=self.device)
                for level in levels.unique():
                    indices = torch.nonzero(levels == level).flatten() + start
                    scores[indices] = self.tensor_distance(values[indices])
        return scores.cpu().numpy()


class LayeringRanking(MultiCriteriaSort):
    """Rank candidates by successive layers of configured fitness values.

    Each layer selects minima over the configured distances. See Yuan, Xu and Wang, Evolutionary
    Many-Objective Optimization Using Ensemble Fitness Ranking (GECCO 2014).

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Raises:
        ValueError: Fitness functions, their weights or distance parameters are invalid.
    """
    uses_candidate_history = True

    def __init__(self, config):
        """Initialize LayeringRanking with the arguments documented on the class."""
        super().__init__(config)
        self.fitness_functions_config = config['fitness_functions']
        if not self.fitness_functions_config:
            raise ValueError('fitness_functions must contain at least one configured fitness function')
        count = len(self.sorting_label_index) if self.sorting_label_index is not None else len(self.criteria_label)
        for entry in self.fitness_functions_config:
            name, params = entry['func'], entry['params']
            if name not in ('lp_norm', 'tchebycheff_norm', 'pbi_norm'):
                raise ValueError(f'Unsupported fitness function: {name}')
            weights = np.asarray(params['weight'], dtype=float)
            if weights.shape != (count,) or not np.isfinite(weights).all() or (weights <= 0).any() \
                    or not np.isclose(weights.sum(), 1.):
                raise ValueError('fitness weight must have one positive finite entry per criterion and sum to 1')
            if name == 'lp_norm' and (not np.isfinite(params['p']) or params['p'] < 1):
                raise ValueError('lp_norm requires finite p >= 1')
            if name == 'pbi_norm' and (not np.isfinite(params['theta']) or params['theta'] <= 0):
                raise ValueError('pbi_norm requires finite theta > 0')

    def calculate_fitness_values(self, criteria_ratings, best_solution):
        """Evaluate each configured distance to a reference solution.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.
            best_solution (numpy.ndarray): Ideal rating vector for the group.

        Returns:
            numpy.ndarray: Matrix of shape (candidates, fitness functions).
        """
        values = np.empty((len(criteria_ratings), len(self.fitness_functions_config)))
        for column, entry in enumerate(self.fitness_functions_config):
            values[:, column] = getattr(self, entry['func'])(criteria_ratings, best_solution, **entry['params'])
        return values

    def cpu_sort_algorithm(self, criteria_ratings):
        """Rank candidates by successive layers of configured fitness values.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.

        Raises:
            ValueError: A fitness function returns a nonfinite cost.
        """
        values = np.asarray(criteria_ratings)
        if not len(values):
            return torch.empty(0, dtype=torch.float64)
        fitness = self.calculate_fitness_values(values, values.max(axis=0))
        if not np.isfinite(fitness).all():
            raise ValueError('fitness functions must return finite costs')
        alive = np.ones(len(values), dtype=bool)
        ranks = np.zeros(len(values), dtype=float)
        layer = 1
        while alive.any():
            indices = np.flatnonzero(alive)
            winners = {indices[np.argmin(fitness[indices, column])] for column in range(fitness.shape[1])}
            selected = list(winners)
            ranks[selected] = layer
            alive[selected] = False
            layer += 1
        return torch.as_tensor(ranks.max() - ranks)

    def sort(self, interaction, criteria_ratings, overall_ratings=None, dominated_scores=None):
        """Rank candidates by successive layers of configured fitness values.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor or None): Reserved overall scores. This method uses
                criterion values only. Default is None.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.

        Raises:
            ValueError: The interaction and score dimensions disagree.
        """
        if len(interaction) != len(criteria_ratings):
            raise ValueError('criteria ratings and interaction lengths must match')
        values = criteria_ratings[:, self.sorting_label_index] if self.sorting_label else criteria_ratings
        scores = torch.zeros(len(values), dtype=torch.float64, device=self.device)
        items = interaction[self.ITEM_ID].detach().cpu().numpy()
        for indices in self.candidate_groups(interaction, dominated_scores):
            # Stable item order makes argmin's first-equal rule explicit.
            ordered = np.asarray(indices)[np.argsort(items[indices], kind='stable')]
            result = self.cpu_sort_algorithm(values[ordered].detach().cpu().numpy())
            scores[ordered.tolist()] = result.to(self.device)
        return scores

    def sort_gpu(self, ratings, num_items, dominated_scores=None):
        """Evaluate consecutive equal-sized user blocks with the CPU routine.

        Args:
            ratings (numpy.ndarray): Rating matrix of shape (rows, criteria) ordered by user.
            num_items (int): Positive number of candidates per complete contiguous user block.
            dominated_scores (array-like or None): Major scores for grouping ties within users when
                supported by the selected path. Default is None.

        Returns:
            numpy.ndarray: Host scores in input order.

        Raises:
            ValueError: The item count is missing or the block layout is unsupported.
        """
        if num_items is None or num_items <= 0 or len(ratings) % num_items:
            raise ValueError('Number of items must define complete per-user candidate blocks')
        scores = np.zeros(len(ratings))
        for start in range(0, len(ratings), num_items):
            indices = np.arange(start, start + num_items)
            groups = [indices]
            if dominated_scores is not None:
                levels = np.asarray(dominated_scores)[indices]
                groups = [indices[levels == level] for level in np.unique(levels)]
            for group in groups:
                scores[group] = self.cpu_sort_algorithm(np.asarray(ratings)[group]).numpy()
        return scores


_preference_notices = {}
_preference_warning = (
    'PreferenceOrderRanking has a known issue in MCRecKit 2.0.0. It compares only leading '
    'criterion prefixes, never uses the last criterion and requires a gap of at least one '
    'rating point. Results depend on criterion order and often tie. It is kept for '
    'compatibility with 1.0.0. See CHANGELOG.md (Known issues). Prefer FastNonDominatedSort or '
    'another method.'
)


def _warn_preference_order():
    """Emit the preference-order warning once in each process."""
    marker = object()
    if _preference_notices.setdefault(os.getpid(), marker) is marker:
        logging.getLogger(__name__).warning(_preference_warning)
        warnings.warn(_preference_warning, UserWarning, stacklevel=3)


class PreferenceOrderRanking(MultiCriteriaSort):
    """Rank by leading criterion prefixes for compatibility with 1.0.0.

    See di Pierro, Khu and Savic, IEEE Transactions on Evolutionary Computation 11(1), 17-45
    (2007).

    Warning:
        Known issue in MCRecKit 2.0.0. The implementation compares only leading prefixes, never
        uses the last criterion and requires a gap of at least one rating point. Results depend
        on criterion order and often tie. See CHANGELOG.md. Prefer FastNonDominatedSort or
        another method.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):
        """Initialize PreferenceOrderRanking with the arguments documented on the class."""
        super().__init__(config)
        _warn_preference_order()

    @staticmethod
    def is_efficient(idx, ratings, k):
        """Test whether a prefix weakly beats all rows with at least one unit gap.

        Args:
            idx (int): Zero-based row index of the candidate.
            ratings (torch.Tensor): Matrix of shape (candidates, criteria) for one group.
            k (int): Length of the leading prefix. The compatibility loop uses zero through the
                criterion count minus one.

        Returns:
            bool: True if all prefix comparisons pass and at least one gap reaches one.
        """
        is_efficient = False
        current_rating = ratings[:, 0:k][idx]
        diff = current_rating - ratings[:, 0:k]
        if diff.ge(0).all() and diff.ge(1).any():
            is_efficient = True

        return is_efficient

    @staticmethod
    @cuda.jit
    def _sort_cuda_kernel(ratings, num_items, ranks):
        """Compare leading rating prefixes within a candidate block."""
        start = cuda.grid(1)
        stride = cuda.gridsize(1)
        num_criteria = ratings.shape[1]

        for idx in range(start, ratings.shape[0], stride):
            # calculate the rating item range for each user
            start_id = math.floor(idx / num_items[0]) * num_items[0]
            end_id = start_id + num_items[0]

            for k in range(num_criteria):
                for i in range(start_id, end_id + 1):
                    break

    def cpu_sort_algorithm(self, criteria_ratings):
        """Rank by leading criterion prefixes for compatibility with 1.0.0.

        Args:
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.

        Returns:
            numpy.ndarray: One score per candidate in the supplied group.
        """

        num_of_criteria = criteria_ratings.shape[1]
        num_of_items = criteria_ratings.shape[0]

        ranks = np.zeros(num_of_items)
        for i in range(num_of_items):
            for k in range(num_of_criteria):
                if self.is_efficient(i, criteria_ratings, k):
                    ranks[i] = num_of_criteria - k
                    break
        return ranks

    def sort_gpu(self, ratings, num_items, dominated_scores=None):
        """Evaluate consecutive user blocks using prefix comparisons.

        Args:
            ratings (torch.Tensor): Rating matrix of shape (rows, criteria) ordered by user.
            num_items (int): Positive number of candidates per complete contiguous user block.
            dominated_scores (array-like or None): Compatibility argument. Prefix comparisons ignore
                this vector. Default is None.

        Returns:
            numpy.ndarray: Host scores in input order.

        Raises:
            ValueError: The item count is missing or the block layout is unsupported.
        """
        if num_items is None:
            raise ValueError('Number of items is not assigned')

        ranks = np.zeros(ratings.shape[0])

        # calculate fitness value for each rating and for all fitness functions
        start_idx = 0
        end_idx = num_items - 1
        while end_idx < ratings.shape[0]:
            user_ratings = ratings[start_idx:end_idx + 1]
            user_ranks = self.cpu_sort_algorithm(user_ratings)
            ranks[start_idx:end_idx + 1] = user_ranks

            start_idx = end_idx + 1
            end_idx += num_items

        return ranks

    def sort(self, interaction, criteria_ratings, overall_ratings, dominated_scores=None):
        """Rank by leading criterion prefixes for compatibility with 1.0.0.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.
            overall_ratings (torch.Tensor): Reserved overall scores. This method uses criterion
                values only.
            dominated_scores (array-like or None): Compatibility argument. Prefix comparisons ignore
                this vector. Default is None.

        Returns:
            torch.Tensor: Scores in input order with larger values preferred.

        Raises:
            ValueError: The interaction and score dimensions disagree.
        """
        if len(criteria_ratings) != len(interaction):
            raise ValueError(f'Number of criteria ratings ({len(criteria_ratings)}) is not the same as number of user '
                             f'item pairs ({len(interaction)})')

        if self.sorting_label:
            sorting_ratings = criteria_ratings[:, self.sorting_label_index]
        else:
            sorting_ratings = criteria_ratings

        num_of_items = interaction.interaction[self.ITEM_ID].unique().shape[0]
        num_of_users_items = interaction.interaction[self.USER_ID].shape[0]

        if num_of_users_items % num_of_items != 0:
            raise ValueError('User item rating is not complete, cannot use this batch sort on GPU ')

        # Process complete user blocks through the compatibility interface.
        dominated_score = self.sort_gpu(sorting_ratings, num_of_items)

        return torch.tensor(dominated_score)


class KDominance(_TorchPairSort):
    """Count nonidentical peers beaten on the required fraction of unequal criteria.

    The required fraction is one divided by one plus dominance_k. See Farina and Amato, IEEE
    Transactions on Systems, Man, and Cybernetics, Part A (2004).

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):

        """Initialize KDominance with the arguments documented on the class."""
        super().__init__(config)

    def cpu_sort_algorithm(self, criteria_ratings):
        """Count nonidentical peers beaten on the required fraction of unequal criteria.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """

        num_ratings = criteria_ratings.shape[0]
        num_criteria = criteria_ratings.shape[1]

        # calculate difference matrix
        dominance_matrix = np.zeros([num_ratings, num_ratings])
        for i, j in itertools.product(range(num_ratings), range(num_ratings)):
            # find difference for each criterion
            diff = criteria_ratings[i] - criteria_ratings[j]

            # find number of criteria for better, equal, and worse
            n_better = len(diff[diff > 0])
            n_equal = len(diff[diff == 0])

            if n_equal < num_criteria and n_better >= (num_criteria - n_equal) / (self.config['dominance_k'] + 1):
                dominance_matrix[i, j] = 1

        # calculate rank
        k_ranks = dominance_matrix.sum(axis=1)

        return torch.tensor(k_ranks)


class EpsilonDominance(_TorchPairSort):
    """Count rows weakly dominated after scaling a candidate by one plus epsilon.

    A candidate dominates a row when every scaled rating reaches the corresponding unscaled
    rating. The comparison includes ties. See Laumanns et al., Evolutionary Computation 10(3),
    2002.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """

    def __init__(self, config):

        """Initialize EpsilonDominance with the arguments documented on the class."""
        super().__init__(config)

    def cpu_sort_algorithm(self, criteria_ratings):
        """Count rows weakly dominated after scaling a candidate by one plus epsilon.

        The CPU path scales first and compares blocks of 128 rows. Counts use double precision.

        Args:
            criteria_ratings (numpy.ndarray): Single group with one candidate per row and one
                criterion per column.

        Returns:
            torch.Tensor: One score per candidate in the supplied group.
        """
        size = len(criteria_ratings)
        scaled = (self.config['epsilon'] + 1) * criteria_ratings
        counts = np.zeros(size, dtype=np.float64)
        for start in range(0, size, 128):
            block = scaled[start:start + 128]
            differences = block[:, None, :] - criteria_ratings[None, :, :]
            dominates = differences.min(axis=-1) >= 0
            counts[start:start + len(block)] = dominates.sum(axis=1)
        return torch.tensor(counts)
