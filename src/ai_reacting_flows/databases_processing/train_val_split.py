"""
Train / validation split by state, used by LearningDatabase.process_database.

With multiple dt, each state of the database gives one row per dt (_flatten_multi_dt_arrays). A random split
of the rows puts the same state in both sets, with different dt: the validation loss is then computed on
states seen in training. Here all rows of one state go to the same set.

Repeated states (e.g. copies of the kinetic steady state, steady_state_points of the 0D reactors) are
different states of the database: they are not grouped.
"""

import numpy as np
from sklearn.model_selection import train_test_split


def split_by_state(state_of_row, train_size, seed):
    """Rows of the training and validation sets, drawn by state.

    state_of_row: (n_rows) index of the state of each row (with multiple dt: index of the state in the database
    before flattening). train_size: fraction of the states in training [-].
    Returns the indices of the rows of each set (rows_train, rows_val), in the order of the draw.
    With one row per state, the result is the same as train_test_split on the rows."""

    # States numbered 0, 1, ... in the order of their first row
    _, first_row, state_number = np.unique(state_of_row, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first_row))
    state_number = rank[state_number]
    n_states = len(first_row)

    # Random draw of the states
    states_train, states_val = train_test_split(np.arange(n_states), train_size=train_size, random_state=seed)

    # Rows of the states of each set, in the order of the draw of their state
    rows = []
    for states_set in [states_train, states_val]:
        position = np.full(n_states, -1)
        position[states_set] = np.arange(len(states_set))

        rows_set = np.flatnonzero(position[state_number] >= 0)
        rows_set = rows_set[np.argsort(position[state_number[rows_set]], kind="stable")]
        rows.append(rows_set)

    return rows[0], rows[1]
