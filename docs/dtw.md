# Dynamic Time Warping (DTW)

Dynamic Time Warping (DTW) is an algorithm for measuring similarity between two temporal sequences that may vary in speed or timing.

## Problem Definition

Given two time series:

- $X = (x_1, x_2, \ldots, x_N)$ of length $N$
- $Y = (y_1, y_2, \ldots, y_M)$ of length $M$

where each $x_i, y_j \in \mathbb{R}^d$ (typically $d = 1$ for univariate series).

Find the optimal warping path $W^* = (w_1^*, \ldots, w_L^*)$ where $w_l = (i_l, j_l)$ that minimizes the total alignment cost:

$$W^* = \arg\min_{W \in \mathcal{W}} \sum_{l=1}^{L} d(x_{i_l}, y_{j_l})$$

where $\mathcal{W}$ denotes the set of all valid warping paths satisfying the boundary, monotonicity, and continuity constraints.
A local distance (or cost) function $d: \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}_{\geq 0}$ that measures the dissimilarity between two points.

## Warping Path

A **warping path** is a sequence of index pairs that defines the alignment between $X$ and $Y$:

$$W = (w_1, w_2, \ldots, w_L)$$

where each $w_l = (i_l, j_l)$ with $i_l \in \{1, \ldots, N\}$ and $j_l \in \{1, \ldots, M\}$.

A valid warping path must satisfy three constraints:

1. **Boundary Condition:** The path starts at $(1, 1)$ and ends at $(N, M)$:
   $$w_1 = (1, 1), \quad w_L = (N, M)$$

   **Variants:**

   - Open-End DTW: $w_1 = (1, 1)$, $w_L = (i, M)$ for any $i$
   - Open-Begin DTW: $w_1 = (i, 1)$ for any $i$, $w_L = (N, M)$
   - Subsequence DTW: $w_1 = (1, j)$, $w_L = (N, j')$ for any $j, j'$

2. **Monotonicity:** The path must not go backward in time:
   $$i_{l+1} \geq i_l, \quad j_{l+1} \geq j_l$$

3. **Continuity (Step Size):** The path can only move to adjacent cells:
   $$i_{l+1} - i_l \leq 1, \quad j_{l+1} - j_l \leq 1$$

Combining monotonicity and continuity, the allowed transitions from $(i, j)$ are:

$$(i, j) \to (i+1, j), \quad (i, j) \to (i, j+1), \quad (i, j) \to (i+1, j+1)$$

## Dynamic Programming Algorithm

The DTW distance can be computed efficiently using dynamic programming.

### Cumulative Cost Matrix

Define the cumulative cost matrix $D$ where $D(i, j)$ represents the minimum cost to align $x_{1:i}$ with $y_{1:j}$:

$$D(i, j) = \min_{W: (1,1) \to (i,j)} \sum_{(i', j') \in W} d(x_{i'}, y_{j'})$$

### Recurrence Relation

**Base Cases:**

$$
\begin{align*}
D(1, 1) &= d(x_1, y_1) \\
D(i, 1) &= D(i-1, 1) + d(x_i, y_1) \quad (i = 2, \ldots, N) \\
D(1, j) &= D(1, j-1) + d(x_1, y_j) \quad (j = 2, \ldots, M)
\end{align*}
$$

**Recursive Case:**

For $i = 2, \ldots, N$ and $j = 2, \ldots, M$:

$$D(i, j) = d(x_i, y_j) + \min\{D(i-1, j), D(i, j-1), D(i-1, j-1)\}$$

**Derivation:**

To reach cell $(i, j)$, the path must come from one of three adjacent cells. The minimum cost to reach $(i, j)$ is the local cost $d(x_i, y_j)$ plus the minimum of the costs to reach each predecessor:

$$
\begin{align*}
D(i, j) &= d(x_i, y_j) + \min \begin{cases}
D(i-1, j-1) & \text{(diagonal move)} \\
D(i-1, j) & \text{(vertical move)} \\
D(i, j-1) & \text{(horizontal move)}
\end{cases}
\end{align*}
$$

The diagonal move $(i-1, j-1) \to (i, j)$ aligns $x_i$ with $y_j$ and advances both sequences.
The vertical move $(i-1, j) \to (i, j)$ aligns $x_i$ with $y_j$ while $y_j$ is repeated.
The horizontal move $(i, j-1) \to (i, j)$ aligns $x_i$ with $y_j$ while $x_i$ is repeated.

**DTW Distance:**

$$\text{DTW}(X, Y) = D(N, M)$$

### Backtracking

To recover the optimal warping path, we trace back from $(N, M)$ to $(1, 1)$:

Starting from $(i, j) = (N, M)$, at each step:

1. If $(i, j) = (1, 1)$, stop
2. Otherwise, move to the predecessor with minimum cost:
   - If $i = 1$: go to $(1, j-1)$
   - Else if $j = 1$: go to $(i-1, 1)$
   - Else: go to $\arg\min\{D(i-1, j-1), D(i-1, j), D(i, j-1)\}$

## Complete Algorithm

**Input:**

- Time series $X = (x_1, \ldots, x_N)$
- Time series $Y = (y_1, \ldots, y_M)$
- Local distance function $d$

**Output:**

- DTW distance $\text{DTW}(X, Y)$
- Optimal warping path $W$

**Procedure:**

```
FORWARD PASS (Cost Matrix Computation):
    # Initialize first cell
    D[1][1] = d(x[1], y[1])

    # Initialize first column
    for i = 2 to N:
        D[i][1] = D[i-1][1] + d(x[i], y[1])

    # Initialize first row
    for j = 2 to M:
        D[1][j] = D[1][j-1] + d(x[1], y[j])

    # Fill the rest of the matrix
    for i = 2 to N:
        for j = 2 to M:
            D[i][j] = d(x[i], y[j]) + min(D[i-1][j-1], D[i-1][j], D[i][j-1])

    dtw_distance = D[N][M]

BACKWARD PASS (Path Recovery):
    # Initialize path with end point
    path = [(N, M)]
    i = N
    j = M

    # Trace back to start
    while i > 1 or j > 1:
        if i == 1:
            j = j - 1
        else if j == 1:
            i = i - 1
        else:
            # Find minimum predecessor
            candidates = [(i-1, j-1), (i-1, j), (i, j-1)]
            costs = [D[i-1][j-1], D[i-1][j], D[i][j-1]]
            min_idx = argmin(costs)
            (i, j) = candidates[min_idx]

        path.append((i, j))

    # Reverse to get path from start to end
    path = reverse(path)

    return dtw_distance, path
```

## Computational Complexity

- **Time Complexity:** $O(NM)$ for computing the full cost matrix
- **Space Complexity:** $O(NM)$ for storing the cost matrix

**Space Optimization:**

If only the DTW distance is needed (not the path), space can be reduced to $O(\min(N, M))$ by storing only two rows (or columns) of the matrix at a time.

## References

1. Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. _IEEE Transactions on Acoustics, Speech, and Signal Processing_, 26(1), 43-49.

2. Berndt, D. J., & Clifford, J. (1994). Using dynamic time warping to find patterns in time series. _KDD Workshop_, 10(16), 359-370.

3. Müller, M. (2007). _Information Retrieval for Music and Motion_. Springer. Chapter 4.

4. Keogh, E., & Ratanamahatana, C. A. (2005). Exact indexing of dynamic time warping. _Knowledge and Information Systems_, 7(3), 358-386.

5. Salvador, S., & Chan, P. (2007). FastDTW: Toward accurate dynamic time warping in linear time and space. _Intelligent Data Analysis_, 11(5), 561-580.
